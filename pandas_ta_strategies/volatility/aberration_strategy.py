import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class AberrationStrategy:
    """Aberration strategy — ATR-based channel breakout

    Aberration = Bollinger Bands with ATR instead of StdDev.
    - Price crosses above SG → LONG
    - Price crosses below XG → SHORT
    - Price returns to ZG → exit

    Trend filter via EMA200.
    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 length: int = 5,
                 atr_length: int = 15,
                 use_trend_filter: bool = True,
                 trend_ema_period: int = 200,
                 atr_period: int = 14,
                 sl_atr_mult: float = 1.0,  # RR 1:3
                 tp_atr_mult: float = 3.0,  # RR 1:3
                 min_sl_pct: float = 0.005,
                 min_tp_pct: float = 0.015,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.60,
                 max_capital_multiple: float = 2.0,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True,
                 initial_capital: float = 10000):
        """Strategy initialization"""
        self.length = length
        self.atr_length = atr_length
        self.use_trend_filter = use_trend_filter
        self.trend_ema_period = trend_ema_period
        self.atr_period = atr_period
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.min_sl_pct = min_sl_pct
        self.min_tp_pct = min_tp_pct
        self.base_position_size_pct = base_position_size_pct
        self.max_position_size_pct = max_position_size_pct
        self.max_capital_multiple = max_capital_multiple
        self.pyramid_multiplier = pyramid_multiplier
        self.reset_after_loss = reset_after_loss
        self.initial_capital = initial_capital

        # Precomputed arrays
        self.zg_series = None  # Middle line
        self.sg_series = None  # Upper band
        self.xg_series = None  # Lower band
        self.ab_atr_series = None  # Aberration ATR
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.price_previous = None
        self.has_open_position = False
        self.current_capital = None
        self.position_signal = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute Aberration + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # Aberration
        aberration_result = ta.aberration(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            length=self.length,
            atr_length=self.atr_length
        )

        if aberration_result is not None and len(aberration_result) > 0:
            cols = aberration_result.columns.tolist()
            print(f"  📋 Aberration columns: {cols}")

            zg_col = [c for c in cols if 'ABER_ZG' in c]
            sg_col = [c for c in cols if 'ABER_SG' in c]
            xg_col = [c for c in cols if 'ABER_XG' in c]
            atr_col = [c for c in cols if 'ABER_ATR' in c]

            if zg_col:
                self.zg_series = aberration_result[zg_col[0]].values
            if sg_col:
                self.sg_series = aberration_result[sg_col[0]].values
            if xg_col:
                self.xg_series = aberration_result[xg_col[0]].values
            if atr_col:
                self.ab_atr_series = aberration_result[atr_col[0]].values

            valid = int(np.sum(~np.isnan(self.sg_series))) if self.sg_series is not None else 0
            print(f"  ✅ Aberration: {valid} valid values")
        else:
            print("  ❌ Aberration calculation failed")
            self.zg_series = np.full(len(data), np.nan)
            self.sg_series = np.full(len(data), np.nan)
            self.xg_series = np.full(len(data), np.nan)

        # ATR (for SL/TP)
        atr_result = ta.atr(high=data['high'], low=data['low'], close=data['close'],
                            length=self.atr_period)
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA200
        if self.use_trend_filter:
            ema_result = ta.ema(close=data['close'], length=self.trend_ema_period)
            self.trend_ema_series = ema_result.values if ema_result is not None else np.full(len(data), np.nan)

        print(f"✅ Precomputed {len(data)} bars")

    def calculate_position_size(self, current_capital: float, price: float) -> float:
        """Anti-martingale + position cap"""
        self.current_capital = current_capital

        if self.last_trade_won and self.pyramid_multiplier > 1.0:
            self.current_position_pct = min(
                self.current_position_pct * self.pyramid_multiplier,
                self.max_position_size_pct
            )
            self.consecutive_wins += 1
        elif self.reset_after_loss:
            self.current_position_pct = self.base_position_size_pct
            self.consecutive_wins = 0

        raw_position_value = current_capital * self.current_position_pct
        max_position_value = self.initial_capital * self.max_capital_multiple

        return min(raw_position_value, max_position_value)

    def take_profit(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        """ATR-based TP (RR 1:3)"""
        if atr is not None and atr > 0 and not np.isnan(atr):
            tp_distance = atr * self.tp_atr_mult
            tp_pct = tp_distance / price
            if tp_pct < self.min_tp_pct:
                tp_distance = price * self.min_tp_pct
            return round(price + tp_distance, 2) if signal == 'long' else round(price - tp_distance, 2)
        return round(price * 1.015, 2) if signal == 'long' else round(price * 0.985, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        """ATR-based SL (RR 1:3)"""
        if atr is not None and atr > 0 and not np.isnan(atr):
            sl_distance = atr * self.sl_atr_mult
            sl_pct = sl_distance / price
            if sl_pct < self.min_sl_pct:
                sl_distance = price * self.min_sl_pct
            return round(price - sl_distance, 2) if signal == 'long' else round(price + sl_distance, 2)
        return round(price * 0.995, 2) if signal == 'long' else round(price * 1.005, 2)

    def on_position_closed(self, pnl: float = None):
        """Called when position closed"""
        self.has_open_position = False
        self.position_signal = None
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — Aberration channel breakout"""
        if self.sg_series is None or self.xg_series is None:
            return None
        if kline_index >= len(self.sg_series):
            return None

        current_sg = self.sg_series[kline_index]
        current_xg = self.xg_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_sg) or pd.isna(current_xg):
            return None

        if self.has_open_position:
            self.price_previous = price
            return None

        if self.price_previous is None:
            self.price_previous = price
            return None

        signal = None

        # Breakout detection
        if self.price_previous <= current_sg and price > current_sg:
            signal = 'long'
        elif self.price_previous >= current_xg and price < current_xg:
            signal = 'short'

        self.price_previous = price

        if signal is None:
            return None

        # Trend filter
        if self.use_trend_filter and self.trend_ema_series is not None:
            current_ema = self.trend_ema_series[kline_index]
            if not np.isnan(current_ema):
                if signal == 'long' and price < current_ema:
                    return None
                if signal == 'short' and price > current_ema:
                    return None

        sl = self.stop_loss(price, signal, current_atr)
        tp = self.take_profit(price, signal, current_atr)

        position_value = self.calculate_position_size(current_capital, price) if current_capital else None

        position = {
            'signal': signal,
            'take_profit': tp,
            'stop_loss': sl,
            'enter_price': price,
            'kline_index': kline_index
        }
        if position_value is not None:
            position['position_value'] = position_value

        self.has_open_position = True
        self.position_signal = signal
        return position


# 🔍 TRADES DEBUG:
# All trades: 1295
# Win: 326 (25.17%)
# Loss: 969 (74.83%)
# Total profit from win trades: $21734.85
# Total loss from loss trades: $24097.59
# Total PnL: $-2362.74
# Average profit per trade: $66.67
# Average loss per trade: $24.87
# Profit/loss ratio: 2.68
#
# 📋 FIRST 5 TRADES:
#   short: entry $87691.53, exit $88147.61, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88152.01, exit $89456.40, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89496.25, exit $89030.96, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $88978.70, exit $89441.48, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $89716.47, exit $89250.03, PnL: $-26.96 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $65139.21, exit $64800.56, PnL: $-24.53 (-0.54%), reason: stop_loss
#   short: entry $64740.13, exit $63781.78, PnL: $55.10 (1.46%), reason: take_profit
#   short: entry $63756.82, exit $62813.03, PnL: $66.61 (1.46%), reason: take_profit
#   short: entry $62607.74, exit $62933.36, PnL: $-24.85 (-0.54%), reason: stop_loss
#   long: entry $62943.39, exit $62851.51, PnL: $-6.34 (-0.17%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 613
# Win Rate: 23.82%
# Profit Factor: 0.83
# Sharpe Ratio: -1.82
# Calmar Ratio: -0.77
# Omega Ratio: 0.85
# 📈 Total long return: -1953.31
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 682
# Win Rate: 26.39%
# Profit Factor: 0.97
# Sharpe Ratio: -0.39
# Calmar Ratio: -0.16
# Omega Ratio: 0.97
# 📈 Total short return: -409.43
#
#
# 📊 Total statistic:
# Total trades: 1295 (613 longs + 682 shorts)
# Sharpe Ratio: -1.52
# Calmar Ratio: -0.47
# Omega Ratio: 0.91
# Max Drawdown: -2529.37 (-25.18%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $7,637.26
# Total return: -23.63%