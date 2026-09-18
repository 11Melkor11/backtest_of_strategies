import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class CKSPStrategy:
    """Chande Kroll Stop strategy — price crossover both lines

    CKSP builds adaptive stop levels from ATR.
    - LONG: close > both long_stop and short_stop
    - SHORT: close < both long_stop and short_stop

    No min_bars_between, no cooldown.
    Natural filtering via ATR-based stops.

    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 p: int = 10,
                 x: float = 1.0,
                 q: int = 9,
                 tvmode: bool = True,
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
        self.p = p
        self.x = x
        self.q = q
        self.tvmode = tvmode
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
        self.long_stop_series = None
        self.short_stop_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.price_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute CKSP + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        cksp_result = ta.cksp(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            p=self.p,
            x=self.x,
            q=self.q,
            tvmode=self.tvmode
        )

        if cksp_result is not None and len(cksp_result) > 0:
            cols = cksp_result.columns.tolist()
            print(f"  📋 CKSP columns: {cols}")

            long_col = [c for c in cols if 'CKSPl' in c]
            short_col = [c for c in cols if 'CKSPs' in c]

            if long_col:
                self.long_stop_series = cksp_result[long_col[0]].values
            if short_col:
                self.short_stop_series = cksp_result[short_col[0]].values

            valid_long = int(np.sum(~np.isnan(self.long_stop_series))) if self.long_stop_series is not None else 0
            print(f"  ✅ CKSP: {valid_long} valid long_stop values")
        else:
            print("  ❌ CKSP calculation failed")
            self.long_stop_series = np.full(len(data), np.nan)
            self.short_stop_series = np.full(len(data), np.nan)

        atr_result = ta.atr(high=data['high'], low=data['low'], close=data['close'],
                            length=self.atr_period)
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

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
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — price crossover both CKSP lines"""
        if self.long_stop_series is None or self.short_stop_series is None:
            return None
        if kline_index >= len(self.long_stop_series):
            return None

        current_long = self.long_stop_series[kline_index]
        current_short = self.short_stop_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_long) or pd.isna(current_short):
            return None

        if self.has_open_position:
            self.price_previous = price
            return None

        if self.price_previous is None:
            self.price_previous = price
            return None

        signal = None

        # LONG: close > both lines (bullish regime)
        if price > current_long and price > current_short:
            signal = 'long'
        # SHORT: close < both lines (bearish regime)
        elif price < current_long and price < current_short:
            signal = 'short'

        self.price_previous = price

        if signal is None:
            return None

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
        return position


# 🔍 TRADES DEBUG:
# All trades: 1320
# Win: 341 (25.83%)
# Loss: 979 (74.17%)
# Total profit from win trades: $23729.30
# Total loss from loss trades: $25528.66
# Total PnL: $-1799.35
# Average profit per trade: $69.59
# Average loss per trade: $26.08
# Profit/loss ratio: 2.67
#
# 📋 FIRST 5 TRADES:
#   long: entry $87727.17, exit $89025.28, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89082.01, exit $88618.87, PnL: $-32.63 (-0.54%), reason: stop_loss
#   short: entry $88600.44, exit $89061.26, PnL: $-27.11 (-0.54%), reason: stop_loss
#   long: entry $89089.61, exit $88626.44, PnL: $-27.03 (-0.54%), reason: stop_loss
#   short: entry $88501.15, exit $88961.45, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $64818.62, exit $63859.11, PnL: $59.32 (1.46%), reason: take_profit
#   short: entry $63867.81, exit $62922.38, PnL: $71.70 (1.46%), reason: take_profit
#   short: entry $62868.81, exit $63195.80, PnL: $-26.75 (-0.54%), reason: stop_loss
#   long: entry $63206.12, exit $62877.51, PnL: $-22.21 (-0.54%), reason: stop_loss
#   short: entry $62798.12, exit $62864.09, PnL: $-5.13 (-0.13%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 638
# Win Rate: 24.61%
# Profit Factor: 0.87
# Sharpe Ratio: -1.39
# Calmar Ratio: -0.75
# Omega Ratio: 0.88
# 📈 Total long return: -1681.64
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 682
# Win Rate: 26.98%
# Profit Factor: 0.99
# Sharpe Ratio: -0.00
# Calmar Ratio: -0.05
# Omega Ratio: 1.00
# 📈 Total short return: -117.71
#
#
# 📊 Total statistic:
# Total trades: 1320 (638 longs + 682 shorts)
# Sharpe Ratio: -0.95
# Calmar Ratio: -0.40
# Omega Ratio: 0.94
# Max Drawdown: -2340.68 (-22.44%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,200.65
# Total return: -17.99%