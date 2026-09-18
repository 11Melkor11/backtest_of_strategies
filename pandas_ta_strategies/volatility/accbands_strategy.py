import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class AccelerationBandsStrategy:
    """Acceleration Bands strategy — High/Low-based channel breakout

    Acceleration Bands use High/Low × coefficient (not StdDev).
    - Price crosses above Upper → LONG
    - Price crosses below Lower → SHORT
    - Price returns to Middle → exit

    Trend filter via EMA200.
    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 length: int = 20,
                 c: float = 4.0,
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
        self.c = c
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
        self.upper_series = None
        self.middle_series = None
        self.lower_series = None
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
        """Precompute Acceleration Bands + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        accbands_result = ta.accbands(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            length=self.length,
            c=self.c
        )

        if accbands_result is not None and len(accbands_result) > 0:
            cols = accbands_result.columns.tolist()
            print(f"  📋 Acceleration Bands columns: {cols}")

            upper_col = [c for c in cols if 'ACCBU' in c]
            lower_col = [c for c in cols if 'ACCBL' in c]
            middle_col = [c for c in cols if 'ACCBM' in c]

            if upper_col:
                self.upper_series = accbands_result[upper_col[0]].values
            if lower_col:
                self.lower_series = accbands_result[lower_col[0]].values
            if middle_col:
                self.middle_series = accbands_result[middle_col[0]].values

            valid = int(np.sum(~np.isnan(self.upper_series))) if self.upper_series is not None else 0
            print(f"  ✅ Acceleration Bands: {valid} valid values")

            if self.upper_series is not None and self.middle_series is not None and self.lower_series is not None:
                sample_idx = 1000
                if sample_idx < len(self.upper_series):
                    print(f"  📊 Sample at index {sample_idx}: "
                          f"UPPER={self.upper_series[sample_idx]:.2f}, "
                          f"MIDDLE={self.middle_series[sample_idx]:.2f}, "
                          f"LOWER={self.lower_series[sample_idx]:.2f}")
        else:
            print("  ❌ Acceleration Bands calculation failed")
            self.upper_series = np.full(len(data), np.nan)
            self.lower_series = np.full(len(data), np.nan)
            self.middle_series = np.full(len(data), np.nan)

        # ATR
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
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — Acceleration Bands breakout"""
        if self.upper_series is None or self.lower_series is None:
            return None
        if kline_index >= len(self.upper_series):
            return None

        current_upper = self.upper_series[kline_index]
        current_lower = self.lower_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_upper) or pd.isna(current_lower):
            return None

        if self.has_open_position:
            self.price_previous = price
            return None

        if self.price_previous is None:
            self.price_previous = price
            return None

        signal = None

        # Breakout detection
        if self.price_previous <= current_upper and price > current_upper:
            signal = 'long'
        elif self.price_previous >= current_lower and price < current_lower:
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
        return position


# 🔍 TRADES DEBUG:
# All trades: 1185
# Win: 292 (24.64%)
# Loss: 893 (75.36%)
# Total profit from win trades: $20007.95
# Total loss from loss trades: $22682.21
# Total PnL: $-2674.26
# Average profit per trade: $68.52
# Average loss per trade: $25.40
# Profit/loss ratio: 2.70
#
# 📋 FIRST 5 TRADES:
#   short: entry $87672.63, exit $88128.62, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88152.01, exit $89456.40, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89496.25, exit $89030.96, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $88501.15, exit $88961.45, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $89339.03, exit $88874.56, PnL: $-26.96 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $63993.60, exit $64326.43, PnL: $-19.76 (-0.54%), reason: stop_loss
#   short: entry $64091.59, exit $64424.93, PnL: $-19.71 (-0.54%), reason: stop_loss
#   long: entry $64472.65, exit $64137.46, PnL: $-19.65 (-0.54%), reason: stop_loss
#   short: entry $64091.39, exit $63142.64, PnL: $53.00 (1.46%), reason: take_profit
#   short: entry $63076.19, exit $62864.09, PnL: $13.88 (0.32%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 577
# Win Rate: 22.88%
# Profit Factor: 0.79
# Sharpe Ratio: -2.36
# Calmar Ratio: -0.80
# Omega Ratio: 0.80
# 📈 Total long return: -2314.84
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 608
# Win Rate: 26.32%
# Profit Factor: 0.97
# Sharpe Ratio: -0.44
# Calmar Ratio: -0.12
# Omega Ratio: 0.96
# 📈 Total short return: -359.42
#
#
# 📊 Total statistic:
# Total trades: 1185 (577 longs + 608 shorts)
# Sharpe Ratio: -1.93
# Calmar Ratio: -0.46
# Omega Ratio: 0.88
# Max Drawdown: -2921.74 (-28.70%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $7,325.74
# Total return: -26.74%