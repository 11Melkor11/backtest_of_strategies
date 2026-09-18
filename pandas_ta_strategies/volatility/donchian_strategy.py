import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class DonchianStrategy:
    """Donchian Channel strategy — breakout with trend filter

    Donchian Channels = Highest High / Lowest Low over N periods.
    - Price closes above DCU → LONG (breakout up)
    - Price closes below DCL → SHORT (breakout down)

    Trend filter via EMA200.
    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 lower_length: int = 20,
                 upper_length: int = 20,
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
        self.lower_length = lower_length
        self.upper_length = upper_length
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
        """Precompute Donchian + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        donchian_result = ta.donchian(
            high=data['high'],
            low=data['low'],
            lower_length=self.lower_length,
            upper_length=self.upper_length
        )

        if donchian_result is not None and len(donchian_result) > 0:
            cols = donchian_result.columns.tolist()
            print(f"  📋 Donchian columns: {cols}")

            lower_col = [c for c in cols if 'DCL' in c]
            middle_col = [c for c in cols if 'DCM' in c]
            upper_col = [c for c in cols if 'DCU' in c]

            if lower_col:
                self.lower_series = donchian_result[lower_col[0]].values
            if middle_col:
                self.middle_series = donchian_result[middle_col[0]].values
            if upper_col:
                self.upper_series = donchian_result[upper_col[0]].values

            valid = int(np.sum(~np.isnan(self.upper_series))) if self.upper_series is not None else 0
            print(f"  ✅ Donchian: {valid} valid values")

            # Sanity check
            if self.upper_series is not None and self.lower_series is not None:
                sample_idx = 1000
                if sample_idx < len(self.upper_series):
                    print(f"  📊 Sample: UPPER={self.upper_series[sample_idx]:.2f}, "
                          f"MIDDLE={self.middle_series[sample_idx]:.2f}, "
                          f"LOWER={self.lower_series[sample_idx]:.2f}")
        else:
            print("  ❌ Donchian calculation failed")
            self.upper_series = np.full(len(data), np.nan)
            self.middle_series = np.full(len(data), np.nan)
            self.lower_series = np.full(len(data), np.nan)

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
        """Generate signal — Donchian Channel breakout (prev bar)"""
        if self.upper_series is None or self.lower_series is None:
            return None
        if kline_index < 1:  # Need previous bar
            return None
        if kline_index >= len(self.upper_series):
            return None

        # Use PREVIOUS bar's channels — price can break them
        prev_upper = self.upper_series[kline_index - 1]
        prev_lower = self.lower_series[kline_index - 1]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(prev_upper) or pd.isna(prev_lower):
            return None

        if self.has_open_position:
            return None

        signal = None

        # Breakout above PREVIOUS upper → LONG
        if price > prev_upper:
            signal = 'long'
        # Breakout below PREVIOUS lower → SHORT
        elif price < prev_lower:
            signal = 'short'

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
# All trades: 1258
# Win: 319 (25.36%)
# Loss: 939 (74.64%)
# Total profit from win trades: $22237.84
# Total loss from loss trades: $24327.08
# Total PnL: $-2089.24
# Average profit per trade: $69.71
# Average loss per trade: $25.91
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   short: entry $87672.63, exit $88128.62, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88152.01, exit $89456.40, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89496.25, exit $89030.96, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $88978.70, exit $89441.48, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $89716.47, exit $89250.03, PnL: $-26.96 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $64818.62, exit $63859.11, PnL: $57.22 (1.46%), reason: take_profit
#   short: entry $63837.42, exit $62892.43, PnL: $69.16 (1.46%), reason: take_profit
#   short: entry $62868.81, exit $63195.80, PnL: $-25.81 (-0.54%), reason: stop_loss
#   long: entry $63206.12, exit $62877.51, PnL: $-21.43 (-0.54%), reason: stop_loss
#   short: entry $62798.12, exit $62864.09, PnL: $-4.95 (-0.13%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 619
# Win Rate: 23.42%
# Profit Factor: 0.82
# Sharpe Ratio: -2.08
# Calmar Ratio: -0.94
# Omega Ratio: 0.83
# 📈 Total long return: -2175.83
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 639
# Win Rate: 27.23%
# Profit Factor: 1.01
# Sharpe Ratio: 0.14
# Calmar Ratio: 0.04
# Omega Ratio: 1.01
# 📈 Total short return: 86.59
#
#
# 📊 Total statistic:
# Total trades: 1258 (619 longs + 639 shorts)
# Sharpe Ratio: -1.32
# Calmar Ratio: -0.45
# Omega Ratio: 0.92
# Max Drawdown: -2341.57 (-23.08%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $7,910.76
# Total return: -20.89%