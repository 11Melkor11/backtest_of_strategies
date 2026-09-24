import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class MidpointStrategy:
    """MidPoint (MIDPOINT) mean-reversion strategy using TA-Lib

    MIDPOINT = (MAX(close, period) + MIN(close, period)) / 2
    It is the midpoint of the highest and lowest close over N bars.

    MIDPOINT is essentially the center of the Donchian channel computed
    on close (not high/low). It represents the "fair value" of the range
    and is a natural mean-reversion anchor.

    Signal: price deviation from MIDPOINT — strict precision mode.
    - LONG: price crosses below MIDPOINT by more than threshold_atr * ATR
    - SHORT: price crosses above MIDPOINT by more than threshold_atr * ATR

    Mean-reversion logic: when price is stretched far from the range
    midpoint, it tends to snap back. The ATR threshold ensures we only
    act on statistically significant deviations, not noise.

    Filters for precision:
    - cooldown: pause N bars after a loss
    - R:R = 1:3 (SL=1.0 ATR, TP=3.0 ATR) → breakeven WR = 25%

    Target: ~1000 trades per 7-month 1m backtest.
    """

    def __init__(self,
                 period: int = 20,
                 atr_period: int = 14,
                 threshold_atr: float = 1.5,
                 cooldown_bars: int = 5,
                 sl_atr_mult: float = 1.0,
                 tp_atr_mult: float = 3.0,
                 min_sl_pct: float = 0.004,
                 min_tp_pct: float = 0.012,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.60,
                 max_capital_multiple: float = 2.0,
                 pyramid_multiplier: float = 1.0,
                 reset_after_loss: bool = True,
                 initial_capital: float = 10000):
        """Strategy initialization"""
        self.period = period
        self.atr_period = atr_period
        self.threshold_atr = threshold_atr
        self.cooldown_bars = cooldown_bars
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
        self.midpoint_series = None
        self.atr_series = None

        # State
        self.prev_price = None
        self.prev_midpoint = None
        self.has_open_position = False
        self.current_capital = None
        self.cooldown_counter = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute MIDPOINT + ATR using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        midpoint = talib.MIDPOINT(close, timeperiod=self.period)
        self.midpoint_series = midpoint if midpoint is not None else np.full(len(data), np.nan)

        valid = int(np.sum(~np.isnan(self.midpoint_series)))
        print(f"  ✅ MIDPOINT({self.period}): {valid} valid values")

        valid_mp = self.midpoint_series[~np.isnan(self.midpoint_series)]
        if len(valid_mp) > 0:
            print(f"📊 MIDPOINT stats: min={valid_mp.min():.2f}, "
                  f"max={valid_mp.max():.2f}, mean={valid_mp.mean():.2f}")

        atr_result = talib.ATR(high, low, close, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)

        print(f"✅ Precomputed {len(data)} bars")

    def calculate_position_size(self, current_capital: float, price: float) -> float:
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
        if atr is not None and atr > 0 and not np.isnan(atr):
            tp_distance = atr * self.tp_atr_mult
            tp_pct = tp_distance / price
            if tp_pct < self.min_tp_pct:
                tp_distance = price * self.min_tp_pct
            return round(price + tp_distance, 2) if signal == 'long' else round(price - tp_distance, 2)
        return round(price * 1.012, 2) if signal == 'long' else round(price * 0.988, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        if atr is not None and atr > 0 and not np.isnan(atr):
            sl_distance = atr * self.sl_atr_mult
            sl_pct = sl_distance / price
            if sl_pct < self.min_sl_pct:
                sl_distance = price * self.min_sl_pct
            return round(price - sl_distance, 2) if signal == 'long' else round(price + sl_distance, 2)
        return round(price * 0.996, 2) if signal == 'long' else round(price * 1.004, 2)

    def on_position_closed(self, pnl: float = None):
        self.has_open_position = False
        if pnl is not None:
            self.last_trade_won = pnl > 0
            if pnl <= 0:
                self.cooldown_counter = self.cooldown_bars

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — MIDPOINT deviation with ATR threshold + cooldown"""
        if self.midpoint_series is None:
            return None
        if kline_index >= len(self.midpoint_series):
            return None

        current_midpoint = self.midpoint_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_midpoint):
            return None

        # Cooldown
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.prev_price = price
            self.prev_midpoint = current_midpoint
            return None

        if self.has_open_position:
            self.prev_price = price
            self.prev_midpoint = current_midpoint
            return None

        if self.prev_price is None or self.prev_midpoint is None:
            self.prev_price = price
            self.prev_midpoint = current_midpoint
            return None

        if current_atr is None or np.isnan(current_atr) or current_atr <= 0:
            self.prev_price = price
            self.prev_midpoint = current_midpoint
            return None

        signal = None
        threshold = self.threshold_atr * current_atr

        # Mean-reversion: price stretched far below/above midpoint
        # Enter on crossover back toward midpoint
        if (self.prev_price >= self.prev_midpoint - threshold
                and price < current_midpoint - threshold):
            signal = 'long'
        elif (self.prev_price <= self.prev_midpoint + threshold
                and price > current_midpoint + threshold):
            signal = 'short'

        self.prev_price = price
        self.prev_midpoint = current_midpoint

        if signal is None:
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
# All trades: 1533
# Win: 422 (27.53%)
# Loss: 1111 (72.47%)
# Total profit from win trades: $24936.99
# Total loss from loss trades: $25060.12
# Total PnL: $-123.14
# Average profit per trade: $59.09
# Average loss per trade: $22.56
# Profit/loss ratio: 2.62
#
# 📋 FIRST 5 TRADES:
#   short: entry $87709.63, exit $88078.08, PnL: $-22.00 (-0.44%), reason: stop_loss
#   long: entry $88303.83, exit $89345.60, PnL: $57.86 (1.16%), reason: take_profit
#   short: entry $89453.55, exit $89829.33, PnL: $-22.08 (-0.44%), reason: stop_loss
#   long: entry $89637.96, exit $89261.55, PnL: $-22.03 (-0.44%), reason: stop_loss
#   long: entry $88742.97, exit $89789.93, PnL: $57.94 (1.16%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $63707.63, exit $63975.26, PnL: $-21.89 (-0.44%), reason: stop_loss
#   long: entry $63887.39, exit $63619.12, PnL: $-21.83 (-0.44%), reason: stop_loss
#   long: entry $63630.76, exit $63363.56, PnL: $-21.78 (-0.44%), reason: stop_loss
#   long: entry $63216.32, exit $62950.86, PnL: $-21.73 (-0.44%), reason: stop_loss
#   long: entry $62619.86, exit $62851.51, PnL: $17.25 (0.35%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 778
# Win Rate: 26.35%
# Profit Factor: 0.94
# Sharpe Ratio: -0.78
# Calmar Ratio: -0.39
# Omega Ratio: 0.94
# 📈 Total long return: -818.79
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 755
# Win Rate: 28.74%
# Profit Factor: 1.06
# Sharpe Ratio: 0.74
# Calmar Ratio: 0.33
# Omega Ratio: 1.06
# 📈 Total short return: 695.65
#
#
# 📊 Total statistic:
# Total trades: 1533 (778 longs + 755 shorts)
# Sharpe Ratio: -0.02
# Calmar Ratio: -0.03
# Omega Ratio: 1.00
# Max Drawdown: -2427.46 (-21.16%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,876.86
# Total return: -1.23%