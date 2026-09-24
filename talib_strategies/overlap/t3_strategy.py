import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class T3Strategy:
    """Triple Exponential Moving Average (T3) crossover strategy using TA-Lib

    T3 is Tim Tillson's smoother, low-lag moving average built from six
    cascaded EMAs and a volume factor (vfactor). TA-Lib's T3 signature:

        T3(close, timeperiod=5, vfactor=0.7)

    Signal: fast T3 / slow T3 crossover — strict precision mode.
    - LONG: fast T3 crosses above slow T3, fast rising, gap small
    - SHORT: fast T3 crosses below slow T3, fast falling, gap small

    T3 is smoother than EMA/DEMA and reacts with very little overshoot,
    so crossovers are less frequent but cleaner. To reach ~1000 trades,
    we use relatively short periods and standard trend filters.

    Strict filters to maximize win rate on fewer, higher-quality signals:
    - momentum filter: fast must move in signal direction
    - distance filter: |fast - slow| <= max_gap_atr * ATR (early crossover only)
    - slow trend filter: slow must be moving in signal direction
    - cooldown: pause N bars after a loss to avoid chop
    - R:R = 1:3 (SL=1.0 ATR, TP=3.0 ATR) → breakeven WR = 25%

    Target: ~1000 trades per 7-month 1m backtest.
    """

    def __init__(self,
                 fast_period: int = 5,
                 slow_period: int = 15,
                 vfactor: float = 0.7,
                 atr_period: int = 14,
                 max_gap_atr: float = 0.3,
                 require_momentum: bool = True,
                 require_slow_trend: bool = True,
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
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.vfactor = vfactor
        self.atr_period = atr_period
        self.max_gap_atr = max_gap_atr
        self.require_momentum = require_momentum
        self.require_slow_trend = require_slow_trend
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
        self.fast_t3_series = None
        self.slow_t3_series = None
        self.atr_series = None

        # State
        self.fast_t3_previous = None
        self.slow_t3_previous = None
        self.current_capital = None
        self.cooldown_counter = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute fast T3 + slow T3 + ATR using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        fast_t3 = talib.T3(close, timeperiod=self.fast_period, vfactor=self.vfactor)
        self.fast_t3_series = fast_t3 if fast_t3 is not None else np.full(len(data), np.nan)
        valid_fast = int(np.sum(~np.isnan(self.fast_t3_series)))
        print(f"  ✅ T3({self.fast_period}, vfactor={self.vfactor}): {valid_fast} valid values")

        slow_t3 = talib.T3(close, timeperiod=self.slow_period, vfactor=self.vfactor)
        self.slow_t3_series = slow_t3 if slow_t3 is not None else np.full(len(data), np.nan)
        valid_slow = int(np.sum(~np.isnan(self.slow_t3_series)))
        print(f"  ✅ T3({self.slow_period}, vfactor={self.vfactor}): {valid_slow} valid values")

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
        if pnl is not None:
            self.last_trade_won = pnl > 0
            if pnl <= 0:
                self.cooldown_counter = self.cooldown_bars

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — T3 crossover with strict precision filters"""
        if self.fast_t3_series is None or self.slow_t3_series is None:
            return None
        if kline_index >= len(self.fast_t3_series):
            return None

        current_fast = self.fast_t3_series[kline_index]
        current_slow = self.slow_t3_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if np.isnan(current_fast) or np.isnan(current_slow):
            return None

        # Cooldown — do NOT update prev values during cooldown
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            return None

        if self.fast_t3_previous is None or self.slow_t3_previous is None:
            self.fast_t3_previous = current_fast
            self.slow_t3_previous = current_slow
            return None

        signal = None

        if self.fast_t3_previous <= self.slow_t3_previous and current_fast > current_slow:
            signal = 'long'
        elif self.fast_t3_previous >= self.slow_t3_previous and current_fast < current_slow:
            signal = 'short'

        # Distance filter — only early crossovers
        if signal is not None and current_atr is not None and not np.isnan(current_atr) and current_atr > 0:
            gap = abs(current_fast - current_slow)
            if gap > self.max_gap_atr * current_atr:
                signal = None

        # Momentum filter — fast must move in signal direction
        if signal is not None and self.require_momentum:
            fast_rising = current_fast > self.fast_t3_previous
            fast_falling = current_fast < self.fast_t3_previous
            if signal == 'long' and not fast_rising:
                signal = None
            if signal == 'short' and not fast_falling:
                signal = None

        # Slow trend filter — slow must also move in signal direction
        if signal is not None and self.require_slow_trend:
            slow_rising = current_slow > self.slow_t3_previous
            slow_falling = current_slow < self.slow_t3_previous
            if signal == 'long' and not slow_rising:
                signal = None
            if signal == 'short' and not slow_falling:
                signal = None

        self.fast_t3_previous = current_fast
        self.slow_t3_previous = current_slow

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

        return position



# 🔍 TRADES DEBUG:
# All trades: 1052
# Win: 249 (23.67%)
# Loss: 803 (76.33%)
# Total profit from win trades: $12408.91
# Total loss from loss trades: $15249.90
# Total PnL: $-2840.99
# Average profit per trade: $49.83
# Average loss per trade: $18.99
# Profit/loss ratio: 2.62
#
# 📋 FIRST 5 TRADES:
#   short: entry $87914.21, exit $88283.52, PnL: $-22.00 (-0.44%), reason: stop_loss
#   short: entry $88065.79, exit $88435.74, PnL: $-21.96 (-0.44%), reason: stop_loss
#   long: entry $88787.88, exit $88415.04, PnL: $-21.90 (-0.44%), reason: stop_loss
#   long: entry $88984.30, exit $88610.64, PnL: $-21.85 (-0.44%), reason: stop_loss
#   long: entry $88762.58, exit $89809.76, PnL: $57.48 (1.16%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $63823.58, exit $64576.55, PnL: $40.85 (1.16%), reason: take_profit
#   long: entry $63616.96, exit $64367.49, PnL: $41.09 (1.16%), reason: take_profit
#   long: entry $64594.66, exit $64323.42, PnL: $-15.68 (-0.44%), reason: stop_loss
#   short: entry $64273.17, exit $63514.59, PnL: $41.25 (1.16%), reason: take_profit
#   long: entry $62723.87, exit $62851.51, PnL: $6.56 (0.18%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 533
# Win Rate: 22.14%
# Profit Factor: 0.74
# Sharpe Ratio: -3.05
# Calmar Ratio: -0.68
# Omega Ratio: 0.74
# 📈 Total long return: -2011.20
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 519
# Win Rate: 25.24%
# Profit Factor: 0.89
# Sharpe Ratio: -1.19
# Calmar Ratio: -0.28
# Omega Ratio: 0.89
# 📈 Total short return: -829.79
#
#
# 📊 Total statistic:
# Total trades: 1052 (533 longs + 519 shorts)
# Sharpe Ratio: -2.97
# Calmar Ratio: -0.48
# Omega Ratio: 0.81
# Max Drawdown: -2955.07 (-29.55%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $7,159.01
# Total return: -28.41%