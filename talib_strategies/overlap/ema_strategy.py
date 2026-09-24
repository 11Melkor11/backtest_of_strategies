import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class EMAStrategy:
    """Exponential Moving Average (EMA) crossover strategy using TA-Lib

    EMA = exponential moving average with smoothing factor 2/(period+1).

    Signal: fast/slow EMA crossover — strict precision mode.
    - LONG: fast EMA crosses above slow EMA, fast rising, gap small
    - SHORT: fast EMA crosses below slow EMA, fast falling, gap small

    Strict filters to maximize win rate on fewer, higher-quality signals:
    - momentum filter: fast must move in signal direction
    - distance filter: |fast - slow| <= max_gap_atr * ATR (early crossover only)
    - slow trend filter: slow must be moving in signal direction
    - cooldown: pause N bars after a loss to avoid chop
    - R:R = 1:3 (SL=1.0 ATR, TP=3.0 ATR) → breakeven WR = 25%

    Target: ~1000 trades per 7-month 1m backtest.
    """

    def __init__(self,
                 fast_period: int = 9,
                 slow_period: int = 26,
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
        self.fast_ema_series = None
        self.slow_ema_series = None
        self.atr_series = None

        # State
        self.fast_ema_previous = None
        self.slow_ema_previous = None
        self.has_open_position = False
        self.current_capital = None
        self.cooldown_counter = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute fast EMA + slow EMA + ATR using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        fast_ema = talib.EMA(close, timeperiod=self.fast_period)
        self.fast_ema_series = fast_ema if fast_ema is not None else np.full(len(data), np.nan)
        valid_fast = int(np.sum(~np.isnan(self.fast_ema_series)))
        print(f"  ✅ EMA({self.fast_period}): {valid_fast} valid values")

        slow_ema = talib.EMA(close, timeperiod=self.slow_period)
        self.slow_ema_series = slow_ema if slow_ema is not None else np.full(len(data), np.nan)
        valid_slow = int(np.sum(~np.isnan(self.slow_ema_series)))
        print(f"  ✅ EMA({self.slow_period}): {valid_slow} valid values")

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
        """Generate signal — EMA crossover with strict precision filters"""
        if self.fast_ema_series is None or self.slow_ema_series is None:
            return None
        if kline_index >= len(self.fast_ema_series):
            return None

        current_fast = self.fast_ema_series[kline_index]
        current_slow = self.slow_ema_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_fast) or pd.isna(current_slow):
            return None

        # Cooldown
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.fast_ema_previous = current_fast
            self.slow_ema_previous = current_slow
            return None

        if self.has_open_position:
            self.fast_ema_previous = current_fast
            self.slow_ema_previous = current_slow
            return None

        if self.fast_ema_previous is None or self.slow_ema_previous is None:
            self.fast_ema_previous = current_fast
            self.slow_ema_previous = current_slow
            return None

        signal = None

        if self.fast_ema_previous <= self.slow_ema_previous and current_fast > current_slow:
            signal = 'long'
        elif self.fast_ema_previous >= self.slow_ema_previous and current_fast < current_slow:
            signal = 'short'

        # Distance filter — only early crossovers
        if signal is not None and current_atr is not None and current_atr > 0:
            gap = abs(current_fast - current_slow)
            if gap > self.max_gap_atr * current_atr:
                signal = None

        # Momentum filter — fast must move in signal direction
        if signal is not None and self.require_momentum:
            fast_rising = current_fast > self.fast_ema_previous
            fast_falling = current_fast < self.fast_ema_previous
            if signal == 'long' and not fast_rising:
                signal = None
            if signal == 'short' and not fast_falling:
                signal = None

        # Slow trend filter — slow must also move in signal direction
        if signal is not None and self.require_slow_trend:
            slow_rising = current_slow > self.slow_ema_previous
            slow_falling = current_slow < self.slow_ema_previous
            if signal == 'long' and not slow_rising:
                signal = None
            if signal == 'short' and not slow_falling:
                signal = None

        self.fast_ema_previous = current_fast
        self.slow_ema_previous = current_slow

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
# All trades: 1243
# Win: 323 (25.99%)
# Loss: 920 (74.01%)
# Total profit from win trades: $17569.98
# Total loss from loss trades: $19062.31
# Total PnL: $-1492.33
# Average profit per trade: $54.40
# Average loss per trade: $20.72
# Profit/loss ratio: 2.63
#
# 📋 FIRST 5 TRADES:
#   short: entry $87672.13, exit $88040.42, PnL: $-22.00 (-0.44%), reason: stop_loss
#   short: entry $87900.91, exit $88270.17, PnL: $-21.96 (-0.44%), reason: stop_loss
#   short: entry $88252.97, exit $88623.71, PnL: $-21.91 (-0.44%), reason: stop_loss
#   short: entry $88460.35, exit $88831.96, PnL: $-21.86 (-0.44%), reason: stop_loss
#   short: entry $88672.63, exit $89045.13, PnL: $-21.81 (-0.44%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64293.43, exit $64023.45, PnL: $-18.85 (-0.44%), reason: stop_loss
#   long: entry $63943.99, exit $63675.48, PnL: $-18.81 (-0.44%), reason: stop_loss
#   long: entry $63702.27, exit $63434.78, PnL: $-18.77 (-0.44%), reason: stop_loss
#   long: entry $62781.48, exit $62517.85, PnL: $-18.73 (-0.44%), reason: stop_loss
#   long: entry $62649.96, exit $62851.51, PnL: $12.81 (0.30%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 625
# Win Rate: 25.28%
# Profit Factor: 0.89
# Sharpe Ratio: -1.30
# Calmar Ratio: -0.56
# Omega Ratio: 0.89
# 📈 Total long return: -1073.51
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 618
# Win Rate: 26.70%
# Profit Factor: 0.96
# Sharpe Ratio: -0.46
# Calmar Ratio: -0.22
# Omega Ratio: 0.96
# 📈 Total short return: -418.82
#
#
# 📊 Total statistic:
# Total trades: 1243 (625 longs + 618 shorts)
# Sharpe Ratio: -1.24
# Calmar Ratio: -0.39
# Omega Ratio: 0.92
# Max Drawdown: -1975.76 (-19.13%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,507.67
# Total return: -14.92%



#

