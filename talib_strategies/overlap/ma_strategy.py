import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class MAStrategy:
    """Moving Average (MA) crossover strategy using TA-Lib

    TA-Lib MA supports multiple types via matype parameter:
        0 = SMA, 1 = EMA, 2 = WMA, 3 = DEMA, 4 = TEMA,
        5 = TRIMA, 6 = KAMA, 7 = MAMA, 8 = T3

    Default: SMA (matype=0) — the simplest, most robust baseline.
    Use matype to switch without rewriting the strategy.

    Signal: fast/slow MA crossover — strict precision mode.
    - LONG: fast MA crosses above slow MA, fast rising, gap small
    - SHORT: fast MA crosses below slow MA, fast falling, gap small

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
                 matype: int = 0,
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
        self.matype = matype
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
        self.fast_ma_series = None
        self.slow_ma_series = None
        self.atr_series = None

        # State
        self.fast_ma_previous = None
        self.slow_ma_previous = None
        self.has_open_position = False
        self.current_capital = None
        self.cooldown_counter = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute fast MA + slow MA + ATR using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        fast_ma = talib.MA(close, timeperiod=self.fast_period, matype=self.matype)
        self.fast_ma_series = fast_ma if fast_ma is not None else np.full(len(data), np.nan)
        valid_fast = int(np.sum(~np.isnan(self.fast_ma_series)))
        print(f"  ✅ MA({self.fast_period}, matype={self.matype}): {valid_fast} valid values")

        slow_ma = talib.MA(close, timeperiod=self.slow_period, matype=self.matype)
        self.slow_ma_series = slow_ma if slow_ma is not None else np.full(len(data), np.nan)
        valid_slow = int(np.sum(~np.isnan(self.slow_ma_series)))
        print(f"  ✅ MA({self.slow_period}, matype={self.matype}): {valid_slow} valid values")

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
        """Generate signal — MA crossover with strict precision filters"""
        if self.fast_ma_series is None or self.slow_ma_series is None:
            return None
        if kline_index >= len(self.fast_ma_series):
            return None

        current_fast = self.fast_ma_series[kline_index]
        current_slow = self.slow_ma_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_fast) or pd.isna(current_slow):
            return None

        # Cooldown
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.fast_ma_previous = current_fast
            self.slow_ma_previous = current_slow
            return None

        if self.has_open_position:
            self.fast_ma_previous = current_fast
            self.slow_ma_previous = current_slow
            return None

        if self.fast_ma_previous is None or self.slow_ma_previous is None:
            self.fast_ma_previous = current_fast
            self.slow_ma_previous = current_slow
            return None

        signal = None

        if self.fast_ma_previous <= self.slow_ma_previous and current_fast > current_slow:
            signal = 'long'
        elif self.fast_ma_previous >= self.slow_ma_previous and current_fast < current_slow:
            signal = 'short'

        # Distance filter — only early crossovers
        if signal is not None and current_atr is not None and current_atr > 0:
            gap = abs(current_fast - current_slow)
            if gap > self.max_gap_atr * current_atr:
                signal = None

        # Momentum filter — fast must move in signal direction
        if signal is not None and self.require_momentum:
            fast_rising = current_fast > self.fast_ma_previous
            fast_falling = current_fast < self.fast_ma_previous
            if signal == 'long' and not fast_rising:
                signal = None
            if signal == 'short' and not fast_falling:
                signal = None

        # Slow trend filter — slow must also move in signal direction
        if signal is not None and self.require_slow_trend:
            slow_rising = current_slow > self.slow_ma_previous
            slow_falling = current_slow < self.slow_ma_previous
            if signal == 'long' and not slow_rising:
                signal = None
            if signal == 'short' and not slow_falling:
                signal = None

        self.fast_ma_previous = current_fast
        self.slow_ma_previous = current_slow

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
# All trades: 1144
# Win: 299 (26.14%)
# Loss: 845 (73.86%)
# Total profit from win trades: $16511.77
# Total loss from loss trades: $17796.68
# Total PnL: $-1284.91
# Average profit per trade: $55.22
# Average loss per trade: $21.06
# Profit/loss ratio: 2.62
#
# 📋 FIRST 5 TRADES:
#   short: entry $87672.63, exit $88040.93, PnL: $-22.00 (-0.44%), reason: stop_loss
#   long: entry $87973.10, exit $87603.68, PnL: $-21.95 (-0.44%), reason: stop_loss
#   short: entry $87567.64, exit $87935.50, PnL: $-21.91 (-0.44%), reason: stop_loss
#   short: entry $87927.31, exit $88296.67, PnL: $-21.86 (-0.44%), reason: stop_loss
#   long: entry $88156.31, exit $89196.35, PnL: $57.48 (1.16%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $63868.51, exit $64136.81, PnL: $-19.16 (-0.44%), reason: stop_loss
#   short: entry $64165.78, exit $64435.33, PnL: $-19.12 (-0.44%), reason: stop_loss
#   long: entry $64592.46, exit $64321.23, PnL: $-19.07 (-0.44%), reason: stop_loss
#   short: entry $64238.08, exit $63479.92, PnL: $50.19 (1.16%), reason: take_profit
#   long: entry $62649.96, exit $62851.51, PnL: $13.13 (0.30%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 548
# Win Rate: 24.82%
# Profit Factor: 0.86
# Sharpe Ratio: -1.52
# Calmar Ratio: -0.80
# Omega Ratio: 0.86
# 📈 Total long return: -1195.44
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 596
# Win Rate: 27.35%
# Profit Factor: 0.99
# Sharpe Ratio: -0.08
# Calmar Ratio: -0.06
# Omega Ratio: 0.99
# 📈 Total short return: -89.47
#
#
# 📊 Total statistic:
# Total trades: 1144 (548 longs + 596 shorts)
# Sharpe Ratio: -1.10
# Calmar Ratio: -0.43
# Omega Ratio: 0.93
# Max Drawdown: -1512.07 (-14.88%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,715.09
# Total return: -12.85%