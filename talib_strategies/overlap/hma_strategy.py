import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class HMAStrategy:
    """Hull Moving Average (HMA) crossover strategy using TA-Lib

    HMA(n) = WMA(2 * WMA(n/2) - WMA(n), sqrt(n))

    Signal: fast/slow HMA crossover — strict filtering for precision.
    - LONG: fast HMA crosses above slow HMA, fast rising, gap small
    - SHORT: fast HMA crosses below slow HMA, fast falling, gap small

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
        self.fast_hma_series = None
        self.slow_hma_series = None
        self.atr_series = None

        # State
        self.fast_hma_previous = None
        self.slow_hma_previous = None
        self.has_open_position = False
        self.current_capital = None
        self.cooldown_counter = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    @staticmethod
    def _hma(close: np.ndarray, period: int) -> np.ndarray:
        half_period = max(1, int(period / 2))
        sqrt_period = max(1, int(np.sqrt(period)))
        wma_half = talib.WMA(close, timeperiod=half_period)
        wma_full = talib.WMA(close, timeperiod=period)
        raw = 2.0 * wma_half - wma_full
        hma = talib.WMA(raw, timeperiod=sqrt_period)
        return hma

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute fast HMA + slow HMA + ATR using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        fast_hma = self._hma(close, self.fast_period)
        self.fast_hma_series = fast_hma if fast_hma is not None else np.full(len(data), np.nan)
        valid_fast = int(np.sum(~np.isnan(self.fast_hma_series)))
        print(f"  ✅ HMA({self.fast_period}): {valid_fast} valid values")

        slow_hma = self._hma(close, self.slow_period)
        self.slow_hma_series = slow_hma if slow_hma is not None else np.full(len(data), np.nan)
        valid_slow = int(np.sum(~np.isnan(self.slow_hma_series)))
        print(f"  ✅ HMA({self.slow_period}): {valid_slow} valid values")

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
        """Generate signal — HMA crossover with strict precision filters"""
        if self.fast_hma_series is None or self.slow_hma_series is None:
            return None
        if kline_index >= len(self.fast_hma_series):
            return None

        current_fast = self.fast_hma_series[kline_index]
        current_slow = self.slow_hma_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_fast) or pd.isna(current_slow):
            return None

        # Cooldown
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.fast_hma_previous = current_fast
            self.slow_hma_previous = current_slow
            return None

        if self.has_open_position:
            self.fast_hma_previous = current_fast
            self.slow_hma_previous = current_slow
            return None

        if self.fast_hma_previous is None or self.slow_hma_previous is None:
            self.fast_hma_previous = current_fast
            self.slow_hma_previous = current_slow
            return None

        signal = None

        if self.fast_hma_previous <= self.slow_hma_previous and current_fast > current_slow:
            signal = 'long'
        elif self.fast_hma_previous >= self.slow_hma_previous and current_fast < current_slow:
            signal = 'short'

        # Distance filter — only early crossovers
        if signal is not None and current_atr is not None and current_atr > 0:
            gap = abs(current_fast - current_slow)
            if gap > self.max_gap_atr * current_atr:
                signal = None

        # Momentum filter — fast must move in signal direction
        if signal is not None and self.require_momentum:
            fast_rising = current_fast > self.fast_hma_previous
            fast_falling = current_fast < self.fast_hma_previous
            if signal == 'long' and not fast_rising:
                signal = None
            if signal == 'short' and not fast_falling:
                signal = None

        # Slow trend filter — slow must also move in signal direction
        if signal is not None and self.require_slow_trend:
            slow_rising = current_slow > self.slow_hma_previous
            slow_falling = current_slow < self.slow_hma_previous
            if signal == 'long' and not slow_rising:
                signal = None
            if signal == 'short' and not slow_falling:
                signal = None

        self.fast_hma_previous = current_fast
        self.slow_hma_previous = current_slow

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
# All trades: 1307
# Win: 335 (25.63%)
# Loss: 972 (74.37%)
# Total profit from win trades: $17562.89
# Total loss from loss trades: $19437.98
# Total PnL: $-1875.09
# Average profit per trade: $52.43
# Average loss per trade: $20.00
# Profit/loss ratio: 2.62
#
# 📋 FIRST 5 TRADES:
#   long: entry $87815.88, exit $88851.90, PnL: $57.99 (1.16%), reason: take_profit
#   short: entry $88760.72, exit $89133.59, PnL: $-22.13 (-0.44%), reason: stop_loss
#   long: entry $89208.92, exit $88834.32, PnL: $-22.07 (-0.44%), reason: stop_loss
#   short: entry $88501.15, exit $88872.93, PnL: $-22.03 (-0.44%), reason: stop_loss
#   short: entry $89056.99, exit $89431.10, PnL: $-21.99 (-0.44%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64051.20, exit $64806.86, PnL: $46.70 (1.16%), reason: take_profit
#   short: entry $64795.52, exit $65067.72, PnL: $-17.83 (-0.44%), reason: stop_loss
#   long: entry $64747.07, exit $64475.19, PnL: $-17.78 (-0.44%), reason: stop_loss
#   short: entry $64273.17, exit $63514.59, PnL: $46.79 (1.16%), reason: take_profit
#   short: entry $63076.19, exit $62864.09, PnL: $12.83 (0.32%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 643
# Win Rate: 23.33%
# Profit Factor: 0.80
# Sharpe Ratio: -2.47
# Calmar Ratio: -0.98
# Omega Ratio: 0.80
# 📈 Total long return: -1963.44
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 664
# Win Rate: 27.86%
# Profit Factor: 1.01
# Sharpe Ratio: 0.15
# Calmar Ratio: 0.04
# Omega Ratio: 1.01
# 📈 Total short return: 88.36
#
#
# 📊 Total statistic:
# Total trades: 1307 (643 longs + 664 shorts)
# Sharpe Ratio: -1.58
# Calmar Ratio: -0.47
# Omega Ratio: 0.91
# Max Drawdown: -2003.79 (-19.92%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,124.91
# Total return: -18.75%