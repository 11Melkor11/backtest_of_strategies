import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class ZLEMAStrategy:
    """Zero-Lag Exponential Moving Average (ZLEMA) crossover strategy.

    ZLEMA is NOT available as a standalone function in open-source TA-Lib.
    It is computed manually using the standard formula shipped by TA-Lib's
    reference implementations and confirmed by multiple sources:

        lag  = int((period - 1) / 2)
        d    = 2 * price - price[lag bars ago]
        ZLEMA = EMA(d, period)

    TA-Lib's EMA is used for the inner smoothing step, which is exactly
    what the reference TA-Lib ZLEMA does [citation:1].

    Note: ZLEMA tracks price very closely and produces many crossovers
    in chop. The distance + slope filters below are essential to
    suppress whipsaws on 1m data [citation:4].

    Signal: fast ZLEMA / slow ZLEMA crossover — strict precision mode.
    - LONG: fast ZLEMA crosses above slow ZLEMA, fast rising, gap small
    - SHORT: fast ZLEMA crosses below slow ZLEMA, fast falling, gap small

    Filters:
    - momentum filter: fast must move in signal direction
    - distance filter: |fast - slow| <= max_gap_atr * ATR (early crossover only)
    - slow trend filter: slow must be moving in signal direction
    - cooldown: pause N bars after a loss
    - R:R = 1:3 (SL=1.0 ATR, TP=3.0 ATR) → breakeven WR = 25%

    Target: ~1000 trades per 7-month 1m backtest.
    """

    def __init__(self,
                 fast_period: int = 9,
                 slow_period: int = 21,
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
        self.fast_zlema_series = None
        self.slow_zlema_series = None
        self.atr_series = None

        # State
        self.fast_zlema_previous = None
        self.slow_zlema_previous = None
        self.current_capital = None
        self.cooldown_counter = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    @staticmethod
    def _zlema(close: np.ndarray, period: int) -> np.ndarray:
        """ZLEMA built from TA-Lib EMA with de-lagged input.

        lag = int((period - 1) / 2)
        d   = 2 * close - close[lag]
        ZLEMA = EMA(d, period)
        """
        lag = int((period - 1) / 2)
        n = len(close)

        d = np.full(n, np.nan)
        if lag > 0 and lag < n:
            d[lag:] = 2.0 * close[lag:] - close[:-lag]
        elif lag == 0:
            d = close.copy()

        # EMA needs valid values; pass only the valid segment
        # to avoid TA-Lib returning all NaN from the leading NaNs.
        result = np.full(n, np.nan)
        valid_mask = ~np.isnan(d)
        if np.sum(valid_mask) >= period:
            valid_d = d[valid_mask]
            ema_vals = talib.EMA(valid_d, timeperiod=period)
            # Map back to original positions
            result[valid_mask] = ema_vals

        return result

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute fast ZLEMA + slow ZLEMA + ATR using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        fast_zlema = self._zlema(close, self.fast_period)
        self.fast_zlema_series = fast_zlema
        valid_fast = int(np.sum(~np.isnan(fast_zlema)))
        print(f"  ✅ ZLEMA({self.fast_period}): {valid_fast} valid values")

        slow_zlema = self._zlema(close, self.slow_period)
        self.slow_zlema_series = slow_zlema
        valid_slow = int(np.sum(~np.isnan(slow_zlema)))
        print(f"  ✅ ZLEMA({self.slow_period}): {valid_slow} valid values")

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
        """Generate signal — ZLEMA crossover with strict precision filters"""
        if self.fast_zlema_series is None or self.slow_zlema_series is None:
            return None
        if kline_index >= len(self.fast_zlema_series):
            return None

        current_fast = self.fast_zlema_series[kline_index]
        current_slow = self.slow_zlema_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if np.isnan(current_fast) or np.isnan(current_slow):
            return None

        # Cooldown — do NOT update prev values during cooldown
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            return None

        if self.fast_zlema_previous is None or self.slow_zlema_previous is None:
            self.fast_zlema_previous = current_fast
            self.slow_zlema_previous = current_slow
            return None

        signal = None

        if self.fast_zlema_previous <= self.slow_zlema_previous and current_fast > current_slow:
            signal = 'long'
        elif self.fast_zlema_previous >= self.slow_zlema_previous and current_fast < current_slow:
            signal = 'short'

        # Distance filter — only early crossovers
        if signal is not None and current_atr is not None and not np.isnan(current_atr) and current_atr > 0:
            gap = abs(current_fast - current_slow)
            if gap > self.max_gap_atr * current_atr:
                signal = None

        # Momentum filter — fast must move in signal direction
        if signal is not None and self.require_momentum:
            fast_rising = current_fast > self.fast_zlema_previous
            fast_falling = current_fast < self.fast_zlema_previous
            if signal == 'long' and not fast_rising:
                signal = None
            if signal == 'short' and not fast_falling:
                signal = None

        # Slow trend filter — slow must also move in signal direction
        if signal is not None and self.require_slow_trend:
            slow_rising = current_slow > self.slow_zlema_previous
            slow_falling = current_slow < self.slow_zlema_previous
            if signal == 'long' and not slow_rising:
                signal = None
            if signal == 'short' and not slow_falling:
                signal = None

        self.fast_zlema_previous = current_fast
        self.slow_zlema_previous = current_slow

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
# All trades: 1452
# Win: 379 (26.10%)
# Loss: 1073 (73.90%)
# Total profit from win trades: $20371.62
# Total loss from loss trades: $21993.93
# Total PnL: $-1622.32
# Average profit per trade: $53.75
# Average loss per trade: $20.50
# Profit/loss ratio: 2.62
#
# 📋 FIRST 5 TRADES:
#   long: entry $87726.77, exit $88761.74, PnL: $57.99 (1.16%), reason: take_profit
#   long: entry $88783.18, exit $88410.36, PnL: $-22.12 (-0.44%), reason: stop_loss
#   short: entry $88379.56, exit $88750.82, PnL: $-22.08 (-0.44%), reason: stop_loss
#   short: entry $88790.52, exit $89163.52, PnL: $-22.03 (-0.44%), reason: stop_loss
#   long: entry $89208.92, exit $88834.32, PnL: $-21.98 (-0.44%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $64622.34, exit $64893.81, PnL: $-18.27 (-0.44%), reason: stop_loss
#   short: entry $64818.32, exit $65090.61, PnL: $-18.23 (-0.44%), reason: stop_loss
#   short: entry $65070.19, exit $64302.21, PnL: $47.97 (1.16%), reason: take_profit
#   short: entry $64273.17, exit $63514.59, PnL: $48.24 (1.16%), reason: take_profit
#   short: entry $63076.19, exit $62864.09, PnL: $13.23 (0.32%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 713
# Win Rate: 24.68%
# Profit Factor: 0.86
# Sharpe Ratio: -1.73
# Calmar Ratio: -0.80
# Omega Ratio: 0.86
# 📈 Total long return: -1540.40
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 739
# Win Rate: 27.47%
# Profit Factor: 0.99
# Sharpe Ratio: -0.08
# Calmar Ratio: -0.04
# Omega Ratio: 0.99
# 📈 Total short return: -81.91
#
#
# 📊 Total statistic:
# Total trades: 1452 (713 longs + 739 shorts)
# Sharpe Ratio: -1.25
# Calmar Ratio: -0.42
# Omega Ratio: 0.93
# Max Drawdown: -1923.15 (-19.12%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,377.68
# Total return: -16.22%