import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class TRIMAStrategy:
    """Triangular Moving Average (TRIMA) crossover strategy using TA-Lib

    TRIMA is a double-smoothed SMA: it applies an SMA to an SMA, giving
    a triangular weighting that emphasizes the middle of the window.
    The result is smoother than SMA and much smoother than EMA — it is
    the slowest of the MA family and produces the cleanest, but rarest,
    crossovers.

    TA-Lib signature:
        TRIMA(close, timeperiod=30)

    Signal: fast TRIMA / slow TRIMA crossover — strict precision mode.
    - LONG: fast TRIMA crosses above slow TRIMA, fast rising, gap small
    - SHORT: fast TRIMA crosses below slow TRIMA, fast falling, gap small

    Strict filters to maximize win rate on fewer, higher-quality signals:
    - momentum filter: fast must move in signal direction
    - distance filter: |fast - slow| <= max_gap_atr * ATR (early crossover only)
    - slow trend filter: slow must be moving in signal direction
    - cooldown: pause N bars after a loss to avoid chop
    - R:R = 1:3 (SL=1.0 ATR, TP=3.0 ATR) → breakeven WR = 25%

    Because TRIMA is so smooth, its crossovers are rare. To reach
    ~1000 trades per 7-month 1m backtest, periods are shorter than
    the default 30.

    Target: ~1000 trades per 7-month 1m backtest.
    """

    def __init__(self,
                 fast_period: int = 10,
                 slow_period: int = 25,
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
        self.fast_trima_series = None
        self.slow_trima_series = None
        self.atr_series = None

        # State
        self.fast_trima_previous = None
        self.slow_trima_previous = None
        self.current_capital = None
        self.cooldown_counter = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute fast TRIMA + slow TRIMA + ATR using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        fast_trima = talib.TRIMA(close, timeperiod=self.fast_period)
        self.fast_trima_series = fast_trima if fast_trima is not None else np.full(len(data), np.nan)
        valid_fast = int(np.sum(~np.isnan(self.fast_trima_series)))
        print(f"  ✅ TRIMA({self.fast_period}): {valid_fast} valid values")

        slow_trima = talib.TRIMA(close, timeperiod=self.slow_period)
        self.slow_trima_series = slow_trima if slow_trima is not None else np.full(len(data), np.nan)
        valid_slow = int(np.sum(~np.isnan(self.slow_trima_series)))
        print(f"  ✅ TRIMA({self.slow_period}): {valid_slow} valid values")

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
        """Generate signal — TRIMA crossover with strict precision filters"""
        if self.fast_trima_series is None or self.slow_trima_series is None:
            return None
        if kline_index >= len(self.fast_trima_series):
            return None

        current_fast = self.fast_trima_series[kline_index]
        current_slow = self.slow_trima_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if np.isnan(current_fast) or np.isnan(current_slow):
            return None

        # Cooldown — do NOT update prev values during cooldown
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            return None

        if self.fast_trima_previous is None or self.slow_trima_previous is None:
            self.fast_trima_previous = current_fast
            self.slow_trima_previous = current_slow
            return None

        signal = None

        if self.fast_trima_previous <= self.slow_trima_previous and current_fast > current_slow:
            signal = 'long'
        elif self.fast_trima_previous >= self.slow_trima_previous and current_fast < current_slow:
            signal = 'short'

        # Distance filter — only early crossovers
        if signal is not None and current_atr is not None and not np.isnan(current_atr) and current_atr > 0:
            gap = abs(current_fast - current_slow)
            if gap > self.max_gap_atr * current_atr:
                signal = None

        # Momentum filter — fast must move in signal direction
        if signal is not None and self.require_momentum:
            fast_rising = current_fast > self.fast_trima_previous
            fast_falling = current_fast < self.fast_trima_previous
            if signal == 'long' and not fast_rising:
                signal = None
            if signal == 'short' and not fast_falling:
                signal = None

        # Slow trend filter — slow must also move in signal direction
        if signal is not None and self.require_slow_trend:
            slow_rising = current_slow > self.slow_trima_previous
            slow_falling = current_slow < self.slow_trima_previous
            if signal == 'long' and not slow_rising:
                signal = None
            if signal == 'short' and not slow_falling:
                signal = None

        self.fast_trima_previous = current_fast
        self.slow_trima_previous = current_slow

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
# All trades: 854
# Win: 246 (28.81%)
# Loss: 608 (71.19%)
# Total profit from win trades: $15534.35
# Total loss from loss trades: $14663.68
# Total PnL: $870.67
# Average profit per trade: $63.15
# Average loss per trade: $24.12
# Profit/loss ratio: 2.62
#
# 📋 FIRST 5 TRADES:
#   short: entry $87914.41, exit $88283.72, PnL: $-22.00 (-0.44%), reason: stop_loss
#   short: entry $88065.79, exit $88435.74, PnL: $-21.96 (-0.44%), reason: stop_loss
#   long: entry $88549.95, exit $89594.63, PnL: $57.73 (1.16%), reason: take_profit
#   short: entry $89331.87, exit $89707.13, PnL: $-22.03 (-0.44%), reason: stop_loss
#   short: entry $89999.90, exit $90377.98, PnL: $-21.99 (-0.44%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $64108.39, exit $64377.70, PnL: $-23.99 (-0.44%), reason: stop_loss
#   long: entry $64607.06, exit $64335.77, PnL: $-23.93 (-0.44%), reason: stop_loss
#   long: entry $64381.04, exit $64110.69, PnL: $-23.88 (-0.44%), reason: stop_loss
#   short: entry $63851.51, exit $63097.92, PnL: $62.84 (1.16%), reason: take_profit
#   long: entry $62768.18, exit $62504.60, PnL: $-23.96 (-0.44%), reason: stop_loss
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 412
# Win Rate: 27.67%
# Profit Factor: 1.00
# Sharpe Ratio: 0.07
# Calmar Ratio: -0.01
# Omega Ratio: 1.01
# 📈 Total long return: -6.25
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 442
# Win Rate: 29.86%
# Profit Factor: 1.12
# Sharpe Ratio: 1.08
# Calmar Ratio: 0.92
# Omega Ratio: 1.12
# 📈 Total short return: 876.92
#
#
# 📊 Total statistic:
# Total trades: 854 (412 longs + 442 shorts)
# Sharpe Ratio: 0.84
# Calmar Ratio: 0.46
# Omega Ratio: 1.07
# Max Drawdown: -1123.68 (-9.45%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,870.67
# Total return: 8.71%