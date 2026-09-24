import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class DEMAStrategy:
    """Double Exponential Moving Average (DEMA) crossover strategy using TA-Lib

    DEMA reduces lag vs traditional EMA:
        EMA1 = EMA(close, period)
        EMA2 = EMA(EMA1, period)
        DEMA = 2 * EMA1 - EMA2

    Signal: fast/slow DEMA crossover — strict filtering for precision.
    - LONG: fast DEMA crosses above slow DEMA, fast rising, gap small
    - SHORT: fast DEMA crosses below slow DEMA, fast falling, gap small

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
        self.fast_dema_series = None
        self.slow_dema_series = None
        self.atr_series = None

        # State
        self.fast_dema_previous = None
        self.slow_dema_previous = None
        self.has_open_position = False
        self.current_capital = None
        self.cooldown_counter = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute fast DEMA + slow DEMA + ATR using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        fast_dema = talib.DEMA(close, timeperiod=self.fast_period)
        self.fast_dema_series = fast_dema if fast_dema is not None else np.full(len(data), np.nan)
        valid_fast = int(np.sum(~np.isnan(self.fast_dema_series)))
        print(f"  ✅ DEMA({self.fast_period}): {valid_fast} valid values")

        slow_dema = talib.DEMA(close, timeperiod=self.slow_period)
        self.slow_dema_series = slow_dema if slow_dema is not None else np.full(len(data), np.nan)
        valid_slow = int(np.sum(~np.isnan(self.slow_dema_series)))
        print(f"  ✅ DEMA({self.slow_period}): {valid_slow} valid values")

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
        """Generate signal — DEMA crossover with strict precision filters"""
        if self.fast_dema_series is None or self.slow_dema_series is None:
            return None
        if kline_index >= len(self.fast_dema_series):
            return None

        current_fast = self.fast_dema_series[kline_index]
        current_slow = self.slow_dema_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_fast) or pd.isna(current_slow):
            return None

        # Cooldown
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.fast_dema_previous = current_fast
            self.slow_dema_previous = current_slow
            return None

        if self.has_open_position:
            self.fast_dema_previous = current_fast
            self.slow_dema_previous = current_slow
            return None

        if self.fast_dema_previous is None or self.slow_dema_previous is None:
            self.fast_dema_previous = current_fast
            self.slow_dema_previous = current_slow
            return None

        signal = None

        if self.fast_dema_previous <= self.slow_dema_previous and current_fast > current_slow:
            signal = 'long'
        elif self.fast_dema_previous >= self.slow_dema_previous and current_fast < current_slow:
            signal = 'short'

        # Distance filter — only early crossovers
        if signal is not None and current_atr is not None and current_atr > 0:
            gap = abs(current_fast - current_slow)
            if gap > self.max_gap_atr * current_atr:
                signal = None

        # Momentum filter — fast must move in signal direction
        if signal is not None and self.require_momentum:
            fast_rising = current_fast > self.fast_dema_previous
            fast_falling = current_fast < self.fast_dema_previous
            if signal == 'long' and not fast_rising:
                signal = None
            if signal == 'short' and not fast_falling:
                signal = None

        # Slow trend filter — slow must also move in signal direction
        if signal is not None and self.require_slow_trend:
            slow_rising = current_slow > self.slow_dema_previous
            slow_falling = current_slow < self.slow_dema_previous
            if signal == 'long' and not slow_rising:
                signal = None
            if signal == 'short' and not slow_falling:
                signal = None

        self.fast_dema_previous = current_fast
        self.slow_dema_previous = current_slow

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
# All trades: 1451
# Win: 372 (25.64%)
# Loss: 1079 (74.36%)
# Total profit from win trades: $19641.20
# Total loss from loss trades: $21661.17
# Total PnL: $-2019.97
# Average profit per trade: $52.80
# Average loss per trade: $20.08
# Profit/loss ratio: 2.63
#
# 📋 FIRST 5 TRADES:
#   short: entry $87890.01, exit $88259.23, PnL: $-22.00 (-0.44%), reason: stop_loss
#   long: entry $88198.52, exit $89239.06, PnL: $57.86 (1.16%), reason: take_profit
#   long: entry $89187.62, exit $88813.11, PnL: $-22.07 (-0.44%), reason: stop_loss
#   short: entry $88501.15, exit $88872.93, PnL: $-22.03 (-0.44%), reason: stop_loss
#   long: entry $89774.38, exit $89397.40, PnL: $-21.98 (-0.44%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $63679.77, exit $63412.37, PnL: $-17.69 (-0.44%), reason: stop_loss
#   short: entry $62555.14, exit $62817.93, PnL: $-17.66 (-0.44%), reason: stop_loss
#   short: entry $62776.02, exit $63039.73, PnL: $-17.62 (-0.44%), reason: stop_loss
#   short: entry $62997.50, exit $63262.15, PnL: $-17.58 (-0.44%), reason: stop_loss
#   short: entry $63010.00, exit $62864.09, PnL: $8.43 (0.21%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 742
# Win Rate: 23.85%
# Profit Factor: 0.83
# Sharpe Ratio: -2.24
# Calmar Ratio: -0.74
# Omega Ratio: 0.83
# 📈 Total long return: -1905.27
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 709
# Win Rate: 27.50%
# Profit Factor: 0.99
# Sharpe Ratio: -0.07
# Calmar Ratio: -0.04
# Omega Ratio: 0.99
# 📈 Total short return: -114.70
#
#
# 📊 Total statistic:
# Total trades: 1451 (742 longs + 709 shorts)
# Sharpe Ratio: -1.62
# Calmar Ratio: -0.39
# Omega Ratio: 0.91
# Max Drawdown: -2706.40 (-25.75%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $7,980.03
# Total return: -20.20%