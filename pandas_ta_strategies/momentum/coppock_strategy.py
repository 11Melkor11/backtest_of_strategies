import pandas as pd
import numpy as np
from typing import Optional, Dict
from collections import deque


class CoppockStrategy:
    """Coppock Curve strategy — INCREMENTAL version

    Key principles:
    - NO precompute — everything calculated bar-by-bar
    - True no look-ahead bias
    - Zero-line crossover signals (classic Coppock logic)
    - ATR-based SL/TP with minimum floors
    - Anti-martingale position sizing

    Note: Coppock was designed for MONTHLY charts. On 1m, use much larger periods.
    """

    def __init__(self,
                 length: int = 10,  # WMA period
                 fast: int = 110,  # Fast ROC period (adapted for 1m)
                 slow: int = 140,  # Slow ROC period (adapted for 1m)
                 atr_period: int = 14,
                 sl_atr_mult: float = 2.0,
                 tp_atr_mult: float = 4.0,
                 min_sl_pct: float = 0.004,
                 min_tp_pct: float = 0.006,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.95,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True):
        """
        Strategy initialization

        Args:
            length: WMA period for smoothing
            fast: Fast ROC period
            slow: Slow ROC period
            atr_period: ATR period
            sl_atr_mult: ATR multiplier for stop loss
            tp_atr_mult: ATR multiplier for take profit
            min_sl_pct: minimum SL percentage
            min_tp_pct: minimum TP percentage
            base_position_size_pct: base position size
            max_position_size_pct: maximum position size
            pyramid_multiplier: anti-martingale multiplier
            reset_after_loss: reset position after loss
        """
        self.length = length
        self.fast = fast
        self.slow = slow
        self.atr_period = atr_period
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.min_sl_pct = min_sl_pct
        self.min_tp_pct = min_tp_pct
        self.base_position_size_pct = base_position_size_pct
        self.max_position_size_pct = max_position_size_pct
        self.pyramid_multiplier = pyramid_multiplier
        self.reset_after_loss = reset_after_loss

        # === INCREMENTAL DATA STORAGE ===
        # We need close prices for ROC calculation
        self.close_history = deque(maxlen=max(self.fast, self.slow) + 1)

        # ROC values history (for WMA calculation)
        self.roc_sum_history = deque(maxlen=self.length)

        # ATR state
        self.prev_close_atr = None
        self.tr_history = deque(maxlen=atr_period)

        # Current Coppock value
        self.coppock_previous = None

        # State
        self.has_open_position = False
        self.current_capital = None
        self.position_signal = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def _calculate_roc(self, period: int) -> Optional[float]:
        """Calculate ROC for given period from history"""
        if len(self.close_history) <= period:
            return None

        current_close = self.close_history[-1]
        past_close = self.close_history[-(period + 1)]

        if past_close == 0:
            return 0.0

        return ((current_close - past_close) / past_close) * 100

    def _calculate_wma(self, values: list, period: int) -> Optional[float]:
        """Calculate Weighted Moving Average"""
        if len(values) < period:
            return None

        recent = values[-period:]
        weights = np.arange(1, period + 1)
        return float(np.sum(np.array(recent) * weights) / np.sum(weights))

    def _update_coppock_incremental(self, close: float) -> Optional[float]:
        """
        Update Coppock Curve incrementally.

        Coppock = WMA(ROC(fast) + ROC(slow), length)
        """
        self.close_history.append(close)

        # Calculate both ROCs
        roc_fast = self._calculate_roc(self.fast)
        roc_slow = self._calculate_roc(self.slow)

        if roc_fast is None or roc_slow is None:
            return None

        # Sum of ROCs
        roc_sum = roc_fast + roc_slow
        self.roc_sum_history.append(roc_sum)

        # WMA of ROC sums
        if len(self.roc_sum_history) < self.length:
            return None

        coppock = self._calculate_wma(list(self.roc_sum_history), self.length)
        return coppock

    def _update_atr_incremental(self, high: float, low: float, close: float) -> Optional[float]:
        """Update ATR incrementally"""
        if self.prev_close_atr is None:
            tr = high - low
            self.prev_close_atr = close
        else:
            tr = max(
                high - low,
                abs(high - self.prev_close_atr),
                abs(low - self.prev_close_atr)
            )
            self.prev_close_atr = close

        self.tr_history.append(tr)

        if len(self.tr_history) < self.atr_period:
            return None

        return sum(self.tr_history) / len(self.tr_history)

    def calculate_position_size(self, current_capital: float, price: float) -> float:
        """Calculate position size with anti-martingale"""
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

        return current_capital * self.current_position_pct

    def take_profit(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        """ATR-based TP with minimum % floor"""
        if atr is not None and atr > 0 and not np.isnan(atr):
            tp_distance = atr * self.tp_atr_mult
            tp_pct = tp_distance / price
            if tp_pct < self.min_tp_pct:
                tp_distance = price * self.min_tp_pct
            if signal == 'long':
                return round(price + tp_distance, 2)
            else:
                return round(price - tp_distance, 2)
        else:
            return round(price * 1.02, 2) if signal == 'long' else round(price * 0.98, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        """ATR-based SL with minimum % floor"""
        if atr is not None and atr > 0 and not np.isnan(atr):
            sl_distance = atr * self.sl_atr_mult
            sl_pct = sl_distance / price
            if sl_pct < self.min_sl_pct:
                sl_distance = price * self.min_sl_pct
            if signal == 'long':
                return round(price - sl_distance, 2)
            else:
                return round(price + sl_distance, 2)
        else:
            return round(price * 0.99, 2) if signal == 'long' else round(price * 1.01, 2)

    def on_position_closed(self, pnl: float = None):
        """Called when position closed"""
        self.has_open_position = False
        self.position_signal = None
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — INCREMENTAL, no look-ahead"""
        if high is None:
            high = price
        if low is None:
            low = price

        # 1. UPDATE COPPOCK INCREMENTALLY
        current_coppock = self._update_coppock_incremental(price)
        if current_coppock is None:
            return None

        # 2. UPDATE ATR
        current_atr = self._update_atr_incremental(high, low, price)

        # 3. CHECK FOR POSITION
        if self.has_open_position:
            self.coppock_previous = current_coppock
            return None

        # 4. GENERATE SIGNAL (zero-line crossover)
        signal = None
        if self.coppock_previous is not None:
            # Cross above 0 → LONG (classic Coppock buy signal)
            if self.coppock_previous <= 0 and current_coppock > 0:
                signal = 'long'
            # Cross below 0 → SHORT
            elif self.coppock_previous >= 0 and current_coppock < 0:
                signal = 'short'

        # Update previous
        self.coppock_previous = current_coppock

        if signal is None:
            return None

        # 5. BUILD POSITION
        sl = self.stop_loss(price, signal, current_atr)
        tp = self.take_profit(price, signal, current_atr)

        if current_capital is not None:
            position_value = self.calculate_position_size(current_capital, price)
        else:
            position_value = None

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
        self.position_signal = signal
        return position

# 🔍 TRADES DEBUG:
# All trades: 1242
# Win: 497 (40.02%)
# Loss: 745 (59.98%)
# Total profit from win trades: $15875.07
# Total loss from loss trades: $18404.99
# Total PnL: $-2529.92
# Average profit per trade: $31.94
# Average loss per trade: $24.70
# Profit/loss ratio: 1.29
#
# 📋 FIRST 5 TRADES:
#   short: entry $87891.91, exit $88261.13, PnL: $-22.00 (-0.44%), reason: stop_loss
#   short: entry $88097.89, exit $88467.98, PnL: $-21.96 (-0.44%), reason: stop_loss
#   short: entry $88579.14, exit $88951.24, PnL: $-21.91 (-0.44%), reason: stop_loss
#   short: entry $88624.04, exit $88996.33, PnL: $-21.86 (-0.44%), reason: stop_loss
#   short: entry $89394.16, exit $88875.57, PnL: $27.76 (0.56%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $64641.24, exit $64266.24, PnL: $20.91 (0.56%), reason: take_profit
#   long: entry $64280.83, exit $64010.90, PnL: $-24.70 (-0.44%), reason: stop_loss
#   long: entry $63870.79, exit $63602.58, PnL: $-16.41 (-0.44%), reason: stop_loss
#   long: entry $62882.39, exit $63247.03, PnL: $20.84 (0.56%), reason: take_profit
#   short: entry $62929.91, exit $62864.09, PnL: $4.74 (0.08%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 645
# Win Rate: 37.36%
# Profit Factor: 0.76
# Sharpe Ratio: -2.84
# Calmar Ratio: -0.95
# Omega Ratio: 0.79
# 📈 Total long return: -2482.51
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 597
# Win Rate: 42.88%
# Profit Factor: 0.99
# Sharpe Ratio: -0.23
# Calmar Ratio: -0.02
# Omega Ratio: 0.98
# 📈 Total short return: -47.41
#
#
# 📊 Total statistic:
# Total trades: 1242 (645 longs + 597 shorts)
# Sharpe Ratio: -2.20
# Calmar Ratio: -0.48
# Omega Ratio: 0.88
# Max Drawdown: -2602.20 (-26.02%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $7,470.08
# Total return: -25.30%