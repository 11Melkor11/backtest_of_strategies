import pandas as pd
import numpy as np
from typing import Optional, Dict
from collections import deque


class ERStrategy:
    """Efficiency Ratio strategy — directional version

    Based on WH SelfInvest approach:
    - Directional ER = ER × sign(net change)
    - LONG when Directional ER > +threshold
    - SHORT when Directional ER < -threshold

    Key principles:
    - INCREMENTAL, no look-ahead
    - ATR-based SL/TP
    - Anti-martingale position sizing
    """

    def __init__(self,
                 er_period: int = 10,
                 threshold: float = 0.6,
                 atr_period: int = 14,
                 sl_atr_mult: float = 2.0,
                 tp_atr_mult: float = 4.0,
                 min_sl_pct: float = 0.004,
                 min_tp_pct: float = 0.006,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.95,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True):
        """Strategy initialization"""
        self.er_period = er_period
        self.threshold = threshold
        self.atr_period = atr_period
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.min_sl_pct = min_sl_pct
        self.min_tp_pct = min_tp_pct
        self.base_position_size_pct = base_position_size_pct
        self.max_position_size_pct = max_position_size_pct
        self.pyramid_multiplier = pyramid_multiplier
        self.reset_after_loss = reset_after_loss

        # Incremental data
        self.close_history = deque(maxlen=er_period + 1)
        self.prev_close_atr = None
        self.tr_history = deque(maxlen=atr_period)

        # State
        self.has_open_position = False
        self.current_capital = None
        self.er_previous = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def _update_er_incremental(self, close: float) -> Optional[float]:
        """Update Efficiency Ratio incrementally"""
        self.close_history.append(close)

        if len(self.close_history) < self.er_period + 1:
            return None

        # Net change: |close[now] - close[now-N]|
        net_change = abs(self.close_history[-1] - self.close_history[0])

        # Sum of absolute changes
        total_change = 0.0
        for i in range(1, len(self.close_history)):
            total_change += abs(self.close_history[i] - self.close_history[i - 1])

        if total_change == 0:
            return 0.0

        return net_change / total_change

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

        # Update ER
        current_er = self._update_er_incremental(price)
        if current_er is None:
            return None

        # Update ATR
        current_atr = self._update_atr_incremental(high, low, price)

        if self.has_open_position:
            self.er_previous = current_er
            return None

        # Directional ER = ER × sign(net change)
        if len(self.close_history) < self.er_period + 1:
            return None

        net_change = self.close_history[-1] - self.close_history[0]
        direction = 1 if net_change > 0 else (-1 if net_change < 0 else 0)

        if direction == 0:
            self.er_previous = current_er
            return None

        directional_er = current_er * direction

        signal = None
        if directional_er > self.threshold:
            signal = 'long'
        elif directional_er < -self.threshold:
            signal = 'short'

        self.er_previous = current_er

        if signal is None:
            return None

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
        return position

# 🔍 TRADES DEBUG:
# All trades: 2757
# Win: 1057 (38.34%)
# Loss: 1700 (61.66%)
# Total profit from win trades: $38200.01
# Total loss from loss trades: $39905.82
# Total PnL: $-1705.81
# Average profit per trade: $36.14
# Average loss per trade: $23.47
# Profit/loss ratio: 1.54
#
# 📋 FIRST 5 TRADES:
#   long: entry $87766.59, exit $88293.01, PnL: $29.98 (0.60%), reason: take_profit
#   long: entry $88444.09, exit $88090.13, PnL: $-30.12 (-0.40%), reason: stop_loss
#   short: entry $88086.11, exit $88438.63, PnL: $-20.02 (-0.40%), reason: stop_loss
#   long: entry $88441.19, exit $88971.66, PnL: $29.92 (0.60%), reason: take_profit
#   short: entry $88679.81, exit $89034.71, PnL: $-30.06 (-0.40%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $63864.94, exit $63481.87, PnL: $24.66 (0.60%), reason: take_profit
#   short: entry $63434.04, exit $63053.56, PnL: $37.10 (0.60%), reason: take_profit
#   short: entry $62986.84, exit $62609.04, PnL: $47.20 (0.60%), reason: take_profit
#   short: entry $62560.84, exit $62811.63, PnL: $-31.76 (-0.40%), reason: stop_loss
#   long: entry $62982.96, exit $62857.74, PnL: $-8.26 (-0.20%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 1337
# Win Rate: 37.40%
# Profit Factor: 0.94
# Sharpe Ratio: -1.08
# Calmar Ratio: -0.56
# Omega Ratio: 0.94
# 📈 Total long return: -1217.69
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 1420
# Win Rate: 39.23%
# Profit Factor: 0.98
# Sharpe Ratio: 0.14
# Calmar Ratio: -0.22
# Omega Ratio: 1.01
# 📈 Total short return: -488.12
#
#
# 📊 Total statistic:
# Total trades: 2757 (1337 longs + 1420 shorts)
# Sharpe Ratio: -0.65
# Calmar Ratio: -0.39
# Omega Ratio: 0.97
# Max Drawdown: -2170.53 (-21.63%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,294.19
# Total return: -17.06%