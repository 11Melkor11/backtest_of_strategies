import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class CMOStrategy:
    """Chande Momentum Oscillator strategy — INCREMENTAL version

    Key principles:
    - NO precompute — everything is calculated bar-by-bar
    - Rolling percentile from past data only
    - True no look-ahead bias (simulates live trading)
    - ATR-based SL/TP with minimum floors
    - Anti-martingale position sizing

    Signal logic:
    - LONG: CMO <= rolling buy threshold (p1 of last N bars)
    - SHORT: CMO >= rolling sell threshold (p95 of last N bars)
    """

    def __init__(self,
                 cmo_period: int = 14,
                 buy_percentile: float = 1.0,
                 sell_percentile: float = 95.0,
                 lookback_bars: int = 425,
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
            cmo_period: CMO calculation period
            buy_percentile: percentile for LONG threshold (lower tail)
            sell_percentile: percentile for SHORT threshold (upper tail)
            lookback_bars: rolling window for percentile calibration
            atr_period: ATR period
            sl_atr_mult: ATR multiplier for stop loss
            tp_atr_mult: ATR multiplier for take profit
            min_sl_pct: minimum SL percentage (fee protection)
            min_tp_pct: minimum TP percentage (fee protection)
            base_position_size_pct: base position size
            max_position_size_pct: maximum position size
            pyramid_multiplier: anti-martingale multiplier
            reset_after_loss: reset position after loss
        """
        self.cmo_period = cmo_period
        self.buy_percentile = buy_percentile
        self.sell_percentile = sell_percentile
        self.lookback_bars = lookback_bars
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
        # CMO needs to keep track of gains/losses
        self.prev_close = None

        # Rolling window of CMO values (past only!)
        self.cmo_history = deque(maxlen=lookback_bars)

        # Current CMO state (incremental calculation)
        self.gains = deque(maxlen=cmo_period)  # Last N gains
        self.losses = deque(maxlen=cmo_period)  # Last N losses

        # ATR state (incremental)
        self.tr_history = deque(maxlen=atr_period)  # True Range history
        self.prev_close_atr = None

        # Current rolling thresholds (computed each bar from cmo_history)
        self.current_buy_threshold = None
        self.current_sell_threshold = None

        # State
        self.has_open_position = False
        self.current_capital = None
        self.position_signal = None
        self.bars_processed = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def _update_cmo_incremental(self, close: float) -> Optional[float]:
        """
        Update CMO incrementally using new close price

        CMO = 100 * (Sum_Gains - Sum_Losses) / (Sum_Gains + Sum_Losses)
        over the last N bars.

        We maintain rolling sum of gains and losses.
        """
        if self.prev_close is None:
            self.prev_close = close
            return None

        # Calculate gain/loss for current bar
        change = close - self.prev_close
        gain = max(change, 0)
        loss = max(-change, 0)

        self.gains.append(gain)
        self.losses.append(loss)

        self.prev_close = close

        # Need enough data
        if len(self.gains) < self.cmo_period:
            return None

        sum_gains = sum(self.gains)
        sum_losses = sum(self.losses)
        total = sum_gains + sum_losses

        if total == 0:
            return 0.0

        cmo = 100.0 * (sum_gains - sum_losses) / total
        return cmo

    def _update_atr_incremental(self, high: float, low: float, close: float) -> Optional[float]:
        """Update ATR incrementally using Wilder's smoothing"""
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

        # Simple ATR: average of TR
        return sum(self.tr_history) / len(self.tr_history)

    def _update_rolling_thresholds(self):
        """
        Update rolling percentile thresholds from cmo_history

        This uses ONLY past data (cmo_history contains past CMO values).
        """
        if len(self.cmo_history) < self.lookback_bars:
            return  # Not enough history yet

        cmo_array = np.array(self.cmo_history)

        self.current_buy_threshold = float(np.percentile(cmo_array, self.buy_percentile))
        self.current_sell_threshold = float(np.percentile(cmo_array, self.sell_percentile))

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
        """
        Generate signal — INCREMENTAL, no look-ahead

        Everything is calculated from current and past data only.
        """
        self.bars_processed += 1

        # Fallback if high/low not provided
        if high is None:
            high = price
        if low is None:
            low = price

        # === 1. UPDATE CMO INCREMENTALLY ===
        current_cmo = self._update_cmo_incremental(price)
        if current_cmo is None:
            return None

        # Add current CMO to rolling history
        self.cmo_history.append(current_cmo)

        # === 2. UPDATE ATR INCREMENTALLY ===
        current_atr = self._update_atr_incremental(high, low, price)

        # === 3. UPDATE ROLLING THRESHOLDS ===
        self._update_rolling_thresholds()

        # === 4. CHECK IF WE CAN TRADE ===
        if self.current_buy_threshold is None or self.current_sell_threshold is None:
            return None  # Not enough history for thresholds

        if self.has_open_position:
            return None

        # === 5. GENERATE SIGNAL ===
        signal = None
        if current_cmo <= self.current_buy_threshold:
            signal = 'long'
        elif current_cmo >= self.current_sell_threshold:
            signal = 'short'

        if signal is None:
            return None

        # === 6. BUILD POSITION ===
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
# All trades: 2245
# Win: 915 (40.76%)
# Loss: 1330 (59.24%)
# Total profit from win trades: $44817.44
# Total loss from loss trades: $41947.61
# Total PnL: $2869.83
# Average profit per trade: $48.98
# Average loss per trade: $31.54
# Profit/loss ratio: 1.55
#
# 📋 FIRST 5 TRADES:
#   short: entry $87764.61, exit $88115.85, PnL: $-20.02 (-0.40%), reason: stop_loss
#   short: entry $88143.11, exit $88495.86, PnL: $-19.98 (-0.40%), reason: stop_loss
#   short: entry $88526.01, exit $88880.29, PnL: $-19.94 (-0.40%), reason: stop_loss
#   long: entry $88639.29, exit $89170.95, PnL: $29.80 (0.60%), reason: take_profit
#   short: entry $89462.41, exit $89820.44, PnL: $-29.94 (-0.40%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $64373.24, exit $63987.12, PnL: $38.47 (0.60%), reason: take_profit
#   long: entry $63622.36, exit $63367.75, PnL: $-38.65 (-0.40%), reason: stop_loss
#   long: entry $63082.56, exit $62830.11, PnL: $-25.69 (-0.40%), reason: stop_loss
#   long: entry $62622.36, exit $62997.97, PnL: $38.39 (0.60%), reason: take_profit
#   short: entry $63033.94, exit $62857.86, PnL: $26.89 (0.28%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 650
# Win Rate: 39.54%
# Profit Factor: 1.00
# Sharpe Ratio: 0.32
# Calmar Ratio: 0.02
# Omega Ratio: 1.03
# 📈 Total long return: 16.68
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 1595
# Win Rate: 41.25%
# Profit Factor: 1.10
# Sharpe Ratio: 1.89
# Calmar Ratio: 2.71
# Omega Ratio: 1.10
# 📈 Total short return: 2853.15
#
#
# 📊 Total statistic:
# Total trades: 2245 (650 longs + 1595 shorts)
# Sharpe Ratio: 1.77
# Calmar Ratio: 1.36
# Omega Ratio: 1.08
# Max Drawdown: -1437.52 (-10.47%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $12,869.83
# Total return: 28.70%