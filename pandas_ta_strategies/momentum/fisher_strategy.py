import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class FisherStrategy:
    """Fisher Transform strategy — pandas_ta based, incremental

    Uses ta.fisher() for calculation but maintains incremental history
    to avoid look-ahead bias.

    Signal logic:
    - Fisher crosses above Trigger → LONG
    - Fisher crosses below Trigger → SHORT
    - Rolling percentile filter for signal quality
    """

    def __init__(self,
                 length: int = 9,
                 signal_period: int = 1,
                 filter_percentile: float = 80.0,  # Filter weak crossovers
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
        """Strategy initialization"""
        self.length = length
        self.signal_period = signal_period
        self.filter_percentile = filter_percentile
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

        # Incremental buffers for pandas_ta
        self.high_history = deque(maxlen=length * 3)
        self.low_history = deque(maxlen=length * 3)
        self.close_history = deque(maxlen=length * 3)

        # Fisher signal history (for percentile filter)
        self.fisher_history = deque(maxlen=lookback_bars)
        self.trigger_history = deque(maxlen=lookback_bars)

        # Previous values for crossover detection
        self.fisher_previous = None
        self.trigger_previous = None

        # ATR state
        self.prev_close_atr = None
        self.tr_history = deque(maxlen=atr_period)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def _calculate_fisher(self) -> tuple:
        """Calculate Fisher + Trigger using pandas_ta

        Returns:
            (fisher, trigger) or (None, None)
        """
        if len(self.high_history) < self.length:
            return None, None

        try:
            high_series = pd.Series(list(self.high_history))
            low_series = pd.Series(list(self.low_history))

            fisher_df = ta.fisher(
                high=high_series,
                low=low_series,
                length=self.length
            )

            if fisher_df is None or len(fisher_df) == 0:
                return None, None

            # pandas_ta fisher returns 2 columns: FISHERT and FISHERTs (signal)
            fisher_col = fisher_df.columns[0]
            trigger_col = fisher_df.columns[1] if len(fisher_df.columns) > 1 else fisher_col

            fisher = fisher_df[fisher_col].iloc[-1]
            trigger = fisher_df[trigger_col].iloc[-1]

            if pd.isna(fisher) or pd.isna(trigger):
                return None, None

            return float(fisher), float(trigger)
        except Exception:
            return None, None

    def _update_atr_incremental(self, high: float, low: float, close: float) -> Optional[float]:
        """Incremental ATR"""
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
        """Anti-martingale sizing"""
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
        """ATR-based TP"""
        if atr is not None and atr > 0 and not np.isnan(atr):
            tp_distance = atr * self.tp_atr_mult
            tp_pct = tp_distance / price
            if tp_pct < self.min_tp_pct:
                tp_distance = price * self.min_tp_pct
            return round(price + tp_distance, 2) if signal == 'long' else round(price - tp_distance, 2)
        return round(price * 1.02, 2) if signal == 'long' else round(price * 0.98, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        """ATR-based SL"""
        if atr is not None and atr > 0 and not np.isnan(atr):
            sl_distance = atr * self.sl_atr_mult
            sl_pct = sl_distance / price
            if sl_pct < self.min_sl_pct:
                sl_distance = price * self.min_sl_pct
            return round(price - sl_distance, 2) if signal == 'long' else round(price + sl_distance, 2)
        return round(price * 0.99, 2) if signal == 'long' else round(price * 1.01, 2)

    def on_position_closed(self, pnl: float = None):
        """Called when position closed"""
        self.has_open_position = False
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — pandas_ta Fisher with crossover logic"""
        if high is None:
            high = price
        if low is None:
            low = price

        # Update buffers
        self.high_history.append(high)
        self.low_history.append(low)
        self.close_history.append(price)

        # Calculate Fisher + Trigger via pandas_ta
        current_fisher, current_trigger = self._calculate_fisher()
        if current_fisher is None:
            return None

        # Store history for filter
        self.fisher_history.append(current_fisher)
        self.trigger_history.append(current_trigger)

        # Update ATR
        current_atr = self._update_atr_incremental(high, low, price)

        # Need enough history for percentile filter
        if len(self.fisher_history) < self.lookback_bars:
            self.fisher_previous = current_fisher
            self.trigger_previous = current_trigger
            return None

        if self.has_open_position:
            self.fisher_previous = current_fisher
            self.trigger_previous = current_trigger
            return None

        # Need previous values for crossover
        if self.fisher_previous is None or self.trigger_previous is None:
            self.fisher_previous = current_fisher
            self.trigger_previous = current_trigger
            return None

        # === CROSSOVER DETECTION ===
        cross_up = (self.fisher_previous <= self.trigger_previous and
                    current_fisher > current_trigger)
        cross_down = (self.fisher_previous >= self.trigger_previous and
                      current_fisher < current_trigger)

        # === PERCENTILE FILTER (filter weak crossovers) ===
        fisher_array = np.array(self.fisher_history)
        abs_fisher = np.abs(fisher_array)
        strength_threshold = float(np.percentile(abs_fisher, self.filter_percentile))

        signal = None

        if cross_up and abs(current_fisher) >= strength_threshold:
            signal = 'long'
        elif cross_down and abs(current_fisher) >= strength_threshold:
            signal = 'short'

        # Update previous
        self.fisher_previous = current_fisher
        self.trigger_previous = current_trigger

        if signal is None:
            return None

        # Build position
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
# All trades: 2336
# Win: 933 (39.94%)
# Loss: 1403 (60.06%)
# Total profit from win trades: $30031.22
# Total loss from loss trades: $33607.39
# Total PnL: $-3576.17
# Average profit per trade: $32.19
# Average loss per trade: $23.95
# Profit/loss ratio: 1.34
#
# 📋 FIRST 5 TRADES:
#   short: entry $87710.23, exit $88078.69, PnL: $-22.00 (-0.44%), reason: stop_loss
#   long: entry $88152.01, exit $88663.19, PnL: $27.93 (0.56%), reason: take_profit
#   long: entry $88628.46, exit $89142.40, PnL: $42.02 (0.56%), reason: take_profit
#   short: entry $89332.67, exit $89707.94, PnL: $-42.01 (-0.44%), reason: stop_loss
#   short: entry $89690.83, exit $89170.52, PnL: $28.02 (0.56%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $63812.48, exit $63544.52, PnL: $-14.24 (-0.44%), reason: stop_loss
#   long: entry $63405.04, exit $63138.80, PnL: $-14.21 (-0.44%), reason: stop_loss
#   long: entry $62773.88, exit $62482.58, PnL: $-15.60 (-0.48%), reason: stop_loss
#   short: entry $62673.83, exit $62937.11, PnL: $-14.15 (-0.44%), reason: stop_loss
#   short: entry $63031.40, exit $62864.09, PnL: $7.87 (0.25%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 1219
# Win Rate: 39.79%
# Profit Factor: 0.91
# Sharpe Ratio: -1.68
# Calmar Ratio: -0.46
# Omega Ratio: 0.90
# 📈 Total long return: -1657.17
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 1117
# Win Rate: 40.11%
# Profit Factor: 0.88
# Sharpe Ratio: -1.82
# Calmar Ratio: -0.53
# Omega Ratio: 0.89
# 📈 Total short return: -1919.00
#
#
# 📊 Total statistic:
# Total trades: 2336 (1219 longs + 1117 shorts)
# Sharpe Ratio: -2.47
# Calmar Ratio: -0.49
# Omega Ratio: 0.90
# Max Drawdown: -3631.99 (-36.15%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $6,423.83
# Total return: -35.76%