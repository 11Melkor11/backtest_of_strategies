import pandas as pd
import pandas_ta as ta
from typing import Optional, Dict
from collections import deque


class AOStrategy:
    """Awesome Oscillator strategy"""

    def __init__(self,
                 fast_period: int = 5,  # Fast period for AO
                 slow_period: int = 34,  # Slow period for AO
                 take_profit_pct: float = 0.02,  # 2%
                 stop_loss_pct: float = 0.01,  # 1%
                 position_size_pct: float = 0.95):  # 95% of capital
        """
        Strategy initialization

        Args:
            fast_period: fast period for AO
            slow_period: slow period for AO
            take_profit_pct: take profit
            stop_loss_pct: stop loss
            position_size_pct: position size percentage of capital
        """
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.take_profit_pct = take_profit_pct
        self.stop_loss_pct = stop_loss_pct
        self.position_size_pct = position_size_pct

        # Data storage
        self.highs = deque(maxlen=slow_period * 3)
        self.lows = deque(maxlen=slow_period * 3)
        self.ao_values = deque(maxlen=10)
        self.ao_previous = None
        self.has_open_position = False
        self.current_capital = None  # Will be set by backtester

    def calculate_position_size(self, current_capital: float, price: float) -> float:
        """
        Calculate position value based on current capital

        Args:
            current_capital: current capital in backtester
            price: current price

        Returns:
            Position value in dollars
        """
        self.current_capital = current_capital
        position_value = current_capital * self.position_size_pct
        return position_value

    def take_profit(self, price: float, signal: str) -> Optional[float]:
        """Take-profit calculating"""
        if signal == 'long':
            take_profit = price * (1 + self.take_profit_pct)

        elif signal == 'short':
            take_profit = price * (1 - self.take_profit_pct)

        else:
            return None

        return round(take_profit, 2)

    def stop_loss(self, price: float, signal: str) -> Optional[float]:
        """Stop-loss calculating"""
        if signal == 'long':
            stop_loss = price * (1 - self.stop_loss_pct)

        elif signal == 'short':
            stop_loss = price * (1 + self.stop_loss_pct)

        else:
            return None

        return round(stop_loss, 2)

    def on_position_closed(self):
        """If position is closed"""
        self.has_open_position = False

    def _calculate_ao(self) -> Optional[float]:
        """Calculate Awesome Oscillator with pandas_ta"""
        if len(self.highs) < self.slow_period:
            return None

        try:
            high_series = pd.Series(list(self.highs))
            low_series = pd.Series(list(self.lows))

            # Calculate AO with pandas_ta
            ao_series = ta.ao(
                high=high_series,
                low=low_series,
                fast=self.fast_period,
                slow=self.slow_period
            )

            if ao_series is not None and len(ao_series) > 0:
                current_value = ao_series.iloc[-1]
                if not pd.isna(current_value):
                    return float(current_value)
        except:
            pass

        return None

    def signal_generator(self, price: float, kline_index: int, current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """
        Generate trade signal

        Args:
            price: real_price (close)
            kline_index: kline_index
            current_capital: current capital for position sizing
            high: high price
            low: low price

        Returns:
            Position dict or None
        """
        # Use price as fallback if high/low not provided
        if high is None:
            high = price
        if low is None:
            low = price

        self.highs.append(high)
        self.lows.append(low)

        # Open position check
        if self.has_open_position:
            return None

        # Calculate AO
        current_ao = self._calculate_ao()
        if current_ao is None:
            return None

        # Save AO value
        self.ao_values.append(current_ao)

        signal = None

        # Zero line crossover (main signal)
        if self.ao_previous is not None:
            if self.ao_previous <= 0 and current_ao > 0:
                signal = 'long'

            elif self.ao_previous >= 0 and current_ao < 0:
                signal = 'short'

        # Update previous value
        self.ao_previous = current_ao

        # Position creating
        if signal is not None:
            # Calculate position value
            if current_capital is not None:
                position_value = self.calculate_position_size(current_capital, price)
            else:
                position_value = None

            position = {
                'signal': signal,
                'take_profit': self.take_profit(price, signal),
                'stop_loss': self.stop_loss(price, signal),
                'enter_price': price,
                'kline_index': kline_index
            }

            # Add position_value if calculated
            if position_value is not None:
                position['position_value'] = position_value

            self.has_open_position = True
            return position

        return None


# 🔍 TRADES DEBUG:
# All trades: 510
# Win: 161 (31.57%)
# Loss: 349 (68.43%)
# Total profit from win trades: $24767.90
# Total loss from loss trades: $27507.01
# Total PnL: $-2739.11
# Average profit per trade: $153.84
# Average loss per trade: $78.82
# Profit/loss ratio: 1.95
#
# 📋 FIRST 5 TRADES:
#   short: entry $87681.31, exit $88558.30, PnL: $-95.04 (-1.00%), reason: stop_loss
#   long: entry $88567.99, exit $90339.17, PnL: $188.16 (2.00%), reason: take_profit
#   short: entry $89999.81, exit $90899.99, PnL: $-95.92 (-1.00%), reason: stop_loss
#   long: entry $90907.69, exit $92725.66, PnL: $189.91 (2.00%), reason: take_profit
#   short: entry $92975.41, exit $93905.35, PnL: $-96.82 (-1.00%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $63192.56, exit $64456.29, PnL: $135.16 (2.00%), reason: take_profit
#   short: entry $64410.04, exit $65054.27, PnL: $-68.91 (-1.00%), reason: stop_loss
#   long: entry $65111.67, exit $64460.42, PnL: $-68.25 (-1.00%), reason: stop_loss
#   short: entry $64442.74, exit $63154.00, PnL: $135.13 (2.00%), reason: take_profit
#   long: entry $62743.96, exit $62857.74, PnL: $12.47 (0.18%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 255
# Win Rate: 30.20%
# Profit Factor: 0.84
# Sharpe Ratio: -1.18
# Calmar Ratio: -0.72
# Omega Ratio: 0.85
# 📈 Total long return: -2310.71
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 255
# Win Rate: 32.94%
# Profit Factor: 0.97
# Sharpe Ratio: -0.14
# Calmar Ratio: -0.13
# Omega Ratio: 0.98
# 📈 Total short return: -428.40
#
#
# 📊 Total statistic:
# Всего сделок: 510 (255 longs + 255 shorts)
# Sharpe Ratio: -0.92
# Calmar Ratio: -0.43
# Omega Ratio: 0.92
# Max Drawdown: -3251.59 (-31.92%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $7,260.89
# Total return: -27.39%