import pandas as pd
import pandas_ta as ta
from typing import Optional, Dict
from collections import deque


class EBSWStrategy:
    """Strategy Even Better Sinewave"""

    def __init__(self,
                 take_profit_pct: float = 0.02,  # 2%
                 stop_loss_pct: float = 0.01,  # 1%
                 length: int = 40,  # Period EBSW
                 bars: int = 10,  # Bars period
                 position_size_pct: float = 0.95):  # 95% of capital
        """
        Strategy initialization

        Args:
            take_profit_pct: take profit
            stop_loss_pct: stop loss
            length: period EBSW
            bars: bars period
            position_size_pct: position size percentage of capital
        """
        self.take_profit_pct = take_profit_pct
        self.stop_loss_pct = stop_loss_pct
        self.length = length
        self.bars = bars
        self.position_size_pct = position_size_pct

        # Data storage
        self.prices = deque(maxlen=length * 3)
        self.ebsw_previous = None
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

    def _calculate_ebsw(self) -> Optional[float]:
        """Calculate EBSW with pandas_ta"""
        if len(self.prices) < self.length:
            return None

        try:
            close_series = pd.Series(list(self.prices))

            # Calculate EBSW with pandas_ta
            ebsw_series = ta.ebsw(
                close=close_series,
                length=self.length,
                bars=self.bars
            )

            if ebsw_series is not None and len(ebsw_series) > 0:
                current_value = ebsw_series.iloc[-1]
                if not pd.isna(current_value):
                    return float(current_value)
        except:
            pass

        return None

    def signal_generator(self, price: float, kline_index: int, current_capital: float = None) -> Optional[Dict]:
        """
        Generate trade signal

        Args:
            price: real_price
            kline_index: kline_index
            current_capital: current capital for position sizing

        Returns:
            Position dict or None
        """
        self.prices.append(price)

        # Open position check
        if self.has_open_position:
            return None

        # Calculate EBSW
        current_ebsw = self._calculate_ebsw()
        if current_ebsw is None:
            return None

        signal = None

        if self.ebsw_previous is not None:
            if self.ebsw_previous <= 0 and current_ebsw > 0:
                signal = 'long'

            elif self.ebsw_previous >= 0 and current_ebsw < 0:
                signal = 'short'

        self.ebsw_previous = current_ebsw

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
# All trades: 507
# Win: 170 (33.53%)
# Loss: 337 (66.47%)
# Total profit from win trades: $34317.55
# Total loss from loss trades: $34659.26
# Total PnL: $-341.71
# Average profit per trade: $201.87
# Average loss per trade: $102.85
# Profit/loss ratio: 1.96
#
# 📋 FIRST 5 TRADES:
#   long: entry $87701.89, exit $89455.75, PnL: $189.96 (2.00%), reason: take_profit
#   short: entry $89628.91, exit $90525.38, PnL: $-96.84 (-1.00%), reason: stop_loss
#   long: entry $90680.49, exit $89773.51, PnL: $-95.92 (-1.00%), reason: stop_loss
#   short: entry $89739.91, exit $90637.49, PnL: $-95.01 (-1.00%), reason: stop_loss
#   long: entry $90700.09, exit $92513.91, PnL: $188.10 (2.00%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $62981.16, exit $64240.66, PnL: $179.55 (2.00%), reason: take_profit
#   short: entry $64386.84, exit $65030.84, PnL: $-91.53 (-1.00%), reason: stop_loss
#   long: entry $65031.97, exit $64381.52, PnL: $-90.66 (-1.00%), reason: stop_loss
#   short: entry $64380.04, exit $63092.56, PnL: $179.50 (2.00%), reason: take_profit
#   long: entry $62654.06, exit $62857.74, PnL: $29.72 (0.32%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 254
# Win Rate: 32.28%
# Profit Factor: 0.94
# Sharpe Ratio: -0.44
# Calmar Ratio: -0.28
# Omega Ratio: 0.94
# 📈 Total long return: -1008.73
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 253
# Win Rate: 34.78%
# Profit Factor: 1.04
# Sharpe Ratio: 0.48
# Calmar Ratio: 0.19
# Omega Ratio: 1.07
# 📈 Total short return: 667.02
#
#
# 📊 Total statistic:
# Всего сделок: 507 (254 longs + 253 shorts)
# Sharpe Ratio: 0.04
# Calmar Ratio: -0.05
# Omega Ratio: 1.00
# Max Drawdown: -5079.22 (-35.38%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,658.29
# Total return: -3.42%