import pandas as pd
import pandas_ta as ta
from typing import Optional, Dict


class DoubleEMAStrategy:
    """Double EMA strategy"""

    def __init__(self,
                 fast_period: int = 7,
                 slow_period: int = 21,
                 take_profit_pct: float = 0.025,  # 2.5%
                 stop_loss_pct: float = 0.005,  # 0.5%
                 position_size_pct: float = 0.95):  # 95% of capital
        """
        Strategy initialization

        Args:
            fast_period: fast period EMA
            slow_period: slow period EMA
            take_profit_pct: take profit
            stop_loss_pct: stop loss
            position_size_pct: position size percentage of capital
        """
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.take_profit_pct = take_profit_pct
        self.stop_loss_pct = stop_loss_pct
        self.position_size_pct = position_size_pct
        self.prices = []
        self.has_open_position = False
        self.current_capital = None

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

        # Need data to calculate EMA
        if len(self.prices) <= self.slow_period:
            return None

        # Calculate EMA
        slow_ema = ta.ema(pd.Series(self.prices), length=self.slow_period)
        fast_ema = ta.ema(pd.Series(self.prices), length=self.fast_period)

        last_slow_ema = round(slow_ema.iloc[-1], 2)
        last_fast_ema = round(fast_ema.iloc[-1], 2)

        # Fast EMA higher slow EMA - long signal
        if last_fast_ema > last_slow_ema:
            signal = 'long'
        # Fast EMA lower than slow EMA - short signal
        elif last_fast_ema < last_slow_ema:
            signal = 'short'
        else:
            return None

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


# 🔍 TRADES DEBUG:
# All trades: 831
# Win: 143 (17.21%)
# Loss: 688 (82.79%)
# Total profit from win trades: $37720.01
# Total loss from loss trades: $37063.75
# Total PnL: $656.26
# Average profit per trade: $263.78
# Average loss per trade: $53.87
# Profit/loss ratio: 4.90
#
# 📋 FIRST 5 TRADES:
#   long: entry $87714.39, exit $89907.07, PnL: $237.46 (2.50%), reason: take_profit
#   long: entry $89983.69, exit $89533.59, PnL: $-48.67 (-0.50%), reason: stop_loss
#   long: entry $89518.49, exit $89070.72, PnL: $-48.44 (-0.50%), reason: stop_loss
#   short: entry $89065.81, exit $89511.32, PnL: $-48.21 (-0.50%), reason: stop_loss
#   long: entry $89613.69, exit $91853.85, PnL: $239.65 (2.50%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $63652.14, exit $63970.52, PnL: $-51.15 (-0.50%), reason: stop_loss
#   long: entry $63973.76, exit $63653.77, PnL: $-50.91 (-0.50%), reason: stop_loss
#   short: entry $63512.84, exit $63830.52, PnL: $-50.66 (-0.50%), reason: stop_loss
#   long: entry $63848.36, exit $63529.00, PnL: $-50.42 (-0.50%), reason: stop_loss
#   short: entry $63491.04, exit $62857.86, PnL: $99.99 (1.00%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 404
# Win Rate: 15.84%
# Profit Factor: 0.93
# Sharpe Ratio: -0.46
# Calmar Ratio: -0.73
# Omega Ratio: 0.94
# 📈 Total long return: -1294.53
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 427
# Win Rate: 18.50%
# Profit Factor: 1.10
# Sharpe Ratio: 0.91
# Calmar Ratio: 1.10
# Omega Ratio: 1.13
# 📈 Total short return: 1950.80
#
#
# 📊 Total statistic:
# Всего сделок: 831 (404 longs + 427 shorts)
# Sharpe Ratio: 0.36
# Calmar Ratio: 0.19
# Omega Ratio: 1.03
# Max Drawdown: -2257.55 (-17.62%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,656.26
# Total return: 6.56%

