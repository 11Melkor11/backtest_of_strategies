import pandas as pd
import pandas_ta as ta
from typing import Optional, Dict
from collections import deque


class APOStrategy:
    """Absolute Price Oscillator strategy with professional money management"""

    def __init__(self,
                 fast_period: int = 12,  # Fast EMA period (classic APO)
                 slow_period: int = 26,  # Slow EMA period (classic APO)
                 ma_type: str = 'ema',  # MA type: 'sma' or 'ema'
                 take_profit_pct: float = 0.025,  # 2.5% - optimized for 1m crypto
                 stop_loss_pct: float = 0.012,  # 1.2% - optimized for 1m crypto
                 base_position_size_pct: float = 0.50,  # Base 50% of capital
                 max_position_size_pct: float = 0.95,  # Max 95% of capital
                 pyramid_multiplier: float = 1.5,  # Multiply position by 1.5 after win
                 reset_after_loss: bool = True):  # Reset position size after loss
        """
        Strategy initialization

        Professional money management for APO strategy:
        - Anti-martingale pyramid: increase position size after winning trades
        - Reset to base size after losing trades
        - Classic APO parameters (12/26)
        - Optimized TP/SL for 1m crypto based on research

        Args:
            fast_period: fast EMA period for APO
            slow_period: slow EMA period for APO
            ma_type: moving average type ('sma' or 'ema')
            take_profit_pct: take profit percentage
            stop_loss_pct: stop loss percentage
            base_position_size_pct: base position size (50% of capital)
            max_position_size_pct: maximum position size (95% of capital)
            pyramid_multiplier: multiplier for position after win
            reset_after_loss: reset position size after loss
        """
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.ma_type = ma_type
        self.take_profit_pct = take_profit_pct
        self.stop_loss_pct = stop_loss_pct
        self.base_position_size_pct = base_position_size_pct
        self.max_position_size_pct = max_position_size_pct
        self.pyramid_multiplier = pyramid_multiplier
        self.reset_after_loss = reset_after_loss

        # Data storage
        self.prices = deque(maxlen=slow_period * 3)
        self.apo_values = deque(maxlen=10)
        self.apo_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management state
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def calculate_position_size(self, current_capital: float, price: float) -> float:
        """
        Calculate position size with anti-martingale pyramid

        Anti-martingale strategy:
        - After winning trade: increase position size
        - After losing trade: reset to base size

        Args:
            current_capital: current capital in backtester
            price: current price

        Returns:
            Position value in dollars
        """
        self.current_capital = current_capital

        # Apply anti-martingale pyramid
        if self.last_trade_won and self.pyramid_multiplier > 1.0:
            # Increase position after win
            self.current_position_pct = min(
                self.current_position_pct * self.pyramid_multiplier,
                self.max_position_size_pct
            )
            self.consecutive_wins += 1
        elif self.reset_after_loss:
            # Reset position after loss
            self.current_position_pct = self.base_position_size_pct
            self.consecutive_wins = 0

        position_value = current_capital * self.current_position_pct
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

    def on_position_closed(self, pnl: float = None):
        """
        Called when position is closed

        Updates money management state for next trade

        Args:
            pnl: profit/loss from closed trade
        """
        self.has_open_position = False

        if pnl is not None:
            self.last_trade_won = pnl > 0

    def _calculate_apo(self) -> Optional[float]:
        """Calculate Absolute Price Oscillator with pandas_ta"""
        if len(self.prices) < self.slow_period:
            return None

        try:
            close_series = pd.Series(list(self.prices))

            # Calculate APO with pandas_ta
            apo_series = ta.apo(
                close=close_series,
                fast=self.fast_period,
                slow=self.slow_period,
                mamode=self.ma_type
            )

            if apo_series is not None and len(apo_series) > 0:
                current_value = apo_series.iloc[-1]
                if not pd.isna(current_value):
                    return float(current_value)
        except:
            pass

        return None

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None) -> Optional[Dict]:
        """
        Generate trade signal

        Signal logic:
        - APO crosses above 0 = LONG (bullish momentum)
        - APO crosses below 0 = SHORT (bearish momentum)

        Uses slope confirmation: only enter if APO slope is in signal direction

        Args:
            price: real_price (close)
            kline_index: kline_index
            current_capital: current capital for position sizing

        Returns:
            Position dict or None
        """
        self.prices.append(price)

        # Open position check
        if self.has_open_position:
            return None

        # Calculate APO
        current_apo = self._calculate_apo()
        if current_apo is None:
            return None

        # Save APO value
        self.apo_values.append(current_apo)

        signal = None

        # Zero line crossover with slope confirmation
        if self.apo_previous is not None:
            # Check for positive slope (rising APO)
            slope_rising = current_apo > self.apo_previous
            slope_falling = current_apo < self.apo_previous

            # LONG: APO crosses above 0 with rising slope
            if self.apo_previous <= 0 and current_apo > 0 and slope_rising:
                signal = 'long'

            # SHORT: APO crosses below 0 with falling slope
            elif self.apo_previous >= 0 and current_apo < 0 and slope_falling:
                signal = 'short'

        # Update previous value
        self.apo_previous = current_apo

        # Position creating
        if signal is not None:
            # Calculate position value with anti-martingale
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

            if position_value is not None:
                position['position_value'] = position_value

            self.has_open_position = True
            return position

        return None


# 🔍 TRADES DEBUG:
# All trades: 375
# Win: 115 (30.67%)
# Loss: 260 (69.33%)
# Total profit from win trades: $24210.33
# Total loss from loss trades: $26826.00
# Total PnL: $-2615.67
# Average profit per trade: $210.52
# Average loss per trade: $103.18
# Profit/loss ratio: 2.04
#
# 📋 FIRST 5 TRADES:
#   short: entry $87857.91, exit $88912.39, PnL: $-114.04 (-1.20%), reason: stop_loss
#   long: entry $88934.79, exit $91157.98, PnL: $234.75 (2.50%), reason: take_profit
#   short: entry $91034.51, exit $92127.11, PnL: $-115.42 (-1.20%), reason: stop_loss
#   long: entry $92168.09, exit $94472.11, PnL: $237.59 (2.50%), reason: take_profit
#   short: entry $94244.91, exit $91888.97, PnL: $243.23 (2.50%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $65329.83, exit $63696.71, PnL: $176.68 (2.50%), reason: take_profit
#   long: entry $63879.76, exit $63113.08, PnL: $-86.86 (-1.20%), reason: stop_loss
#   short: entry $63103.04, exit $63860.40, PnL: $-85.87 (-1.20%), reason: stop_loss
#   long: entry $63916.46, exit $63149.34, PnL: $-84.89 (-1.20%), reason: stop_loss
#   short: entry $63082.44, exit $62857.86, PnL: $24.88 (0.36%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 187
# Win Rate: 27.81%
# Profit Factor: 0.80
# Sharpe Ratio: -1.41
# Calmar Ratio: -0.80
# Omega Ratio: 0.80
# 📈 Total long return: -2846.84
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 188
# Win Rate: 33.51%
# Profit Factor: 1.02
# Sharpe Ratio: 0.22
# Calmar Ratio: 0.06
# Omega Ratio: 1.04
# 📈 Total short return: 231.17
#
#
# 📊 Total statistic:
# Всего сделок: 375 (187 longs + 188 shorts)
# Sharpe Ratio: -0.81
# Calmar Ratio: -0.37
# Omega Ratio: 0.91
# Max Drawdown: -3834.78 (-35.63%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $7,384.33
# Total return: -26.16%