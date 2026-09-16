import pandas as pd
import pandas_ta as ta
from typing import Optional, Dict
from collections import deque


class BIASStrategy:
    """BIAS (Bias/Deviation) strategy with confidence-based position sizing

    Based on:
    - Mean reversion logic: price deviates from MA -> reversal
    - Confidence-based position sizing (from hedge fund practice)
    - Anti-martingale pyramid after wins
    """

    def __init__(self,
                 length: int = 20,  # BIAS period (classic = 20)
                 mamode: str = 'sma',  # MA type: 'sma' or 'ema'
                 take_profit_pct: float = 0.020,  # 2.0% - mean reversion target
                 stop_loss_pct: float = 0.010,  # 1.0% - RR 2:1
                 bias_threshold: float = 1.0,  # Min |BIAS| % for signal
                 strong_bias_threshold: float = 2.0,  # Strong signal threshold
                 base_position_size_pct: float = 0.50,  # Base 50%
                 max_position_size_pct: float = 0.95,  # Max 95%
                 pyramid_multiplier: float = 1.5,  # Multiply after win
                 reset_after_loss: bool = True):
        """
        Strategy initialization

        Args:
            length: BIAS period (classic = 20)
            mamode: moving average type ('sma' or 'ema')
            take_profit_pct: take profit percentage
            stop_loss_pct: stop loss percentage
            bias_threshold: minimum |BIAS| % for signal generation
            strong_bias_threshold: strong signal threshold (full position)
            base_position_size_pct: base position size
            max_position_size_pct: maximum position size
            pyramid_multiplier: multiplier after win
            reset_after_loss: reset position after loss
        """
        self.length = length
        self.mamode = mamode
        self.take_profit_pct = take_profit_pct
        self.stop_loss_pct = stop_loss_pct
        self.bias_threshold = bias_threshold
        self.strong_bias_threshold = strong_bias_threshold
        self.base_position_size_pct = base_position_size_pct
        self.max_position_size_pct = max_position_size_pct
        self.pyramid_multiplier = pyramid_multiplier
        self.reset_after_loss = reset_after_loss

        # Data storage
        self.prices = deque(maxlen=length * 3)
        self.bias_values = deque(maxlen=10)
        self.has_open_position = False
        self.current_capital = None

        # Money management state
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def calculate_position_size(self, current_capital: float, price: float,
                                bias_value: float) -> float:
        """
        Calculate position size with confidence-based sizing + anti-martingale

        Confidence = how strong is BIAS signal:
        - |BIAS| < bias_threshold: no trade (0%)
        - bias_threshold <= |BIAS| < strong_bias_threshold: light position (50% of base)
        - |BIAS| >= strong_bias_threshold: full position

        Plus anti-martingale pyramid after wins

        Args:
            current_capital: current capital
            price: current price
            bias_value: current BIAS value (in %)

        Returns:
            Position value in dollars
        """
        self.current_capital = current_capital

        # Confidence-based base size
        abs_bias = abs(bias_value)
        if abs_bias >= self.strong_bias_threshold:
            confidence_mult = 1.0  # Full position
        elif abs_bias >= self.bias_threshold:
            confidence_mult = 0.5  # Light position
        else:
            return 0  # No trade

        # Apply anti-martingale pyramid
        if self.last_trade_won and self.pyramid_multiplier > 1.0:
            self.current_position_pct = min(
                self.current_position_pct * self.pyramid_multiplier,
                self.max_position_size_pct
            )
            self.consecutive_wins += 1
        elif self.reset_after_loss:
            self.current_position_pct = self.base_position_size_pct
            self.consecutive_wins = 0

        # Final position = base * confidence * anti-martingale
        position_value = current_capital * self.current_position_pct * confidence_mult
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
        """Called when position is closed"""
        self.has_open_position = False

        if pnl is not None:
            self.last_trade_won = pnl > 0

    def _calculate_bias(self) -> Optional[float]:
        """
        Calculate BIAS with pandas_ta

        Returns:
            BIAS value in PERCENT (multiplied by 100)
        """
        if len(self.prices) < self.length:
            return None

        try:
            close_series = pd.Series(list(self.prices))

            # Calculate BIAS with pandas_ta
            bias_series = ta.bias(
                close=close_series,
                length=self.length,
                mamode=self.mamode
            )

            if bias_series is not None and len(bias_series) > 0:
                current_value = bias_series.iloc[-1]
                if not pd.isna(current_value):
                    # pandas_ta returns BIAS as ratio (e.g., 0.015), convert to %
                    return float(current_value) * 100
        except:
            pass

        return None

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None) -> Optional[Dict]:
        """
        Generate trade signal

        Signal logic (mean reversion):
        - BIAS <= -bias_threshold = oversold -> LONG (price will revert up)
        - BIAS >= +bias_threshold = overbought -> SHORT (price will revert down)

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

        # Calculate BIAS
        current_bias = self._calculate_bias()
        if current_bias is None:
            return None

        # Save BIAS value
        self.bias_values.append(current_bias)

        signal = None

        # Mean reversion signals
        # Oversold -> LONG
        if current_bias <= -self.bias_threshold:
            signal = 'long'
        # Overbought -> SHORT
        elif current_bias >= self.bias_threshold:
            signal = 'short'

        # Position creating
        if signal is not None:
            # Calculate position value with confidence-based sizing
            if current_capital is not None:
                position_value = self.calculate_position_size(
                    current_capital, price, current_bias
                )
                # Skip trade if position value is 0 (low confidence)
                if position_value == 0:
                    return None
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
# All trades: 136
# Win: 54 (39.71%)
# Loss: 82 (60.29%)
# Total profit from win trades: $3801.44
# Total loss from loss trades: $2876.38
# Total PnL: $925.06
# Average profit per trade: $70.40
# Average loss per trade: $35.08
# Profit/loss ratio: 2.01
#
# 📋 FIRST 5 TRADES:
#   short: entry $93578.64, exit $91725.41, PnL: $49.01 (1.96%), reason: take_profit
#   short: entry $91602.84, exit $92537.37, PnL: $-39.20 (-1.04%), reason: stop_loss
#   short: entry $95844.11, exit $96821.92, PnL: $-26.03 (-1.04%), reason: stop_loss
#   long: entry $92733.77, exit $91788.08, PnL: $-25.95 (-1.04%), reason: stop_loss
#   long: entry $88158.61, exit $89903.81, PnL: $48.78 (1.96%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $58946.19, exit $60113.10, PnL: $101.42 (1.96%), reason: take_profit
#   short: entry $60141.09, exit $60754.64, PnL: $-54.34 (-1.04%), reason: stop_loss
#   short: entry $60692.13, exit $59490.19, PnL: $53.63 (1.96%), reason: take_profit
#   long: entry $62069.21, exit $61436.23, PnL: $-42.88 (-1.04%), reason: stop_loss
#   short: entry $63237.18, exit $63882.33, PnL: $-28.48 (-1.04%), reason: stop_loss
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 68
# Win Rate: 42.65%
# Profit Factor: 1.55
# Sharpe Ratio: 1.32
# Calmar Ratio: 2.32
# Omega Ratio: 1.40
# 📈 Total long return: 743.25
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 68
# Win Rate: 36.76%
# Profit Factor: 1.12
# Sharpe Ratio: 0.36
# Calmar Ratio: 0.57
# Omega Ratio: 1.10
# 📈 Total short return: 181.81
#
#
# 📊 Total statistic:
# Total trades: 136 (68 longs + 68 shorts)
# Sharpe Ratio: 1.19
# Calmar Ratio: 1.44
# Omega Ratio: 1.24
# Max Drawdown: -341.42 (-3.19%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,925.06
# Total return: 9.25%