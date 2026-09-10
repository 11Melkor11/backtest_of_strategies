import pandas as pd
import pandas_ta as ta
from typing import Optional, Dict
from collections import deque


class BRARStrategy:
    """BRAR (Popularity/Willingness) strategy with sentiment filters

    Key features:
    - AR/BR crossover signals (sentiment momentum)
    - Oversold/overbought levels filtering
    - Anti-martingale position sizing
    - Volume confirmation (optional)

    Signal logic:
    - LONG: BR crosses above AR while AR > 100 (buyers stronger than sentiment)
    - SHORT: BR < 50 or AR < 50 (oversold) OR BR > 300 (overbought)
    """

    def __init__(self,
                 length: int = 26,
                 drift: int = 1,
                 scalar: float = 100,
                 take_profit_pct: float = 0.020,
                 stop_loss_pct: float = 0.010,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.95,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True,
                 use_extreme_levels: bool = True,
                 oversold_level: float = 50.0,
                 overbought_level: float = 300.0,
                 debug: bool = False):
        """
        Strategy initialization

        Args:
            length: BRAR period (default 26)
            drift: drift for close reference (default 1, use 2-3 for crypto)
            scalar: scalar multiplier (default 100)
            take_profit_pct: take profit percentage
            stop_loss_pct: stop loss percentage
            base_position_size_pct: base position size
            max_position_size_pct: maximum position size
            pyramid_multiplier: multiplier after win
            reset_after_loss: reset position after loss
            use_extreme_levels: use extreme oversold/overbought signals
            oversold_level: oversold threshold
            overbought_level: overbought threshold
            debug: print debug info
        """
        self.length = length
        self.drift = drift
        self.scalar = scalar
        self.take_profit_pct = take_profit_pct
        self.stop_loss_pct = stop_loss_pct
        self.base_position_size_pct = base_position_size_pct
        self.max_position_size_pct = max_position_size_pct
        self.pyramid_multiplier = pyramid_multiplier
        self.reset_after_loss = reset_after_loss
        self.use_extreme_levels = use_extreme_levels
        self.oversold_level = oversold_level
        self.overbought_level = overbought_level
        self.debug = debug

        # Data storage
        self.opens = deque(maxlen=length * 3)
        self.highs = deque(maxlen=length * 3)
        self.lows = deque(maxlen=length * 3)
        self.closes = deque(maxlen=length * 3)

        self.ar_previous = None
        self.br_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management state
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

        # Debug counters
        self._debug_signals = 0

    def calculate_position_size(self, current_capital: float, price: float) -> float:
        """Calculate position size with anti-martingale pyramid"""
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

        position_value = current_capital * self.current_position_pct

        if self.debug:
            print(f"  [SIZE] capital=${current_capital:.2f}, pct={self.current_position_pct:.3f}, "
                  f"value=${position_value:.2f}, last_won={self.last_trade_won}")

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

    def _calculate_brar(self) -> tuple:
        """Calculate BRAR with pandas_ta

        Returns:
            (ar_value, br_value) or (None, None)
        """
        if len(self.closes) < self.length + 1:
            return None, None

        try:
            open_series = pd.Series(list(self.opens))
            high_series = pd.Series(list(self.highs))
            low_series = pd.Series(list(self.lows))
            close_series = pd.Series(list(self.closes))

            # Calculate BRAR with pandas_ta
            brar_df = ta.brar(
                open_=open_series,
                high=high_series,
                low=low_series,
                close=close_series,
                length=self.length,
                scalar=self.scalar,
                drift=self.drift
            )

            if brar_df is None or len(brar_df) == 0:
                return None, None

            # Extract AR and BR columns
            ar_col = f'AR_{self.length}'
            br_col = f'BR_{self.length}'

            if ar_col in brar_df.columns and br_col in brar_df.columns:
                ar_value = brar_df[ar_col].iloc[-1]
                br_value = brar_df[br_col].iloc[-1]

                if not pd.isna(ar_value) and not pd.isna(br_value):
                    return float(ar_value), float(br_value)
        except Exception as e:
            if self.debug:
                print(f"  [ERROR] BRAR calculation failed: {e}")

        return None, None

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         open_price: float = None, high: float = None,
                         low: float = None, volume: float = None) -> Optional[Dict]:
        """Generate trade signal"""
        if open_price is None:
            open_price = price
        if high is None:
            high = price
        if low is None:
            low = price

        # Store data
        self.opens.append(open_price)
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(price)

        # Open position check
        if self.has_open_position:
            return None

        # Calculate BRAR
        ar_value, br_value = self._calculate_brar()
        if ar_value is None or br_value is None:
            return None

        signal = None
        signal_reason = None

        # Signal logic 1: Extreme oversold (LONG)
        if self.use_extreme_levels:
            if br_value < self.oversold_level or ar_value < self.oversold_level:
                signal = 'long'
                signal_reason = f'Oversold (AR={ar_value:.1f}, BR={br_value:.1f})'

            # Signal logic 2: Extreme overbought (SHORT)
            elif br_value > self.overbought_level or ar_value > self.overbought_level:
                signal = 'short'
                signal_reason = f'Overbought (AR={ar_value:.1f}, BR={br_value:.1f})'

        # Signal logic 3: BR crosses above AR (LONG) - buyers stronger
        if signal is None and self.ar_previous is not None and self.br_previous is not None:
            # BR crosses above AR
            if self.br_previous <= self.ar_previous and br_value > ar_value:
                if ar_value > 100:  # Only if sentiment is positive
                    signal = 'long'
                    signal_reason = f'BR crossed above AR (AR={ar_value:.1f}, BR={br_value:.1f})'

            # BR crosses below AR (SHORT)
            elif self.br_previous >= self.ar_previous and br_value < ar_value:
                if ar_value < 100:  # Only if sentiment is negative
                    signal = 'short'
                    signal_reason = f'BR crossed below AR (AR={ar_value:.1f}, BR={br_value:.1f})'

        # Update previous values
        self.ar_previous = ar_value
        self.br_previous = br_value

        # Debug output
        if self.debug and signal is not None:
            print(f"\n[KLINE {kline_index}] {signal.upper()}")
            print(f"  Price: ${price:.2f}")
            print(f"  AR: {ar_value:.2f}, BR: {br_value:.2f}")
            print(f"  Reason: {signal_reason}")

        # Position creating
        if signal is not None:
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
            self._debug_signals += 1
            return position

        return None


# 🔍 TRADES DEBUG:
# All trades: 347
# Win: 113 (32.56%)
# Loss: 234 (67.44%)
# Total profit from win trades: $13314.11
# Total loss from loss trades: $14019.16
# Total PnL: $-705.05
# Average profit per trade: $117.82
# Average loss per trade: $59.91
# Profit/loss ratio: 1.97
#
# 📋 FIRST 5 TRADES:
#   short: entry $87889.81, exit $88768.89, PnL: $-50.02 (-1.00%), reason: stop_loss
#   long: entry $88500.09, exit $90269.91, PnL: $99.48 (2.00%), reason: take_profit
#   long: entry $89755.79, exit $91550.72, PnL: $150.71 (2.00%), reason: take_profit
#   short: entry $91668.91, exit $92585.78, PnL: $-96.94 (-1.00%), reason: stop_loss
#   long: entry $92783.19, exit $94638.67, PnL: $101.01 (2.00%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $64412.94, exit $65057.20, PnL: $-71.20 (-1.00%), reason: stop_loss
#   long: entry $64629.76, exit $63983.34, PnL: $-47.11 (-1.00%), reason: stop_loss
#   long: entry $63973.46, exit $63333.61, PnL: $-46.87 (-1.00%), reason: stop_loss
#   long: entry $63333.96, exit $62700.50, PnL: $-46.64 (-1.00%), reason: stop_loss
#   long: entry $62622.36, exit $62857.74, PnL: $17.43 (0.38%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 302
# Win Rate: 32.12%
# Profit Factor: 0.92
# Sharpe Ratio: -0.52
# Calmar Ratio: -0.61
# Omega Ratio: 0.94
# 📈 Total long return: -959.13
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 45
# Win Rate: 35.56%
# Profit Factor: 1.13
# Sharpe Ratio: 0.31
# Calmar Ratio: 0.16
# Omega Ratio: 1.10
# 📈 Total short return: 254.08
#
#
# 📊 Total statistic:
# Total trades: 347 (302 longs + 45 shorts)
# Sharpe Ratio: -0.37
# Calmar Ratio: -0.22
# Omega Ratio: 0.96
# Max Drawdown: -1663.07 (-15.60%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,294.95
# Total return: -7.05%