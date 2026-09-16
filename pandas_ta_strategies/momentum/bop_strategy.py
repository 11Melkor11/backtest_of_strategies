import pandas as pd
import pandas_ta as ta
from typing import Optional, Dict
from collections import deque


class BOPStrategy:
    """Balance of Power strategy with professional filters

    Key features:
    - Smoothed BOP (SMA) to reduce noise
    - Narrow bar filter (ATR-based) to avoid doji false signals
    - Volume confirmation (optional)
    - ATR-based stop loss with minimum % floor
    - Anti-martingale position sizing
    """

    def __init__(self,
                 bop_period: int = 14,
                 bop_smoothing: str = 'sma',
                 atr_period: int = 14,
                 atr_range_threshold: float = 0.5,
                 take_profit_pct: float = 0.020,
                 stop_loss_atr_mult: float = 1.5,
                 min_stop_loss_pct: float = 0.003,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.95,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True,
                 use_volume_filter: bool = False,
                 volume_ma_period: int = 20,
                 debug: bool = False):
        """
        Strategy initialization

        Args:
            bop_period: BOP smoothing period
            bop_smoothing: smoothing type ('sma' or 'ema')
            atr_period: ATR period for narrow bar filter
            atr_range_threshold: minimum bar range as fraction of ATR
            take_profit_pct: take profit percentage
            stop_loss_atr_mult: ATR multiplier for stop loss
            min_stop_loss_pct: minimum SL percentage
            base_position_size_pct: base position size
            max_position_size_pct: maximum position size
            pyramid_multiplier: multiplier after win
            reset_after_loss: reset position after loss
            use_volume_filter: use volume filter
            volume_ma_period: volume MA period
            debug: print debug info
        """
        self.bop_period = bop_period
        self.bop_smoothing = bop_smoothing
        self.atr_period = atr_period
        self.atr_range_threshold = atr_range_threshold
        self.take_profit_pct = take_profit_pct
        self.stop_loss_atr_mult = stop_loss_atr_mult
        self.min_stop_loss_pct = min_stop_loss_pct
        self.base_position_size_pct = base_position_size_pct
        self.max_position_size_pct = max_position_size_pct
        self.pyramid_multiplier = pyramid_multiplier
        self.reset_after_loss = reset_after_loss
        self.use_volume_filter = use_volume_filter
        self.volume_ma_period = volume_ma_period
        self.debug = debug

        # Data storage
        self.opens = deque(maxlen=bop_period * 3)
        self.highs = deque(maxlen=max(bop_period, atr_period) * 3)
        self.lows = deque(maxlen=max(bop_period, atr_period) * 3)
        self.closes = deque(maxlen=bop_period * 3)
        self.volumes = deque(maxlen=volume_ma_period * 2)

        self.bop_previous = None
        self.has_open_position = False
        self.current_capital = None
        self.current_stop_loss = None

        # Money management state
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

        # Debug counters
        self._debug_signals = 0
        self._debug_rejected_narrow = 0
        self._debug_rejected_volume = 0
        self._debug_crossovers = 0
        self._debug_atr_sum = 0.0
        self._debug_atr_count = 0
        self._debug_sl_pct_sum = 0.0
        self._debug_sl_pct_count = 0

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
        """Take-profit calculating (fixed %)"""
        if signal == 'long':
            take_profit = price * (1 + self.take_profit_pct)
        elif signal == 'short':
            take_profit = price * (1 - self.take_profit_pct)
        else:
            return None
        return round(take_profit, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        """
        Stop-loss calculating (ATR-based with minimum % floor)
        """
        sl_pct_used = None

        if atr is not None and atr > 0:
            atr_sl_distance = atr * self.stop_loss_atr_mult
            atr_sl_pct = atr_sl_distance / price

            if atr_sl_pct < self.min_stop_loss_pct:
                sl_distance = price * self.min_stop_loss_pct
                sl_pct_used = self.min_stop_loss_pct * 100
                if self.debug:
                    print(f"  [SL] ATR SL too tight ({atr_sl_pct * 100:.3f}%), "
                          f"using min {self.min_stop_loss_pct * 100:.3f}%")
            else:
                sl_distance = atr_sl_distance
                sl_pct_used = atr_sl_pct * 100

            if signal == 'long':
                stop_loss = price - sl_distance
            else:
                stop_loss = price + sl_distance
        else:
            sl_pct_used = 1.0
            if signal == 'long':
                stop_loss = price * (1 - 0.01)
            else:
                stop_loss = price * (1 + 0.01)

        self._debug_sl_pct_sum += sl_pct_used
        self._debug_sl_pct_count += 1

        return round(stop_loss, 2)

    def on_position_closed(self, pnl: float = None):
        """Called when position is closed"""
        self.has_open_position = False
        self.current_stop_loss = None

        if pnl is not None:
            self.last_trade_won = pnl > 0

    def _calculate_bop(self) -> Optional[float]:
        """Calculate smoothed BOP with pandas_ta"""
        if len(self.closes) < self.bop_period:
            return None

        try:
            open_series = pd.Series(list(self.opens))
            high_series = pd.Series(list(self.highs))
            low_series = pd.Series(list(self.lows))
            close_series = pd.Series(list(self.closes))

            bop_series = ta.bop(
                open_=open_series,
                high=high_series,
                low=low_series,
                close=close_series
            )

            if bop_series is None or len(bop_series) == 0:
                return None

            if self.bop_smoothing == 'ema':
                smoothed = ta.ema(bop_series, length=self.bop_period)
            else:
                smoothed = ta.sma(bop_series, length=self.bop_period)

            if smoothed is not None and len(smoothed) > 0:
                current_value = smoothed.iloc[-1]
                if not pd.isna(current_value):
                    return float(current_value)
        except:
            pass

        return None

    def _calculate_atr(self) -> Optional[float]:
        """Calculate ATR"""
        if len(self.closes) < self.atr_period:
            return None

        try:
            high_series = pd.Series(list(self.highs))
            low_series = pd.Series(list(self.lows))
            close_series = pd.Series(list(self.closes))

            atr_series = ta.atr(
                high=high_series,
                low=low_series,
                close=close_series,
                length=self.atr_period
            )

            if atr_series is not None and len(atr_series) > 0:
                current_value = atr_series.iloc[-1]
                if not pd.isna(current_value):
                    return float(current_value)
        except:
            pass

        return None

    def _check_narrow_bar_filter(self, high: float, low: float, atr: float) -> bool:
        """Check if current bar is too narrow"""
        if atr is None or atr <= 0:
            return True

        bar_range = high - low
        if bar_range < atr * self.atr_range_threshold:
            return False

        return True

    def _check_volume_filter(self, current_volume: float) -> bool:
        """Check if volume is above average"""
        if not self.use_volume_filter:
            return True

        if len(self.volumes) < self.volume_ma_period:
            return True

        avg_volume = sum(self.volumes) / len(self.volumes)
        return current_volume >= avg_volume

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
        if volume is not None:
            self.volumes.append(volume)

        # Open position check
        if self.has_open_position:
            return None

        # Calculate smoothed BOP
        current_bop = self._calculate_bop()
        if current_bop is None:
            return None

        # Calculate ATR
        current_atr = self._calculate_atr()

        if current_atr is not None:
            self._debug_atr_sum += current_atr / price * 100
            self._debug_atr_count += 1

        # Narrow bar filter
        if not self._check_narrow_bar_filter(high, low, current_atr):
            self._debug_rejected_narrow += 1
            self.bop_previous = current_bop
            return None

        # Volume filter
        if volume is not None and not self._check_volume_filter(volume):
            self._debug_rejected_volume += 1
            self.bop_previous = current_bop
            return None

        signal = None

        # Zero line crossover
        if self.bop_previous is not None:
            if self.bop_previous <= 0 and current_bop > 0:
                signal = 'long'
                self._debug_crossovers += 1
            elif self.bop_previous >= 0 and current_bop < 0:
                signal = 'short'
                self._debug_crossovers += 1

        # DEBUG output
        if self.debug and signal is not None:
            atr_pct = (current_atr / price * 100) if current_atr else 0
            bar_range_pct = (high - low) / price * 100
            print(f"\n[KLINE {kline_index}] {signal.upper()}")
            print(f"  Price: ${price:.2f}, Open: ${open_price:.2f}, "
                  f"High: ${high:.2f}, Low: ${low:.2f}")
            print(f"  BOP: prev={self.bop_previous:.4f} -> curr={current_bop:.4f}")
            print(f"  ATR: ${current_atr:.2f} ({atr_pct:.4f}%)" if current_atr else "  ATR: None")
            print(f"  Bar range: ${high - low:.2f} ({bar_range_pct:.4f}%)")

        # Update previous value
        self.bop_previous = current_bop

        # Position creating
        if signal is not None:
            sl = self.stop_loss(price, signal, current_atr)
            tp = self.take_profit(price, signal)

            if current_capital is not None:
                position_value = self.calculate_position_size(current_capital, price)
            else:
                position_value = None

            if self.debug:
                sl_pct = abs(sl - price) / price * 100
                tp_pct = abs(tp - price) / price * 100
                print(f"  SL: ${sl:.2f} ({sl_pct:.4f}%), TP: ${tp:.2f} ({tp_pct:.4f}%)")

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
            self.current_stop_loss = sl
            self._debug_signals += 1
            return position

        return None

# 🔍 TRADES DEBUG:
# All trades: 1425
# Win: 213 (14.95%)
# Loss: 1212 (85.05%)
# Total profit from win trades: $22789.38
# Total loss from loss trades: $23533.10
# Total PnL: $-743.73
# Average profit per trade: $106.99
# Average loss per trade: $19.42
# Profit/loss ratio: 5.51
#
# 📋 FIRST 5 TRADES:
#   short: entry $87694.43, exit $87975.11, PnL: $-17.00 (-0.34%), reason: stop_loss
#   short: entry $87882.11, exit $88163.39, PnL: $-16.97 (-0.34%), reason: stop_loss
#   long: entry $88186.92, exit $89932.67, PnL: $97.65 (1.96%), reason: take_profit
#   short: entry $89465.65, exit $89765.77, PnL: $-26.83 (-0.36%), reason: stop_loss
#   long: entry $89774.38, exit $89482.15, PnL: $-17.34 (-0.35%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $65010.00, exit $65218.07, PnL: $-23.44 (-0.34%), reason: stop_loss
#   long: entry $65321.83, exit $65112.84, PnL: $-15.58 (-0.34%), reason: stop_loss
#   short: entry $65020.20, exit $63732.54, PnL: $89.69 (1.96%), reason: take_profit
#   long: entry $63666.47, exit $63462.77, PnL: $-23.56 (-0.34%), reason: stop_loss
#   short: entry $63427.76, exit $62864.09, PnL: $40.03 (0.87%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 715
# Win Rate: 13.99%
# Profit Factor: 0.90
# Sharpe Ratio: -1.19
# Calmar Ratio: -0.53
# Omega Ratio: 0.88
# 📈 Total long return: -1218.02
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 710
# Win Rate: 15.92%
# Profit Factor: 1.04
# Sharpe Ratio: 0.31
# Calmar Ratio: 0.21
# Omega Ratio: 1.03
# 📈 Total short return: 474.29
#
#
# 📊 Total statistic:
# Total trades: 1425 (715 longs + 710 shorts)
# Sharpe Ratio: -0.60
# Calmar Ratio: -0.16
# Omega Ratio: 0.96
# Max Drawdown: -2600.05 (-22.97%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,256.27
# Total return: -7.44%