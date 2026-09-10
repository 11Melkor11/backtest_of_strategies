import pandas as pd
import pandas_ta as ta
from typing import Optional, Dict
from collections import deque


class CCIStrategy:
    """CCI strategy optimized for 1m crypto cross-asset trading

    Key improvements:
    - Incremental EMA200 (fast)
    - Min TP% protection from fees
    - Extreme levels (CCI < -200 / > 200) instead of crossover
    - ATR-based SL/TP
    - Anti-martingale position sizing
    """

    def __init__(self,
                 cci_period: int = 20,
                 cci_overbought: float = 200.0,  # Extreme level
                 cci_oversold: float = -200.0,  # Extreme level
                 trend_ema_period: int = 200,
                 atr_period: int = 14,
                 sl_atr_mult: float = 2.0,  # Increased
                 tp_atr_mult: float = 4.0,  # Increased
                 min_sl_pct: float = 0.004,  # 0.4% min SL
                 min_tp_pct: float = 0.006,  # 0.6% min TP (fees protection)
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.95,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True,
                 use_trend_filter: bool = True):
        """Strategy initialization"""
        self.cci_period = cci_period
        self.cci_overbought = cci_overbought
        self.cci_oversold = cci_oversold
        self.trend_ema_period = trend_ema_period
        self.atr_period = atr_period
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.min_sl_pct = min_sl_pct
        self.min_tp_pct = min_tp_pct
        self.base_position_size_pct = base_position_size_pct
        self.max_position_size_pct = max_position_size_pct
        self.pyramid_multiplier = pyramid_multiplier
        self.reset_after_loss = reset_after_loss
        self.use_trend_filter = use_trend_filter

        # Data storage
        max_len = max(cci_period, atr_period, trend_ema_period) * 3
        self.highs = deque(maxlen=max_len)
        self.lows = deque(maxlen=max_len)
        self.closes = deque(maxlen=max_len)

        self.cci_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Incremental EMA200 (fast)
        self._ema200 = None
        self._ema200_count = 0
        self._ema200_alpha = 2.0 / (trend_ema_period + 1)

        # Money management state
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def _update_ema200(self, price: float) -> float:
        """Incremental EMA200 update (fast)"""
        self._ema200_count += 1
        if self._ema200 is None:
            self._ema200 = price
        else:
            self._ema200 = (price - self._ema200) * self._ema200_alpha + self._ema200
        return self._ema200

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
        if atr is not None and atr > 0:
            tp_distance = atr * self.tp_atr_mult
            tp_pct = tp_distance / price

            # Enforce minimum TP% (fees protection)
            if tp_pct < self.min_tp_pct:
                tp_distance = price * self.min_tp_pct

            if signal == 'long':
                return round(price + tp_distance, 2)
            else:
                return round(price - tp_distance, 2)
        else:
            if signal == 'long':
                return round(price * 1.02, 2)
            else:
                return round(price * 0.98, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        """ATR-based SL with minimum % floor"""
        if atr is not None and atr > 0:
            sl_distance = atr * self.sl_atr_mult
            sl_pct = sl_distance / price

            if sl_pct < self.min_sl_pct:
                sl_distance = price * self.min_sl_pct

            if signal == 'long':
                return round(price - sl_distance, 2)
            else:
                return round(price + sl_distance, 2)
        else:
            if signal == 'long':
                return round(price * 0.99, 2)
            else:
                return round(price * 1.01, 2)

    def on_position_closed(self, pnl: float = None):
        """Called when position closed"""
        self.has_open_position = False
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def _calculate_cci(self) -> Optional[float]:
        """Calculate CCI with pandas_ta"""
        if len(self.closes) < self.cci_period:
            return None
        try:
            cci_series = ta.cci(
                high=pd.Series(list(self.highs)),
                low=pd.Series(list(self.lows)),
                close=pd.Series(list(self.closes)),
                length=self.cci_period
            )
            if cci_series is not None and len(cci_series) > 0:
                val = cci_series.iloc[-1]
                if not pd.isna(val):
                    return float(val)
        except:
            pass
        return None

    def _calculate_atr(self) -> Optional[float]:
        """Calculate ATR"""
        if len(self.closes) < self.atr_period:
            return None
        try:
            atr_series = ta.atr(
                high=pd.Series(list(self.highs)),
                low=pd.Series(list(self.lows)),
                close=pd.Series(list(self.closes)),
                length=self.atr_period
            )
            if atr_series is not None and len(atr_series) > 0:
                val = atr_series.iloc[-1]
                if not pd.isna(val):
                    return float(val)
        except:
            pass
        return None

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal"""
        if high is None:
            high = price
        if low is None:
            low = price

        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(price)

        # Update EMA200 incrementally (FAST)
        current_ema = self._update_ema200(price)

        if self.has_open_position:
            return None

        current_cci = self._calculate_cci()
        if current_cci is None:
            return None

        current_atr = self._calculate_atr()

        signal = None

        # Extreme levels instead of crossover
        if current_cci <= self.cci_oversold:
            # Extreme oversold → LONG (mean reversion)
            if not self.use_trend_filter or (current_ema is not None and price > current_ema):
                signal = 'long'

        elif current_cci >= self.cci_overbought:
            # Extreme overbought → SHORT
            if not self.use_trend_filter or (current_ema is not None and price < current_ema):
                signal = 'short'

        self.cci_previous = current_cci

        if signal is not None:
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

        return None

# 🔍 TRADES DEBUG:
# All trades: 2838
# Win: 1116 (39.32%)
# Loss: 1722 (60.68%)
# Total profit from win trades: $47025.92
# Total loss from loss trades: $47090.42
# Total PnL: $-64.50
# Average profit per trade: $42.14
# Average loss per trade: $27.35
# Profit/loss ratio: 1.54
#
# 📋 FIRST 5 TRADES:
#   long: entry $87719.19, exit $88245.32, PnL: $29.98 (0.60%), reason: take_profit
#   long: entry $88302.29, exit $88831.92, PnL: $45.10 (0.60%), reason: take_profit
#   long: entry $88840.99, exit $88485.45, PnL: $-38.32 (-0.40%), reason: stop_loss
#   short: entry $88440.71, exit $88794.65, PnL: $-20.09 (-0.40%), reason: stop_loss
#   long: entry $88793.49, exit $89326.07, PnL: $30.03 (0.60%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $63837.06, exit $63581.59, PnL: $-37.81 (-0.40%), reason: stop_loss
#   short: entry $63605.34, exit $63223.83, PnL: $29.69 (0.60%), reason: take_profit
#   short: entry $63212.94, exit $62833.78, PnL: $44.66 (0.60%), reason: take_profit
#   short: entry $62622.24, exit $62872.85, PnL: $-37.95 (-0.40%), reason: stop_loss
#   long: entry $62897.36, exit $62857.74, PnL: $-3.14 (-0.06%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 1258
# Win Rate: 38.39%
# Profit Factor: 0.94
# Sharpe Ratio: -0.85
# Calmar Ratio: -0.68
# Omega Ratio: 0.95
# 📈 Total long return: -1146.84
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 1580
# Win Rate: 40.06%
# Profit Factor: 1.04
# Sharpe Ratio: 1.15
# Calmar Ratio: 0.64
# Omega Ratio: 1.06
# 📈 Total short return: 1082.35
#
#
# 📊 Total statistic:
# Total trades: 2838 (1258 longs + 1580 shorts)
# Sharpe Ratio: 0.37
# Calmar Ratio: -0.02
# Omega Ratio: 1.01
# Max Drawdown: -1941.06 (-16.83%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,935.50
# Total return: -0.64%