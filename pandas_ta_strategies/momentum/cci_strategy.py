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
# Total profit from win trades: $32183.19
# Total loss from loss trades: $37278.82
# Total PnL: $-5095.63
# Average profit per trade: $28.84
# Average loss per trade: $21.65
# Profit/loss ratio: 1.33
#
# 📋 FIRST 5 TRADES:
#   long: entry $87727.87, exit $88236.59, PnL: $27.99 (0.56%), reason: take_profit
#   long: entry $88311.03, exit $88823.13, PnL: $42.11 (0.56%), reason: take_profit
#   long: entry $88849.78, exit $88476.69, PnL: $-42.08 (-0.44%), reason: stop_loss
#   short: entry $88431.96, exit $88803.44, PnL: $-22.07 (-0.44%), reason: stop_loss
#   long: entry $88802.28, exit $89317.23, PnL: $28.01 (0.56%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $63843.38, exit $63575.29, PnL: $-20.54 (-0.44%), reason: stop_loss
#   short: entry $63599.04, exit $63230.09, PnL: $13.70 (0.56%), reason: take_profit
#   short: entry $63206.68, exit $62840.00, PnL: $20.61 (0.56%), reason: take_profit
#   short: entry $62616.04, exit $62879.08, PnL: $-20.60 (-0.44%), reason: stop_loss
#   long: entry $62903.59, exit $62851.51, PnL: $-2.52 (-0.10%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 1258
# Win Rate: 38.39%
# Profit Factor: 0.81
# Sharpe Ratio: -3.68
# Calmar Ratio: -0.57
# Omega Ratio: 0.81
# 📈 Total long return: -2995.28
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 1580
# Win Rate: 40.06%
# Profit Factor: 0.90
# Sharpe Ratio: -1.68
# Calmar Ratio: -0.40
# Omega Ratio: 0.92
# 📈 Total short return: -2100.35
#
#
# 📊 Total statistic:
# Total trades: 2838 (1258 longs + 1580 shorts)
# Sharpe Ratio: -3.61
# Calmar Ratio: -0.48
# Omega Ratio: 0.87
# Max Drawdown: -5388.89 (-52.68%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $4,904.37
# Total return: -50.96%