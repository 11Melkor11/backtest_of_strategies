import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class MinusDIStrategy:
    """MINUS_DI strategy using TA-Lib

    -DI measures bearish pressure.
    Needs +DI for direction:
    - LONG: +DI crosses -DI up
    - SHORT: -DI crosses +DI up

    Uses ADX as trend strength filter (optional).
    """

    def __init__(self,
                 timeperiod: int = 14,
                 use_adx_filter: bool = True,
                 adx_threshold: float = 20.0,
                 use_trend_filter: bool = True,
                 trend_ema_period: int = 200,
                 atr_period: int = 14,
                 sl_atr_mult: float = 1.0,
                 tp_atr_mult: float = 3.0,
                 min_sl_pct: float = 0.005,
                 min_tp_pct: float = 0.015,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.60,
                 max_capital_multiple: float = 2.0,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True,
                 initial_capital: float = 10000):
        """Strategy initialization"""
        self.timeperiod = timeperiod
        self.use_adx_filter = use_adx_filter
        self.adx_threshold = adx_threshold
        self.use_trend_filter = use_trend_filter
        self.trend_ema_period = trend_ema_period
        self.atr_period = atr_period
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.min_sl_pct = min_sl_pct
        self.min_tp_pct = min_tp_pct
        self.base_position_size_pct = base_position_size_pct
        self.max_position_size_pct = max_position_size_pct
        self.max_capital_multiple = max_capital_multiple
        self.pyramid_multiplier = pyramid_multiplier
        self.reset_after_loss = reset_after_loss
        self.initial_capital = initial_capital

        # Precomputed arrays
        self.minus_di_series = None
        self.plus_di_series = None
        self.adx_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.plus_previous = None
        self.minus_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute -DI, +DI, ADX + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)

        # -DI (main), +DI (for direction), ADX (filter)
        minus_di_result = talib.MINUS_DI(high, low, close, timeperiod=self.timeperiod)
        plus_di_result = talib.PLUS_DI(high, low, close, timeperiod=self.timeperiod)
        adx_result = talib.ADX(high, low, close, timeperiod=self.timeperiod)

        if minus_di_result is not None:
            self.minus_di_series = minus_di_result
            self.plus_di_series = plus_di_result
            self.adx_series = adx_result
            valid = int(np.sum(~np.isnan(self.minus_di_series)))
            print(f"  ✅ MINUS_DI({self.timeperiod}): {valid} valid values")

            valid_mdi = self.minus_di_series[~np.isnan(self.minus_di_series)]
            if len(valid_mdi) > 0:
                print(f"📊 -DI stats: min={valid_mdi.min():.2f}, max={valid_mdi.max():.2f}, "
                      f"mean={valid_mdi.mean():.2f}")
        else:
            print("  ❌ MINUS_DI calculation failed")
            self.minus_di_series = np.full(len(data), np.nan)
            self.plus_di_series = np.full(len(data), np.nan)
            self.adx_series = np.full(len(data), np.nan)

        # ATR
        atr_result = talib.ATR(high, low, close, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA
        if self.use_trend_filter:
            ema_result = talib.EMA(close, timeperiod=self.trend_ema_period)
            self.trend_ema_series = ema_result if ema_result is not None else np.full(len(data), np.nan)

        print(f"✅ Precomputed {len(data)} bars")

    def calculate_position_size(self, current_capital: float, price: float) -> float:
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

        raw_position_value = current_capital * self.current_position_pct
        max_position_value = self.initial_capital * self.max_capital_multiple

        return min(raw_position_value, max_position_value)

    def take_profit(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        if atr is not None and atr > 0 and not np.isnan(atr):
            tp_distance = atr * self.tp_atr_mult
            tp_pct = tp_distance / price
            if tp_pct < self.min_tp_pct:
                tp_distance = price * self.min_tp_pct
            return round(price + tp_distance, 2) if signal == 'long' else round(price - tp_distance, 2)
        return round(price * 1.015, 2) if signal == 'long' else round(price * 0.985, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        if atr is not None and atr > 0 and not np.isnan(atr):
            sl_distance = atr * self.sl_atr_mult
            sl_pct = sl_distance / price
            if sl_pct < self.min_sl_pct:
                sl_distance = price * self.min_sl_pct
            return round(price - sl_distance, 2) if signal == 'long' else round(price + sl_distance, 2)
        return round(price * 0.995, 2) if signal == 'long' else round(price * 1.005, 2)

    def on_position_closed(self, pnl: float = None):
        self.has_open_position = False
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — +DI/-DI crossover with ADX filter"""
        if self.plus_di_series is None or self.minus_di_series is None:
            return None
        if kline_index >= len(self.plus_di_series):
            return None

        current_plus = self.plus_di_series[kline_index]
        current_minus = self.minus_di_series[kline_index]
        current_adx = self.adx_series[kline_index] if self.adx_series is not None else None
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_plus) or pd.isna(current_minus):
            return None

        if self.has_open_position:
            self.plus_previous = current_plus
            self.minus_previous = current_minus
            return None

        if self.plus_previous is None or self.minus_previous is None:
            self.plus_previous = current_plus
            self.minus_previous = current_minus
            return None

        signal = None

        # +DI crosses -DI up → LONG
        if self.plus_previous <= self.minus_previous and current_plus > current_minus:
            signal = 'long'
        # -DI crosses +DI up → SHORT
        elif self.plus_previous >= self.minus_previous and current_plus < current_minus:
            signal = 'short'

        self.plus_previous = current_plus
        self.minus_previous = current_minus

        if signal is None:
            return None

        # ADX filter (trend strength)
        if self.use_adx_filter and current_adx is not None:
            if not np.isnan(current_adx) and current_adx < self.adx_threshold:
                return None

        # Trend filter
        if self.use_trend_filter and self.trend_ema_series is not None:
            current_ema = self.trend_ema_series[kline_index]
            if not np.isnan(current_ema):
                if signal == 'long' and price < current_ema:
                    return None
                if signal == 'short' and price > current_ema:
                    return None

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
# All trades: 886
# Win: 236 (26.64%)
# Loss: 650 (73.36%)
# Total profit from win trades: $17166.29
# Total loss from loss trades: $17719.10
# Total PnL: $-552.82
# Average profit per trade: $72.74
# Average loss per trade: $27.26
# Profit/loss ratio: 2.67
#
# 📋 FIRST 5 TRADES:
#   short: entry $87842.11, exit $88298.98, PnL: $-27.00 (-0.54%), reason: stop_loss
#   long: entry $88135.51, exit $89439.66, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89680.87, exit $89214.62, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $89304.37, exit $89768.85, PnL: $-27.04 (-0.54%), reason: stop_loss
#   short: entry $89291.07, exit $89755.47, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $63994.80, exit $64327.64, PnL: $-25.59 (-0.54%), reason: stop_loss
#   long: entry $64563.46, exit $64227.80, PnL: $-25.52 (-0.54%), reason: stop_loss
#   short: entry $64268.27, exit $63316.91, PnL: $68.83 (1.46%), reason: take_profit
#   short: entry $62649.73, exit $62975.58, PnL: $-30.77 (-0.54%), reason: stop_loss
#   long: entry $63071.71, exit $62851.51, PnL: $-17.47 (-0.37%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 414
# Win Rate: 24.40%
# Profit Factor: 0.87
# Sharpe Ratio: -1.22
# Calmar Ratio: -1.16
# Omega Ratio: 0.87
# 📈 Total long return: -1109.22
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 472
# Win Rate: 28.60%
# Profit Factor: 1.06
# Sharpe Ratio: 0.76
# Calmar Ratio: 0.58
# Omega Ratio: 1.08
# 📈 Total short return: 556.41
#
#
# 📊 Total statistic:
# Total trades: 886 (414 longs + 472 shorts)
# Sharpe Ratio: -0.24
# Calmar Ratio: -0.29
# Omega Ratio: 0.98
# Max Drawdown: -954.56 (-9.50%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,447.18
# Total return: -5.53%