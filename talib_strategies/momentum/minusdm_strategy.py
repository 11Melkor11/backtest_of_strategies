import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict
from collections import deque


class MinusDMStrategy:
    """MINUS_DM strategy using TA-Lib

    -DM = raw negative directional movement (unnormalized).
    Used as filter for -DI signals:
    - LONG: +DI crosses -DI up AND -DM > +DM (bearish context)
    - SHORT: -DI crosses +DI up AND -DM > +DM
    """

    def __init__(self,
                 timeperiod: int = 14,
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
        self.minus_dm_series = None
        self.plus_dm_series = None
        self.minus_di_series = None
        self.plus_di_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.plus_di_previous = None
        self.minus_di_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute -DM, +DM, ±DI + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)

        # -DM, +DM (raw)
        minus_dm_result = talib.MINUS_DM(high, low, timeperiod=self.timeperiod)
        plus_dm_result = talib.PLUS_DM(high, low, timeperiod=self.timeperiod)

        # ±DI (normalized)
        minus_di_result = talib.MINUS_DI(high, low, close, timeperiod=self.timeperiod)
        plus_di_result = talib.PLUS_DI(high, low, close, timeperiod=self.timeperiod)

        if minus_dm_result is not None:
            self.minus_dm_series = minus_dm_result
            self.plus_dm_series = plus_dm_result
            self.minus_di_series = minus_di_result
            self.plus_di_series = plus_di_result
            valid = int(np.sum(~np.isnan(self.minus_dm_series)))
            print(f"  ✅ MINUS_DM({self.timeperiod}): {valid} valid values")

            valid_mdm = self.minus_dm_series[~np.isnan(self.minus_dm_series)]
            if len(valid_mdm) > 0:
                print(f"📊 -DM stats: min={valid_mdm.min():.2f}, max={valid_mdm.max():.2f}, "
                      f"mean={valid_mdm.mean():.2f}")
        else:
            print("  ❌ MINUS_DM calculation failed")
            self.minus_dm_series = np.full(len(data), np.nan)
            self.plus_dm_series = np.full(len(data), np.nan)
            self.minus_di_series = np.full(len(data), np.nan)
            self.plus_di_series = np.full(len(data), np.nan)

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
        """Generate signal — +DI/-DI crossover with -DM filter"""
        if self.plus_di_series is None or self.minus_di_series is None:
            return None
        if kline_index >= len(self.plus_di_series):
            return None

        current_plus_di = self.plus_di_series[kline_index]
        current_minus_di = self.minus_di_series[kline_index]
        current_minus_dm = self.minus_dm_series[kline_index] if self.minus_dm_series is not None else None
        current_plus_dm = self.plus_dm_series[kline_index] if self.plus_dm_series is not None else None
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_plus_di) or pd.isna(current_minus_di):
            return None

        if self.has_open_position:
            self.plus_di_previous = current_plus_di
            self.minus_di_previous = current_minus_di
            return None

        if self.plus_di_previous is None or self.minus_di_previous is None:
            self.plus_di_previous = current_plus_di
            self.minus_di_previous = current_minus_di
            return None

        signal = None

        # +DI crosses -DI up → LONG
        if self.plus_di_previous <= self.minus_di_previous and current_plus_di > current_minus_di:
            signal = 'long'
        # -DI crosses +DI up → SHORT
        elif self.plus_di_previous >= self.minus_di_previous and current_plus_di < current_minus_di:
            signal = 'short'

        self.plus_di_previous = current_plus_di
        self.minus_di_previous = current_minus_di

        if signal is None:
            return None

        # -DM filter: -DM should dominate for SHORT, +DM for LONG
        if current_minus_dm is not None and current_plus_dm is not None:
            if not np.isnan(current_minus_dm) and not np.isnan(current_plus_dm):
                if signal == 'short' and current_minus_dm < current_plus_dm:
                    return None  # Bears not dominant
                if signal == 'long' and current_plus_dm < current_minus_dm:
                    return None  # Bulls not dominant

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
# All trades: 986
# Win: 264 (26.77%)
# Loss: 722 (73.23%)
# Total profit from win trades: $19126.40
# Total loss from loss trades: $19548.79
# Total PnL: $-422.39
# Average profit per trade: $72.45
# Average loss per trade: $27.08
# Profit/loss ratio: 2.68
#
# 📋 FIRST 5 TRADES:
#   short: entry $87842.11, exit $88298.98, PnL: $-27.00 (-0.54%), reason: stop_loss
#   long: entry $88205.92, exit $89511.11, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89680.87, exit $89214.62, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $89304.37, exit $89768.85, PnL: $-27.04 (-0.54%), reason: stop_loss
#   short: entry $89291.07, exit $89755.47, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $63994.80, exit $64327.64, PnL: $-25.65 (-0.54%), reason: stop_loss
#   long: entry $64321.63, exit $65273.40, PnL: $69.14 (1.46%), reason: take_profit
#   short: entry $64367.26, exit $63414.43, PnL: $83.61 (1.46%), reason: take_profit
#   short: entry $62649.73, exit $62975.58, PnL: $-31.20 (-0.54%), reason: stop_loss
#   long: entry $63071.71, exit $62851.51, PnL: $-17.71 (-0.37%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 452
# Win Rate: 25.88%
# Profit Factor: 0.93
# Sharpe Ratio: -0.53
# Calmar Ratio: -0.43
# Omega Ratio: 0.95
# 📈 Total long return: -601.29
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 534
# Win Rate: 27.53%
# Profit Factor: 1.02
# Sharpe Ratio: 0.27
# Calmar Ratio: 0.13
# Omega Ratio: 1.03
# 📈 Total short return: 178.90
#
#
# 📊 Total statistic:
# Total trades: 986 (452 longs + 534 shorts)
# Sharpe Ratio: -0.16
# Calmar Ratio: -0.15
# Omega Ratio: 0.99
# Max Drawdown: -1387.79 (-13.81%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,577.61
# Total return: -4.22%