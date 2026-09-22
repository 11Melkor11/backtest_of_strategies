import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class TRIXStrategy:
    """TRIX strategy using TA-Lib

    TRIX = 1-day ROC of triple-smoothed EMA.
    Very smooth — filters noise, but lags.

    Signal: zero-line crossover with EMA200 filter.
    """

    def __init__(self,
                 timeperiod: int = 30,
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

        self.trix_series = None
        self.trend_ema_series = None
        self.atr_series = None

        self.trix_previous = None
        self.has_open_position = False
        self.current_capital = None

        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute TRIX + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        # TRIX
        trix_result = talib.TRIX(close, timeperiod=self.timeperiod)

        if trix_result is not None:
            self.trix_series = trix_result
            valid = int(np.sum(~np.isnan(self.trix_series)))
            print(f"  ✅ TRIX({self.timeperiod}): {valid} valid values")

            valid_trix = self.trix_series[~np.isnan(self.trix_series)]
            if len(valid_trix) > 0:
                print(f"📊 TRIX stats: min={valid_trix.min():.4f}, max={valid_trix.max():.4f}, "
                      f"mean={valid_trix.mean():.4f}, std={valid_trix.std():.4f}")
        else:
            print("  ❌ TRIX calculation failed")
            self.trix_series = np.full(len(data), np.nan)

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
        """Generate signal — TRIX zero-line crossover"""
        if self.trix_series is None:
            return None
        if kline_index >= len(self.trix_series):
            return None

        current_trix = self.trix_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_trix):
            return None

        if self.has_open_position:
            self.trix_previous = current_trix
            return None

        if self.trix_previous is None:
            self.trix_previous = current_trix
            return None

        signal = None

        # Zero-line crossover
        if self.trix_previous <= 0 and current_trix > 0:
            signal = 'long'
        elif self.trix_previous >= 0 and current_trix < 0:
            signal = 'short'

        self.trix_previous = current_trix

        if signal is None:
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
# All trades: 693
# Win: 181 (26.12%)
# Loss: 512 (73.88%)
# Total profit from win trades: $13225.28
# Total loss from loss trades: $13925.04
# Total PnL: $-699.76
# Average profit per trade: $73.07
# Average loss per trade: $27.20
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   short: entry $87872.41, exit $88329.44, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88300.83, exit $89607.42, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89565.56, exit $89099.91, PnL: $-32.54 (-0.54%), reason: stop_loss
#   long: entry $89649.96, exit $89183.88, PnL: $-27.03 (-0.54%), reason: stop_loss
#   short: entry $89057.39, exit $89520.58, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $64003.90, exit $64336.78, PnL: $-25.13 (-0.54%), reason: stop_loss
#   short: entry $63965.00, exit $64297.69, PnL: $-25.06 (-0.54%), reason: stop_loss
#   long: entry $64685.07, exit $64348.77, PnL: $-24.98 (-0.54%), reason: stop_loss
#   short: entry $64229.88, exit $63279.09, PnL: $67.39 (1.46%), reason: take_profit
#   short: entry $62916.11, exit $62864.09, PnL: $3.50 (0.06%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 355
# Win Rate: 25.07%
# Profit Factor: 0.89
# Sharpe Ratio: -0.82
# Calmar Ratio: -0.68
# Omega Ratio: 0.91
# 📈 Total long return: -817.58
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 338
# Win Rate: 27.22%
# Profit Factor: 1.02
# Sharpe Ratio: 0.01
# Calmar Ratio: 0.10
# Omega Ratio: 1.00
# 📈 Total short return: 117.82
#
#
# 📊 Total statistic:
# Total trades: 693 (355 longs + 338 shorts)
# Sharpe Ratio: -0.58
# Calmar Ratio: -0.29
# Omega Ratio: 0.95
# Max Drawdown: -1211.99 (-11.91%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,300.24
# Total return: -7.00%