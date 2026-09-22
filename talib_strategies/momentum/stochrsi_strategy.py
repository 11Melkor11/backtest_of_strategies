import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict
from collections import deque


class STOCHRSIStrategy:
    """STOCHRSI (Stochastic RSI) strategy using TA-Lib

    STOCHRSI = Stochastic applied to RSI.
    More sensitive than RSI — reaches extremes more often.

    Signal: percentile-based extremes of FastD.
    """

    def __init__(self,
                 timeperiod: int = 14,
                 fastk_period: int = 5,
                 fastd_period: int = 3,
                 buy_percentile: float = 5.0,
                 sell_percentile: float = 95.0,
                 lookback_bars: int = 425,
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
        self.fastk_period = fastk_period
        self.fastd_period = fastd_period
        self.buy_percentile = buy_percentile
        self.sell_percentile = sell_percentile
        self.lookback_bars = lookback_bars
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

        self.fastk_series = None
        self.fastd_series = None
        self.trend_ema_series = None
        self.atr_series = None

        self.fastd_history = deque(maxlen=lookback_bars)

        self.has_open_position = False
        self.current_capital = None

        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute STOCHRSI + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        # STOCHRSI — returns 2 arrays: fastk, fastd
        fastk_result, fastd_result = talib.STOCHRSI(
            close,
            timeperiod=self.timeperiod,
            fastk_period=self.fastk_period,
            fastd_period=self.fastd_period,
            fastd_matype=0
        )

        if fastk_result is not None and fastd_result is not None:
            self.fastk_series = fastk_result
            self.fastd_series = fastd_result
            valid = int(np.sum(~np.isnan(self.fastd_series)))
            print(f"  ✅ STOCHRSI({self.timeperiod}/{self.fastk_period}/{self.fastd_period}): {valid} valid values")

            valid_fastd = self.fastd_series[~np.isnan(self.fastd_series)]
            if len(valid_fastd) > 0:
                print(f"📊 FastD stats: min={valid_fastd.min():.2f}, max={valid_fastd.max():.2f}, "
                      f"mean={valid_fastd.mean():.2f}, std={valid_fastd.std():.2f}")
        else:
            print("  ❌ STOCHRSI calculation failed")
            self.fastk_series = np.full(len(data), np.nan)
            self.fastd_series = np.full(len(data), np.nan)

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
        """Generate signal — percentile-based FastD"""
        if self.fastd_series is None:
            return None
        if kline_index >= len(self.fastd_series):
            return None

        current_fastd = self.fastd_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_fastd):
            return None

        self.fastd_history.append(current_fastd)

        if self.has_open_position:
            return None

        if len(self.fastd_history) < self.lookback_bars:
            return None

        fastd_array = np.array(self.fastd_history)
        buy_threshold = float(np.percentile(fastd_array, self.buy_percentile))
        sell_threshold = float(np.percentile(fastd_array, self.sell_percentile))

        signal = None
        if current_fastd <= buy_threshold:
            signal = 'long'
        elif current_fastd >= sell_threshold:
            signal = 'short'

        if signal is None:
            return None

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
# All trades: 991
# Win: 260 (26.24%)
# Loss: 731 (73.76%)
# Total profit from win trades: $19551.49
# Total loss from loss trades: $20443.94
# Total PnL: $-892.45
# Average profit per trade: $75.20
# Average loss per trade: $27.97
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   short: entry $87627.24, exit $88082.99, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88311.03, exit $89617.77, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89688.87, exit $89222.58, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $88821.12, exit $89283.08, PnL: $-27.04 (-0.54%), reason: stop_loss
#   short: entry $89107.69, exit $89571.14, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $63663.43, exit $63994.55, PnL: $-24.29 (-0.54%), reason: stop_loss
#   long: entry $63941.69, exit $64887.84, PnL: $65.48 (1.46%), reason: take_profit
#   long: entry $64852.68, exit $64515.52, PnL: $-29.27 (-0.54%), reason: stop_loss
#   short: entry $64539.05, exit $63583.68, PnL: $65.77 (1.46%), reason: take_profit
#   short: entry $63275.27, exit $62864.09, PnL: $34.29 (0.63%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 471
# Win Rate: 24.84%
# Profit Factor: 0.88
# Sharpe Ratio: -1.08
# Calmar Ratio: -0.73
# Omega Ratio: 0.89
# 📈 Total long return: -1138.30
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 520
# Win Rate: 27.50%
# Profit Factor: 1.02
# Sharpe Ratio: 0.19
# Calmar Ratio: 0.16
# Omega Ratio: 1.02
# 📈 Total short return: 245.85
#
#
# 📊 Total statistic:
# Total trades: 991 (471 longs + 520 shorts)
# Sharpe Ratio: -0.59
# Calmar Ratio: -0.28
# Omega Ratio: 0.96
# Max Drawdown: -1661.17 (-15.62%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,107.55
# Total return: -8.92%