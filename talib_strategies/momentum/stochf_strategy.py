import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict
from collections import deque


class STOCHFStrategy:
    """STOCHF (Stochastic Fast) strategy using TA-Lib

    STOCHF = fast Stochastic — raw %K, SMA-smoothed %D.
    More reactive but noisier than STOCH.

    Signal: percentile-based extremes of %D.
    """

    def __init__(self,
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
        """Precompute STOCHF + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)

        # STOCHF — returns 2 arrays
        fastk_result, fastd_result = talib.STOCHF(
            high, low, close,
            fastk_period=self.fastk_period,
            fastd_period=self.fastd_period,
            fastd_matype=0
        )

        if fastk_result is not None and fastd_result is not None:
            self.fastk_series = fastk_result
            self.fastd_series = fastd_result
            valid = int(np.sum(~np.isnan(self.fastd_series)))
            print(f"  ✅ STOCHF({self.fastk_period}/{self.fastd_period}): {valid} valid values")

            valid_fastd = self.fastd_series[~np.isnan(self.fastd_series)]
            if len(valid_fastd) > 0:
                print(f"📊 %D stats: min={valid_fastd.min():.2f}, max={valid_fastd.max():.2f}, "
                      f"mean={valid_fastd.mean():.2f}, std={valid_fastd.std():.2f}")
        else:
            print("  ❌ STOCHF calculation failed")
            self.fastk_series = np.full(len(data), np.nan)
            self.fastd_series = np.full(len(data), np.nan)

        atr_result = talib.ATR(high, low, close, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)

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
        """Generate signal — percentile-based %D"""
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
# All trades: 963
# Win: 254 (26.38%)
# Loss: 709 (73.62%)
# Total profit from win trades: $19074.12
# Total loss from loss trades: $19780.41
# Total PnL: $-706.29
# Average profit per trade: $75.09
# Average loss per trade: $27.90
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   short: entry $87615.84, exit $88071.53, PnL: $-27.00 (-0.54%), reason: stop_loss
#   long: entry $88264.03, exit $89570.07, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89601.76, exit $89135.93, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $88878.31, exit $89340.57, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $89496.95, exit $90821.24, PnL: $72.88 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $64271.47, exit $63320.06, PnL: $67.92 (1.46%), reason: take_profit
#   short: entry $62572.84, exit $62898.29, PnL: $-30.37 (-0.54%), reason: stop_loss
#   short: entry $62862.61, exit $63189.56, PnL: $-25.22 (-0.54%), reason: stop_loss
#   long: entry $63137.31, exit $62809.06, PnL: $-25.15 (-0.54%), reason: stop_loss
#   short: entry $62929.81, exit $62864.09, PnL: $3.92 (0.08%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 458
# Win Rate: 24.24%
# Profit Factor: 0.87
# Sharpe Ratio: -1.38
# Calmar Ratio: -1.16
# Omega Ratio: 0.86
# 📈 Total long return: -1297.95
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 505
# Win Rate: 28.32%
# Profit Factor: 1.06
# Sharpe Ratio: 0.56
# Calmar Ratio: 0.53
# Omega Ratio: 1.06
# 📈 Total short return: 591.66
#
#
# 📊 Total statistic:
# Total trades: 963 (458 longs + 505 shorts)
# Sharpe Ratio: -0.51
# Calmar Ratio: -0.32
# Omega Ratio: 0.96
# Max Drawdown: -1162.46 (-11.12%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,293.71
# Total return: -7.06%