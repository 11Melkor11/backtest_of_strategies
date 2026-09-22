import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict
from collections import deque


class PVTStrategy:
    """PVT (Price Volume Trend) strategy using TA-Lib — 1m crypto balanced

    Целевая частота: ~1000 сделок за обозреваемый период (~6 мес 1m данных).
    Не ограничиваем искусственно — настраиваем пороги так, чтобы
    естественная частота сигналов давала нужное количество входов.

    Сигналы (mean-reversion):
    - PVT <= rolling p10  ИЛИ  z-score <= -2.0  → LONG
    - PVT >= rolling p90  ИЛИ  z-score >= +2.0  → SHORT
    """

    def __init__(self,
                 timeperiod: int = 1,
                 buy_percentile: float = 10.0,      # среднее между 5 и 20
                 sell_percentile: float = 90.0,     # среднее между 95 и 80
                 lookback_bars: int = 120,          # 2 часа — компромисс
                 zscore_threshold: float = 2.0,     # оставляем как доп. триггер
                 use_trend_filter: bool = True,     # включаем — отсекает ~50% шума
                 trend_ema_period: int = 100,       # 100 баров ≈ 1.7 часа
                 atr_period: int = 14,
                 sl_atr_mult: float = 1.2,          # между 1.0 и 1.5
                 tp_atr_mult: float = 2.0,          # между 1.5 и 3.0
                 min_sl_pct: float = 0.003,         # между 0.002 и 0.005
                 min_tp_pct: float = 0.006,         # между 0.003 и 0.015
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.60,
                 max_capital_multiple: float = 2.0,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True,
                 initial_capital: float = 10000):
        """Strategy initialization"""
        self.timeperiod = timeperiod
        self.buy_percentile = buy_percentile
        self.sell_percentile = sell_percentile
        self.lookback_bars = lookback_bars
        self.zscore_threshold = zscore_threshold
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
        self.pvt_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling PVT history
        self.pvt_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

        # Debug counters
        self.signals_generated = 0
        self.signals_blocked_by_history = 0
        self.signals_blocked_by_trend = 0
        self.signals_blocked_by_position = 0
        self.bars_processed = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute PVT + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        volume = data['volume'].values.astype(np.float64)

        pvt_result = talib.PVT(close, volume)

        if pvt_result is not None:
            self.pvt_series = pvt_result
            valid = int(np.sum(~np.isnan(self.pvt_series)))
            print(f"  ✅ PVT: {valid} valid values")
            valid_pvt = self.pvt_series[~np.isnan(self.pvt_series)]
            if len(valid_pvt) > 0:
                print(f"📊 PVT stats: min={valid_pvt.min():.2e}, max={valid_pvt.max():.2e}, "
                      f"mean={valid_pvt.mean():.2e}")
        else:
            print("  ❌ PVT calculation failed")
            self.pvt_series = np.full(len(data), np.nan)

        atr_result = talib.ATR(high, low, close, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)

        if self.use_trend_filter:
            ema_result = talib.EMA(close, timeperiod=self.trend_ema_period)
            self.trend_ema_series = ema_result if ema_result is not None else np.full(len(data), np.nan)

        print(f"✅ Precomputed {len(data)} bars")
        print(f"⚙️  Params: lookback={self.lookback_bars}, p_low={self.buy_percentile}, "
              f"p_high={self.sell_percentile}, z_thr={self.zscore_threshold}, "
              f"trend_filter={self.use_trend_filter}(EMA{self.trend_ema_period})")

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
        return round(price * 1.006, 2) if signal == 'long' else round(price * 0.994, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        if atr is not None and atr > 0 and not np.isnan(atr):
            sl_distance = atr * self.sl_atr_mult
            sl_pct = sl_distance / price
            if sl_pct < self.min_sl_pct:
                sl_distance = price * self.min_sl_pct
            return round(price - sl_distance, 2) if signal == 'long' else round(price + sl_distance, 2)
        return round(price * 0.997, 2) if signal == 'long' else round(price * 1.003, 2)

    def on_position_closed(self, pnl: float = None):
        self.has_open_position = False
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — percentile + z-score hybrid"""
        if self.pvt_series is None:
            return None
        if kline_index >= len(self.pvt_series):
            return None

        self.bars_processed += 1

        current_pvt = self.pvt_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if np.isnan(current_pvt):
            return None

        self.pvt_history.append(current_pvt)

        if self.has_open_position:
            self.signals_blocked_by_position += 1
            return None

        if len(self.pvt_history) < self.lookback_bars:
            self.signals_blocked_by_history += 1
            return None

        pvt_array = np.array(self.pvt_history)
        buy_threshold = float(np.percentile(pvt_array, self.buy_percentile))
        sell_threshold = float(np.percentile(pvt_array, self.sell_percentile))

        pvt_mean = float(pvt_array.mean())
        pvt_std = float(pvt_array.std())
        zscore = (current_pvt - pvt_mean) / pvt_std if pvt_std > 0 else 0.0

        signal = None

        # Гибридный триггер
        if current_pvt <= buy_threshold or zscore <= -self.zscore_threshold:
            signal = 'long'
        elif current_pvt >= sell_threshold or zscore >= self.zscore_threshold:
            signal = 'short'

        if signal is None:
            return None

        # Trend filter
        if self.use_trend_filter and self.trend_ema_series is not None:
            current_ema = self.trend_ema_series[kline_index]
            if not np.isnan(current_ema):
                if signal == 'long' and price < current_ema:
                    self.signals_blocked_by_trend += 1
                    return None
                if signal == 'short' and price > current_ema:
                    self.signals_blocked_by_trend += 1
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
        self.signals_generated += 1
        return position


# 🔍 TRADES DEBUG:
# All trades: 565
# Win: 188 (33.27%)
# Loss: 377 (66.73%)
# Total profit from win trades: $5434.07
# Total loss from loss trades: $6546.94
# Total PnL: $-1112.87
# Average profit per trade: $28.90
# Average loss per trade: $17.37
# Profit/loss ratio: 1.66
#
# 📋 FIRST 5 TRADES:
#   short: entry $87872.41, exit $88153.65, PnL: $-17.00 (-0.34%), reason: stop_loss
#   short: entry $89432.76, exit $88913.94, PnL: $27.96 (0.56%), reason: take_profit
#   long: entry $89998.80, exit $89710.86, PnL: $-20.42 (-0.34%), reason: stop_loss
#   short: entry $89623.44, exit $89910.29, PnL: $-16.99 (-0.34%), reason: stop_loss
#   short: entry $89716.13, exit $90003.28, PnL: $-16.96 (-0.34%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $63946.50, exit $64151.17, PnL: $-15.17 (-0.34%), reason: stop_loss
#   short: entry $64165.68, exit $64371.06, PnL: $-15.14 (-0.34%), reason: stop_loss
#   short: entry $64786.32, exit $64993.68, PnL: $-15.11 (-0.34%), reason: stop_loss
#   short: entry $64349.46, exit $63976.16, PnL: $24.85 (0.56%), reason: take_profit
#   long: entry $62978.70, exit $62851.51, PnL: $-11.85 (-0.22%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 270
# Win Rate: 27.78%
# Profit Factor: 0.63
# Sharpe Ratio: -3.64
# Calmar Ratio: -1.05
# Omega Ratio: 0.63
# 📈 Total long return: -1254.60
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 295
# Win Rate: 38.31%
# Profit Factor: 1.05
# Sharpe Ratio: 0.21
# Calmar Ratio: 0.12
# Omega Ratio: 1.03
# 📈 Total short return: 141.74
#
#
# 📊 Total statistic:
# Total trades: 565 (270 longs + 295 shorts)
# Sharpe Ratio: -2.22
# Calmar Ratio: -0.46
# Omega Ratio: 0.82
# Max Drawdown: -1201.58 (-11.95%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,887.13
# Total return: -11.13%
