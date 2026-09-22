from collections import deque

import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class KDJStrategy:
    """KDJ (KDJ Stochastic) strategy using TA-Lib

    K/D: stochastic lines (0-100).
    J: divergence gauge, can go beyond 0-100.

    Signal: J-line extreme reversal.
    - J <= rolling p5 → extreme oversold → LONG
    - J >= rolling p95 → extreme overbought → SHORT
    """

    def __init__(self,
                 fastk_period: int = 9,
                 slowk_period: int = 3,
                 slowd_period: int = 3,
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
        self.slowk_period = slowk_period
        self.slowd_period = slowd_period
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

        # Precomputed arrays
        self.k_series = None
        self.d_series = None
        self.j_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling J history for percentile
        self.j_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute KDJ + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)

        # KDJ — returns 3 arrays
        k_result, d_result, j_result = talib.KDJ(
            high, low, close,
            fastk_period=self.fastk_period,
            slowk_period=self.slowk_period,
            slowk_matype=13,  # RMA (Wilder's)
            slowd_period=self.slowd_period,
            slowd_matype=13  # RMA (Wilder's)
        )

        if k_result is not None and d_result is not None and j_result is not None:
            self.k_series = k_result
            self.d_series = d_result
            self.j_series = j_result
            valid = int(np.sum(~np.isnan(self.j_series)))
            print(f"  ✅ KDJ({self.fastk_period}/{self.slowk_period}/{self.slowd_period}): {valid} valid values")

            valid_j = self.j_series[~np.isnan(self.j_series)]
            if len(valid_j) > 0:
                print(f"📊 J stats: min={valid_j.min():.2f}, max={valid_j.max():.2f}, "
                      f"mean={valid_j.mean():.2f}, std={valid_j.std():.2f}")
        else:
            print("  ❌ KDJ calculation failed")
            self.k_series = np.full(len(data), np.nan)
            self.d_series = np.full(len(data), np.nan)
            self.j_series = np.full(len(data), np.nan)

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
        """Generate signal — percentile-based J-line extremes"""
        if self.j_series is None:
            return None
        if kline_index >= len(self.j_series):
            return None

        current_j = self.j_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_j):
            return None

        # Add to rolling history
        self.j_history.append(current_j)

        if self.has_open_position:
            return None

        if len(self.j_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        j_array = np.array(self.j_history)
        buy_threshold = float(np.percentile(j_array, self.buy_percentile))
        sell_threshold = float(np.percentile(j_array, self.sell_percentile))

        signal = None

        # J <= p5 → extreme oversold → LONG
        # J >= p95 → extreme overbought → SHORT
        if current_j <= buy_threshold:
            signal = 'long'
        elif current_j >= sell_threshold:
            signal = 'short'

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
# All trades: 990
# Win: 264 (26.67%)
# Loss: 726 (73.33%)
# Total profit from win trades: $20515.00
# Total loss from loss trades: $20994.53
# Total PnL: $-479.53
# Average profit per trade: $77.71
# Average loss per trade: $28.92
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   short: entry $87612.84, exit $88068.52, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88119.91, exit $89423.83, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89736.67, exit $89270.13, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $88885.81, exit $89348.10, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $89536.05, exit $89070.55, PnL: $-26.96 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64889.39, exit $64552.03, PnL: $-25.72 (-0.54%), reason: stop_loss
#   short: entry $64355.36, exit $63402.71, PnL: $69.39 (1.46%), reason: take_profit
#   short: entry $62590.64, exit $62916.17, PnL: $-31.02 (-0.54%), reason: stop_loss
#   long: entry $63137.31, exit $62809.06, PnL: $-25.76 (-0.54%), reason: stop_loss
#   short: entry $62929.81, exit $62864.09, PnL: $4.02 (0.08%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 461
# Win Rate: 25.16%
# Profit Factor: 0.91
# Sharpe Ratio: -0.91
# Calmar Ratio: -0.61
# Omega Ratio: 0.91
# 📈 Total long return: -939.86
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 529
# Win Rate: 27.98%
# Profit Factor: 1.04
# Sharpe Ratio: 0.41
# Calmar Ratio: 0.30
# Omega Ratio: 1.04
# 📈 Total short return: 460.32
#
#
# 📊 Total statistic:
# Total trades: 990 (461 longs + 529 shorts)
# Sharpe Ratio: -0.30
# Calmar Ratio: -0.16
# Omega Ratio: 0.98
# Max Drawdown: -1706.56 (-15.24%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,520.47
# Total return: -4.80%