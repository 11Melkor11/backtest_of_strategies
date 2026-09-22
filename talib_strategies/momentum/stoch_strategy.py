import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict
from collections import deque


class STOCHStrategy:
    """STOCH (Stochastic) strategy using TA-Lib

    STOCH = position of close in high/low range (0-100).
    TA-Lib Slow Stochastic with %K and %D.

    Signal: percentile-based extremes of %D.
    - %D <= rolling p5 → extreme oversold → LONG
    - %D >= rolling p95 → extreme overbought → SHORT
    """

    def __init__(self,
                 fastk_period: int = 5,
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
        self.slowk_series = None
        self.slowd_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling %D history
        self.slowd_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute STOCH + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)

        # STOCH returns 2 arrays: slowk, slowd
        slowk_result, slowd_result = talib.STOCH(
            high, low, close,
            fastk_period=self.fastk_period,
            slowk_period=self.slowk_period,
            slowk_matype=0,  # SMA for %K
            slowd_period=self.slowd_period,
            slowd_matype=0  # SMA for %D
        )

        if slowk_result is not None and slowd_result is not None:
            self.slowk_series = slowk_result
            self.slowd_series = slowd_result
            valid = int(np.sum(~np.isnan(self.slowd_series)))
            print(f"  ✅ STOCH({self.fastk_period}/{self.slowk_period}/{self.slowd_period}): {valid} valid values")

            valid_slowd = self.slowd_series[~np.isnan(self.slowd_series)]
            if len(valid_slowd) > 0:
                print(f"📊 %D stats: min={valid_slowd.min():.2f}, max={valid_slowd.max():.2f}, "
                      f"mean={valid_slowd.mean():.2f}, std={valid_slowd.std():.2f}")
        else:
            print("  ❌ STOCH calculation failed")
            self.slowk_series = np.full(len(data), np.nan)
            self.slowd_series = np.full(len(data), np.nan)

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
        """Generate signal — percentile-based %D"""
        if self.slowd_series is None:
            return None
        if kline_index >= len(self.slowd_series):
            return None

        current_slowd = self.slowd_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_slowd):
            return None

        # Add to rolling history
        self.slowd_history.append(current_slowd)

        if self.has_open_position:
            return None

        if len(self.slowd_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        slowd_array = np.array(self.slowd_history)
        buy_threshold = float(np.percentile(slowd_array, self.buy_percentile))
        sell_threshold = float(np.percentile(slowd_array, self.sell_percentile))

        signal = None

        # Mean-reversion:
        # %D <= p5 → extreme oversold → LONG
        # %D >= p95 → extreme overbought → SHORT
        if current_slowd <= buy_threshold:
            signal = 'long'
        elif current_slowd >= sell_threshold:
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
# All trades: 898
# Win: 248 (27.62%)
# Loss: 650 (72.38%)
# Total profit from win trades: $19628.13
# Total loss from loss trades: $19187.99
# Total PnL: $440.15
# Average profit per trade: $79.15
# Average loss per trade: $29.52
# Profit/loss ratio: 2.68
#
# 📋 FIRST 5 TRADES:
#   short: entry $87604.14, exit $88059.77, PnL: $-27.00 (-0.54%), reason: stop_loss
#   long: entry $88270.63, exit $89576.77, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89601.76, exit $89135.93, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $88885.81, exit $89348.10, PnL: $-27.04 (-0.54%), reason: stop_loss
#   short: entry $89100.19, exit $89563.61, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64818.58, exit $64481.59, PnL: $-33.96 (-0.54%), reason: stop_loss
#   short: entry $64298.97, exit $63347.15, PnL: $76.30 (1.46%), reason: take_profit
#   short: entry $62567.34, exit $62892.76, PnL: $-34.11 (-0.54%), reason: stop_loss
#   short: entry $62858.91, exit $63185.85, PnL: $-28.33 (-0.54%), reason: stop_loss
#   long: entry $63117.31, exit $62851.51, PnL: $-23.08 (-0.44%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 427
# Win Rate: 25.53%
# Profit Factor: 0.91
# Sharpe Ratio: -0.69
# Calmar Ratio: -0.97
# Omega Ratio: 0.93
# 📈 Total long return: -823.92
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 471
# Win Rate: 29.51%
# Profit Factor: 1.13
# Sharpe Ratio: 1.16
# Calmar Ratio: 1.48
# Omega Ratio: 1.13
# 📈 Total short return: 1264.06
#
#
# 📊 Total statistic:
# Total trades: 898 (427 longs + 471 shorts)
# Sharpe Ratio: 0.40
# Calmar Ratio: 0.26
# Omega Ratio: 1.03
# Max Drawdown: -964.38 (-8.48%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,440.15
# Total return: 4.40%