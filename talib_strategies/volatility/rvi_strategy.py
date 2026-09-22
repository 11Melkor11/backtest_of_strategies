import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict
from collections import deque


class RVIStrategy:
    """RVI (Relative Volatility Index) strategy using TA-Lib

    RVI = RSI on StdDev — direction of volatility.
    - RVI > 50 → bullish volatility → LONG filter
    - RVI < 50 → bearish volatility → SHORT filter

    Signal: percentile-based extremes (contrarian or trend).
    """

    def __init__(self,
                 timeperiod: int = 14,
                 stddev_period: int = 10,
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
        self.stddev_period = stddev_period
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
        self.rvi_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling RVI history
        self.rvi_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute RVI + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        # RVI
        rvi_result = talib.RVI(
            close,
            timeperiod=self.timeperiod,
            stddevperiod=self.stddev_period
        )

        if rvi_result is not None:
            self.rvi_series = rvi_result
            valid = int(np.sum(~np.isnan(self.rvi_series)))
            print(f"  ✅ RVI({self.timeperiod}/{self.stddev_period}): {valid} valid values")

            valid_rvi = self.rvi_series[~np.isnan(self.rvi_series)]
            if len(valid_rvi) > 0:
                print(f"📊 RVI stats: min={valid_rvi.min():.2f}, max={valid_rvi.max():.2f}, "
                      f"mean={valid_rvi.mean():.2f}, std={valid_rvi.std():.2f}")
        else:
            print("  ❌ RVI calculation failed")
            self.rvi_series = np.full(len(data), np.nan)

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
        """Generate signal — percentile-based RVI"""
        if self.rvi_series is None:
            return None
        if kline_index >= len(self.rvi_series):
            return None

        current_rvi = self.rvi_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_rvi):
            return None

        # Add to rolling history
        self.rvi_history.append(current_rvi)

        if self.has_open_position:
            return None

        if len(self.rvi_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        rvi_array = np.array(self.rvi_history)
        buy_threshold = float(np.percentile(rvi_array, self.buy_percentile))
        sell_threshold = float(np.percentile(rvi_array, self.sell_percentile))

        signal = None

        # Mean-reversion:
        # RVI <= p5 → extreme low (volatility on downs) → LONG
        # RVI >= p95 → extreme high (volatility on ups) → SHORT
        if current_rvi <= buy_threshold:
            signal = 'long'
        elif current_rvi >= sell_threshold:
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
# All trades: 739
# Win: 188 (25.44%)
# Loss: 551 (74.56%)
# Total profit from win trades: $13558.53
# Total loss from loss trades: $14911.51
# Total PnL: $-1352.98
# Average profit per trade: $72.12
# Average loss per trade: $27.06
# Profit/loss ratio: 2.66
#
# 📋 FIRST 5 TRADES:
#   short: entry $87597.64, exit $88053.23, PnL: $-27.00 (-0.54%), reason: stop_loss
#   long: entry $88374.24, exit $89681.91, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89601.76, exit $89135.93, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $89021.60, exit $89484.60, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $90030.50, exit $89562.43, PnL: $-26.96 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64227.02, exit $63893.11, PnL: $-23.13 (-0.54%), reason: stop_loss
#   long: entry $64067.51, exit $65015.52, PnL: $62.37 (1.46%), reason: take_profit
#   long: entry $64818.38, exit $64481.39, PnL: $-27.88 (-0.54%), reason: stop_loss
#   short: entry $64355.36, exit $63402.71, PnL: $62.65 (1.46%), reason: take_profit
#   short: entry $62930.31, exit $62864.09, PnL: $4.42 (0.09%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 369
# Win Rate: 24.12%
# Profit Factor: 0.86
# Sharpe Ratio: -1.29
# Calmar Ratio: -0.58
# Omega Ratio: 0.86
# 📈 Total long return: -1027.88
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 370
# Win Rate: 26.76%
# Profit Factor: 0.96
# Sharpe Ratio: -0.20
# Calmar Ratio: -0.18
# Omega Ratio: 0.98
# 📈 Total short return: -325.10
#
#
# 📊 Total statistic:
# Total trades: 739 (369 longs + 370 shorts)
# Sharpe Ratio: -1.04
# Calmar Ratio: -0.38
# Omega Ratio: 0.92
# Max Drawdown: -1832.41 (-17.66%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,647.02
# Total return: -13.53%