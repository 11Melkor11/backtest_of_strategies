import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict
from collections import deque


class ROCR100Strategy:
    """ROCR100 (Rate of Change Ratio 100) strategy using TA-Lib

    ROCR100 = 100 * close / close[N] — centered at 100.
    ROCR100 = 100 + ROC.

    Signal: percentile-based extremes (mean-reversion).
    """

    def __init__(self,
                 timeperiod: int = 10,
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
        self.rocr100_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling ROCR100 history
        self.rocr100_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute ROCR100 + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        # ROCR100
        rocr100_result = talib.ROCR100(close, timeperiod=self.timeperiod)

        if rocr100_result is not None:
            self.rocr100_series = rocr100_result
            valid = int(np.sum(~np.isnan(self.rocr100_series)))
            print(f"  ✅ ROCR100({self.timeperiod}): {valid} valid values")

            valid_rocr100 = self.rocr100_series[~np.isnan(self.rocr100_series)]
            if len(valid_rocr100) > 0:
                print(f"📊 ROCR100 stats: min={valid_rocr100.min():.4f}, max={valid_rocr100.max():.4f}, "
                      f"mean={valid_rocr100.mean():.4f}, std={valid_rocr100.std():.4f}")
        else:
            print("  ❌ ROCR100 calculation failed")
            self.rocr100_series = np.full(len(data), np.nan)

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
        """Generate signal — percentile-based ROCR100"""
        if self.rocr100_series is None:
            return None
        if kline_index >= len(self.rocr100_series):
            return None

        current_rocr100 = self.rocr100_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_rocr100):
            return None

        # Add to rolling history
        self.rocr100_history.append(current_rocr100)

        if self.has_open_position:
            return None

        if len(self.rocr100_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        rocr100_array = np.array(self.rocr100_history)
        buy_threshold = float(np.percentile(rocr100_array, self.buy_percentile))
        sell_threshold = float(np.percentile(rocr100_array, self.sell_percentile))

        signal = None

        # Mean-reversion:
        # ROCR100 <= p5 → extreme negative → LONG
        # ROCR100 >= p95 → extreme positive → SHORT
        if current_rocr100 <= buy_threshold:
            signal = 'long'
        elif current_rocr100 >= sell_threshold:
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
# All trades: 814
# Win: 230 (28.26%)
# Loss: 584 (71.74%)
# Total profit from win trades: $18851.46
# Total loss from loss trades: $18040.27
# Total PnL: $811.19
# Average profit per trade: $81.96
# Average loss per trade: $30.89
# Profit/loss ratio: 2.65
#
# 📋 FIRST 5 TRADES:
#   long: entry $87801.98, exit $89101.19, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89147.31, exit $88683.84, PnL: $-32.63 (-0.54%), reason: stop_loss
#   short: entry $89061.69, exit $89524.90, PnL: $-27.11 (-0.54%), reason: stop_loss
#   long: entry $89536.05, exit $89070.55, PnL: $-27.03 (-0.54%), reason: stop_loss
#   long: entry $89402.84, exit $90725.74, PnL: $72.88 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $63831.62, exit $64163.61, PnL: $-29.22 (-0.54%), reason: stop_loss
#   long: entry $64806.58, exit $64469.65, PnL: $-29.13 (-0.54%), reason: stop_loss
#   short: entry $64364.46, exit $63411.68, PnL: $78.58 (1.46%), reason: take_profit
#   short: entry $62607.54, exit $62933.16, PnL: $-35.13 (-0.54%), reason: stop_loss
#   short: entry $62938.61, exit $62864.09, PnL: $5.32 (0.10%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 365
# Win Rate: 28.49%
# Profit Factor: 1.06
# Sharpe Ratio: 0.63
# Calmar Ratio: 0.74
# Omega Ratio: 1.08
# 📈 Total long return: 481.59
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 449
# Win Rate: 28.06%
# Profit Factor: 1.03
# Sharpe Ratio: 0.40
# Calmar Ratio: 0.50
# Omega Ratio: 1.04
# 📈 Total short return: 329.60
#
#
# 📊 Total statistic:
# Total trades: 814 (365 longs + 449 shorts)
# Sharpe Ratio: 0.72
# Calmar Ratio: 0.62
# Omega Ratio: 1.06
# Max Drawdown: -733.17 (-6.51%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,811.19
# Total return: 8.11%