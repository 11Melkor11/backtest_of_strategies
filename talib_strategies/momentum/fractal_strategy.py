import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class FRACTALStrategy:
    """FRACTAL (Williams Fractal) strategy using TA-Lib

    TA-Lib FRACTAL returns 2 arrays: swing_high, swing_low.
    Each value describes the bar R periods back (lag).

    Signal (Bill Williams logic):
    - Track last confirmed fractals
    - LONG: price breaks above latest swing high
    - SHORT: price breaks below latest swing low
    """

    def __init__(self,
                 left_bars: int = 2,
                 right_bars: int = 2,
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
        self.left_bars = left_bars
        self.right_bars = right_bars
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
        self.swing_high_series = None
        self.swing_low_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Arrays for fractal pivot lookup
        self.high_array = None
        self.low_array = None

        # Fractal tracking
        self.last_swing_high = None
        self.last_swing_low = None
        self.last_swing_high_idx = None
        self.last_swing_low_idx = None

        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute FRACTAL + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)

        # Store for fractal pivot lookup
        self.high_array = high
        self.low_array = low

        # FRACTAL
        swing_high, swing_low = talib.FRACTAL(
            high, low,
            leftbars=self.left_bars,
            rightbars=self.right_bars
        )

        if swing_high is not None and swing_low is not None:
            self.swing_high_series = swing_high
            self.swing_low_series = swing_low
            valid_high = int(np.sum(swing_high == 100))
            valid_low = int(np.sum(swing_low == 100))
            print(f"  ✅ FRACTAL({self.left_bars}/{self.right_bars}): "
                  f"{valid_high} swing highs, {valid_low} swing lows")
        else:
            print("  ❌ FRACTAL calculation failed")
            self.swing_high_series = np.zeros(len(data))
            self.swing_low_series = np.zeros(len(data))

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
        """Generate signal — Williams Fractal breakout"""
        if self.swing_high_series is None or self.swing_low_series is None:
            return None
        if kline_index >= len(self.swing_high_series):
            return None
        if self.high_array is None or self.low_array is None:
            return None

        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        # === UPDATE CONFIRMED FRACTALS ===
        if self.swing_high_series[kline_index] == 100:
            pivot_idx = kline_index - self.right_bars
            if 0 <= pivot_idx < len(self.high_array):
                self.last_swing_high = self.high_array[pivot_idx]
                self.last_swing_high_idx = pivot_idx

        if self.swing_low_series[kline_index] == 100:
            pivot_idx = kline_index - self.right_bars
            if 0 <= pivot_idx < len(self.low_array):
                self.last_swing_low = self.low_array[pivot_idx]
                self.last_swing_low_idx = pivot_idx

        if self.has_open_position:
            return None

        if self.last_swing_high is None and self.last_swing_low is None:
            return None

        signal = None

        # LONG: price breaks above last confirmed swing high
        if self.last_swing_high is not None:
            if price > self.last_swing_high:
                signal = 'long'

        # SHORT: price breaks below last confirmed swing low
        if self.last_swing_low is not None:
            if price < self.last_swing_low:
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
# All trades: 1303
# Win: 339 (26.02%)
# Loss: 964 (73.98%)
# Total profit from win trades: $23401.31
# Total loss from loss trades: $24843.68
# Total PnL: $-1442.36
# Average profit per trade: $69.03
# Average loss per trade: $25.77
# Profit/loss ratio: 2.68
#
# 📋 FIRST 5 TRADES:
#   long: entry $87727.87, exit $89025.99, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89082.01, exit $88618.87, PnL: $-32.63 (-0.54%), reason: stop_loss
#   short: entry $88600.44, exit $89061.26, PnL: $-27.11 (-0.54%), reason: stop_loss
#   long: entry $89089.61, exit $88626.44, PnL: $-27.03 (-0.54%), reason: stop_loss
#   short: entry $88501.15, exit $88961.45, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $64818.62, exit $63859.11, PnL: $61.90 (1.46%), reason: take_profit
#   short: entry $63837.42, exit $62892.43, PnL: $74.82 (1.46%), reason: take_profit
#   short: entry $62868.81, exit $63195.80, PnL: $-27.92 (-0.54%), reason: stop_loss
#   long: entry $63206.12, exit $62877.51, PnL: $-23.18 (-0.54%), reason: stop_loss
#   short: entry $62798.12, exit $62864.09, PnL: $-5.35 (-0.13%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 635
# Win Rate: 24.72%
# Profit Factor: 0.88
# Sharpe Ratio: -1.32
# Calmar Ratio: -0.81
# Omega Ratio: 0.89
# 📈 Total long return: -1521.60
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 668
# Win Rate: 27.25%
# Profit Factor: 1.01
# Sharpe Ratio: 0.15
# Calmar Ratio: 0.04
# Omega Ratio: 1.01
# 📈 Total short return: 79.24
#
#
# 📊 Total statistic:
# Total trades: 1303 (635 longs + 668 shorts)
# Sharpe Ratio: -0.80
# Calmar Ratio: -0.38
# Omega Ratio: 0.95
# Max Drawdown: -1929.20 (-18.80%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,557.64
# Total return: -14.42%