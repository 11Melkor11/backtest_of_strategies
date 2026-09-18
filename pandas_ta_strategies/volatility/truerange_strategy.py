import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class TrueRangeStrategy:
    """True Range strategy — percentile-based volatility filter + EMA crossover

    TR = max(high-low, |high-prev_close|, |low-prev_close|).
    Use TR percentile as volatility filter for EMA crossovers.

    Signal: EMA crossover, only when TR is in "normal" range.
    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 fast_length: int = 21,
                 slow_length: int = 50,
                 lookback_bars: int = 425,
                 min_tr_percentile: float = 10.0,
                 max_tr_percentile: float = 90.0,
                 use_trend_filter: bool = True,
                 trend_ema_period: int = 200,
                 atr_period: int = 14,
                 sl_atr_mult: float = 1.0,  # RR 1:3
                 tp_atr_mult: float = 3.0,  # RR 1:3
                 min_sl_pct: float = 0.005,
                 min_tp_pct: float = 0.015,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.60,
                 max_capital_multiple: float = 2.0,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True,
                 initial_capital: float = 10000):
        """Strategy initialization"""
        self.fast_length = fast_length
        self.slow_length = slow_length
        self.lookback_bars = lookback_bars
        self.min_tr_percentile = min_tr_percentile
        self.max_tr_percentile = max_tr_percentile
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
        self.tr_series = None
        self.fast_ema_series = None
        self.slow_ema_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling TR history
        self.tr_history = deque(maxlen=lookback_bars)

        # State
        self.fast_previous = None
        self.slow_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute True Range + EMAs + ATR vectorized"""
        print("🔧 Precomputing indicators...")

        # True Range
        tr_result = ta.true_range(
            high=data['high'],
            low=data['low'],
            close=data['close']
        )

        if tr_result is not None and len(tr_result) > 0:
            self.tr_series = tr_result.values
            valid = int(np.sum(~np.isnan(self.tr_series)))
            print(f"  ✅ True Range: {valid} valid values")

            valid_tr = self.tr_series[~np.isnan(self.tr_series)]
            if len(valid_tr) > 0:
                print(f"📊 TR stats: min={valid_tr.min():.2f}, max={valid_tr.max():.2f}, "
                      f"mean={valid_tr.mean():.2f}, std={valid_tr.std():.2f}")
        else:
            print("  ❌ True Range calculation failed")
            self.tr_series = np.full(len(data), np.nan)

        # Fast EMA
        fast_ema = ta.ema(close=data['close'], length=self.fast_length)
        self.fast_ema_series = fast_ema.values if fast_ema is not None else np.full(len(data), np.nan)

        # Slow EMA
        slow_ema = ta.ema(close=data['close'], length=self.slow_length)
        self.slow_ema_series = slow_ema.values if slow_ema is not None else np.full(len(data), np.nan)

        # ATR (for SL/TP)
        atr_result = ta.atr(high=data['high'], low=data['low'], close=data['close'],
                            length=self.atr_period)
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA200
        if self.use_trend_filter:
            trend_ema = ta.ema(close=data['close'], length=self.trend_ema_period)
            self.trend_ema_series = trend_ema.values if trend_ema is not None else np.full(len(data), np.nan)

        print(f"✅ Precomputed {len(data)} bars")

    def calculate_position_size(self, current_capital: float, price: float) -> float:
        """Anti-martingale + position cap"""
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
        """ATR-based TP (RR 1:3)"""
        if atr is not None and atr > 0 and not np.isnan(atr):
            tp_distance = atr * self.tp_atr_mult
            tp_pct = tp_distance / price
            if tp_pct < self.min_tp_pct:
                tp_distance = price * self.min_tp_pct
            return round(price + tp_distance, 2) if signal == 'long' else round(price - tp_distance, 2)
        return round(price * 1.015, 2) if signal == 'long' else round(price * 0.985, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        """ATR-based SL (RR 1:3)"""
        if atr is not None and atr > 0 and not np.isnan(atr):
            sl_distance = atr * self.sl_atr_mult
            sl_pct = sl_distance / price
            if sl_pct < self.min_sl_pct:
                sl_distance = price * self.min_sl_pct
            return round(price - sl_distance, 2) if signal == 'long' else round(price + sl_distance, 2)
        return round(price * 0.995, 2) if signal == 'long' else round(price * 1.005, 2)

    def on_position_closed(self, pnl: float = None):
        """Called when position closed"""
        self.has_open_position = False
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — EMA crossover + TR percentile filter"""
        if self.tr_series is None:
            return None
        if kline_index >= len(self.tr_series):
            return None

        current_tr = self.tr_series[kline_index]
        current_fast = self.fast_ema_series[kline_index]
        current_slow = self.slow_ema_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_tr) or pd.isna(current_fast) or pd.isna(current_slow):
            return None

        # Add to rolling history
        self.tr_history.append(current_tr)

        if self.has_open_position:
            self.fast_previous = current_fast
            self.slow_previous = current_slow
            return None

        if self.fast_previous is None or self.slow_previous is None:
            self.fast_previous = current_fast
            self.slow_previous = current_slow
            return None

        signal = None
        if self.fast_previous <= self.slow_previous and current_fast > current_slow:
            signal = 'long'
        elif self.fast_previous >= self.slow_previous and current_fast < current_slow:
            signal = 'short'

        self.fast_previous = current_fast
        self.slow_previous = current_slow

        if signal is None:
            return None

        # TR percentile filter — only trade in normal volatility
        if len(self.tr_history) >= self.lookback_bars:
            tr_array = np.array(self.tr_history)
            min_threshold = float(np.percentile(tr_array, self.min_tr_percentile))
            max_threshold = float(np.percentile(tr_array, self.max_tr_percentile))

            if current_tr < min_threshold or current_tr > max_threshold:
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
# All trades: 619
# Win: 176 (28.43%)
# Loss: 443 (71.57%)
# Total profit from win trades: $13569.71
# Total loss from loss trades: $12765.30
# Total PnL: $804.40
# Average profit per trade: $77.10
# Average loss per trade: $28.82
# Profit/loss ratio: 2.68
#
# 📋 FIRST 5 TRADES:
#   short: entry $87880.71, exit $88337.78, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88177.92, exit $89482.69, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89509.05, exit $89043.69, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $89299.07, exit $89763.52, PnL: $-27.04 (-0.54%), reason: stop_loss
#   short: entry $89871.01, exit $90338.43, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $63843.88, exit $64788.58, PnL: $77.49 (1.46%), reason: take_profit
#   short: entry $64746.52, exit $65083.27, PnL: $-34.66 (-0.54%), reason: stop_loss
#   short: entry $64805.12, exit $63845.81, PnL: $77.83 (1.46%), reason: take_profit
#   short: entry $63823.32, exit $62878.54, PnL: $94.08 (1.46%), reason: take_profit
#   long: entry $63106.31, exit $62851.51, PnL: $-27.54 (-0.42%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 300
# Win Rate: 26.33%
# Profit Factor: 0.95
# Sharpe Ratio: -0.25
# Calmar Ratio: -0.31
# Omega Ratio: 0.97
# 📈 Total long return: -290.62
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 319
# Win Rate: 30.41%
# Profit Factor: 1.17
# Sharpe Ratio: 1.32
# Calmar Ratio: 1.17
# Omega Ratio: 1.18
# 📈 Total short return: 1095.03
#
#
# 📊 Total statistic:
# Total trades: 619 (300 longs + 319 shorts)
# Sharpe Ratio: 0.79
# Calmar Ratio: 0.43
# Omega Ratio: 1.07
# Max Drawdown: -993.26 (-9.32%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,804.40
# Total return: 8.04%