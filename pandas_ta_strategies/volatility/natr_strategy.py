import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class NATRStrategy:
    """NATR strategy — percentile-based volatility filter + EMA crossover

    NATR = ATR as % of price — universal volatility measure.
    Use NATR percentile to filter EMA crossovers.

    Signal: EMA crossover, only when NATR is in "normal" range.
    """

    def __init__(self,
                 fast_length: int = 21,
                 slow_length: int = 50,
                 natr_length: int = 14,
                 lookback_bars: int = 425,
                 min_natr_percentile: float = 10.0,
                 max_natr_percentile: float = 90.0,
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
        self.fast_length = fast_length
        self.slow_length = slow_length
        self.natr_length = natr_length
        self.lookback_bars = lookback_bars
        self.min_natr_percentile = min_natr_percentile
        self.max_natr_percentile = max_natr_percentile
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
        self.natr_series = None
        self.fast_ema_series = None
        self.slow_ema_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling NATR history
        self.natr_history = deque(maxlen=lookback_bars)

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
        """Precompute NATR + EMAs + ATR vectorized"""
        print("🔧 Precomputing indicators...")

        # NATR
        natr_result = ta.natr(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            length=self.natr_length
        )

        if natr_result is not None and len(natr_result) > 0:
            self.natr_series = natr_result.values
            valid = int(np.sum(~np.isnan(self.natr_series)))
            print(f"  ✅ NATR({self.natr_length}): {valid} valid values")

            valid_natr = self.natr_series[~np.isnan(self.natr_series)]
            if len(valid_natr) > 0:
                print(f"📊 NATR stats: min={valid_natr.min():.4f}%, max={valid_natr.max():.4f}%, "
                      f"mean={valid_natr.mean():.4f}%")
        else:
            print("  ❌ NATR calculation failed")
            self.natr_series = np.full(len(data), np.nan)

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
        """Generate signal — EMA crossover + NATR filter"""
        if self.natr_series is None:
            return None
        if kline_index >= len(self.natr_series):
            return None

        current_natr = self.natr_series[kline_index]
        current_fast = self.fast_ema_series[kline_index]
        current_slow = self.slow_ema_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_natr) or pd.isna(current_fast) or pd.isna(current_slow):
            return None

        # Add to rolling history
        self.natr_history.append(current_natr)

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

        # NATR percentile filter — only trade in normal volatility
        if len(self.natr_history) >= self.lookback_bars:
            natr_array = np.array(self.natr_history)
            min_threshold = float(np.percentile(natr_array, self.min_natr_percentile))
            max_threshold = float(np.percentile(natr_array, self.max_natr_percentile))

            if current_natr < min_threshold or current_natr > max_threshold:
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
# All trades: 647
# Win: 166 (25.66%)
# Loss: 481 (74.34%)
# Total profit from win trades: $11828.66
# Total loss from loss trades: $12857.97
# Total PnL: $-1029.31
# Average profit per trade: $71.26
# Average loss per trade: $26.73
# Profit/loss ratio: 2.67
#
# 📋 FIRST 5 TRADES:
#   short: entry $87880.71, exit $88337.78, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88177.92, exit $89482.69, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89509.05, exit $89043.69, PnL: $-32.54 (-0.54%), reason: stop_loss
#   long: entry $89446.64, exit $90770.19, PnL: $73.08 (1.46%), reason: take_profit
#   short: entry $89871.01, exit $90338.43, PnL: $-32.69 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64247.82, exit $63913.80, PnL: $-24.07 (-0.54%), reason: stop_loss
#   long: entry $64079.61, exit $65027.80, PnL: $64.90 (1.46%), reason: take_profit
#   long: entry $64851.48, exit $64514.33, PnL: $-29.02 (-0.54%), reason: stop_loss
#   short: entry $64243.48, exit $63292.48, PnL: $65.19 (1.46%), reason: take_profit
#   long: entry $63106.31, exit $62851.51, PnL: $-22.87 (-0.42%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 321
# Win Rate: 24.61%
# Profit Factor: 0.87
# Sharpe Ratio: -0.98
# Calmar Ratio: -0.57
# Omega Ratio: 0.88
# 📈 Total long return: -855.76
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 326
# Win Rate: 26.69%
# Profit Factor: 0.97
# Sharpe Ratio: -0.13
# Calmar Ratio: -0.12
# Omega Ratio: 0.98
# 📈 Total short return: -173.55
#
#
# 📊 Total statistic:
# Total trades: 647 (321 longs + 326 shorts)
# Sharpe Ratio: -0.77
# Calmar Ratio: -0.34
# Omega Ratio: 0.93
# Max Drawdown: -1518.35 (-14.94%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,970.69
# Total return: -10.29%