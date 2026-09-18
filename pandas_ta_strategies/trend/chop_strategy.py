import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class CHOPStrategy:
    """CHOP strategy — EMA crossover with CHOP filter

    CHOP = Choppiness Index.
    - CHOP > 61.8 → ranging → SKIP signals
    - CHOP < 38.2 → trending → TRADE signals

    Signal: EMA crossover on close.
    Filter: CHOP < threshold (trending market).
    """

    def __init__(self,
                 chop_length: int = 14,
                 chop_threshold: float = 50.0,  # Max CHOP for trading
                 fast_length: int = 21,
                 slow_length: int = 50,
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
        self.chop_length = chop_length
        self.chop_threshold = chop_threshold
        self.fast_length = fast_length
        self.slow_length = slow_length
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
        self.chop_series = None
        self.fast_ema_series = None
        self.slow_ema_series = None
        self.trend_ema_series = None
        self.atr_series = None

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
        """Precompute CHOP + EMAs + ATR vectorized"""
        print("🔧 Precomputing indicators...")

        # CHOP
        chop_result = ta.chop(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            length=self.chop_length
        )

        if chop_result is not None and len(chop_result) > 0:
            self.chop_series = chop_result.values
            valid = int(np.sum(~np.isnan(self.chop_series)))
            print(f"  ✅ CHOP({self.chop_length}): {valid} valid values")
        else:
            print("  ❌ CHOP calculation failed")
            self.chop_series = np.full(len(data), np.nan)

        # Fast EMA
        fast_ema = ta.ema(close=data['close'], length=self.fast_length)
        self.fast_ema_series = fast_ema.values if fast_ema is not None else np.full(len(data), np.nan)

        # Slow EMA
        slow_ema = ta.ema(close=data['close'], length=self.slow_length)
        self.slow_ema_series = slow_ema.values if slow_ema is not None else np.full(len(data), np.nan)

        # ATR
        atr_result = ta.atr(high=data['high'], low=data['low'], close=data['close'],
                            length=self.atr_period)
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA200
        if self.use_trend_filter:
            trend_result = ta.ema(close=data['close'], length=self.trend_ema_period)
            self.trend_ema_series = trend_result.values if trend_result is not None else np.full(len(data), np.nan)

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
        """Generate signal — EMA crossover with CHOP filter"""
        if self.chop_series is None:
            return None
        if kline_index >= len(self.chop_series):
            return None

        current_chop = self.chop_series[kline_index]
        current_fast = self.fast_ema_series[kline_index]
        current_slow = self.slow_ema_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_chop) or pd.isna(current_fast) or pd.isna(current_slow):
            return None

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

        # CHOP filter — only trade when market is trending (CHOP < threshold)
        if current_chop > self.chop_threshold:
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
# All trades: 687
# Win: 191 (27.80%)
# Loss: 496 (72.20%)
# Total profit from win trades: $14947.85
# Total loss from loss trades: $14424.96
# Total PnL: $522.89
# Average profit per trade: $78.26
# Average loss per trade: $29.08
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   short: entry $87880.71, exit $88337.78, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88177.92, exit $89482.69, PnL: $72.79 (1.46%), reason: take_profit
#   short: entry $89407.36, exit $89872.37, PnL: $-32.55 (-0.54%), reason: stop_loss
#   short: entry $89057.39, exit $89520.58, PnL: $-27.04 (-0.54%), reason: stop_loss
#   short: entry $89299.07, exit $89763.52, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $63843.88, exit $64788.58, PnL: $76.34 (1.46%), reason: take_profit
#   long: entry $64987.90, exit $64650.02, PnL: $-34.13 (-0.54%), reason: stop_loss
#   long: entry $64851.48, exit $64514.33, PnL: $-28.35 (-0.54%), reason: stop_loss
#   short: entry $64243.48, exit $63292.48, PnL: $76.47 (1.46%), reason: take_profit
#   long: entry $63106.31, exit $62851.51, PnL: $-26.82 (-0.42%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 342
# Win Rate: 26.32%
# Profit Factor: 0.96
# Sharpe Ratio: -0.28
# Calmar Ratio: -0.48
# Omega Ratio: 0.97
# 📈 Total long return: -318.25
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 345
# Win Rate: 29.28%
# Profit Factor: 1.12
# Sharpe Ratio: 0.93
# Calmar Ratio: 1.27
# Omega Ratio: 1.12
# 📈 Total short return: 841.14
#
#
# 📊 Total statistic:
# Total trades: 687 (342 longs + 345 shorts)
# Sharpe Ratio: 0.47
# Calmar Ratio: 0.39
# Omega Ratio: 1.04
# Max Drawdown: -697.34 (-6.61%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,522.89
# Total return: 5.23%