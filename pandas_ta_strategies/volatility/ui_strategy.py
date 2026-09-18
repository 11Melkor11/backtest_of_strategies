import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class UlcerIndexStrategy:
    """Ulcer Index strategy — percentile-based risk filter + EMA crossover

    UI measures depth + duration of drawdowns.
    - Low UI → low risk → trade
    - High UI → high risk → skip

    Signal: EMA crossover + UI < threshold (low risk).
    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 fast_length: int = 21,
                 slow_length: int = 50,
                 ui_length: int = 14,
                 lookback_bars: int = 425,
                 max_ui_percentile: float = 90.0,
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
        self.ui_length = ui_length
        self.lookback_bars = lookback_bars
        self.max_ui_percentile = max_ui_percentile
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
        self.ui_series = None
        self.fast_ema_series = None
        self.slow_ema_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling UI history
        self.ui_history = deque(maxlen=lookback_bars)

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
        """Precompute UI + EMAs + ATR vectorized"""
        print("🔧 Precomputing indicators...")

        # Ulcer Index
        ui_result = ta.ui(
            close=data['close'],
            length=self.ui_length
        )

        if ui_result is not None and len(ui_result) > 0:
            self.ui_series = ui_result.values
            valid = int(np.sum(~np.isnan(self.ui_series)))
            print(f"  ✅ UI({self.ui_length}): {valid} valid values")

            valid_ui = self.ui_series[~np.isnan(self.ui_series)]
            if len(valid_ui) > 0:
                print(f"📊 UI stats: min={valid_ui.min():.4f}, max={valid_ui.max():.4f}, "
                      f"mean={valid_ui.mean():.4f}, std={valid_ui.std():.4f}")
        else:
            print("  ❌ UI calculation failed")
            self.ui_series = np.full(len(data), np.nan)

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
        """Generate signal — EMA crossover + UI percentile filter"""
        if self.ui_series is None:
            return None
        if kline_index >= len(self.ui_series):
            return None

        current_ui = self.ui_series[kline_index]
        current_fast = self.fast_ema_series[kline_index]
        current_slow = self.slow_ema_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_ui) or pd.isna(current_fast) or pd.isna(current_slow):
            return None

        # Add to rolling history
        self.ui_history.append(current_ui)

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

        # UI percentile filter — only trade in LOW risk regime
        if len(self.ui_history) >= self.lookback_bars:
            ui_array = np.array(self.ui_history)
            max_threshold = float(np.percentile(ui_array, self.max_ui_percentile))

            if current_ui > max_threshold:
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
# All trades: 691
# Win: 183 (26.48%)
# Loss: 508 (73.52%)
# Total profit from win trades: $13680.09
# Total loss from loss trades: $14160.84
# Total PnL: $-480.75
# Average profit per trade: $74.75
# Average loss per trade: $27.88
# Profit/loss ratio: 2.68
#
# 📋 FIRST 5 TRADES:
#   short: entry $87880.71, exit $88337.78, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88177.92, exit $89482.69, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89509.05, exit $89043.69, PnL: $-32.54 (-0.54%), reason: stop_loss
#   long: entry $89716.47, exit $89250.03, PnL: $-27.03 (-0.54%), reason: stop_loss
#   long: entry $89446.64, exit $90770.19, PnL: $72.88 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $63955.09, exit $63622.60, PnL: $-25.54 (-0.54%), reason: stop_loss
#   long: entry $63843.88, exit $64788.58, PnL: $68.87 (1.46%), reason: take_profit
#   long: entry $64851.48, exit $64514.33, PnL: $-30.79 (-0.54%), reason: stop_loss
#   short: entry $64243.48, exit $63292.48, PnL: $69.18 (1.46%), reason: take_profit
#   long: entry $63106.31, exit $62851.51, PnL: $-24.26 (-0.42%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 373
# Win Rate: 25.47%
# Profit Factor: 0.92
# Sharpe Ratio: -0.67
# Calmar Ratio: -0.60
# Omega Ratio: 0.92
# 📈 Total long return: -643.31
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 318
# Win Rate: 27.67%
# Profit Factor: 1.03
# Sharpe Ratio: 0.27
# Calmar Ratio: 0.15
# Omega Ratio: 1.03
# 📈 Total short return: 162.56
#
#
# 📊 Total statistic:
# Total trades: 691 (373 longs + 318 shorts)
# Sharpe Ratio: -0.30
# Calmar Ratio: -0.22
# Omega Ratio: 0.97
# Max Drawdown: -1112.67 (-10.71%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,519.25
# Total return: -4.81%