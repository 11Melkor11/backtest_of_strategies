import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class HL2Strategy:
    """HL2 strategy — median price with EMA crossover

    HL2 = (high + low) / 2 — smoother than close-only.

    Signal logic:
    - Compute HL2 = (high + low) / 2
    - Compute fast EMA and slow EMA of HL2
    - LONG: fast EMA crosses above slow EMA
    - SHORT: fast EMA crosses below slow EMA

    Using median price reduces noise vs close-only.
    """

    def __init__(self,
                 fast_length: int = 21,
                 slow_length: int = 50,
                 use_trend_filter: bool = True,
                 trend_ema_period: int = 200,
                 min_bars_between: int = 60,
                 cooldown_after_loss: int = 120,
                 atr_period: int = 14,
                 sl_atr_mult: float = 1.0,  # RR 1:3
                 tp_atr_mult: float = 3.0,  # RR 1:3
                 min_sl_pct: float = 0.005,
                 min_tp_pct: float = 0.015,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.95,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True):
        """Strategy initialization"""
        self.fast_length = fast_length
        self.slow_length = slow_length
        self.use_trend_filter = use_trend_filter
        self.trend_ema_period = trend_ema_period
        self.min_bars_between = min_bars_between
        self.cooldown_after_loss = cooldown_after_loss
        self.atr_period = atr_period
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.min_sl_pct = min_sl_pct
        self.min_tp_pct = min_tp_pct
        self.base_position_size_pct = base_position_size_pct
        self.max_position_size_pct = max_position_size_pct
        self.pyramid_multiplier = pyramid_multiplier
        self.reset_after_loss = reset_after_loss

        # Precomputed arrays
        self.hl2_series = None
        self.fast_ema_series = None
        self.slow_ema_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.fast_previous = None
        self.slow_previous = None
        self.has_open_position = False
        self.current_capital = None
        self.trades_count = 0
        self.last_trade_bar = -999999
        self.last_close_bar = -999999
        self._current_bar = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute HL2 + EMAs + ATR vectorized"""
        print("🔧 Precomputing indicators...")

        # HL2 = (high + low) / 2
        self.hl2_series = ta.hl2(high=data['high'], low=data['low']).values
        valid = int(np.sum(~np.isnan(self.hl2_series)))
        print(f"  ✅ HL2: {valid} valid values")

        # Fast EMA of HL2
        hl2_pd = pd.Series(self.hl2_series)
        fast_ema = ta.ema(hl2_pd, length=self.fast_length)
        self.fast_ema_series = fast_ema.values if fast_ema is not None else np.full(len(data), np.nan)

        # Slow EMA of HL2
        slow_ema = ta.ema(hl2_pd, length=self.slow_length)
        self.slow_ema_series = slow_ema.values if slow_ema is not None else np.full(len(data), np.nan)

        # ATR (from original high/low/close)
        atr_result = ta.atr(
            high=data['high'], low=data['low'], close=data['close'],
            length=self.atr_period
        )
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA200 (on close)
        if self.use_trend_filter:
            trend_result = ta.ema(close=data['close'], length=self.trend_ema_period)
            self.trend_ema_series = trend_result.values if trend_result is not None else np.full(len(data), np.nan)

        print(f"✅ Precomputed {len(data)} bars")

    def calculate_position_size(self, current_capital: float, price: float) -> float:
        """Anti-martingale sizing"""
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
        return current_capital * self.current_position_pct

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
        self.last_close_bar = self._current_bar
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — EMA crossover on HL2"""
        self._current_bar = kline_index

        if self.fast_ema_series is None or self.slow_ema_series is None:
            return None
        if kline_index >= len(self.fast_ema_series):
            return None

        current_fast = self.fast_ema_series[kline_index]
        current_slow = self.slow_ema_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_fast) or pd.isna(current_slow):
            return None

        if self.has_open_position:
            self.fast_previous = current_fast
            self.slow_previous = current_slow
            return None

        # FILTER 1: Min bars between trades
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # FILTER 2: Cooldown after loss
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if self.fast_previous is None or self.slow_previous is None:
            self.fast_previous = current_fast
            self.slow_previous = current_slow
            return None

        signal = None

        # EMA crossover
        if self.fast_previous <= self.slow_previous and current_fast > current_slow:
            signal = 'long'
        elif self.fast_previous >= self.slow_previous and current_fast < current_slow:
            signal = 'short'

        self.fast_previous = current_fast
        self.slow_previous = current_slow

        if signal is None:
            return None

        # FILTER 3: Trend filter (EMA200)
        if self.use_trend_filter and self.trend_ema_series is not None:
            current_trend = self.trend_ema_series[kline_index]
            if not np.isnan(current_trend):
                if signal == 'long' and price < current_trend:
                    return None
                if signal == 'short' and price > current_trend:
                    return None

        # Build position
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
        self.trades_count += 1
        self.last_trade_bar = kline_index
        return position

# 🔍 TRADES DEBUG:
# All trades: 626
# Win: 172 (27.48%)
# Loss: 454 (72.52%)
# Total profit from win trades: $13892.51
# Total loss from loss trades: $13864.27
# Total PnL: $28.25
# Average profit per trade: $80.77
# Average loss per trade: $30.54
# Profit/loss ratio: 2.64
#
# 📋 FIRST 5 TRADES:
#   short: entry $87880.71, exit $88337.78, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88209.72, exit $89514.96, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89509.05, exit $89043.69, PnL: $-40.68 (-0.54%), reason: stop_loss
#   long: entry $90013.70, exit $89545.72, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $90060.21, exit $89591.98, PnL: $-26.94 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64084.51, exit $65032.77, PnL: $71.91 (1.46%), reason: take_profit
#   short: entry $64702.53, exit $65039.04, PnL: $-40.20 (-0.54%), reason: stop_loss
#   short: entry $64805.12, exit $63845.81, PnL: $72.17 (1.46%), reason: take_profit
#   short: entry $63823.32, exit $62878.54, PnL: $109.05 (1.46%), reason: take_profit
#   long: entry $63086.31, exit $62851.51, PnL: $-37.50 (-0.39%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 314
# Win Rate: 25.48%
# Profit Factor: 0.89
# Sharpe Ratio: -0.61
# Calmar Ratio: -0.66
# Omega Ratio: 0.93
# 📈 Total long return: -752.04
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 312
# Win Rate: 29.49%
# Profit Factor: 1.11
# Sharpe Ratio: 0.96
# Calmar Ratio: 0.68
# Omega Ratio: 1.13
# 📈 Total short return: 780.28
#
#
# 📊 Total statistic:
# Total trades: 626 (314 longs + 312 shorts)
# Sharpe Ratio: 0.27
# Calmar Ratio: 0.01
# Omega Ratio: 1.02
# Max Drawdown: -1152.14 (-11.37%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,028.25
# Total return: 0.28%