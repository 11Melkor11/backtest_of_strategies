import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class UOStrategy:
    """Ultimate Oscillator strategy — Williams' divergence method

    Uses 3-step Williams signal:
    - Bullish: price lower low, UO higher low, UO dipped below 30, then breaks above divergence high
    - Bearish: price higher high, UO lower high, UO rose above 70, then breaks below divergence low

    Simplified: use UO zero-line cross with trend filter as fallback.
    """

    def __init__(self,
                 fast: int = 7,
                 medium: int = 14,
                 slow: int = 28,
                 use_divergence: bool = True,  # Williams' divergence method
                 use_zero_cross: bool = False,  # Alternative: zero-line cross at 50
                 divergence_lookback: int = 20,  # Bars to find divergence
                 use_trend_filter: bool = True,  # EMA200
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
        self.fast = fast
        self.medium = medium
        self.slow = slow
        self.use_divergence = use_divergence
        self.use_zero_cross = use_zero_cross
        self.divergence_lookback = divergence_lookback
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
        self.uo_series = None
        self.ema_series = None
        self.atr_series = None

        # History for divergence detection
        self.uo_history = deque(maxlen=divergence_lookback)
        self.price_history = deque(maxlen=divergence_lookback)

        # State
        self.uo_previous = None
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
        """Precompute UO + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # UO via pandas_ta
        uo_result = ta.uo(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            fast=self.fast,
            medium=self.medium,
            slow=self.slow
        )

        if uo_result is not None and len(uo_result) > 0:
            self.uo_series = uo_result.values
            valid = int(np.sum(~np.isnan(self.uo_series)))
            print(f"  ✅ UO: {valid} valid values")

            valid_uo = self.uo_series[~np.isnan(self.uo_series)]
            if len(valid_uo) > 0:
                print(f"📊 UO stats: min={valid_uo.min():.2f}, max={valid_uo.max():.2f}, "
                      f"mean={valid_uo.mean():.2f}, std={valid_uo.std():.2f}")
        else:
            print("  ❌ UO calculation failed")
            self.uo_series = np.full(len(data), np.nan)

        # ATR
        atr_result = ta.atr(
            high=data['high'], low=data['low'], close=data['close'],
            length=self.atr_period
        )
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        # EMA200
        if self.use_trend_filter:
            ema_result = ta.ema(close=data['close'], length=self.trend_ema_period)
            self.ema_series = ema_result.values if ema_result is not None else np.full(len(data), np.nan)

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
        """Generate signal — UO Williams' divergence or zero-cross"""
        self._current_bar = kline_index

        if self.uo_series is None:
            return None
        if kline_index >= len(self.uo_series):
            return None

        current_uo = self.uo_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_uo):
            return None

        # Add to history
        self.uo_history.append(current_uo)
        self.price_history.append(price)

        if self.has_open_position:
            self.uo_previous = current_uo
            return None

        # FILTER 1: Min bars between trades
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # FILTER 2: Cooldown after loss
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        signal = None

        # === WILLIAMS' DIVERGENCE METHOD (simplified) ===
        if self.use_divergence and len(self.uo_history) >= 5:
            uo_arr = np.array(self.uo_history)
            price_arr = np.array(self.price_history)

            # Simple bullish divergence: price lower low, UO higher low, UO was < 30
            recent_price_min = price_arr.min()
            recent_uo_min = uo_arr.min()

            # Check if UO dipped below 30 recently
            uo_dipped_oversold = recent_uo_min < 30

            # Bullish: price making new low but UO not
            if (price <= recent_price_min * 1.001 and
                    current_uo > recent_uo_min * 1.05 and
                    uo_dipped_oversold and
                    current_uo > 30):
                signal = 'long'

            # Bearish divergence: price higher high, UO lower high, UO was > 70
            recent_price_max = price_arr.max()
            recent_uo_max = uo_arr.max()
            uo_rose_overbought = recent_uo_max > 70

            if (price >= recent_price_max * 0.999 and
                    current_uo < recent_uo_max * 0.95 and
                    uo_rose_overbought and
                    current_uo < 70):
                signal = 'short'

        # === ZERO-LINE CROSS (fallback) ===
        if signal is None and self.use_zero_cross and self.uo_previous is not None:
            if self.uo_previous <= 50 and current_uo > 50:
                signal = 'long'
            elif self.uo_previous >= 50 and current_uo < 50:
                signal = 'short'

        self.uo_previous = current_uo

        if signal is None:
            return None

        # FILTER 3: Trend filter (EMA200)
        if self.use_trend_filter and self.ema_series is not None:
            current_ema = self.ema_series[kline_index]
            if not np.isnan(current_ema):
                if signal == 'long' and price < current_ema:
                    return None
                if signal == 'short' and price > current_ema:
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
# All trades: 493
# Win: 128 (25.96%)
# Loss: 365 (74.04%)
# Total profit from win trades: $10512.30
# Total loss from loss trades: $11120.93
# Total PnL: $-608.63
# Average profit per trade: $82.13
# Average loss per trade: $30.47
# Profit/loss ratio: 2.70
#
# 📋 FIRST 5 TRADES:
#   long: entry $87689.67, exit $88987.21, PnL: $72.98 (1.46%), reason: take_profit
#   short: entry $88616.84, exit $89077.74, PnL: $-40.80 (-0.54%), reason: stop_loss
#   long: entry $89575.06, exit $89109.36, PnL: $-27.08 (-0.54%), reason: stop_loss
#   short: entry $89860.01, exit $90327.37, PnL: $-27.02 (-0.54%), reason: stop_loss
#   short: entry $90035.40, exit $90503.67, PnL: $-26.95 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $64734.13, exit $65070.81, PnL: $-38.16 (-0.54%), reason: stop_loss
#   long: entry $64918.79, exit $64581.28, PnL: $-25.33 (-0.54%), reason: stop_loss
#   short: entry $64357.26, exit $63404.58, PnL: $68.32 (1.46%), reason: take_profit
#   short: entry $62723.13, exit $63049.35, PnL: $-38.18 (-0.54%), reason: stop_loss
#   short: entry $62938.61, exit $62864.09, PnL: $4.62 (0.10%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 264
# Win Rate: 25.00%
# Profit Factor: 0.91
# Sharpe Ratio: -0.75
# Calmar Ratio: -0.64
# Omega Ratio: 0.90
# 📈 Total long return: -558.94
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 229
# Win Rate: 27.07%
# Profit Factor: 0.99
# Sharpe Ratio: -0.08
# Calmar Ratio: -0.06
# Omega Ratio: 0.99
# 📈 Total short return: -49.70
#
#
# 📊 Total statistic:
# Total trades: 493 (264 longs + 229 shorts)
# Sharpe Ratio: -0.59
# Calmar Ratio: -0.35
# Omega Ratio: 0.94
# Max Drawdown: -890.03 (-8.69%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,391.37
# Total return: -6.09%