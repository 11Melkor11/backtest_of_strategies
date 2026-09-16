import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class WILLRStrategy:
    """Williams %R strategy — percentile-based extreme

    WILLR = inverted Stochastic %K (no smoothing).
    - Faster but noisier than Stochastic
    - Percentile-based extremes + trend filter are mandatory
    """

    def __init__(self,
                 length: int = 14,
                 buy_percentile: float = 5.0,
                 sell_percentile: float = 95.0,
                 lookback_bars: int = 425,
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
        self.length = length
        self.buy_percentile = buy_percentile
        self.sell_percentile = sell_percentile
        self.lookback_bars = lookback_bars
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
        self.willr_series = None
        self.ema_series = None
        self.atr_series = None

        # Rolling WILLR history
        self.willr_history = deque(maxlen=lookback_bars)

        # State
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
        """Precompute WILLR + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # Williams %R via pandas_ta
        willr_result = ta.willr(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            length=self.length
        )

        if willr_result is not None and len(willr_result) > 0:
            self.willr_series = willr_result.values
            valid = int(np.sum(~np.isnan(self.willr_series)))
            print(f"  ✅ WILLR: {valid} valid values")

            valid_willr = self.willr_series[~np.isnan(self.willr_series)]
            if len(valid_willr) > 0:
                print(f"📊 WILLR stats: min={valid_willr.min():.2f}, max={valid_willr.max():.2f}, "
                      f"mean={valid_willr.mean():.2f}, std={valid_willr.std():.2f}")
        else:
            print("  ❌ WILLR calculation failed")
            self.willr_series = np.full(len(data), np.nan)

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
        """Generate signal — percentile-based WILLR"""
        self._current_bar = kline_index

        if self.willr_series is None:
            return None
        if kline_index >= len(self.willr_series):
            return None

        current_willr = self.willr_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_willr):
            return None

        # Add to rolling history
        self.willr_history.append(current_willr)

        if self.has_open_position:
            return None

        # FILTER 1: Min bars between trades
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # FILTER 2: Cooldown after loss
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if len(self.willr_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        willr_array = np.array(self.willr_history)
        # Lower tail = oversold (WILLR near -100)
        buy_threshold = float(np.percentile(willr_array, self.buy_percentile))
        # Upper tail = overbought (WILLR near 0)
        sell_threshold = float(np.percentile(willr_array, self.sell_percentile))

        signal = None

        # WILLR is inverted: oversold = -100, overbought = 0
        # p5 = very low (near -100) = oversold → LONG
        if current_willr <= buy_threshold:
            signal = 'long'
        # p95 = very high (near 0) = overbought → SHORT
        elif current_willr >= sell_threshold:
            signal = 'short'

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
# All trades: 673
# Win: 192 (28.53%)
# Loss: 481 (71.47%)
# Total profit from win trades: $17703.39
# Total loss from loss trades: $16564.13
# Total PnL: $1139.26
# Average profit per trade: $92.21
# Average loss per trade: $34.44
# Profit/loss ratio: 2.68
#
# 📋 FIRST 5 TRADES:
#   long: entry $87784.58, exit $89083.53, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89089.01, exit $88625.84, PnL: $-40.79 (-0.54%), reason: stop_loss
#   long: entry $90259.73, exit $89790.47, PnL: $-27.08 (-0.54%), reason: stop_loss
#   short: entry $89738.93, exit $90205.66, PnL: $-27.02 (-0.54%), reason: stop_loss
#   long: entry $90076.31, exit $89608.00, PnL: $-26.94 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64178.62, exit $65128.27, PnL: $80.74 (1.46%), reason: take_profit
#   long: entry $65026.20, exit $64688.13, PnL: $-45.12 (-0.54%), reason: stop_loss
#   short: entry $64325.17, exit $63372.97, PnL: $81.04 (1.46%), reason: take_profit
#   short: entry $62637.44, exit $62963.22, PnL: $-45.29 (-0.54%), reason: stop_loss
#   short: entry $62929.71, exit $62864.09, PnL: $4.69 (0.08%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 340
# Win Rate: 24.41%
# Profit Factor: 0.87
# Sharpe Ratio: -1.11
# Calmar Ratio: -1.14
# Omega Ratio: 0.87
# 📈 Total long return: -1107.79
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 333
# Win Rate: 32.73%
# Profit Factor: 1.28
# Sharpe Ratio: 2.15
# Calmar Ratio: 2.31
# Omega Ratio: 1.30
# 📈 Total short return: 2247.05
#
#
# 📊 Total statistic:
# Total trades: 673 (340 longs + 333 shorts)
# Sharpe Ratio: 0.82
# Calmar Ratio: 0.59
# Omega Ratio: 1.07
# Max Drawdown: -1173.81 (-9.69%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $11,139.26
# Total return: 11.39%