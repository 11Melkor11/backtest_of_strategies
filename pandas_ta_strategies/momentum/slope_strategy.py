import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class SlopeStrategy:
    """Slope strategy — percentile-based trend signal

    Slope = Linear Regression slope — measures trend direction and speed.

    Signal logic:
    - LONG: Slope <= rolling_p_buy (extreme negative slope — reversal up)
    - SHORT: Slope >= rolling_p_sell (extreme positive slope — reversal down)

    Or alternatively: zero-line crossover for trend-following.
    """

    def __init__(self,
                 length: int = 14,
                 mode: str = 'percentile',  # 'percentile' or 'crossover'
                 buy_percentile: float = 5.0,
                 sell_percentile: float = 95.0,
                 lookback_bars: int = 425,
                 use_trend_filter: bool = True,
                 trend_ema_period: int = 200,
                 min_bars_between: int = 60,
                 cooldown_after_loss: int = 120,
                 atr_period: int = 14,
                 sl_atr_mult: float = 1.0,
                 tp_atr_mult: float = 3.0,
                 min_sl_pct: float = 0.005,
                 min_tp_pct: float = 0.015,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.95,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True):
        """Strategy initialization"""
        self.length = length
        self.mode = mode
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
        self.slope_series = None
        self.ema_series = None
        self.atr_series = None

        # Rolling slope history
        self.slope_history = deque(maxlen=lookback_bars)

        # State
        self.slope_previous = None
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
        """Precompute Slope + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # Slope via pandas_ta
        slope_result = ta.slope(close=data['close'], length=self.length)
        if slope_result is not None and len(slope_result) > 0:
            self.slope_series = slope_result.values
            valid = int(np.sum(~np.isnan(self.slope_series)))
            print(f"  ✅ Slope: {valid} valid values")

            valid_slope = self.slope_series[~np.isnan(self.slope_series)]
            if len(valid_slope) > 0:
                print(f"📊 Slope stats: min={valid_slope.min():.4f}, max={valid_slope.max():.4f}, "
                      f"mean={valid_slope.mean():.4f}, std={valid_slope.std():.4f}")
        else:
            print("  ❌ Slope calculation failed")
            self.slope_series = np.full(len(data), np.nan)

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
        """Generate signal — slope-based"""
        self._current_bar = kline_index

        if self.slope_series is None:
            return None
        if kline_index >= len(self.slope_series):
            return None

        current_slope = self.slope_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_slope):
            return None

        # Add to rolling history
        self.slope_history.append(current_slope)

        if self.has_open_position:
            self.slope_previous = current_slope
            return None

        # FILTER 1: Min bars between trades
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # FILTER 2: Cooldown after loss
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        signal = None

        if self.mode == 'percentile':
            # Percentile-based (mean reversion on slope extremes)
            if len(self.slope_history) < self.lookback_bars:
                return None

            slope_array = np.array(self.slope_history)
            buy_threshold = float(np.percentile(slope_array, self.buy_percentile))
            sell_threshold = float(np.percentile(slope_array, self.sell_percentile))

            if current_slope <= buy_threshold:
                signal = 'long'
            elif current_slope >= sell_threshold:
                signal = 'short'
        else:  # 'crossover'
            # Zero-line crossover (trend-following)
            if self.slope_previous is None:
                self.slope_previous = current_slope
                return None

            if self.slope_previous <= 0 and current_slope > 0:
                signal = 'long'
            elif self.slope_previous >= 0 and current_slope < 0:
                signal = 'short'

        self.slope_previous = current_slope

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
# All trades: 551
# Win: 157 (28.49%)
# Loss: 394 (71.51%)
# Total profit from win trades: $14232.27
# Total loss from loss trades: $13479.69
# Total PnL: $752.58
# Average profit per trade: $90.65
# Average loss per trade: $34.21
# Profit/loss ratio: 2.65
#
# 📋 FIRST 5 TRADES:
#   long: entry $87937.49, exit $89238.71, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89145.21, exit $88681.75, PnL: $-40.79 (-0.54%), reason: stop_loss
#   long: entry $90008.80, exit $89540.85, PnL: $-27.08 (-0.54%), reason: stop_loss
#   long: entry $90238.72, exit $89769.57, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $90096.81, exit $91429.98, PnL: $72.83 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $64480.45, exit $64145.21, PnL: $-29.17 (-0.54%), reason: stop_loss
#   short: entry $63786.42, exit $64118.17, PnL: $-29.10 (-0.54%), reason: stop_loss
#   long: entry $64853.68, exit $64516.51, PnL: $-29.01 (-0.54%), reason: stop_loss
#   short: entry $63701.73, exit $62758.76, PnL: $78.26 (1.46%), reason: take_profit
#   short: entry $62647.73, exit $62973.57, PnL: $-43.73 (-0.54%), reason: stop_loss
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 245
# Win Rate: 24.90%
# Profit Factor: 0.86
# Sharpe Ratio: -0.76
# Calmar Ratio: -1.41
# Omega Ratio: 0.90
# 📈 Total long return: -871.99
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 306
# Win Rate: 31.37%
# Profit Factor: 1.22
# Sharpe Ratio: 1.65
# Calmar Ratio: 2.62
# Omega Ratio: 1.24
# 📈 Total short return: 1624.57
#
#
# 📊 Total statistic:
# Total trades: 551 (245 longs + 306 shorts)
# Sharpe Ratio: 0.79
# Calmar Ratio: 0.61
# Omega Ratio: 1.08
# Max Drawdown: -705.13 (-6.17%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,752.58
# Total return: 7.53%