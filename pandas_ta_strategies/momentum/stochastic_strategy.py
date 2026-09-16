import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class StochasticStrategy:
    """Stochastic strategy — percentile-based %D extreme

    Signal logic:
    - LONG: %D <= rolling_p_buy (extreme oversold)
    - SHORT: %D >= rolling_p_sell (extreme overbought)

    Using %D (smoothed) for stability, not raw %K.
    """

    def __init__(self,
                 k: int = 14,
                 d: int = 3,
                 smooth_k: int = 3,
                 use_d_line: bool = True,  # Use %D (smoothed) not %K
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
        self.k = k
        self.d = d
        self.smooth_k = smooth_k
        self.use_d_line = use_d_line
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
        self.k_series = None
        self.d_series = None
        self.ema_series = None
        self.atr_series = None

        # Rolling %D history
        self.stoch_history = deque(maxlen=lookback_bars)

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
        """Precompute Stochastic + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # Stochastic via pandas_ta
        stoch_result = ta.stoch(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            k=self.k,
            d=self.d,
            smooth_k=self.smooth_k
        )

        if stoch_result is not None and len(stoch_result) > 0:
            cols = stoch_result.columns.tolist()
            print(f"  📋 Stoch columns: {cols}")

            # pandas_ta returns STOCHk_* and STOCHd_*
            k_col = [c for c in cols if 'STOCHk' in c]
            d_col = [c for c in cols if 'STOCHd' in c]

            if k_col:
                self.k_series = stoch_result[k_col[0]].values
            if d_col:
                self.d_series = stoch_result[d_col[0]].values
            elif k_col:
                # Fallback: use K as D
                self.d_series = self.k_series.copy()

            valid = int(np.sum(~np.isnan(self.d_series))) if self.d_series is not None else 0
            print(f"  ✅ Stochastic: {valid} valid values")

            if self.d_series is not None:
                valid_d = self.d_series[~np.isnan(self.d_series)]
                if len(valid_d) > 0:
                    print(f"📊 Stoch %D stats: min={valid_d.min():.2f}, max={valid_d.max():.2f}, "
                          f"mean={valid_d.mean():.2f}, std={valid_d.std():.2f}")
        else:
            print("  ❌ Stochastic calculation failed")
            self.k_series = np.full(len(data), np.nan)
            self.d_series = np.full(len(data), np.nan)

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
        """Generate signal — percentile-based Stochastic"""
        self._current_bar = kline_index

        if self.d_series is None:
            return None
        if kline_index >= len(self.d_series):
            return None

        # Use %D (smoothed) or %K
        current_stoch = self.d_series[kline_index] if self.use_d_line else self.k_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_stoch):
            return None

        # Add to rolling history
        self.stoch_history.append(current_stoch)

        if self.has_open_position:
            return None

        # FILTER 1: Min bars between trades
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # FILTER 2: Cooldown after loss
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if len(self.stoch_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        stoch_array = np.array(self.stoch_history)
        buy_threshold = float(np.percentile(stoch_array, self.buy_percentile))
        sell_threshold = float(np.percentile(stoch_array, self.sell_percentile))

        signal = None

        if current_stoch <= buy_threshold:
            signal = 'long'
        elif current_stoch >= sell_threshold:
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
# All trades: 618
# Win: 158 (25.57%)
# Loss: 460 (74.43%)
# Total profit from win trades: $13522.02
# Total loss from loss trades: $14112.01
# Total PnL: $-589.99
# Average profit per trade: $85.58
# Average loss per trade: $30.68
# Profit/loss ratio: 2.79
#
# 📋 FIRST 5 TRADES:
#   long: entry $87788.78, exit $89087.79, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89586.26, exit $89120.50, PnL: $-40.79 (-0.54%), reason: stop_loss
#   long: entry $90191.02, exit $89722.12, PnL: $-27.08 (-0.54%), reason: stop_loss
#   short: entry $89731.33, exit $90198.02, PnL: $-27.02 (-0.54%), reason: stop_loss
#   long: entry $90109.41, exit $89640.94, PnL: $-26.94 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $63971.00, exit $63638.42, PnL: $-25.51 (-0.54%), reason: stop_loss
#   short: entry $64029.70, exit $64362.72, PnL: $-25.45 (-0.54%), reason: stop_loss
#   long: entry $64556.46, exit $64220.83, PnL: $-25.37 (-0.54%), reason: stop_loss
#   short: entry $64374.46, exit $63421.53, PnL: $68.44 (1.46%), reason: take_profit
#   long: entry $63117.31, exit $62851.51, PnL: $-31.24 (-0.44%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 310
# Win Rate: 22.58%
# Profit Factor: 0.78
# Sharpe Ratio: -1.85
# Calmar Ratio: -1.31
# Omega Ratio: 0.79
# 📈 Total long return: -1607.19
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 308
# Win Rate: 28.57%
# Profit Factor: 1.15
# Sharpe Ratio: 0.58
# Calmar Ratio: 0.83
# Omega Ratio: 1.08
# 📈 Total short return: 1017.20
#
#
# 📊 Total statistic:
# Total trades: 618 (310 longs + 308 shorts)
# Sharpe Ratio: -0.83
# Calmar Ratio: -0.24
# Omega Ratio: 0.93
# Max Drawdown: -1298.91 (-12.20%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,410.01
# Total return: -5.90%