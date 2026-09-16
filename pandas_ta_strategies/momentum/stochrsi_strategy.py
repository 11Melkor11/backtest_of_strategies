import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class StochRSIStrategy:
    """StochRSI strategy — percentile-based %D extreme

    StochRSI = Stochastic applied to RSI — faster but noisier than RSI.

    Signal logic:
    - LONG: %D <= rolling_p_buy (extreme oversold)
    - SHORT: %D >= rolling_p_sell (extreme overbought)
    """

    def __init__(self,
                 length: int = 14,
                 rsi_length: int = 14,
                 k: int = 3,
                 d: int = 3,
                 use_d_line: bool = True,  # Use %D (smoothed)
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
        self.rsi_length = rsi_length
        self.k = k
        self.d = d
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
        self.stochrsi_history = deque(maxlen=lookback_bars)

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
        """Precompute StochRSI + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # StochRSI via pandas_ta
        stochrsi_result = ta.stochrsi(
            close=data['close'],
            length=self.length,
            rsi_length=self.rsi_length,
            k=self.k,
            d=self.d
        )

        if stochrsi_result is not None and len(stochrsi_result) > 0:
            cols = stochrsi_result.columns.tolist()
            print(f"  📋 StochRSI columns: {cols}")

            k_col = [c for c in cols if 'STOCHRSIk' in c or ('k' in c.lower() and 'stochrsi' in c.lower())]
            d_col = [c for c in cols if 'STOCHRSId' in c or ('d' in c.lower() and 'stochrsi' in c.lower())]

            if k_col:
                self.k_series = stochrsi_result[k_col[0]].values
            if d_col:
                self.d_series = stochrsi_result[d_col[0]].values
            elif k_col:
                self.d_series = self.k_series.copy()

            valid = int(np.sum(~np.isnan(self.d_series))) if self.d_series is not None else 0
            print(f"  ✅ StochRSI: {valid} valid values")

            if self.d_series is not None:
                valid_d = self.d_series[~np.isnan(self.d_series)]
                if len(valid_d) > 0:
                    print(f"📊 StochRSI %D stats: min={valid_d.min():.4f}, max={valid_d.max():.4f}, "
                          f"mean={valid_d.mean():.4f}, std={valid_d.std():.4f}")
        else:
            print("  ❌ StochRSI calculation failed")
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
        """Generate signal — percentile-based StochRSI"""
        self._current_bar = kline_index

        if self.d_series is None:
            return None
        if kline_index >= len(self.d_series):
            return None

        current_stochrsi = self.d_series[kline_index] if self.use_d_line else self.k_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_stochrsi):
            return None

        # Add to rolling history
        self.stochrsi_history.append(current_stochrsi)

        if self.has_open_position:
            return None

        # FILTER 1: Min bars between trades
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # FILTER 2: Cooldown after loss
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if len(self.stochrsi_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        stochrsi_array = np.array(self.stochrsi_history)
        buy_threshold = float(np.percentile(stochrsi_array, self.buy_percentile))
        sell_threshold = float(np.percentile(stochrsi_array, self.sell_percentile))

        signal = None

        if current_stochrsi <= buy_threshold:
            signal = 'long'
        elif current_stochrsi >= sell_threshold:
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
# All trades: 695
# Win: 178 (25.61%)
# Loss: 517 (74.39%)
# Total profit from win trades: $14695.61
# Total loss from loss trades: $15868.59
# Total PnL: $-1172.98
# Average profit per trade: $82.56
# Average loss per trade: $30.69
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   long: entry $87691.97, exit $88989.55, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $88928.69, exit $90244.57, PnL: $110.28 (1.46%), reason: take_profit
#   long: entry $90098.21, exit $89629.79, PnL: $-52.23 (-0.54%), reason: stop_loss
#   short: entry $89738.93, exit $90205.66, PnL: $-27.36 (-0.54%), reason: stop_loss
#   long: entry $90049.30, exit $89581.14, PnL: $-27.27 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $64017.90, exit $64350.85, PnL: $-23.88 (-0.54%), reason: stop_loss
#   long: entry $64538.25, exit $64202.72, PnL: $-23.81 (-0.54%), reason: stop_loss
#   short: entry $64374.46, exit $63421.53, PnL: $64.22 (1.46%), reason: take_profit
#   short: entry $62577.44, exit $62902.91, PnL: $-35.89 (-0.54%), reason: stop_loss
#   short: entry $62929.71, exit $62864.09, PnL: $3.72 (0.08%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 343
# Win Rate: 22.16%
# Profit Factor: 0.77
# Sharpe Ratio: -2.15
# Calmar Ratio: -1.20
# Omega Ratio: 0.77
# 📈 Total long return: -1841.16
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 352
# Win Rate: 28.98%
# Profit Factor: 1.09
# Sharpe Ratio: 0.73
# Calmar Ratio: 0.44
# Omega Ratio: 1.09
# 📈 Total short return: 668.18
#
#
# 📊 Total statistic:
# Total trades: 695 (343 longs + 352 shorts)
# Sharpe Ratio: -0.90
# Calmar Ratio: -0.38
# Omega Ratio: 0.93
# Max Drawdown: -1578.56 (-15.22%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,827.02
# Total return: -11.73%