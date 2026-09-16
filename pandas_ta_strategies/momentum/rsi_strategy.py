import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class RSIStrategy:
    """RSI strategy — percentile-based with quality filters

    Instead of fixed 70/30, use rolling percentiles.
    This adapts RSI levels to the asset and regime.

    Signal logic:
    - LONG: RSI <= rolling_p_buy AND price > EMA200
    - SHORT: RSI >= rolling_p_sell AND price < EMA200
    """

    def __init__(self,
                 length: int = 14,
                 buy_percentile: float = 5.0,  # Stricter
                 sell_percentile: float = 95.0,  # Stricter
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
        self.rsi_series = None
        self.ema_series = None
        self.atr_series = None

        # Rolling RSI history
        self.rsi_history = deque(maxlen=lookback_bars)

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
        """Precompute RSI + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # RSI via pandas_ta
        rsi_result = ta.rsi(close=data['close'], length=self.length)
        if rsi_result is not None and len(rsi_result) > 0:
            self.rsi_series = rsi_result.values
            valid = int(np.sum(~np.isnan(self.rsi_series)))
            print(f"  ✅ RSI: {valid} valid values")

            valid_rsi = self.rsi_series[~np.isnan(self.rsi_series)]
            if len(valid_rsi) > 0:
                print(f"📊 RSI stats: min={valid_rsi.min():.2f}, max={valid_rsi.max():.2f}, "
                      f"mean={valid_rsi.mean():.2f}, std={valid_rsi.std():.2f}")
        else:
            print("  ❌ RSI calculation failed")
            self.rsi_series = np.full(len(data), np.nan)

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
        """Generate signal — percentile-based RSI"""
        self._current_bar = kline_index

        if self.rsi_series is None:
            return None
        if kline_index >= len(self.rsi_series):
            return None

        current_rsi = self.rsi_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_rsi):
            return None

        # Add to rolling history
        self.rsi_history.append(current_rsi)

        if self.has_open_position:
            return None

        # FILTER 1: Min bars between trades
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # FILTER 2: Cooldown after loss
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if len(self.rsi_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        rsi_array = np.array(self.rsi_history)
        buy_threshold = float(np.percentile(rsi_array, self.buy_percentile))
        sell_threshold = float(np.percentile(rsi_array, self.sell_percentile))

        signal = None

        if current_rsi <= buy_threshold:
            signal = 'long'
        elif current_rsi >= sell_threshold:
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
# All trades: 467
# Win: 128 (27.41%)
# Loss: 339 (72.59%)
# Total profit from win trades: $11420.05
# Total loss from loss trades: $11267.58
# Total PnL: $152.47
# Average profit per trade: $89.22
# Average loss per trade: $33.24
# Profit/loss ratio: 2.68
#
# 📋 FIRST 5 TRADES:
#   long: entry $87769.48, exit $89068.20, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89568.86, exit $89103.19, PnL: $-40.79 (-0.54%), reason: stop_loss
#   long: entry $90049.10, exit $89580.94, PnL: $-27.08 (-0.54%), reason: stop_loss
#   long: entry $90030.00, exit $91362.18, PnL: $73.02 (1.46%), reason: take_profit
#   long: entry $91153.61, exit $92502.42, PnL: $110.33 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $64414.84, exit $64079.95, PnL: $-27.54 (-0.54%), reason: stop_loss
#   short: entry $63899.51, exit $64231.85, PnL: $-27.48 (-0.54%), reason: stop_loss
#   long: entry $64553.85, exit $64218.24, PnL: $-27.39 (-0.54%), reason: stop_loss
#   short: entry $63733.43, exit $62789.98, PnL: $73.89 (1.46%), reason: take_profit
#   short: entry $62843.62, exit $63170.47, PnL: $-41.29 (-0.54%), reason: stop_loss
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 229
# Win Rate: 24.89%
# Profit Factor: 0.91
# Sharpe Ratio: -0.73
# Calmar Ratio: -0.59
# Omega Ratio: 0.90
# 📈 Total long return: -503.45
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 238
# Win Rate: 29.83%
# Profit Factor: 1.12
# Sharpe Ratio: 0.97
# Calmar Ratio: 0.76
# Omega Ratio: 1.15
# 📈 Total short return: 655.92
#
#
# 📊 Total statistic:
# Total trades: 467 (229 longs + 238 shorts)
# Sharpe Ratio: 0.21
# Calmar Ratio: 0.09
# Omega Ratio: 1.02
# Max Drawdown: -944.28 (-8.53%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,152.47
# Total return: 1.52%