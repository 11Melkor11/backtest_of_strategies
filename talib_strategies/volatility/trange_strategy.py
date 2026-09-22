import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict
from collections import deque


class TRANGEStrategy:
    """TRANGE (True Range) strategy using TA-Lib

    TRANGE = max(H-L, |H-prevC|, |L-prevC|) — raw bar volatility.
    Building block for ATR, NATR, ADX.

    Signal: EMA crossover filtered by TRANGE percentile.
    """

    def __init__(self,
                 trange_min_percentile: float = 50.0,
                 lookback_bars: int = 425,
                 fast_ema: int = 21,
                 slow_ema: int = 50,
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
        self.trange_min_percentile = trange_min_percentile
        self.lookback_bars = lookback_bars
        self.fast_ema = fast_ema
        self.slow_ema = slow_ema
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
        self.trange_series = None
        self.atr_series = None
        self.fast_ema_series = None
        self.slow_ema_series = None
        self.trend_ema_series = None

        # Rolling TRANGE history
        self.trange_history = deque(maxlen=lookback_bars)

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
        """Precompute TRANGE + ATR + EMAs using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)

        # TRANGE
        trange_result = talib.TRANGE(high, low, close)

        if trange_result is not None:
            self.trange_series = trange_result
            valid = int(np.sum(~np.isnan(self.trange_series)))
            print(f"  ✅ TRANGE: {valid} valid values")

            valid_trange = self.trange_series[~np.isnan(self.trange_series)]
            if len(valid_trange) > 0:
                print(f"📊 TRANGE stats: min={valid_trange.min():.2f}, max={valid_trange.max():.2f}, "
                      f"mean={valid_trange.mean():.2f}")
        else:
            print("  ❌ TRANGE calculation failed")
            self.trange_series = np.full(len(data), np.nan)

        # ATR for SL/TP
        atr_result = talib.ATR(high, low, close, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)

        # Fast EMA
        fast_result = talib.EMA(close, timeperiod=self.fast_ema)
        self.fast_ema_series = fast_result if fast_result is not None else np.full(len(data), np.nan)

        # Slow EMA
        slow_result = talib.EMA(close, timeperiod=self.slow_ema)
        self.slow_ema_series = slow_result if slow_result is not None else np.full(len(data), np.nan)

        # Trend EMA
        if self.use_trend_filter:
            ema_result = talib.EMA(close, timeperiod=self.trend_ema_period)
            self.trend_ema_series = ema_result if ema_result is not None else np.full(len(data), np.nan)

        print(f"✅ Precomputed {len(data)} bars")

    def calculate_position_size(self, current_capital: float, price: float) -> float:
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
        if atr is not None and atr > 0 and not np.isnan(atr):
            tp_distance = atr * self.tp_atr_mult
            tp_pct = tp_distance / price
            if tp_pct < self.min_tp_pct:
                tp_distance = price * self.min_tp_pct
            return round(price + tp_distance, 2) if signal == 'long' else round(price - tp_distance, 2)
        return round(price * 1.015, 2) if signal == 'long' else round(price * 0.985, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        if atr is not None and atr > 0 and not np.isnan(atr):
            sl_distance = atr * self.sl_atr_mult
            sl_pct = sl_distance / price
            if sl_pct < self.min_sl_pct:
                sl_distance = price * self.min_sl_pct
            return round(price - sl_distance, 2) if signal == 'long' else round(price + sl_distance, 2)
        return round(price * 0.995, 2) if signal == 'long' else round(price * 1.005, 2)

    def on_position_closed(self, pnl: float = None):
        self.has_open_position = False
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — EMA crossover filtered by TRANGE percentile"""
        if self.trange_series is None:
            return None
        if kline_index >= len(self.trange_series):
            return None

        current_trange = self.trange_series[kline_index]
        current_fast = self.fast_ema_series[kline_index]
        current_slow = self.slow_ema_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_trange) or pd.isna(current_fast) or pd.isna(current_slow):
            return None

        # Add to rolling history
        self.trange_history.append(current_trange)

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

        # TRANGE percentile filter — only trade when current bar is wide enough
        if len(self.trange_history) >= self.lookback_bars:
            trange_array = np.array(self.trange_history)
            min_threshold = float(np.percentile(trange_array, self.trange_min_percentile))
            if current_trange < min_threshold:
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
# All trades: 619
# Win: 170 (27.46%)
# Loss: 449 (72.54%)
# Total profit from win trades: $12956.06
# Total loss from loss trades: $12956.02
# Total PnL: $0.04
# Average profit per trade: $76.21
# Average loss per trade: $28.86
# Profit/loss ratio: 2.64
#
# 📋 FIRST 5 TRADES:
#   short: entry $87880.71, exit $88337.78, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88177.92, exit $89482.69, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89524.25, exit $89058.81, PnL: $-32.54 (-0.54%), reason: stop_loss
#   long: entry $89716.47, exit $89250.03, PnL: $-27.03 (-0.54%), reason: stop_loss
#   short: entry $89057.39, exit $89520.58, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64103.71, exit $65052.25, PnL: $72.35 (1.46%), reason: take_profit
#   short: entry $64697.53, exit $65034.02, PnL: $-32.36 (-0.54%), reason: stop_loss
#   long: entry $64903.39, exit $64565.96, PnL: $-26.87 (-0.54%), reason: stop_loss
#   short: entry $64243.48, exit $63292.48, PnL: $72.48 (1.46%), reason: take_profit
#   short: entry $62885.01, exit $62864.09, PnL: $0.80 (0.01%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 295
# Win Rate: 26.10%
# Profit Factor: 0.94
# Sharpe Ratio: -0.35
# Calmar Ratio: -0.55
# Omega Ratio: 0.95
# 📈 Total long return: -401.98
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 324
# Win Rate: 28.70%
# Profit Factor: 1.06
# Sharpe Ratio: 0.59
# Calmar Ratio: 0.55
# Omega Ratio: 1.08
# 📈 Total short return: 402.02
#
#
# 📊 Total statistic:
# Total trades: 619 (295 longs + 324 shorts)
# Sharpe Ratio: 0.19
# Calmar Ratio: 0.00
# Omega Ratio: 1.02
# Max Drawdown: -784.76 (-7.34%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,000.04
# Total return: 0.00%