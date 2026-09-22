import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class ADRStrategy:
    """ADR (Average Day Range) strategy using TA-Lib

    ADR = SMA(High - Low, N) — average bar range (ignores gaps).
    ADR is a volatility filter, NOT a directional signal.

    Signal: EMA crossover filtered by ADR volatility.
    - LONG/SHORT: EMA crossover
    - Filter: current range > ADR * multiplier
    """

    def __init__(self,
                 adr_timeperiod: int = 14,
                 adr_multiplier: float = 1.0,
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
        self.adr_timeperiod = adr_timeperiod
        self.adr_multiplier = adr_multiplier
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
        self.adr_series = None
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
        """Precompute ADR + EMAs + ATR using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)

        # ADR
        adr_result = talib.ADR(high, low, timeperiod=self.adr_timeperiod)

        if adr_result is not None:
            self.adr_series = adr_result
            valid = int(np.sum(~np.isnan(self.adr_series)))
            print(f"  ✅ ADR({self.adr_timeperiod}): {valid} valid values")

            valid_adr = self.adr_series[~np.isnan(self.adr_series)]
            if len(valid_adr) > 0:
                print(f"📊 ADR stats: min={valid_adr.min():.2f}, max={valid_adr.max():.2f}, "
                      f"mean={valid_adr.mean():.2f}")
        else:
            print("  ❌ ADR calculation failed")
            self.adr_series = np.full(len(data), np.nan)

        # Fast EMA
        fast_result = talib.EMA(close, timeperiod=self.fast_ema)
        self.fast_ema_series = fast_result if fast_result is not None else np.full(len(data), np.nan)

        # Slow EMA
        slow_result = talib.EMA(close, timeperiod=self.slow_ema)
        self.slow_ema_series = slow_result if slow_result is not None else np.full(len(data), np.nan)

        # ATR
        atr_result = talib.ATR(high, low, close, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)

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
        """Generate signal — EMA crossover filtered by ADR"""
        if self.adr_series is None:
            return None
        if kline_index >= len(self.adr_series):
            return None

        current_adr = self.adr_series[kline_index]
        current_fast = self.fast_ema_series[kline_index]
        current_slow = self.slow_ema_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_adr) or pd.isna(current_fast) or pd.isna(current_slow):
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

        # ADR filter — only trade when current bar range > ADR * multiplier
        if high is not None and low is not None:
            current_range = high - low
            if current_range < current_adr * self.adr_multiplier:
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
# All trades: 604
# Win: 157 (25.99%)
# Loss: 447 (74.01%)
# Total profit from win trades: $11078.09
# Total loss from loss trades: $11821.85
# Total PnL: $-743.76
# Average profit per trade: $70.56
# Average loss per trade: $26.45
# Profit/loss ratio: 2.67
#
# 📋 FIRST 5 TRADES:
#   short: entry $87880.71, exit $88337.78, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88177.92, exit $89482.69, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89524.25, exit $89058.81, PnL: $-32.54 (-0.54%), reason: stop_loss
#   long: entry $89716.47, exit $89250.03, PnL: $-27.03 (-0.54%), reason: stop_loss
#   long: entry $89446.64, exit $90770.19, PnL: $72.88 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $63843.88, exit $64788.58, PnL: $67.15 (1.46%), reason: take_profit
#   short: entry $64697.53, exit $65034.02, PnL: $-30.03 (-0.54%), reason: stop_loss
#   long: entry $64903.39, exit $64565.96, PnL: $-24.94 (-0.54%), reason: stop_loss
#   short: entry $64243.48, exit $63292.48, PnL: $67.27 (1.46%), reason: take_profit
#   long: entry $63106.31, exit $62851.51, PnL: $-23.59 (-0.42%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 279
# Win Rate: 24.73%
# Profit Factor: 0.88
# Sharpe Ratio: -0.87
# Calmar Ratio: -0.45
# Omega Ratio: 0.89
# 📈 Total long return: -648.21
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 325
# Win Rate: 27.08%
# Profit Factor: 0.98
# Sharpe Ratio: 0.03
# Calmar Ratio: -0.07
# Omega Ratio: 1.00
# 📈 Total short return: -95.55
#
#
# 📊 Total statistic:
# Total trades: 604 (279 longs + 325 shorts)
# Sharpe Ratio: -0.56
# Calmar Ratio: -0.26
# Omega Ratio: 0.95
# Max Drawdown: -1450.14 (-14.31%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,256.24
# Total return: -7.44%