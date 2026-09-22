import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class WADStrategy:
    """WAD (Williams' Accumulation/Distribution) strategy using TA-Lib

    WAD = cumulative Williams A/D — money flow without volume.
    - WAD crosses above its EMA → LONG
    - WAD crosses below its EMA → SHORT
    """

    def __init__(self,
                 fast_ema: int = 10,
                 slow_ema: int = 30,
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

        self.wad_series = None
        self.fast_ema_series = None
        self.slow_ema_series = None
        self.trend_ema_series = None
        self.atr_series = None

        self.fast_previous = None
        self.slow_previous = None
        self.has_open_position = False
        self.current_capital = None

        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute WAD + EMAs + ATR using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)

        # WAD
        wad_result = talib.WAD(high, low, close)

        if wad_result is not None:
            self.wad_series = wad_result
            valid = int(np.sum(~np.isnan(self.wad_series)))
            print(f"  ✅ WAD: {valid} valid values")

            valid_wad = self.wad_series[~np.isnan(self.wad_series)]
            if len(valid_wad) > 0:
                print(f"📊 WAD stats: min={valid_wad.min():.2e}, max={valid_wad.max():.2e}")
        else:
            print("  ❌ WAD calculation failed")
            self.wad_series = np.full(len(data), np.nan)

        # Fast EMA of WAD
        wad_pd = pd.Series(self.wad_series)
        fast_result = talib.EMA(wad_pd.values, timeperiod=self.fast_ema)
        self.fast_ema_series = fast_result if fast_result is not None else np.full(len(data), np.nan)

        # Slow EMA of WAD
        slow_result = talib.EMA(wad_pd.values, timeperiod=self.slow_ema)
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
        """Generate signal — WAD fast/slow EMA crossover"""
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

        if self.fast_previous is None or self.slow_previous is None:
            self.fast_previous = current_fast
            self.slow_previous = current_slow
            return None

        signal = None

        # Fast EMA crosses slow EMA up → LONG
        if self.fast_previous <= self.slow_previous and current_fast > current_slow:
            signal = 'long'
        # Fast EMA crosses slow EMA down → SHORT
        elif self.fast_previous >= self.slow_previous and current_fast < current_slow:
            signal = 'short'

        self.fast_previous = current_fast
        self.slow_previous = current_slow

        if signal is None:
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
# All trades: 874
# Win: 241 (27.57%)
# Loss: 633 (72.43%)
# Total profit from win trades: $18961.46
# Total loss from loss trades: $18476.27
# Total PnL: $485.19
# Average profit per trade: $78.68
# Average loss per trade: $29.19
# Profit/loss ratio: 2.70
#
# 📋 FIRST 5 TRADES:
#   short: entry $87672.63, exit $88128.62, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88378.94, exit $89686.68, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89733.77, exit $89267.25, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $89181.58, exit $89645.41, PnL: $-27.04 (-0.54%), reason: stop_loss
#   short: entry $89291.07, exit $89755.47, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64820.98, exit $64483.98, PnL: $-34.07 (-0.54%), reason: stop_loss
#   short: entry $64188.38, exit $63238.20, PnL: $76.54 (1.46%), reason: take_profit
#   short: entry $62645.03, exit $62970.86, PnL: $-34.22 (-0.54%), reason: stop_loss
#   long: entry $63151.41, exit $62823.09, PnL: $-28.41 (-0.54%), reason: stop_loss
#   long: entry $62978.70, exit $62851.51, PnL: $-11.65 (-0.22%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 439
# Win Rate: 25.06%
# Profit Factor: 0.90
# Sharpe Ratio: -0.92
# Calmar Ratio: -0.91
# Omega Ratio: 0.91
# 📈 Total long return: -954.07
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 435
# Win Rate: 30.11%
# Profit Factor: 1.16
# Sharpe Ratio: 1.41
# Calmar Ratio: 1.38
# Omega Ratio: 1.16
# 📈 Total short return: 1439.26
#
#
# 📊 Total statistic:
# Total trades: 874 (439 longs + 435 shorts)
# Sharpe Ratio: 0.39
# Calmar Ratio: 0.23
# Omega Ratio: 1.03
# Max Drawdown: -1210.99 (-10.39%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,485.19
# Total return: 4.85%