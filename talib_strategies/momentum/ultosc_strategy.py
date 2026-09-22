import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict
from collections import deque


class ULTOSCStrategy:
    """ULTOSC (Ultimate Oscillator) strategy using TA-Lib

    ULTOSC = weighted average of 3 timeframes (7, 14, 28).
    Range 0-100, combines multiple timeframes.

    Signal: percentile-based extremes.
    - ULTOSC <= rolling p5 → extreme oversold → LONG
    - ULTOSC >= rolling p95 → extreme overbought → SHORT
    """

    def __init__(self,
                 timeperiod1: int = 7,
                 timeperiod2: int = 14,
                 timeperiod3: int = 28,
                 buy_percentile: float = 5.0,
                 sell_percentile: float = 95.0,
                 lookback_bars: int = 425,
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
        self.timeperiod1 = timeperiod1
        self.timeperiod2 = timeperiod2
        self.timeperiod3 = timeperiod3
        self.buy_percentile = buy_percentile
        self.sell_percentile = sell_percentile
        self.lookback_bars = lookback_bars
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
        self.ultosc_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling ULTOSC history
        self.ultosc_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute ULTOSC + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)

        # ULTOSC
        ultosc_result = talib.ULTOSC(
            high, low, close,
            timeperiod1=self.timeperiod1,
            timeperiod2=self.timeperiod2,
            timeperiod3=self.timeperiod3
        )

        if ultosc_result is not None:
            self.ultosc_series = ultosc_result
            valid = int(np.sum(~np.isnan(self.ultosc_series)))
            print(f"  ✅ ULTOSC({self.timeperiod1}/{self.timeperiod2}/{self.timeperiod3}): {valid} valid values")

            valid_ultosc = self.ultosc_series[~np.isnan(self.ultosc_series)]
            if len(valid_ultosc) > 0:
                print(f"📊 ULTOSC stats: min={valid_ultosc.min():.2f}, max={valid_ultosc.max():.2f}, "
                      f"mean={valid_ultosc.mean():.2f}, std={valid_ultosc.std():.2f}")
        else:
            print("  ❌ ULTOSC calculation failed")
            self.ultosc_series = np.full(len(data), np.nan)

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
        """Generate signal — percentile-based ULTOSC"""
        if self.ultosc_series is None:
            return None
        if kline_index >= len(self.ultosc_series):
            return None

        current_ultosc = self.ultosc_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_ultosc):
            return None

        # Add to rolling history
        self.ultosc_history.append(current_ultosc)

        if self.has_open_position:
            return None

        if len(self.ultosc_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        ultosc_array = np.array(self.ultosc_history)
        buy_threshold = float(np.percentile(ultosc_array, self.buy_percentile))
        sell_threshold = float(np.percentile(ultosc_array, self.sell_percentile))

        signal = None

        # Mean-reversion:
        # ULTOSC <= p5 → extreme oversold → LONG
        # ULTOSC >= p95 → extreme overbought → SHORT
        if current_ultosc <= buy_threshold:
            signal = 'long'
        elif current_ultosc >= sell_threshold:
            signal = 'short'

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
# All trades: 800
# Win: 208 (26.00%)
# Loss: 592 (74.00%)
# Total profit from win trades: $15167.70
# Total loss from loss trades: $16252.14
# Total PnL: $-1084.43
# Average profit per trade: $72.92
# Average loss per trade: $27.45
# Profit/loss ratio: 2.66
#
# 📋 FIRST 5 TRADES:
#   long: entry $87691.97, exit $88989.55, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $88968.90, exit $88506.35, PnL: $-32.63 (-0.54%), reason: stop_loss
#   short: entry $89100.19, exit $89563.61, PnL: $-27.11 (-0.54%), reason: stop_loss
#   long: entry $90242.52, exit $89773.35, PnL: $-27.03 (-0.54%), reason: stop_loss
#   short: entry $89946.30, exit $90414.12, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64214.32, exit $65164.50, PnL: $64.52 (1.46%), reason: take_profit
#   long: entry $64992.80, exit $64654.90, PnL: $-28.85 (-0.54%), reason: stop_loss
#   short: entry $64280.57, exit $63329.03, PnL: $64.81 (1.46%), reason: take_profit
#   short: entry $62698.53, exit $63024.62, PnL: $-28.97 (-0.54%), reason: stop_loss
#   short: entry $62929.71, exit $62864.09, PnL: $3.76 (0.08%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 382
# Win Rate: 23.04%
# Profit Factor: 0.80
# Sharpe Ratio: -1.83
# Calmar Ratio: -1.16
# Omega Ratio: 0.81
# 📈 Total long return: -1601.84
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 418
# Win Rate: 28.71%
# Profit Factor: 1.06
# Sharpe Ratio: 0.68
# Calmar Ratio: 0.38
# Omega Ratio: 1.08
# 📈 Total short return: 517.41
#
#
# 📊 Total statistic:
# Total trades: 800 (382 longs + 418 shorts)
# Sharpe Ratio: -0.71
# Calmar Ratio: -0.39
# Omega Ratio: 0.94
# Max Drawdown: -1406.18 (-13.72%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,915.57
# Total return: -10.84%
