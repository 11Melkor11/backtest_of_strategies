import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class VORTEXStrategy:
    """VORTEX (Vortex Indicator) strategy using TA-Lib

    VORTEX = VI+ vs VI- — directional movement.
    - LONG: VI+ crosses VI- up
    - SHORT: VI- crosses VI+ up

    Trend filter via EMA200.
    """

    def __init__(self,
                 timeperiod: int = 14,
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
        self.timeperiod = timeperiod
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
        self.plus_vi_series = None
        self.minus_vi_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.plus_vi_previous = None
        self.minus_vi_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute VORTEX + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)

        # VORTEX — returns 2 arrays: plus_vi, minus_vi
        plus_vi_result, minus_vi_result = talib.VORTEX(
            high, low, close,
            timeperiod=self.timeperiod
        )

        if plus_vi_result is not None and minus_vi_result is not None:
            self.plus_vi_series = plus_vi_result
            self.minus_vi_series = minus_vi_result
            valid = int(np.sum(~np.isnan(self.plus_vi_series)))
            print(f"  ✅ VORTEX({self.timeperiod}): {valid} valid values")

            valid_plus = self.plus_vi_series[~np.isnan(self.plus_vi_series)]
            if len(valid_plus) > 0:
                print(f"📊 VI+ stats: min={valid_plus.min():.4f}, max={valid_plus.max():.4f}, "
                      f"mean={valid_plus.mean():.4f}")
        else:
            print("  ❌ VORTEX calculation failed")
            self.plus_vi_series = np.full(len(data), np.nan)
            self.minus_vi_series = np.full(len(data), np.nan)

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
        """Generate signal — VI+/VI- crossover"""
        if self.plus_vi_series is None or self.minus_vi_series is None:
            return None
        if kline_index >= len(self.plus_vi_series):
            return None

        current_plus = self.plus_vi_series[kline_index]
        current_minus = self.minus_vi_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_plus) or pd.isna(current_minus):
            return None

        if self.has_open_position:
            self.plus_vi_previous = current_plus
            self.minus_vi_previous = current_minus
            return None

        if self.plus_vi_previous is None or self.minus_vi_previous is None:
            self.plus_vi_previous = current_plus
            self.minus_vi_previous = current_minus
            return None

        signal = None

        # VI+ crosses VI- up → LONG
        if self.plus_vi_previous <= self.minus_vi_previous and current_plus > current_minus:
            signal = 'long'
        # VI- crosses VI+ up → SHORT
        elif self.plus_vi_previous >= self.minus_vi_previous and current_plus < current_minus:
            signal = 'short'

        self.plus_vi_previous = current_plus
        self.minus_vi_previous = current_minus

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
# All trades: 1073
# Win: 286 (26.65%)
# Loss: 787 (73.35%)
# Total profit from win trades: $20594.88
# Total loss from loss trades: $21083.13
# Total PnL: $-488.25
# Average profit per trade: $72.01
# Average loss per trade: $26.79
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   short: entry $87709.63, exit $88165.81, PnL: $-27.00 (-0.54%), reason: stop_loss
#   long: entry $88381.94, exit $89689.73, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89665.07, exit $89198.90, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $89304.37, exit $89768.85, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $89527.25, exit $90851.98, PnL: $72.88 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $64299.03, exit $65250.46, PnL: $68.99 (1.46%), reason: take_profit
#   long: entry $65167.62, exit $64828.81, PnL: $-30.84 (-0.54%), reason: stop_loss
#   short: entry $64522.35, exit $63567.23, PnL: $69.29 (1.46%), reason: take_profit
#   short: entry $62577.44, exit $62902.91, PnL: $-30.98 (-0.54%), reason: stop_loss
#   long: entry $63059.91, exit $62851.51, PnL: $-16.70 (-0.35%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 520
# Win Rate: 25.19%
# Profit Factor: 0.90
# Sharpe Ratio: -0.94
# Calmar Ratio: -0.81
# Omega Ratio: 0.91
# 📈 Total long return: -1024.94
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 553
# Win Rate: 28.03%
# Profit Factor: 1.05
# Sharpe Ratio: 0.54
# Calmar Ratio: 0.42
# Omega Ratio: 1.05
# 📈 Total short return: 536.70
#
#
# 📊 Total statistic:
# Total trades: 1073 (520 longs + 553 shorts)
# Sharpe Ratio: -0.25
# Calmar Ratio: -0.19
# Omega Ratio: 0.98
# Max Drawdown: -1276.45 (-12.58%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,511.75
# Total return: -4.88%