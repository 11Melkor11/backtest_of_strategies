import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class PVOStrategy:
    """PVO (Percentage Volume Oscillator) strategy using TA-Lib

    PVO = 100 * (EMA(volume, fast) - EMA(volume, slow)) / EMA(volume, slow).
    Confirmation tool — used as filter for EMA crossover.

    Signal: EMA crossover filtered by PVO > 0 (volume above average).
    """

    def __init__(self,
                 pvo_fast: int = 12,
                 pvo_slow: int = 26,
                 pvo_matype: int = 1,  # 1 = EMA
                 use_pvo_filter: bool = True,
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
        self.pvo_fast = pvo_fast
        self.pvo_slow = pvo_slow
        self.pvo_matype = pvo_matype
        self.use_pvo_filter = use_pvo_filter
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
        self.pvo_series = None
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
        """Precompute PVO + EMAs + ATR using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        volume = data['volume'].values.astype(np.float64)

        # PVO — native TA-Lib function
        pvo_result = talib.PVO(
            volume,
            fastperiod=self.pvo_fast,
            slowperiod=self.pvo_slow,
            matype=self.pvo_matype
        )

        if pvo_result is not None:
            self.pvo_series = pvo_result
            valid = int(np.sum(~np.isnan(self.pvo_series)))
            print(f"  ✅ PVO({self.pvo_fast}/{self.pvo_slow}, matype={self.pvo_matype}): {valid} valid values")

            valid_pvo = self.pvo_series[~np.isnan(self.pvo_series)]
            if len(valid_pvo) > 0:
                print(f"📊 PVO stats: min={valid_pvo.min():.2f}%, max={valid_pvo.max():.2f}%, "
                      f"mean={valid_pvo.mean():.2f}%")
        else:
            print("  ❌ PVO calculation failed")
            self.pvo_series = np.full(len(data), np.nan)

        # Fast EMA (price)
        fast_result = talib.EMA(close, timeperiod=self.fast_ema)
        self.fast_ema_series = fast_result if fast_result is not None else np.full(len(data), np.nan)

        # Slow EMA (price)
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
        """Generate signal — EMA crossover filtered by PVO"""
        if self.fast_ema_series is None or self.slow_ema_series is None:
            return None
        if kline_index >= len(self.fast_ema_series):
            return None

        current_fast = self.fast_ema_series[kline_index]
        current_slow = self.slow_ema_series[kline_index]
        current_pvo = self.pvo_series[kline_index] if self.pvo_series is not None else None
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
        if self.fast_previous <= self.slow_previous and current_fast > current_slow:
            signal = 'long'
        elif self.fast_previous >= self.slow_previous and current_fast < current_slow:
            signal = 'short'

        self.fast_previous = current_fast
        self.slow_previous = current_slow

        if signal is None:
            return None

        # PVO filter — only trade when volume confirms (PVO > 0)
        if self.use_pvo_filter and current_pvo is not None:
            if not np.isnan(current_pvo) and current_pvo < 0:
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
# All trades: 542
# Win: 150 (27.68%)
# Loss: 392 (72.32%)
# Total profit from win trades: $11197.23
# Total loss from loss trades: $11076.42
# Total PnL: $120.81
# Average profit per trade: $74.65
# Average loss per trade: $28.26
# Profit/loss ratio: 2.64
#
# 📋 FIRST 5 TRADES:
#   short: entry $87880.71, exit $88337.78, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88370.84, exit $89678.46, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89524.25, exit $89058.81, PnL: $-32.54 (-0.54%), reason: stop_loss
#   long: entry $89716.47, exit $89250.03, PnL: $-27.03 (-0.54%), reason: stop_loss
#   long: entry $90259.02, exit $89789.77, PnL: $-26.96 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $63955.09, exit $63622.60, PnL: $-27.07 (-0.54%), reason: stop_loss
#   long: entry $64079.61, exit $65027.80, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $64851.48, exit $64514.33, PnL: $-32.63 (-0.54%), reason: stop_loss
#   short: entry $64243.48, exit $63292.48, PnL: $73.32 (1.46%), reason: take_profit
#   short: entry $62937.81, exit $62864.09, PnL: $5.89 (0.10%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 282
# Win Rate: 26.95%
# Profit Factor: 0.97
# Sharpe Ratio: -0.02
# Calmar Ratio: -0.20
# Omega Ratio: 1.00
# 📈 Total long return: -161.08
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 260
# Win Rate: 28.46%
# Profit Factor: 1.05
# Sharpe Ratio: 0.43
# Calmar Ratio: 0.35
# Omega Ratio: 1.06
# 📈 Total short return: 281.89
#
#
# 📊 Total statistic:
# Total trades: 542 (282 longs + 260 shorts)
# Sharpe Ratio: 0.29
# Calmar Ratio: 0.08
# Omega Ratio: 1.03
# Max Drawdown: -806.89 (-7.97%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,120.81
# Total return: 1.21%