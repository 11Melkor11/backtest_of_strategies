import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class MACDFIXStrategy:
    """MACDFIX (MACD Fix 12/26) strategy using TA-Lib

    Fixed fastperiod=12, slowperiod=26 (non-configurable).
    Signal period can be adjusted.

    Signal: MACD/Signal crossover with zero-line filter.
    """

    def __init__(self,
                 signal_period: int = 9,
                 use_zero_filter: bool = True,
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
        self.signal_period = signal_period
        self.use_zero_filter = use_zero_filter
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
        self.macd_series = None
        self.signal_series = None
        self.hist_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.macd_previous = None
        self.signal_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute MACDFIX + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        # MACDFIX — fixed 12/26, only signal_period adjustable
        macd_result, signal_result, hist_result = talib.MACDFIX(
            close,
            signalperiod=self.signal_period
        )

        if macd_result is not None and signal_result is not None:
            self.macd_series = macd_result
            self.signal_series = signal_result
            self.hist_series = hist_result
            valid = int(np.sum(~np.isnan(self.macd_series)))
            print(f"  ✅ MACDFIX(12/26/{self.signal_period}): {valid} valid values")

            valid_macd = self.macd_series[~np.isnan(self.macd_series)]
            if len(valid_macd) > 0:
                print(f"📊 MACDFIX stats: min={valid_macd.min():.2f}, max={valid_macd.max():.2f}, "
                      f"mean={valid_macd.mean():.2f}")
        else:
            print("  ❌ MACDFIX calculation failed")
            self.macd_series = np.full(len(data), np.nan)
            self.signal_series = np.full(len(data), np.nan)
            self.hist_series = np.full(len(data), np.nan)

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
        """Generate signal — MACDFIX/Signal crossover with zero-line filter"""
        if self.macd_series is None or self.signal_series is None:
            return None
        if kline_index >= len(self.macd_series):
            return None

        current_macd = self.macd_series[kline_index]
        current_signal = self.signal_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_macd) or pd.isna(current_signal):
            return None

        if self.has_open_position:
            self.macd_previous = current_macd
            self.signal_previous = current_signal
            return None

        if self.macd_previous is None or self.signal_previous is None:
            self.macd_previous = current_macd
            self.signal_previous = current_signal
            return None

        signal = None

        # MACD crosses Signal up → LONG
        if self.macd_previous <= self.signal_previous and current_macd > current_signal:
            if not self.use_zero_filter or current_macd > 0:
                signal = 'long'
        # MACD crosses Signal down → SHORT
        elif self.macd_previous >= self.signal_previous and current_macd < current_signal:
            if not self.use_zero_filter or current_macd < 0:
                signal = 'short'

        self.macd_previous = current_macd
        self.signal_previous = current_signal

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
# All trades: 1020
# Win: 242 (23.73%)
# Loss: 778 (76.27%)
# Total profit from win trades: $15509.22
# Total loss from loss trades: $18592.88
# Total PnL: $-3083.66
# Average profit per trade: $64.09
# Average loss per trade: $23.90
# Profit/loss ratio: 2.68
#
# 📋 FIRST 5 TRADES:
#   long: entry $87726.77, exit $89024.87, PnL: $72.99 (1.46%), reason: take_profit
#   short: entry $88683.33, exit $89144.57, PnL: $-32.64 (-0.54%), reason: stop_loss
#   long: entry $89208.92, exit $88745.12, PnL: $-27.10 (-0.54%), reason: stop_loss
#   short: entry $88501.15, exit $88961.45, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $90347.43, exit $89877.72, PnL: $-26.96 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $63859.81, exit $64191.95, PnL: $-18.66 (-0.54%), reason: stop_loss
#   short: entry $64070.59, exit $64403.82, PnL: $-18.61 (-0.54%), reason: stop_loss
#   long: entry $64592.46, exit $64256.64, PnL: $-18.55 (-0.54%), reason: stop_loss
#   short: entry $64171.68, exit $63221.75, PnL: $50.04 (1.46%), reason: take_profit
#   short: entry $63076.19, exit $62864.09, PnL: $13.10 (0.32%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 502
# Win Rate: 22.51%
# Profit Factor: 0.78
# Sharpe Ratio: -2.38
# Calmar Ratio: -0.61
# Omega Ratio: 0.79
# 📈 Total long return: -1991.57
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 518
# Win Rate: 24.90%
# Profit Factor: 0.88
# Sharpe Ratio: -1.15
# Calmar Ratio: -0.33
# Omega Ratio: 0.89
# 📈 Total short return: -1092.10
#
#
# 📊 Total statistic:
# Total trades: 1020 (502 longs + 518 shorts)
# Sharpe Ratio: -2.48
# Calmar Ratio: -0.47
# Omega Ratio: 0.84
# Max Drawdown: -3292.44 (-32.69%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $6,916.34
# Total return: -30.84%