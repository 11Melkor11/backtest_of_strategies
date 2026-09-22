import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class PVIStrategy:
    """PVI (Positive Volume Index) strategy using TA-Lib

    PVI = cumulative index that changes only when volume increases.
    Tracks "crowd" activity in noisy periods.

    Signal: PVI vs EMA crossover.
    - PVI > EMA → crowd buying → LONG
    - PVI < EMA → crowd selling → SHORT
    """

    def __init__(self,
                 ema_length: int = 100,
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
        self.ema_length = ema_length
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

        self.pvi_series = None
        self.ema_series = None
        self.trend_ema_series = None
        self.atr_series = None

        self.pvi_previous = None
        self.ema_previous = None
        self.has_open_position = False
        self.current_capital = None

        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute PVI + EMA + ATR using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        volume = data['volume'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        # PVI
        pvi_result = talib.PVI(close, volume)

        if pvi_result is not None:
            self.pvi_series = pvi_result
            valid = int(np.sum(~np.isnan(self.pvi_series)))
            print(f"  ✅ PVI: {valid} valid values")

            valid_pvi = self.pvi_series[~np.isnan(self.pvi_series)]
            if len(valid_pvi) > 0:
                print(f"📊 PVI stats: min={valid_pvi.min():.2f}, max={valid_pvi.max():.2f}, "
                      f"mean={valid_pvi.mean():.2f}")
        else:
            print("  ❌ PVI calculation failed")
            self.pvi_series = np.full(len(data), np.nan)

        # EMA of PVI
        ema_result = talib.EMA(self.pvi_series, timeperiod=self.ema_length)
        self.ema_series = ema_result if ema_result is not None else np.full(len(data), np.nan)

        # ATR (on price)
        atr_result = talib.ATR(high, low, close, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA (on price)
        if self.use_trend_filter:
            ema_trend = talib.EMA(close, timeperiod=self.trend_ema_period)
            self.trend_ema_series = ema_trend if ema_trend is not None else np.full(len(data), np.nan)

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
        """Generate signal — PVI vs EMA crossover"""
        if self.pvi_series is None or self.ema_series is None:
            return None
        if kline_index >= len(self.pvi_series):
            return None

        current_pvi = self.pvi_series[kline_index]
        current_ema = self.ema_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_pvi) or pd.isna(current_ema):
            return None

        if self.has_open_position:
            self.pvi_previous = current_pvi
            self.ema_previous = current_ema
            return None

        if self.pvi_previous is None or self.ema_previous is None:
            self.pvi_previous = current_pvi
            self.ema_previous = current_ema
            return None

        signal = None

        # PVI crosses above EMA → LONG
        if self.pvi_previous <= self.ema_previous and current_pvi > current_ema:
            signal = 'long'
        # PVI crosses below EMA → SHORT
        elif self.pvi_previous >= self.ema_previous and current_pvi < current_ema:
            signal = 'short'

        self.pvi_previous = current_pvi
        self.ema_previous = current_ema

        if signal is None:
            return None

        # Trend filter
        if self.use_trend_filter and self.trend_ema_series is not None:
            current_trend_ema = self.trend_ema_series[kline_index]
            if not np.isnan(current_trend_ema):
                if signal == 'long' and price < current_trend_ema:
                    return None
                if signal == 'short' and price > current_trend_ema:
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
# All trades: 759
# Win: 196 (25.82%)
# Loss: 563 (74.18%)
# Total profit from win trades: $15045.72
# Total loss from loss trades: $16007.48
# Total PnL: $-961.77
# Average profit per trade: $76.76
# Average loss per trade: $28.43
# Profit/loss ratio: 2.70
#
# 📋 FIRST 5 TRADES:
#   short: entry $87860.71, exit $88317.68, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88175.32, exit $89480.05, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89485.45, exit $89020.22, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $88896.71, exit $89359.07, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $90520.85, exit $90050.23, PnL: $-26.96 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64174.62, exit $65124.21, PnL: $64.68 (1.46%), reason: take_profit
#   short: entry $64641.24, exit $63684.35, PnL: $78.22 (1.46%), reason: take_profit
#   short: entry $63824.32, exit $62879.53, PnL: $78.90 (1.46%), reason: take_profit
#   short: entry $62581.54, exit $62907.03, PnL: $-29.44 (-0.54%), reason: stop_loss
#   long: entry $63071.71, exit $62851.51, PnL: $-16.71 (-0.37%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 365
# Win Rate: 24.66%
# Profit Factor: 0.88
# Sharpe Ratio: -1.03
# Calmar Ratio: -0.59
# Omega Ratio: 0.89
# 📈 Total long return: -959.93
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 394
# Win Rate: 26.90%
# Profit Factor: 1.00
# Sharpe Ratio: -0.03
# Calmar Ratio: -0.00
# Omega Ratio: 1.00
# 📈 Total short return: -1.83
#
#
# 📊 Total statistic:
# Total trades: 759 (365 longs + 394 shorts)
# Sharpe Ratio: -0.72
# Calmar Ratio: -0.30
# Omega Ratio: 0.94
# Max Drawdown: -1697.74 (-16.08%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,038.23
# Total return: -9.62%
