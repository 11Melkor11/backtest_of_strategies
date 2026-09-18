import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class ThermoStrategy:
    """Elder's Thermometer strategy — cool market entry

    Thermo measures bar-to-bar range extension (market temperature).
    - Enter when Thermo < EMA (market is cool/quiet)
    - Exit when Thermo > 3× EMA (market overheated)

    Signal: EMA crossover + Thermo < EMA filter (cool market).
    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 thermo_length: int = 20,
                 thermo_long: float = 2.0,
                 thermo_short: float = 0.5,
                 fast_length: int = 21,
                 slow_length: int = 50,
                 use_trend_filter: bool = True,
                 trend_ema_period: int = 200,
                 atr_period: int = 14,
                 sl_atr_mult: float = 1.0,  # RR 1:3
                 tp_atr_mult: float = 3.0,  # RR 1:3
                 min_sl_pct: float = 0.005,
                 min_tp_pct: float = 0.015,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.60,
                 max_capital_multiple: float = 2.0,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True,
                 initial_capital: float = 10000):
        """Strategy initialization"""
        self.thermo_length = thermo_length
        self.thermo_long = thermo_long
        self.thermo_short = thermo_short
        self.fast_length = fast_length
        self.slow_length = slow_length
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
        self.thermo_series = None
        self.thermo_ma_series = None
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
        """Precompute THERMO + EMAs + ATR vectorized"""
        print("🔧 Precomputing indicators...")

        # Elder's Thermometer
        thermo_result = ta.thermo(
            high=data['high'],
            low=data['low'],
            length=self.thermo_length,
            long=self.thermo_long,
            short=self.thermo_short
        )

        if thermo_result is not None and len(thermo_result) > 0:
            cols = thermo_result.columns.tolist()
            print(f"  📋 THERMO columns: {cols}")

            thermo_col = [c for c in cols if c.startswith('THERMO_')]
            ma_col = [c for c in cols if c.startswith('THERMOma')]

            if thermo_col:
                self.thermo_series = thermo_result[thermo_col[0]].values
            if ma_col:
                self.thermo_ma_series = thermo_result[ma_col[0]].values

            valid = int(np.sum(~np.isnan(self.thermo_series))) if self.thermo_series is not None else 0
            print(f"  ✅ THERMO({self.thermo_length}): {valid} valid values")
        else:
            print("  ❌ THERMO calculation failed")
            self.thermo_series = np.full(len(data), np.nan)
            self.thermo_ma_series = np.full(len(data), np.nan)

        # Fast EMA
        fast_ema = ta.ema(close=data['close'], length=self.fast_length)
        self.fast_ema_series = fast_ema.values if fast_ema is not None else np.full(len(data), np.nan)

        # Slow EMA
        slow_ema = ta.ema(close=data['close'], length=self.slow_length)
        self.slow_ema_series = slow_ema.values if slow_ema is not None else np.full(len(data), np.nan)

        # ATR
        atr_result = ta.atr(high=data['high'], low=data['low'], close=data['close'],
                            length=self.atr_period)
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA200
        if self.use_trend_filter:
            trend_ema = ta.ema(close=data['close'], length=self.trend_ema_period)
            self.trend_ema_series = trend_ema.values if trend_ema is not None else np.full(len(data), np.nan)

        print(f"✅ Precomputed {len(data)} bars")

    def calculate_position_size(self, current_capital: float, price: float) -> float:
        """Anti-martingale + position cap"""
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
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — EMA crossover + Thermo cool filter"""
        if self.thermo_series is None or self.thermo_ma_series is None:
            return None
        if kline_index >= len(self.thermo_series):
            return None

        current_thermo = self.thermo_series[kline_index]
        current_thermo_ma = self.thermo_ma_series[kline_index]
        current_fast = self.fast_ema_series[kline_index]
        current_slow = self.slow_ema_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_thermo) or pd.isna(current_thermo_ma):
            return None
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

        # THERMO filter — only trade when market is COOL (thermo < EMA)
        if current_thermo >= current_thermo_ma:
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
# All trades: 556
# Win: 149 (26.80%)
# Loss: 407 (73.20%)
# Total profit from win trades: $11051.94
# Total loss from loss trades: $11433.50
# Total PnL: $-381.56
# Average profit per trade: $74.17
# Average loss per trade: $28.09
# Profit/loss ratio: 2.64
#
# 📋 FIRST 5 TRADES:
#   short: entry $87619.54, exit $88075.25, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88826.48, exit $90140.85, PnL: $72.79 (1.46%), reason: take_profit
#   short: entry $89871.01, exit $90338.43, PnL: $-32.55 (-0.54%), reason: stop_loss
#   short: entry $89647.23, exit $90113.49, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $90091.21, exit $91424.29, PnL: $72.88 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $64247.82, exit $63913.80, PnL: $-26.05 (-0.54%), reason: stop_loss
#   short: entry $63994.70, exit $64327.54, PnL: $-25.99 (-0.54%), reason: stop_loss
#   short: entry $64746.52, exit $65083.27, PnL: $-25.92 (-0.54%), reason: stop_loss
#   short: entry $64235.28, exit $63284.40, PnL: $69.90 (1.46%), reason: take_profit
#   long: entry $63106.31, exit $62851.51, PnL: $-24.52 (-0.42%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 301
# Win Rate: 24.58%
# Profit Factor: 0.86
# Sharpe Ratio: -0.96
# Calmar Ratio: -0.75
# Omega Ratio: 0.88
# 📈 Total long return: -866.09
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 255
# Win Rate: 29.41%
# Profit Factor: 1.10
# Sharpe Ratio: 0.84
# Calmar Ratio: 0.42
# Omega Ratio: 1.13
# 📈 Total short return: 484.54
#
#
# 📊 Total statistic:
# Total trades: 556 (301 longs + 255 shorts)
# Sharpe Ratio: -0.10
# Calmar Ratio: -0.16
# Omega Ratio: 0.99
# Max Drawdown: -1183.68 (-11.55%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,618.44
# Total return: -3.82%