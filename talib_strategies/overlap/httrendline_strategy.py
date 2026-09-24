import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class HTTrendlineStrategy:
    """Hilbert Transform Instantaneous Trendline (HT_TRENDLINE) strategy using TA-Lib

    HT_TRENDLINE is John Ehlers' adaptive trendline that uses the Hilbert Transform
    to separate the trend component from cyclic noise. It appears much like a
    moving average but with significantly reduced lag [citation:1][citation:5].

    Unlike traditional MAs, HT_TRENDLINE automatically adjusts to the dominant
    market cycle, making it responsive to trend changes while filtering
    short-term noise [citation:4].

    Signal: price / trendline crossover — strict precision mode.
    - LONG: price crosses above HT_TRENDLINE
    - SHORT: price crosses below HT_TRENDLINE

    Strict filters to maximize win rate on fewer, higher-quality signals:
    - momentum filter: trendline must move in signal direction (slope confirmation)
    - distance filter: |price - trendline| <= max_dist_atr * ATR (avoid chasing)
    - cooldown: pause N bars after a loss to avoid chop
    - R:R = 1:3 (SL=1.0 ATR, TP=3.0 ATR) → breakeven WR = 25%

    Target: ~1000 trades per 7-month 1m backtest.
    """

    def __init__(self,
                 atr_period: int = 14,
                 max_dist_atr: float = 1.0,
                 require_slope: bool = True,
                 cooldown_bars: int = 5,
                 sl_atr_mult: float = 1.0,
                 tp_atr_mult: float = 3.0,
                 min_sl_pct: float = 0.004,
                 min_tp_pct: float = 0.012,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.60,
                 max_capital_multiple: float = 2.0,
                 pyramid_multiplier: float = 1.0,
                 reset_after_loss: bool = True,
                 initial_capital: float = 10000):
        """Strategy initialization"""
        self.atr_period = atr_period
        self.max_dist_atr = max_dist_atr
        self.require_slope = require_slope
        self.cooldown_bars = cooldown_bars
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
        self.ht_trendline_series = None
        self.atr_series = None

        # State
        self.prev_price = None
        self.prev_trendline = None
        self.has_open_position = False
        self.current_capital = None
        self.cooldown_counter = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute HT_TRENDLINE + ATR using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        ht_trendline = talib.HT_TRENDLINE(close)
        self.ht_trendline_series = ht_trendline if ht_trendline is not None else np.full(len(data), np.nan)

        valid = int(np.sum(~np.isnan(self.ht_trendline_series)))
        print(f"  ✅ HT_TRENDLINE: {valid} valid values")

        valid_tl = self.ht_trendline_series[~np.isnan(self.ht_trendline_series)]
        if len(valid_tl) > 0:
            print(f"📊 HT_TRENDLINE stats: min={valid_tl.min():.2f}, "
                  f"max={valid_tl.max():.2f}, mean={valid_tl.mean():.2f}")

        atr_result = talib.ATR(high, low, close, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)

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
        return round(price * 1.012, 2) if signal == 'long' else round(price * 0.988, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        if atr is not None and atr > 0 and not np.isnan(atr):
            sl_distance = atr * self.sl_atr_mult
            sl_pct = sl_distance / price
            if sl_pct < self.min_sl_pct:
                sl_distance = price * self.min_sl_pct
            return round(price - sl_distance, 2) if signal == 'long' else round(price + sl_distance, 2)
        return round(price * 0.996, 2) if signal == 'long' else round(price * 1.004, 2)

    def on_position_closed(self, pnl: float = None):
        self.has_open_position = False
        if pnl is not None:
            self.last_trade_won = pnl > 0
            if pnl <= 0:
                self.cooldown_counter = self.cooldown_bars

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — HT_TRENDLINE crossover with strict precision filters"""
        if self.ht_trendline_series is None:
            return None
        if kline_index >= len(self.ht_trendline_series):
            return None

        current_trendline = self.ht_trendline_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_trendline):
            return None

        # Cooldown
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.prev_price = price
            self.prev_trendline = current_trendline
            return None

        if self.has_open_position:
            self.prev_price = price
            self.prev_trendline = current_trendline
            return None

        if self.prev_price is None or self.prev_trendline is None:
            self.prev_price = price
            self.prev_trendline = current_trendline
            return None

        signal = None

        # Price / trendline crossover
        if self.prev_price <= self.prev_trendline and price > current_trendline:
            signal = 'long'
        elif self.prev_price >= self.prev_trendline and price < current_trendline:
            signal = 'short'

        # Distance filter — avoid chasing overextended moves
        if signal is not None and current_atr is not None and current_atr > 0:
            distance = abs(price - current_trendline)
            if distance > self.max_dist_atr * current_atr:
                signal = None

        # Slope filter — trendline must move in signal direction
        if signal is not None and self.require_slope:
            tl_rising = current_trendline > self.prev_trendline
            tl_falling = current_trendline < self.prev_trendline
            if signal == 'long' and not tl_rising:
                signal = None
            if signal == 'short' and not tl_falling:
                signal = None

        self.prev_price = price
        self.prev_trendline = current_trendline

        if signal is None:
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
# All trades: 1306
# Win: 319 (24.43%)
# Loss: 987 (75.57%)
# Total profit from win trades: $15448.92
# Total loss from loss trades: $18280.57
# Total PnL: $-2831.65
# Average profit per trade: $48.43
# Average loss per trade: $18.52
# Profit/loss ratio: 2.61
#
# 📋 FIRST 5 TRADES:
#   long: entry $87980.20, exit $87610.75, PnL: $-22.00 (-0.44%), reason: stop_loss
#   short: entry $87574.84, exit $87942.72, PnL: $-21.96 (-0.44%), reason: stop_loss
#   short: entry $87919.91, exit $88289.24, PnL: $-21.91 (-0.44%), reason: stop_loss
#   short: entry $88110.29, exit $88480.43, PnL: $-21.86 (-0.44%), reason: stop_loss
#   long: entry $88529.55, exit $89573.99, PnL: $57.48 (1.16%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $64290.13, exit $65048.59, PnL: $41.22 (1.16%), reason: take_profit
#   short: entry $64740.13, exit $65012.09, PnL: $-15.73 (-0.44%), reason: stop_loss
#   short: entry $64739.53, exit $65011.48, PnL: $-15.70 (-0.44%), reason: stop_loss
#   short: entry $64296.67, exit $63537.81, PnL: $41.29 (1.16%), reason: take_profit
#   long: entry $62669.47, exit $62851.51, PnL: $9.68 (0.27%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 641
# Win Rate: 22.62%
# Profit Factor: 0.76
# Sharpe Ratio: -2.99
# Calmar Ratio: -0.73
# Omega Ratio: 0.77
# 📈 Total long return: -2156.21
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 665
# Win Rate: 26.17%
# Profit Factor: 0.93
# Sharpe Ratio: -0.78
# Calmar Ratio: -0.23
# Omega Ratio: 0.93
# 📈 Total short return: -675.44
#
#
# 📊 Total statistic:
# Total trades: 1306 (641 longs + 665 shorts)
# Sharpe Ratio: -2.61
# Calmar Ratio: -0.48
# Omega Ratio: 0.85
# Max Drawdown: -2953.22 (-29.35%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $7,168.35
# Total return: -28.32%