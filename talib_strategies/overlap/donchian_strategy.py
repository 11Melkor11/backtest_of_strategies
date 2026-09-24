import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class DonchianChannelsStrategy:
    """Donchian Channels breakout strategy using TA-Lib

    Donchian Channels = highest high / lowest low over N bars.
        upper = MAX(high, period)
        lower = MIN(low, period)
        middle = (upper + lower) / 2

    Signal: breakout of the PREVIOUS bar's channel — strict precision mode.
    - LONG: prev close <= prev upper AND current close > prev upper
    - SHORT: prev close >= prev lower AND current close < prev lower

    Strict filters:
    - distance filter: breakout must not exceed max_break_atr * ATR beyond
      the channel line (avoids chasing late/exhausted breakouts)
    - momentum filter: current bar must close in signal direction (close > open
      for long, close < open for short) — confirms real buying/selling pressure
    - cooldown: pause N bars after a loss
    - R:R = 1:3 (SL=1.0 ATR, TP=3.0 ATR) → breakeven WR = 25%

    Target: ~1000 trades per 7-month 1m backtest.
    """

    def __init__(self,
                 period: int = 30,
                 atr_period: int = 14,
                 max_break_atr: float = 0.3,
                 require_momentum: bool = True,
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
        self.period = period
        self.atr_period = atr_period
        self.max_break_atr = max_break_atr
        self.require_momentum = require_momentum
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
        self.upper_series = None
        self.middle_series = None
        self.lower_series = None
        self.atr_series = None
        self.open_series = None

        # State
        self.prev_close = None
        self.has_open_position = False
        self.current_capital = None
        self.cooldown_counter = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute Donchian channels + ATR using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)
        open_price = data['open'].values.astype(np.float64)

        upper = talib.MAX(high, timeperiod=self.period)
        lower = talib.MIN(low, timeperiod=self.period)
        middle = (upper + lower) / 2.0

        self.upper_series = upper
        self.middle_series = middle
        self.lower_series = lower
        self.open_series = open_price

        valid = int(np.sum(~np.isnan(upper)))
        print(f"  ✅ DONCHIAN({self.period}) [MAX/MIN]: {valid} valid values")

        valid_width = (upper - lower)[~np.isnan(upper)]
        if len(valid_width) > 0:
            print(f"📊 Channel width: min={valid_width.min():.2f}, "
                  f"max={valid_width.max():.2f}, mean={valid_width.mean():.2f}")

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
        """Generate signal — Donchian breakout vs PREVIOUS channel with strict filters"""
        if self.upper_series is None:
            return None
        if kline_index < 1 or kline_index >= len(self.upper_series):
            return None

        upper_prev = self.upper_series[kline_index - 1]
        lower_prev = self.lower_series[kline_index - 1]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None
        current_open = self.open_series[kline_index]

        if pd.isna(upper_prev) or pd.isna(lower_prev):
            self.prev_close = price
            return None

        # Cooldown
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.prev_close = price
            return None

        if self.has_open_position:
            self.prev_close = price
            return None

        if self.prev_close is None:
            self.prev_close = price
            return None

        signal = None

        if self.prev_close <= upper_prev and price > upper_prev:
            signal = 'long'
        elif self.prev_close >= lower_prev and price < lower_prev:
            signal = 'short'

        # Distance filter — avoid chasing exhausted breakouts
        if signal is not None and current_atr is not None and current_atr > 0:
            if signal == 'long':
                break_dist = price - upper_prev
            else:
                break_dist = lower_prev - price
            if break_dist > self.max_break_atr * current_atr:
                signal = None

        # Momentum filter — bar must close in signal direction
        if signal is not None and self.require_momentum:
            if signal == 'long' and price <= current_open:
                signal = None
            if signal == 'short' and price >= current_open:
                signal = None

        self.prev_close = price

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
# All trades: 1413
# Win: 355 (25.12%)
# Loss: 1058 (74.88%)
# Total profit from win trades: $17271.18
# Total loss from loss trades: $19683.95
# Total PnL: $-2412.76
# Average profit per trade: $48.65
# Average loss per trade: $18.60
# Profit/loss ratio: 2.61
#
# 📋 FIRST 5 TRADES:
#   long: entry $87778.88, exit $88814.46, PnL: $57.99 (1.16%), reason: take_profit
#   short: entry $88595.04, exit $88967.22, PnL: $-22.13 (-0.44%), reason: stop_loss
#   short: entry $88774.12, exit $89147.04, PnL: $-22.08 (-0.44%), reason: stop_loss
#   long: entry $89208.92, exit $88834.32, PnL: $-22.03 (-0.44%), reason: stop_loss
#   long: entry $89381.94, exit $89006.61, PnL: $-21.98 (-0.44%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $64905.81, exit $64139.76, PnL: $43.37 (1.16%), reason: take_profit
#   short: entry $64080.09, exit $63323.79, PnL: $43.62 (1.16%), reason: take_profit
#   short: entry $63243.97, exit $62497.55, PnL: $43.87 (1.16%), reason: take_profit
#   short: entry $62467.45, exit $62729.86, PnL: $-16.74 (-0.44%), reason: stop_loss
#   long: entry $62886.09, exit $62851.51, PnL: $-2.85 (-0.07%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 688
# Win Rate: 23.69%
# Profit Factor: 0.81
# Sharpe Ratio: -2.30
# Calmar Ratio: -0.63
# Omega Ratio: 0.82
# 📈 Total long return: -1833.69
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 725
# Win Rate: 26.48%
# Profit Factor: 0.94
# Sharpe Ratio: -0.65
# Calmar Ratio: -0.20
# Omega Ratio: 0.95
# 📈 Total short return: -579.07
#
#
# 📊 Total statistic:
# Total trades: 1413 (688 longs + 725 shorts)
# Sharpe Ratio: -2.04
# Calmar Ratio: -0.42
# Omega Ratio: 0.89
# Max Drawdown: -2966.91 (-28.92%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $7,587.24
# Total return: -24.13%