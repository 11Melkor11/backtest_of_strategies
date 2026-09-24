import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class MidPriceStrategy:
    """MidPrice (MIDPRICE) mean-reversion strategy using TA-Lib

    MIDPRICE = (MAX(high, period) + MIN(low, period)) / 2

    Unlike MIDPOINT (which uses close), MIDPRICE uses the actual high/low
    extremes — it is the true center of the Donchian channel. This makes
    it a more robust "fair value" anchor for the current range.

    Signal: price deviation from MIDPRICE — strict precision mode.
    - LONG: price crosses below MIDPRICE by more than threshold_atr * ATR
    - SHORT: price crosses above MIDPRICE by more than threshold_atr * ATR

    Mean-reversion logic: when price is stretched far from the range
    center, it tends to snap back. The ATR threshold filters noise.

    Filters for precision:
    - cooldown: pause N bars after a loss
    - R:R = 1:3 (SL=1.0 ATR, TP=3.0 ATR) → breakeven WR = 25%

    Target: ~1000 trades per 7-month 1m backtest.
    """

    def __init__(self,
                 period: int = 20,
                 atr_period: int = 14,
                 threshold_atr: float = 1.5,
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
        self.threshold_atr = threshold_atr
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
        self.midprice_series = None
        self.atr_series = None

        # State
        self.prev_price = None
        self.prev_midprice = None
        self.has_open_position = False
        self.current_capital = None
        self.cooldown_counter = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute MIDPRICE + ATR using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        midprice = talib.MIDPRICE(high, low, timeperiod=self.period)
        self.midprice_series = midprice if midprice is not None else np.full(len(data), np.nan)

        valid = int(np.sum(~np.isnan(self.midprice_series)))
        print(f"  ✅ MIDPRICE({self.period}): {valid} valid values")

        valid_mp = self.midprice_series[~np.isnan(self.midprice_series)]
        if len(valid_mp) > 0:
            print(f"📊 MIDPRICE stats: min={valid_mp.min():.2f}, "
                  f"max={valid_mp.max():.2f}, mean={valid_mp.mean():.2f}")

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
        """Generate signal — MIDPRICE deviation with ATR threshold + cooldown"""
        if self.midprice_series is None:
            return None
        if kline_index >= len(self.midprice_series):
            return None

        current_midprice = self.midprice_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_midprice):
            return None

        # Cooldown
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.prev_price = price
            self.prev_midprice = current_midprice
            return None

        if self.has_open_position:
            self.prev_price = price
            self.prev_midprice = current_midprice
            return None

        if self.prev_price is None or self.prev_midprice is None:
            self.prev_price = price
            self.prev_midprice = current_midprice
            return None

        if current_atr is None or np.isnan(current_atr) or current_atr <= 0:
            self.prev_price = price
            self.prev_midprice = current_midprice
            return None

        signal = None
        threshold = self.threshold_atr * current_atr

        # Mean-reversion: price stretched far below/above midprice
        if (self.prev_price >= self.prev_midprice - threshold
                and price < current_midprice - threshold):
            signal = 'long'
        elif (self.prev_price <= self.prev_midprice + threshold
                and price > current_midprice + threshold):
            signal = 'short'

        self.prev_price = price
        self.prev_midprice = current_midprice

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
# All trades: 1597
# Win: 419 (26.24%)
# Loss: 1178 (73.76%)
# Total profit from win trades: $24769.30
# Total loss from loss trades: $26374.46
# Total PnL: $-1605.16
# Average profit per trade: $59.12
# Average loss per trade: $22.39
# Profit/loss ratio: 2.64
#
# 📋 FIRST 5 TRADES:
#   short: entry $87722.23, exit $88090.73, PnL: $-22.00 (-0.44%), reason: stop_loss
#   short: entry $88174.18, exit $88544.58, PnL: $-21.96 (-0.44%), reason: stop_loss
#   long: entry $88453.64, exit $89497.19, PnL: $57.73 (1.16%), reason: take_profit
#   short: entry $89804.32, exit $88744.41, PnL: $58.09 (1.16%), reason: take_profit
#   long: entry $88854.18, exit $89902.45, PnL: $58.40 (1.16%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $64841.48, exit $64569.20, PnL: $-18.60 (-0.44%), reason: stop_loss
#   long: entry $64423.24, exit $64152.71, PnL: $-18.56 (-0.44%), reason: stop_loss
#   long: entry $64029.00, exit $63760.13, PnL: $-18.51 (-0.44%), reason: stop_loss
#   long: entry $63706.37, exit $63438.86, PnL: $-18.47 (-0.44%), reason: stop_loss
#   long: entry $62619.86, exit $62851.51, PnL: $14.66 (0.35%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 816
# Win Rate: 25.25%
# Profit Factor: 0.89
# Sharpe Ratio: -1.51
# Calmar Ratio: -0.50
# Omega Ratio: 0.89
# 📈 Total long return: -1441.60
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 781
# Win Rate: 27.27%
# Profit Factor: 0.99
# Sharpe Ratio: -0.14
# Calmar Ratio: -0.06
# Omega Ratio: 0.99
# 📈 Total short return: -163.56
#
#
# 📊 Total statistic:
# Total trades: 1597 (816 longs + 781 shorts)
# Sharpe Ratio: -1.17
# Calmar Ratio: -0.28
# Omega Ratio: 0.94
# Max Drawdown: -3397.85 (-28.85%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,394.84
# Total return: -16.05%