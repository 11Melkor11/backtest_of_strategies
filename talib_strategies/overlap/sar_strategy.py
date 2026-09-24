import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class SARStrategy:
    """Parabolic SAR (SAR) trend-following strategy using TA-Lib

    SAR flips from below price (uptrend) to above price (downtrend) at
    every trend reversal. The signal is a FLIP of SAR relative to price,
    not a direct price/SAR crossover.

    Signal:
    - LONG: sign(price - SAR) changes from <=0 to >0 (flip up)
    - SHORT: sign(price - SAR) changes from >=0 to <0 (flip down)

    Strict filters for precision:
    - distance filter: |price - SAR| <= max_dist_atr * ATR at flip
    - cooldown: pause N bars after a loss
    - R:R = 1:3 (SL=1.0 ATR, TP=3.0 ATR) → breakeven WR = 25%

    Target: ~1000 trades per 7-month 1m backtest.
    """

    def __init__(self,
                 acceleration: float = 0.02,
                 maximum: float = 0.2,
                 atr_period: int = 14,
                 max_dist_atr: float = 2.0,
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
        self.acceleration = acceleration
        self.maximum = maximum
        self.atr_period = atr_period
        self.max_dist_atr = max_dist_atr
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
        self.sar_series = None
        self.atr_series = None
        self.close_series = None

        # State
        self.prev_sign = None  # sign of (close - SAR) on previous bar
        self.has_open_position = False
        self.current_capital = None
        self.cooldown_counter = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute SAR + ATR using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)

        sar = talib.SAR(
            high, low,
            acceleration=self.acceleration,
            maximum=self.maximum
        )
        self.sar_series = sar if sar is not None else np.full(len(data), np.nan)
        self.close_series = close

        valid = int(np.sum(~np.isnan(self.sar_series)))
        print(f"  ✅ SAR(acc={self.acceleration}, max={self.maximum}): {valid} valid values")

        # Count flips for sanity check
        signs = np.sign(close - self.sar_series)
        flips = int(np.sum(np.diff(signs[~np.isnan(self.sar_series)]) != 0))
        print(f"📊 SAR flips detected: {flips}")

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
        """Generate signal — SAR flip detection via sign change"""
        if self.sar_series is None:
            return None
        if kline_index >= len(self.sar_series):
            return None

        current_sar = self.sar_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_sar):
            return None

        # Cooldown
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.prev_sign = np.sign(price - current_sar)
            return None

        if self.has_open_position:
            self.prev_sign = np.sign(price - current_sar)
            return None

        # Current sign of (price - SAR)
        current_sign = np.sign(price - current_sar)

        if self.prev_sign is None:
            self.prev_sign = current_sign
            return None

        signal = None

        # Flip detection: sign changed
        if self.prev_sign <= 0 and current_sign > 0:
            signal = 'long'
        elif self.prev_sign >= 0 and current_sign < 0:
            signal = 'short'

        # Distance filter — at flip, price-SAR distance should be modest
        if signal is not None and current_atr is not None and current_atr > 0:
            distance = abs(price - current_sar)
            if distance > self.max_dist_atr * current_atr:
                signal = None

        self.prev_sign = current_sign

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
# All trades: 1291
# Win: 328 (25.41%)
# Loss: 963 (74.59%)
# Total profit from win trades: $16584.04
# Total loss from loss trades: $18627.20
# Total PnL: $-2043.15
# Average profit per trade: $50.56
# Average loss per trade: $19.34
# Profit/loss ratio: 2.61
#
# 📋 FIRST 5 TRADES:
#   long: entry $87592.36, exit $88625.74, PnL: $57.99 (1.16%), reason: take_profit
#   short: entry $88605.14, exit $88977.36, PnL: $-22.13 (-0.44%), reason: stop_loss
#   short: entry $89025.00, exit $89398.98, PnL: $-22.08 (-0.44%), reason: stop_loss
#   short: entry $89412.56, exit $89788.17, PnL: $-22.03 (-0.44%), reason: stop_loss
#   short: entry $89800.92, exit $88741.05, PnL: $57.96 (1.16%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $64846.48, exit $64574.18, PnL: $-17.35 (-0.44%), reason: stop_loss
#   long: entry $64521.95, exit $64251.01, PnL: $-17.31 (-0.44%), reason: stop_loss
#   short: entry $64367.26, exit $63607.58, PnL: $45.56 (1.16%), reason: take_profit
#   short: entry $63803.32, exit $63050.28, PnL: $45.82 (1.16%), reason: take_profit
#   long: entry $62646.56, exit $62851.51, PnL: $12.20 (0.31%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 670
# Win Rate: 24.63%
# Profit Factor: 0.85
# Sharpe Ratio: -1.80
# Calmar Ratio: -0.57
# Omega Ratio: 0.86
# 📈 Total long return: -1473.65
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 621
# Win Rate: 26.25%
# Profit Factor: 0.94
# Sharpe Ratio: -0.68
# Calmar Ratio: -0.22
# Omega Ratio: 0.94
# 📈 Total short return: -569.51
#
#
# 📊 Total statistic:
# Total trades: 1291 (670 longs + 621 shorts)
# Sharpe Ratio: -1.76
# Calmar Ratio: -0.40
# Omega Ratio: 0.90
# Max Drawdown: -2578.49 (-25.64%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $7,956.85
# Total return: -20.43%