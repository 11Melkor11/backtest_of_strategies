import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class SAREXTStrategy:
    """Parabolic SAR Extended (SAREXT) trend-following strategy using TA-Lib

    SAREXT is a flexible version of the classic Parabolic SAR with full
    control over initial acceleration, acceleration step, maximum, and
    the offset applied on reversal . It also supports separate long/short
    initialization parameters.

    Signal: SAREXТ flip detection via sign change of (price - SAREXT).
    - LONG: sign(price - SAREXT) changes from <=0 to >0
    - SHORT: sign(price - SAREXT) changes from >=0 to <0

    Unlike classic SAR, SAREXT accepts independent long/short parameters,
    which lets us tune sensitivity asymmetrically. On 1m crypto, downtrends
    are often sharper, so we use a larger acceleration on the short side.

    Strict filters for precision:
    - distance filter: |price - SAREXT| <= max_dist_atr * ATR at flip
    - cooldown: pause N bars after a loss
    - R:R = 1:3 (SL=1.0 ATR, TP=3.0 ATR) → breakeven WR = 25%

    Target: ~1000 trades per 7-month 1m backtest.
    """

    def __init__(self,
                 startvalue: float = 0.0,
                 offsetonreverse: float = 0.0,
                 accelerationinitlong: float = 0.02,
                 accelerationlong: float = 0.02,
                 accelerationmaxlong: float = 0.20,
                 accelerationinitshort: float = 0.02,
                 accelerationshort: float = 0.02,
                 accelerationmaxshort: float = 0.20,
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
        self.startvalue = startvalue
        self.offsetonreverse = offsetonreverse
        self.accelerationinitlong = accelerationinitlong
        self.accelerationlong = accelerationlong
        self.accelerationmaxlong = accelerationmaxlong
        self.accelerationinitshort = accelerationinitshort
        self.accelerationshort = accelerationshort
        self.accelerationmaxshort = accelerationmaxshort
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
        self.sarext_series = None
        self.atr_series = None

        # State
        self.prev_sign = None
        self.has_open_position = False
        self.current_capital = None
        self.cooldown_counter = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute SAREXT + ATR using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)

        sarext = talib.SAREXT(
            high, low,
            startvalue=self.startvalue,
            offsetonreverse=self.offsetonreverse,
            accelerationinitlong=self.accelerationinitlong,
            accelerationlong=self.accelerationlong,
            accelerationmaxlong=self.accelerationmaxlong,
            accelerationinitshort=self.accelerationinitshort,
            accelerationshort=self.accelerationshort,
            accelerationmaxshort=self.accelerationmaxshort
        )
        self.sarext_series = sarext if sarext is not None else np.full(len(data), np.nan)

        valid = int(np.sum(~np.isnan(self.sarext_series)))
        print(f"  ✅ SAREXT: {valid} valid values")

        valid_sar = self.sarext_series[~np.isnan(self.sarext_series)]
        if len(valid_sar) > 0:
            print(f"📊 SAREXT stats: min={valid_sar.min():.2f}, "
                  f"max={valid_sar.max():.2f}, mean={valid_sar.mean():.2f}")

        # Count flips for sanity check
        signs = np.sign(close - self.sarext_series)
        flips = int(np.sum(np.diff(signs[~np.isnan(self.sarext_series)]) != 0))
        print(f"📊 SAREXT flips detected: {flips}")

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
        """Generate signal — SAREXT flip detection via sign change"""
        if self.sarext_series is None:
            return None
        if kline_index >= len(self.sarext_series):
            return None

        current_sarext = self.sarext_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_sarext):
            return None

        # Cooldown
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.prev_sign = np.sign(price - current_sarext)
            return None

        if self.has_open_position:
            self.prev_sign = np.sign(price - current_sarext)
            return None

        current_sign = np.sign(price - current_sarext)

        if self.prev_sign is None:
            self.prev_sign = current_sign
            return None

        signal = None

        # Flip detection: sign changed
        if self.prev_sign <= 0 and current_sign > 0:
            signal = 'long'
        elif self.prev_sign >= 0 and current_sign < 0:
            signal = 'short'

        # Distance filter — at flip, price-SAREXT distance should be modest
        if signal is not None and current_atr is not None and current_atr > 0:
            distance = abs(price - current_sarext)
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