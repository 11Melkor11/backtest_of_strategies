import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class MAVPStrategy:
    """Moving Average with Variable Period (MAVP) trend strategy using TA-Lib

    MAVP computes a moving average whose period varies per bar, driven by
    a companion period series. Fractional periods are truncated and clamped
    to [minperiod, maxperiod].

    Since MAVP is a single line, we build a crossover signal against price.
    The period series is derived from ATR volatility: high volatility →
    shorter period (more responsive), low volatility → longer period
    (more smoothing).

    Signal: price / MAVP crossover — strict precision mode.
    - LONG: price crosses above MAVP
    - SHORT: price crosses below MAVP

    Filters for precision:
    - slope filter: MAVP must move in signal direction
    - cooldown: pause N bars after a loss
    - R:R = 1:3 (SL=1.0 ATR, TP=3.0 ATR) → breakeven WR = 25%

    Target: ~1000 trades per 7-month 1m backtest.
    """

    def __init__(self,
                 min_period: int = 5,
                 max_period: int = 30,
                 matype: int = 0,
                 atr_period: int = 14,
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
        self.min_period = min_period
        self.max_period = max_period
        self.matype = matype
        self.atr_period = atr_period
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
        self.mavp_series = None
        self.atr_series = None

        # State
        self.prev_price = None
        self.prev_mavp = None
        self.has_open_position = False
        self.current_capital = None
        self.cooldown_counter = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute MAVP + ATR using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        # ATR first — used to derive adaptive periods
        atr_result = talib.ATR(high, low, close, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)

        # Build period series from ATR: high vol → short period, low vol → long
        # Normalize ATR to [0,1] using rolling window, then map to [min,max]
        atr_clean = np.where(np.isnan(self.atr_series), 0, self.atr_series)
        atr_rolling_max = pd.Series(atr_clean).rolling(
            window=self.max_period * 5, min_periods=self.max_period
        ).max().values

        atr_norm = np.divide(
            atr_clean, atr_rolling_max,
            out=np.zeros_like(atr_clean),
            where=atr_rolling_max > 0
        )
        # Invert: high vol → small period
        periods = self.max_period - atr_norm * (self.max_period - self.min_period)
        periods = np.clip(periods, self.min_period, self.max_period)
        periods = np.nan_to_num(periods, nan=self.min_period)

        # MAVP
        mavp = talib.MAVP(
            close, periods,
            minperiod=self.min_period,
            maxperiod=self.max_period,
            matype=self.matype
        )
        self.mavp_series = mavp if mavp is not None else np.full(len(data), np.nan)

        valid = int(np.sum(~np.isnan(self.mavp_series)))
        print(f"  ✅ MAVP(min={self.min_period}, max={self.max_period}, matype={self.matype}): {valid} valid values")

        valid_mavp = self.mavp_series[~np.isnan(self.mavp_series)]
        if len(valid_mavp) > 0:
            print(f"📊 MAVP stats: min={valid_mavp.min():.2f}, "
                  f"max={valid_mavp.max():.2f}, mean={valid_mavp.mean():.2f}")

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
        """Generate signal — MAVP / price crossover with slope + cooldown filters"""
        if self.mavp_series is None:
            return None
        if kline_index >= len(self.mavp_series):
            return None

        current_mavp = self.mavp_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_mavp):
            return None

        # Cooldown
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.prev_price = price
            self.prev_mavp = current_mavp
            return None

        if self.has_open_position:
            self.prev_price = price
            self.prev_mavp = current_mavp
            return None

        if self.prev_price is None or self.prev_mavp is None:
            self.prev_price = price
            self.prev_mavp = current_mavp
            return None

        signal = None

        # Price / MAVP crossover
        if self.prev_price <= self.prev_mavp and price > current_mavp:
            signal = 'long'
        elif self.prev_price >= self.prev_mavp and price < current_mavp:
            signal = 'short'

        # Slope filter — MAVP must move in signal direction
        if signal is not None and self.require_slope:
            mavp_rising = current_mavp > self.prev_mavp
            mavp_falling = current_mavp < self.prev_mavp
            if signal == 'long' and not mavp_rising:
                signal = None
            if signal == 'short' and not mavp_falling:
                signal = None

        self.prev_price = price
        self.prev_mavp = current_mavp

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
# All trades: 1579
# Win: 415 (26.28%)
# Loss: 1164 (73.72%)
# Total profit from win trades: $22632.87
# Total loss from loss trades: $24137.29
# Total PnL: $-1504.42
# Average profit per trade: $54.54
# Average loss per trade: $20.74
# Profit/loss ratio: 2.63
#
# 📋 FIRST 5 TRADES:
#   short: entry $87704.73, exit $88073.16, PnL: $-22.00 (-0.44%), reason: stop_loss
#   long: entry $88191.82, exit $89232.28, PnL: $57.86 (1.16%), reason: take_profit
#   long: entry $89167.72, exit $88793.28, PnL: $-22.08 (-0.44%), reason: stop_loss
#   short: entry $88725.23, exit $89097.95, PnL: $-22.03 (-0.44%), reason: stop_loss
#   long: entry $89398.34, exit $89022.94, PnL: $-21.98 (-0.44%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $63701.97, exit $63434.48, PnL: $-18.66 (-0.44%), reason: stop_loss
#   short: entry $63282.27, exit $62535.39, PnL: $49.12 (1.16%), reason: take_profit
#   short: entry $62515.35, exit $62777.97, PnL: $-18.74 (-0.44%), reason: stop_loss
#   long: entry $62729.57, exit $62466.16, PnL: $-18.69 (-0.44%), reason: stop_loss
#   long: entry $62585.46, exit $62851.51, PnL: $17.17 (0.41%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 759
# Win Rate: 26.22%
# Profit Factor: 0.93
# Sharpe Ratio: -0.82
# Calmar Ratio: -0.45
# Omega Ratio: 0.94
# 📈 Total long return: -777.57
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 820
# Win Rate: 26.34%
# Profit Factor: 0.94
# Sharpe Ratio: -0.72
# Calmar Ratio: -0.42
# Omega Ratio: 0.94
# 📈 Total short return: -726.85
#
#
# 📊 Total statistic:
# Total trades: 1579 (759 longs + 820 shorts)
# Sharpe Ratio: -1.09
# Calmar Ratio: -0.43
# Omega Ratio: 0.94
# Max Drawdown: -1739.62 (-17.24%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,495.58
# Total return: -15.04%