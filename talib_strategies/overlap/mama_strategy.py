import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class MAMAStrategy:
    """MESA Adaptive Moving Average (MAMA) + FAMA crossover strategy using TA-Lib

    MAMA is an adaptive EMA whose smoothing factor is driven by the
    dominant-cycle phase rate measured with a Hilbert transform.
    TA-Lib returns two lines: MAMA (fast) and FAMA (slow follower).

    Signal: MAMA / FAMA crossover — strict precision mode.
    - LONG: MAMA crosses above FAMA
    - SHORT: MAMA crosses below FAMA

    Filters:
    - cooldown: pause N bars after a loss to avoid chop
    - R:R = 1:3 (SL=1.0 ATR, TP=3.0 ATR) → breakeven WR = 25%

    Target: ~1000 trades per 7-month 1m backtest.
    """

    def __init__(self,
                 fast_limit: float = 0.5,
                 slow_limit: float = 0.05,
                 atr_period: int = 14,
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
        self.fast_limit = fast_limit
        self.slow_limit = slow_limit
        self.atr_period = atr_period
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
        self.mama_series = None
        self.fama_series = None
        self.atr_series = None

        # State
        self.mama_previous = None
        self.fama_previous = None
        self.has_open_position = False
        self.current_capital = None
        self.cooldown_counter = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute MAMA + FAMA + ATR using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        mama, fama = talib.MAMA(
            close,
            fastlimit=self.fast_limit,
            slowlimit=self.slow_limit
        )

        self.mama_series = mama if mama is not None else np.full(len(data), np.nan)
        self.fama_series = fama if fama is not None else np.full(len(data), np.nan)

        valid = int(np.sum(~np.isnan(mama)))
        print(f"  ✅ MAMA/FAMA (fast={self.fast_limit}, slow={self.slow_limit}): {valid} valid values")

        valid_mama = mama[~np.isnan(mama)]
        if len(valid_mama) > 0:
            print(f"📊 MAMA stats: min={valid_mama.min():.2f}, "
                  f"max={valid_mama.max():.2f}, mean={valid_mama.mean():.2f}")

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
        """Generate signal — MAMA / FAMA crossover with cooldown"""
        if self.mama_series is None or self.fama_series is None:
            return None
        if kline_index >= len(self.mama_series):
            return None

        current_mama = self.mama_series[kline_index]
        current_fama = self.fama_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_mama) or pd.isna(current_fama):
            return None

        # Cooldown
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.mama_previous = current_mama
            self.fama_previous = current_fama
            return None

        if self.has_open_position:
            self.mama_previous = current_mama
            self.fama_previous = current_fama
            return None

        if self.mama_previous is None or self.fama_previous is None:
            self.mama_previous = current_mama
            self.fama_previous = current_fama
            return None

        signal = None

        if self.mama_previous <= self.fama_previous and current_mama > current_fama:
            signal = 'long'
        elif self.mama_previous >= self.fama_previous and current_mama < current_fama:
            signal = 'short'

        self.mama_previous = current_mama
        self.fama_previous = current_fama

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
# All trades: 1309
# Win: 350 (26.74%)
# Loss: 959 (73.26%)
# Total profit from win trades: $20155.55
# Total loss from loss trades: $21025.68
# Total PnL: $-870.13
# Average profit per trade: $57.59
# Average loss per trade: $21.92
# Profit/loss ratio: 2.63
#
# 📋 FIRST 5 TRADES:
#   short: entry $87842.11, exit $88211.12, PnL: $-22.00 (-0.44%), reason: stop_loss
#   short: entry $88262.87, exit $88633.65, PnL: $-21.96 (-0.44%), reason: stop_loss
#   short: entry $88460.35, exit $88831.96, PnL: $-21.91 (-0.44%), reason: stop_loss
#   short: entry $88672.73, exit $89045.23, PnL: $-21.86 (-0.44%), reason: stop_loss
#   short: entry $88865.71, exit $89239.02, PnL: $-21.81 (-0.44%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $65054.29, exit $64286.50, PnL: $52.95 (1.16%), reason: take_profit
#   long: entry $64284.33, exit $64014.39, PnL: $-20.19 (-0.44%), reason: stop_loss
#   long: entry $63889.59, exit $63621.31, PnL: $-20.15 (-0.44%), reason: stop_loss
#   long: entry $63693.07, exit $63425.61, PnL: $-20.11 (-0.44%), reason: stop_loss
#   long: entry $62711.07, exit $62851.51, PnL: $9.30 (0.20%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 659
# Win Rate: 26.25%
# Profit Factor: 0.94
# Sharpe Ratio: -0.75
# Calmar Ratio: -0.42
# Omega Ratio: 0.94
# 📈 Total long return: -675.17
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 650
# Win Rate: 27.23%
# Profit Factor: 0.98
# Sharpe Ratio: -0.16
# Calmar Ratio: -0.12
# Omega Ratio: 0.99
# 📈 Total short return: -194.96
#
#
# 📊 Total statistic:
# Total trades: 1309 (659 longs + 650 shorts)
# Sharpe Ratio: -0.64
# Calmar Ratio: -0.27
# Omega Ratio: 0.96
# Max Drawdown: -1724.11 (-16.06%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,129.87
# Total return: -8.70%