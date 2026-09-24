import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class KAMAStrategy:
    """Kaufman Adaptive Moving Average (KAMA) trend strategy using TA-Lib

    KAMA is NOT available in open-source TA-Lib. It is computed manually
    using the Efficiency Ratio (ER) and a scaled smoothing constant (SC).

    Formula:
        ER = |Close - Close[n]| / SUM(|Close - Close[1]|, n)
        SC = [ER * (fast_sc - slow_sc) + slow_sc]^2
        KAMA = KAMA[prev] + SC * (Close - KAMA[prev])

    Signal: Price / KAMA crossover — strict precision mode.
    - LONG: price crosses above KAMA
    - SHORT: price crosses below KAMA

    KAMA's adaptive nature automatically filters noise: when ER is low
    (choppy market), SC is small and KAMA barely moves — the crossover
    is suppressed by the flat line [citation:18]. When ER is high (trend),
    SC increases and KAMA follows price closely.

    Strict filters to maximize win rate:
    - slope filter: KAMA must be moving in signal direction
    - cooldown: pause N bars after a loss
    - R:R = 1:3 (SL=1.0 ATR, TP=3.0 ATR) → breakeven WR = 25%

    Target: ~1000 trades per 7-month 1m backtest.
    """

    def __init__(self,
                 er_period: int = 10,
                 fast_period: int = 2,
                 slow_period: int = 30,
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
        self.er_period = er_period
        self.fast_period = fast_period
        self.slow_period = slow_period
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
        self.kama_series = None
        self.atr_series = None

        # State
        self.prev_price = None
        self.prev_kama = None
        self.has_open_position = False
        self.current_capital = None
        self.cooldown_counter = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def _compute_kama(self, close: np.ndarray) -> np.ndarray:
        """Kaufman Adaptive Moving Average computed manually.

        ER = |Close - Close[n]| / SUM(|Close - Close[1]|, n)
        SC = [ER * (fast_sc - slow_sc) + slow_sc]^2
        KAMA = KAMA[prev] + SC * (Close - KAMA[prev])
        """
        n = len(close)
        kama = np.full(n, np.nan)

        fast_sc = 2.0 / (self.fast_period + 1)
        slow_sc = 2.0 / (self.slow_period + 1)

        # Initial KAMA = SMA of first er_period bars
        if n > self.er_period:
            kama[self.er_period] = np.mean(close[:self.er_period + 1])

        for i in range(self.er_period + 1, n):
            # Efficiency Ratio
            change = abs(close[i] - close[i - self.er_period])
            volatility = np.sum(np.abs(np.diff(close[i - self.er_period:i + 1])))

            if volatility == 0:
                er = 0.0
            else:
                er = change / volatility

            # Scaled Smoothing Constant (squared)
            sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2

            # KAMA recursive update
            kama[i] = kama[i - 1] + sc * (close[i] - kama[i - 1])

        return kama

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute KAMA + ATR using manual calculation + TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        # KAMA computed manually (not available in TA-Lib)
        kama = self._compute_kama(close)
        self.kama_series = kama

        valid = int(np.sum(~np.isnan(kama)))
        print(f"  ✅ KAMA({self.er_period},{self.fast_period},{self.slow_period}): {valid} valid values")

        valid_kama = kama[~np.isnan(kama)]
        if len(valid_kama) > 0:
            print(f"📊 KAMA stats: min={valid_kama.min():.2f}, "
                  f"max={valid_kama.max():.2f}, mean={valid_kama.mean():.2f}")

        # ATR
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
        """Generate signal — KAMA crossover with strict precision filters"""
        if self.kama_series is None:
            return None
        if kline_index >= len(self.kama_series):
            return None

        current_kama = self.kama_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_kama):
            return None

        # Cooldown
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.prev_price = price
            self.prev_kama = current_kama
            return None

        if self.has_open_position:
            self.prev_price = price
            self.prev_kama = current_kama
            return None

        if self.prev_price is None or self.prev_kama is None:
            self.prev_price = price
            self.prev_kama = current_kama
            return None

        signal = None

        # Price / KAMA crossover
        if self.prev_price <= self.prev_kama and price > current_kama:
            signal = 'long'
        elif self.prev_price >= self.prev_kama and price < current_kama:
            signal = 'short'

        # Slope filter — KAMA must move in signal direction
        if signal is not None and self.require_slope:
            kama_rising = current_kama > self.prev_kama
            kama_falling = current_kama < self.prev_kama
            if signal == 'long' and not kama_rising:
                signal = None
            if signal == 'short' and not kama_falling:
                signal = None

        self.prev_price = price
        self.prev_kama = current_kama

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
# All trades: 1543
# Win: 411 (26.64%)
# Loss: 1132 (73.36%)
# Total profit from win trades: $22878.19
# Total loss from loss trades: $23933.09
# Total PnL: $-1054.90
# Average profit per trade: $55.66
# Average loss per trade: $21.14
# Profit/loss ratio: 2.63
#
# 📋 FIRST 5 TRADES:
#   short: entry $87680.43, exit $88048.76, PnL: $-22.00 (-0.44%), reason: stop_loss
#   long: entry $88000.80, exit $87631.27, PnL: $-21.95 (-0.44%), reason: stop_loss
#   long: entry $87596.76, exit $88630.20, PnL: $57.73 (1.16%), reason: take_profit
#   short: entry $88605.14, exit $88977.36, PnL: $-22.03 (-0.44%), reason: stop_loss
#   short: entry $88945.20, exit $89318.85, PnL: $-21.99 (-0.44%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64749.47, exit $64477.58, PnL: $-19.65 (-0.44%), reason: stop_loss
#   short: entry $64514.55, exit $63753.12, PnL: $51.71 (1.16%), reason: take_profit
#   long: entry $63666.77, exit $63399.42, PnL: $-19.72 (-0.44%), reason: stop_loss
#   long: entry $62773.88, exit $62510.28, PnL: $-19.68 (-0.44%), reason: stop_loss
#   long: entry $62564.66, exit $62851.51, PnL: $19.57 (0.44%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 798
# Win Rate: 25.19%
# Profit Factor: 0.89
# Sharpe Ratio: -1.42
# Calmar Ratio: -0.85
# Omega Ratio: 0.89
# 📈 Total long return: -1370.34
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 745
# Win Rate: 28.19%
# Profit Factor: 1.03
# Sharpe Ratio: 0.40
# Calmar Ratio: 0.20
# Omega Ratio: 1.03
# 📈 Total short return: 315.44
#
#
# 📊 Total statistic:
# Total trades: 1543 (798 longs + 745 shorts)
# Sharpe Ratio: -0.73
# Calmar Ratio: -0.33
# Omega Ratio: 0.96
# Max Drawdown: -1664.46 (-16.05%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,945.10
# Total return: -10.55%