import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict
from collections import deque


class SMIStrategy:
    """SMI (Stochastic Momentum Index) strategy using TA-Lib

    SMI = double-smoothed stochastic momentum, range -100..+100.
    Blau's version of Stochastic with close vs midpoint.

    Signal: percentile-based extremes.
    - SMI <= rolling p5 → extreme oversold → LONG
    - SMI >= rolling p95 → extreme overbought → SHORT
    """

    def __init__(self,
                 timeperiod: int = 13,
                 fastperiod: int = 2,
                 slowperiod: int = 25,
                 signalperiod: int = 9,
                 buy_percentile: float = 5.0,
                 sell_percentile: float = 95.0,
                 lookback_bars: int = 425,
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
        self.timeperiod = timeperiod
        self.fastperiod = fastperiod
        self.slowperiod = slowperiod
        self.signalperiod = signalperiod
        self.buy_percentile = buy_percentile
        self.sell_percentile = sell_percentile
        self.lookback_bars = lookback_bars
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
        self.smi_series = None
        self.signal_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling SMI history
        self.smi_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute SMI + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)

        # SMI returns 2 arrays: SMI, Signal
        smi_result, signal_result = talib.SMI(
            high, low, close,
            timeperiod=self.timeperiod,
            fastperiod=self.fastperiod,
            slowperiod=self.slowperiod,
            signalperiod=self.signalperiod
        )

        if smi_result is not None and signal_result is not None:
            self.smi_series = smi_result
            self.signal_series = signal_result
            valid = int(np.sum(~np.isnan(self.smi_series)))
            print(
                f"  ✅ SMI({self.timeperiod}/{self.fastperiod}/{self.slowperiod}/{self.signalperiod}): {valid} valid values")

            valid_smi = self.smi_series[~np.isnan(self.smi_series)]
            if len(valid_smi) > 0:
                print(f"📊 SMI stats: min={valid_smi.min():.2f}, max={valid_smi.max():.2f}, "
                      f"mean={valid_smi.mean():.2f}, std={valid_smi.std():.2f}")
        else:
            print("  ❌ SMI calculation failed")
            self.smi_series = np.full(len(data), np.nan)
            self.signal_series = np.full(len(data), np.nan)

        # ATR
        atr_result = talib.ATR(high, low, close, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA
        if self.use_trend_filter:
            ema_result = talib.EMA(close, timeperiod=self.trend_ema_period)
            self.trend_ema_series = ema_result if ema_result is not None else np.full(len(data), np.nan)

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
        """Generate signal — percentile-based SMI"""
        if self.smi_series is None:
            return None
        if kline_index >= len(self.smi_series):
            return None

        current_smi = self.smi_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_smi):
            return None

        # Add to rolling history
        self.smi_history.append(current_smi)

        if self.has_open_position:
            return None

        if len(self.smi_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        smi_array = np.array(self.smi_history)
        buy_threshold = float(np.percentile(smi_array, self.buy_percentile))
        sell_threshold = float(np.percentile(smi_array, self.sell_percentile))

        signal = None

        # Mean-reversion:
        # SMI <= p5 → extreme oversold → LONG
        # SMI >= p95 → extreme overbought → SHORT
        if current_smi <= buy_threshold:
            signal = 'long'
        elif current_smi >= sell_threshold:
            signal = 'short'

        if signal is None:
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
# All trades: 487
# Win: 125 (25.67%)
# Loss: 362 (74.33%)
# Total profit from win trades: $9625.04
# Total loss from loss trades: $10361.89
# Total PnL: $-736.86
# Average profit per trade: $77.00
# Average loss per trade: $28.62
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   long: entry $87759.68, exit $89058.25, PnL: $72.98 (1.46%), reason: take_profit
#   long: entry $88800.08, exit $90114.06, PnL: $88.22 (1.46%), reason: take_profit
#   long: entry $90149.11, exit $89680.43, PnL: $-32.92 (-0.54%), reason: stop_loss
#   short: entry $90035.40, exit $90503.67, PnL: $-27.35 (-0.54%), reason: stop_loss
#   long: entry $90480.55, exit $91819.39, PnL: $73.72 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $64550.05, exit $64214.46, PnL: $-30.13 (-0.54%), reason: stop_loss
#   short: entry $63899.51, exit $64231.85, PnL: $-25.04 (-0.54%), reason: stop_loss
#   short: entry $63553.44, exit $63883.99, PnL: $-24.97 (-0.54%), reason: stop_loss
#   long: entry $64547.15, exit $64211.58, PnL: $-24.89 (-0.54%), reason: stop_loss
#   short: entry $64361.26, exit $63408.52, PnL: $67.14 (1.46%), reason: take_profit
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 233
# Win Rate: 26.18%
# Profit Factor: 0.95
# Sharpe Ratio: -0.28
# Calmar Ratio: -0.18
# Omega Ratio: 0.96
# 📈 Total long return: -244.24
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 254
# Win Rate: 25.20%
# Profit Factor: 0.91
# Sharpe Ratio: -0.65
# Calmar Ratio: -0.35
# Omega Ratio: 0.91
# 📈 Total short return: -492.62
#
#
# 📊 Total statistic:
# Total trades: 487 (233 longs + 254 shorts)
# Sharpe Ratio: -0.67
# Calmar Ratio: -0.26
# Omega Ratio: 0.93
# Max Drawdown: -1477.07 (-13.85%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,263.14
# Total return: -7.37%