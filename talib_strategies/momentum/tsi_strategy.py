import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict
from collections import deque


class TSIStrategy:
    """TSI (True Strength Index) strategy using TA-Lib

    TSI = double-smoothed momentum (Blau), range -100..+100.
    - TSI <= rolling p5 → extreme oversold → LONG
    - TSI >= rolling p95 → extreme overbought → SHORT

    Uses percentile-based thresholds for universal adaptation.
    """

    def __init__(self,
                 first_period: int = 25,
                 second_period: int = 13,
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
        self.first_period = first_period
        self.second_period = second_period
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
        self.tsi_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling TSI history
        self.tsi_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute TSI + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        # TSI — TA-Lib uses firstperiod/secondperiod
        tsi_result = talib.TSI(
            close,
            firstperiod=self.first_period,  # ← правильно
            secondperiod=self.second_period  # ← правильно
        )

        if tsi_result is not None:
            self.tsi_series = tsi_result
            valid = int(np.sum(~np.isnan(self.tsi_series)))
            print(f"  ✅ TSI({self.first_period}/{self.second_period}): {valid} valid values")

            valid_tsi = self.tsi_series[~np.isnan(self.tsi_series)]
            if len(valid_tsi) > 0:
                print(f"📊 TSI stats: min={valid_tsi.min():.2f}, max={valid_tsi.max():.2f}, "
                      f"mean={valid_tsi.mean():.2f}, std={valid_tsi.std():.2f}")
        else:
            print("  ❌ TSI calculation failed")
            self.tsi_series = np.full(len(data), np.nan)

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
        """Generate signal — percentile-based TSI"""
        if self.tsi_series is None:
            return None
        if kline_index >= len(self.tsi_series):
            return None

        current_tsi = self.tsi_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_tsi):
            return None

        # Add to rolling history
        self.tsi_history.append(current_tsi)

        if self.has_open_position:
            return None

        if len(self.tsi_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        tsi_array = np.array(self.tsi_history)
        buy_threshold = float(np.percentile(tsi_array, self.buy_percentile))
        sell_threshold = float(np.percentile(tsi_array, self.sell_percentile))

        signal = None

        # Mean-reversion:
        # TSI <= p5 → extreme oversold → LONG
        # TSI >= p95 → extreme overbought → SHORT
        if current_tsi <= buy_threshold:
            signal = 'long'
        elif current_tsi >= sell_threshold:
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
# All trades: 365
# Win: 98 (26.85%)
# Loss: 267 (73.15%)
# Total profit from win trades: $7518.74
# Total loss from loss trades: $7740.22
# Total PnL: $-221.48
# Average profit per trade: $76.72
# Average loss per trade: $28.99
# Profit/loss ratio: 2.65
#
# 📋 FIRST 5 TRADES:
#   long: entry $88143.61, exit $89447.87, PnL: $72.98 (1.46%), reason: take_profit
#   long: entry $89523.95, exit $89058.51, PnL: $-32.63 (-0.54%), reason: stop_loss
#   short: entry $90058.79, exit $90527.19, PnL: $-27.11 (-0.54%), reason: stop_loss
#   long: entry $91089.41, exit $92437.26, PnL: $73.08 (1.46%), reason: take_profit
#   long: entry $92755.67, exit $92273.44, PnL: $-32.67 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $63710.57, exit $64653.29, PnL: $70.95 (1.46%), reason: take_profit
#   long: entry $64480.45, exit $64145.21, PnL: $-31.72 (-0.54%), reason: stop_loss
#   short: entry $63932.91, exit $64265.43, PnL: $-26.36 (-0.54%), reason: stop_loss
#   long: entry $64806.58, exit $64469.65, PnL: $-26.28 (-0.54%), reason: stop_loss
#   short: entry $63773.42, exit $62829.38, PnL: $70.88 (1.46%), reason: take_profit
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 175
# Win Rate: 27.43%
# Profit Factor: 0.99
# Sharpe Ratio: 0.13
# Calmar Ratio: -0.04
# Omega Ratio: 1.02
# 📈 Total long return: -38.62
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 190
# Win Rate: 26.32%
# Profit Factor: 0.95
# Sharpe Ratio: -0.22
# Calmar Ratio: -0.18
# Omega Ratio: 0.96
# 📈 Total short return: -182.86
#
#
# 📊 Total statistic:
# Total trades: 365 (175 longs + 190 shorts)
# Sharpe Ratio: -0.07
# Calmar Ratio: -0.11
# Omega Ratio: 0.99
# Max Drawdown: -1090.21 (-10.30%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,778.52
# Total return: -2.21%