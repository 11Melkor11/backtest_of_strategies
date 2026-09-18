import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class PVOLStrategy:
    """PVOL strategy — percentile-based Price-Volume

    PVOL = close × volume — money turnover per bar.
    - PVOL <= p5 → extreme low turnover → LONG (mean reversion)
    - PVOL >= p95 → extreme high turnover → SHORT (mean reversion)

    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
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

        self.pvol_series = None
        self.trend_ema_series = None
        self.atr_series = None

        self.pvol_history = deque(maxlen=lookback_bars)

        self.has_open_position = False
        self.current_capital = None

        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute PVOL + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        pvol_result = ta.pvol(
            close=data['close'],
            volume=data['volume'],
            signed=False  # unsigned = raw money turnover
        )

        if pvol_result is not None and len(pvol_result) > 0:
            self.pvol_series = pvol_result.values
            valid = int(np.sum(~np.isnan(self.pvol_series)))
            print(f"  ✅ PVOL: {valid} valid values")

            valid_pvol = self.pvol_series[~np.isnan(self.pvol_series)]
            if len(valid_pvol) > 0:
                print(f"📊 PVOL stats: min={valid_pvol.min():.2e}, max={valid_pvol.max():.2e}, "
                      f"mean={valid_pvol.mean():.2e}")
        else:
            print("  ❌ PVOL calculation failed")
            self.pvol_series = np.full(len(data), np.nan)

        atr_result = ta.atr(high=data['high'], low=data['low'], close=data['close'],
                            length=self.atr_period)
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        if self.use_trend_filter:
            ema_result = ta.ema(close=data['close'], length=self.trend_ema_period)
            self.trend_ema_series = ema_result.values if ema_result is not None else np.full(len(data), np.nan)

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
        if self.pvol_series is None:
            return None
        if kline_index >= len(self.pvol_series):
            return None

        current_pvol = self.pvol_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_pvol):
            return None

        self.pvol_history.append(current_pvol)

        if self.has_open_position:
            return None

        if len(self.pvol_history) < self.lookback_bars:
            return None

        pvol_array = np.array(self.pvol_history)
        buy_threshold = float(np.percentile(pvol_array, self.buy_percentile))
        sell_threshold = float(np.percentile(pvol_array, self.sell_percentile))

        signal = None
        if current_pvol <= buy_threshold:
            signal = 'long'
        elif current_pvol >= sell_threshold:
            signal = 'short'

        if signal is None:
            return None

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
# All trades: 1031
# Win: 264 (25.61%)
# Loss: 767 (74.39%)
# Total profit from win trades: $18551.37
# Total loss from loss trades: $20007.34
# Total PnL: $-1455.97
# Average profit per trade: $70.27
# Average loss per trade: $26.09
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   short: entry $87556.74, exit $88012.13, PnL: $-27.01 (-0.54%), reason: stop_loss
#   short: entry $87857.51, exit $88314.46, PnL: $-26.93 (-0.54%), reason: stop_loss
#   long: entry $88131.71, exit $89435.80, PnL: $72.59 (1.46%), reason: take_profit
#   short: entry $89331.87, exit $89796.48, PnL: $-32.47 (-0.54%), reason: stop_loss
#   short: entry $89304.37, exit $89768.85, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64872.39, exit $64535.12, PnL: $-22.85 (-0.54%), reason: stop_loss
#   short: entry $64526.05, exit $63570.87, PnL: $61.63 (1.46%), reason: take_profit
#   short: entry $63553.54, exit $62612.76, PnL: $74.49 (1.46%), reason: take_profit
#   short: entry $62554.64, exit $62879.99, PnL: $-27.79 (-0.54%), reason: stop_loss
#   long: entry $62909.79, exit $62851.51, PnL: $-4.81 (-0.11%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 375
# Win Rate: 23.73%
# Profit Factor: 0.85
# Sharpe Ratio: -1.46
# Calmar Ratio: -0.57
# Omega Ratio: 0.84
# 📈 Total long return: -1092.99
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 656
# Win Rate: 26.68%
# Profit Factor: 0.97
# Sharpe Ratio: -0.21
# Calmar Ratio: -0.19
# Omega Ratio: 0.98
# 📈 Total short return: -362.98
#
#
# 📊 Total statistic:
# Total trades: 1031 (375 longs + 656 shorts)
# Sharpe Ratio: -1.02
# Calmar Ratio: -0.38
# Omega Ratio: 0.93
# Max Drawdown: -1920.68 (-19.08%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,544.03
# Total return: -14.56%