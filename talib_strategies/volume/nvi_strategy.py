import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class NVIStrategy:
    """NVI (Negative Volume Index) strategy using TA-Lib

    NVI = cumulative index that changes only when volume decreases.
    Tracks "smart money" activity in quiet periods.

    Signal: NVI vs EMA crossover.
    - NVI > EMA → smart money buying → LONG
    - NVI < EMA → smart money selling → SHORT
    """

    def __init__(self,
                 ema_length: int = 100,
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
        self.ema_length = ema_length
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
        self.nvi_series = None
        self.ema_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.nvi_previous = None
        self.ema_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute NVI + EMA + ATR using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        volume = data['volume'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        # NVI
        nvi_result = talib.NVI(close, volume)

        if nvi_result is not None:
            self.nvi_series = nvi_result
            valid = int(np.sum(~np.isnan(self.nvi_series)))
            print(f"  ✅ NVI: {valid} valid values")

            valid_nvi = self.nvi_series[~np.isnan(self.nvi_series)]
            if len(valid_nvi) > 0:
                print(f"📊 NVI stats: min={valid_nvi.min():.2f}, max={valid_nvi.max():.2f}, "
                      f"mean={valid_nvi.mean():.2f}")
        else:
            print("  ❌ NVI calculation failed")
            self.nvi_series = np.full(len(data), np.nan)

        # EMA of NVI
        ema_result = talib.EMA(self.nvi_series, timeperiod=self.ema_length)
        self.ema_series = ema_result if ema_result is not None else np.full(len(data), np.nan)

        # ATR (on price)
        atr_result = talib.ATR(high, low, close, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA (on price)
        if self.use_trend_filter:
            ema_trend = talib.EMA(close, timeperiod=self.trend_ema_period)
            self.trend_ema_series = ema_trend if ema_trend is not None else np.full(len(data), np.nan)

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
        """Generate signal — NVI vs EMA crossover"""
        if self.nvi_series is None or self.ema_series is None:
            return None
        if kline_index >= len(self.nvi_series):
            return None

        current_nvi = self.nvi_series[kline_index]
        current_ema = self.ema_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_nvi) or pd.isna(current_ema):
            return None

        if self.has_open_position:
            self.nvi_previous = current_nvi
            self.ema_previous = current_ema
            return None

        if self.nvi_previous is None or self.ema_previous is None:
            self.nvi_previous = current_nvi
            self.ema_previous = current_ema
            return None

        signal = None

        # NVI crosses above EMA → LONG
        if self.nvi_previous <= self.ema_previous and current_nvi > current_ema:
            signal = 'long'
        # NVI crosses below EMA → SHORT
        elif self.nvi_previous >= self.ema_previous and current_nvi < current_ema:
            signal = 'short'

        self.nvi_previous = current_nvi
        self.ema_previous = current_ema

        if signal is None:
            return None

        # Trend filter
        if self.use_trend_filter and self.trend_ema_series is not None:
            current_trend_ema = self.trend_ema_series[kline_index]
            if not np.isnan(current_trend_ema):
                if signal == 'long' and price < current_trend_ema:
                    return None
                if signal == 'short' and price > current_trend_ema:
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
# All trades: 956
# Win: 243 (25.42%)
# Loss: 713 (74.58%)
# Total profit from win trades: $17116.63
# Total loss from loss trades: $18663.67
# Total PnL: $-1547.04
# Average profit per trade: $70.44
# Average loss per trade: $26.18
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   long: entry $87896.39, exit $89196.99, PnL: $72.98 (1.46%), reason: take_profit
#   long: entry $89165.52, exit $88701.95, PnL: $-32.63 (-0.54%), reason: stop_loss
#   long: entry $89398.34, exit $88933.56, PnL: $-27.10 (-0.54%), reason: stop_loss
#   long: entry $89566.16, exit $90891.47, PnL: $73.08 (1.46%), reason: take_profit
#   long: entry $91379.04, exit $90903.96, PnL: $-32.67 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64249.62, exit $63915.59, PnL: $-22.54 (-0.54%), reason: stop_loss
#   long: entry $64077.11, exit $65025.26, PnL: $60.77 (1.46%), reason: take_profit
#   long: entry $64843.38, exit $64506.27, PnL: $-27.17 (-0.54%), reason: stop_loss
#   short: entry $64260.57, exit $63309.33, PnL: $61.04 (1.46%), reason: take_profit
#   short: entry $63282.27, exit $62864.09, PnL: $32.38 (0.64%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 468
# Win Rate: 23.29%
# Profit Factor: 0.82
# Sharpe Ratio: -1.87
# Calmar Ratio: -0.75
# Omega Ratio: 0.82
# 📈 Total long return: -1678.88
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 488
# Win Rate: 27.46%
# Profit Factor: 1.01
# Sharpe Ratio: 0.20
# Calmar Ratio: 0.06
# Omega Ratio: 1.02
# 📈 Total short return: 131.85
#
#
# 📊 Total statistic:
# Total trades: 956 (468 longs + 488 shorts)
# Sharpe Ratio: -1.13
# Calmar Ratio: -0.35
# Omega Ratio: 0.92
# Max Drawdown: -2315.49 (-22.21%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,452.96
# Total return: -15.47%