import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class PVTStrategy:
    """PVT strategy — EMA crossover on Price Volume Trend

    PVT = cumulative(%Δclose × volume) — volume-weighted price trend.
    - PVT crosses above its EMA → LONG
    - PVT crosses below its EMA → SHORT

    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 fast_length: int = 10,
                 slow_length: int = 30,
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
        self.fast_length = fast_length
        self.slow_length = slow_length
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

        self.pvt_series = None
        self.fast_ema_series = None
        self.slow_ema_series = None
        self.trend_ema_series = None
        self.atr_series = None

        self.fast_previous = None
        self.slow_previous = None
        self.has_open_position = False
        self.current_capital = None

        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute PVT + EMAs + ATR vectorized"""
        print("🔧 Precomputing indicators...")

        pvt_result = ta.pvt(
            close=data['close'],
            volume=data['volume']
        )

        if pvt_result is not None and len(pvt_result) > 0:
            # Handle Series or DataFrame
            if hasattr(pvt_result, 'columns'):
                cols = pvt_result.columns.tolist()
                print(f"  📋 PVT columns: {cols}")
                self.pvt_series = pvt_result.iloc[:, 0].values
            else:
                self.pvt_series = pvt_result.values

            valid = int(np.sum(~np.isnan(self.pvt_series)))
            print(f"  ✅ PVT: {valid} valid values")

            valid_pvt = self.pvt_series[~np.isnan(self.pvt_series)]
            if len(valid_pvt) > 0:
                print(f"📊 PVT stats: min={valid_pvt.min():.2e}, max={valid_pvt.max():.2e}, "
                      f"mean={valid_pvt.mean():.2e}")
        else:
            print("  ❌ PVT calculation failed")
            self.pvt_series = np.full(len(data), np.nan)

        # Fast EMA
        pvt_pd = pd.Series(self.pvt_series)
        fast_ema = ta.ema(pvt_pd, length=self.fast_length)
        self.fast_ema_series = fast_ema.values if fast_ema is not None else np.full(len(data), np.nan)

        # Slow EMA
        slow_ema = ta.ema(pvt_pd, length=self.slow_length)
        self.slow_ema_series = slow_ema.values if slow_ema is not None else np.full(len(data), np.nan)

        # ATR
        atr_result = ta.atr(high=data['high'], low=data['low'], close=data['close'],
                            length=self.atr_period)
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA200
        if self.use_trend_filter:
            trend_ema = ta.ema(close=data['close'], length=self.trend_ema_period)
            self.trend_ema_series = trend_ema.values if trend_ema is not None else np.full(len(data), np.nan)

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
        if self.fast_ema_series is None or self.slow_ema_series is None:
            return None
        if kline_index >= len(self.fast_ema_series):
            return None

        current_fast = self.fast_ema_series[kline_index]
        current_slow = self.slow_ema_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_fast) or pd.isna(current_slow):
            return None

        if self.has_open_position:
            self.fast_previous = current_fast
            self.slow_previous = current_slow
            return None

        if self.fast_previous is None or self.slow_previous is None:
            self.fast_previous = current_fast
            self.slow_previous = current_slow
            return None

        signal = None

        if self.fast_previous <= self.slow_previous and current_fast > current_slow:
            signal = 'long'
        elif self.fast_previous >= self.slow_previous and current_fast < current_slow:
            signal = 'short'

        self.fast_previous = current_fast
        self.slow_previous = current_slow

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
# All trades: 789
# Win: 199 (25.22%)
# Loss: 590 (74.78%)
# Total profit from win trades: $14718.86
# Total loss from loss trades: $16134.06
# Total PnL: $-1415.20
# Average profit per trade: $73.96
# Average loss per trade: $27.35
# Profit/loss ratio: 2.70
#
# 📋 FIRST 5 TRADES:
#   short: entry $87848.01, exit $88304.91, PnL: $-27.00 (-0.54%), reason: stop_loss
#   long: entry $88163.92, exit $89468.48, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89534.95, exit $89069.46, PnL: $-32.54 (-0.54%), reason: stop_loss
#   long: entry $89339.03, exit $88874.56, PnL: $-27.03 (-0.54%), reason: stop_loss
#   long: entry $89462.45, exit $90786.22, PnL: $72.88 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $64579.64, exit $63623.67, PnL: $62.22 (1.46%), reason: take_profit
#   short: entry $63641.04, exit $63972.04, PnL: $-27.82 (-0.54%), reason: stop_loss
#   short: entry $63675.53, exit $62732.94, PnL: $62.47 (1.46%), reason: take_profit
#   short: entry $62786.92, exit $63113.48, PnL: $-27.93 (-0.54%), reason: stop_loss
#   short: entry $62798.12, exit $62864.09, PnL: $-5.37 (-0.13%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 408
# Win Rate: 23.53%
# Profit Factor: 0.84
# Sharpe Ratio: -1.65
# Calmar Ratio: -0.79
# Omega Ratio: 0.83
# 📈 Total long return: -1398.95
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 381
# Win Rate: 27.03%
# Profit Factor: 1.00
# Sharpe Ratio: 0.04
# Calmar Ratio: -0.01
# Omega Ratio: 1.00
# 📈 Total short return: -16.25
#
#
# 📊 Total statistic:
# Total trades: 789 (408 longs + 381 shorts)
# Sharpe Ratio: -1.13
# Calmar Ratio: -0.40
# Omega Ratio: 0.91
# Max Drawdown: -1803.16 (-17.52%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,584.80
# Total return: -14.15%