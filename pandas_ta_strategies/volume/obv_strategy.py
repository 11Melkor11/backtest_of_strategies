import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class OBVStrategy:
    """OBV strategy — EMA crossover on On-Balance Volume

    OBV = cumulative ±volume based on close direction.
    - OBV crosses above its EMA → LONG (accumulation)
    - OBV crosses below its EMA → SHORT (distribution)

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

        # Precomputed arrays
        self.obv_series = None
        self.fast_ema_series = None
        self.slow_ema_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.fast_previous = None
        self.slow_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute OBV + EMAs + ATR vectorized"""
        print("🔧 Precomputing indicators...")

        obv_result = ta.obv(
            close=data['close'],
            volume=data['volume']
        )

        if obv_result is not None and len(obv_result) > 0:
            self.obv_series = obv_result.values
            valid = int(np.sum(~np.isnan(self.obv_series)))
            print(f"  ✅ OBV: {valid} valid values")

            valid_obv = self.obv_series[~np.isnan(self.obv_series)]
            if len(valid_obv) > 0:
                print(f"📊 OBV stats: min={valid_obv.min():.2e}, max={valid_obv.max():.2e}")
        else:
            print("  ❌ OBV calculation failed")
            self.obv_series = np.full(len(data), np.nan)

        # Fast EMA of OBV
        obv_pd = pd.Series(self.obv_series)
        fast_ema = ta.ema(obv_pd, length=self.fast_length)
        self.fast_ema_series = fast_ema.values if fast_ema is not None else np.full(len(data), np.nan)

        # Slow EMA of OBV
        slow_ema = ta.ema(obv_pd, length=self.slow_length)
        self.slow_ema_series = slow_ema.values if slow_ema is not None else np.full(len(data), np.nan)

        # ATR (on price)
        atr_result = ta.atr(high=data['high'], low=data['low'], close=data['close'],
                            length=self.atr_period)
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA200 (on price)
        if self.use_trend_filter:
            trend_ema = ta.ema(close=data['close'], length=self.trend_ema_period)
            self.trend_ema_series = trend_ema.values if trend_ema is not None else np.full(len(data), np.nan)

        print(f"✅ Precomputed {len(data)} bars")

    def calculate_position_size(self, current_capital: float, price: float) -> float:
        """Anti-martingale + position cap"""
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
        """ATR-based TP (RR 1:3)"""
        if atr is not None and atr > 0 and not np.isnan(atr):
            tp_distance = atr * self.tp_atr_mult
            tp_pct = tp_distance / price
            if tp_pct < self.min_tp_pct:
                tp_distance = price * self.min_tp_pct
            return round(price + tp_distance, 2) if signal == 'long' else round(price - tp_distance, 2)
        return round(price * 1.015, 2) if signal == 'long' else round(price * 0.985, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        """ATR-based SL (RR 1:3)"""
        if atr is not None and atr > 0 and not np.isnan(atr):
            sl_distance = atr * self.sl_atr_mult
            sl_pct = sl_distance / price
            if sl_pct < self.min_sl_pct:
                sl_distance = price * self.min_sl_pct
            return round(price - sl_distance, 2) if signal == 'long' else round(price + sl_distance, 2)
        return round(price * 0.995, 2) if signal == 'long' else round(price * 1.005, 2)

    def on_position_closed(self, pnl: float = None):
        """Called when position closed"""
        self.has_open_position = False
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — OBV fast/slow EMA crossover"""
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

        # Fast EMA crosses slow EMA up → LONG
        if self.fast_previous <= self.slow_previous and current_fast > current_slow:
            signal = 'long'
        # Fast EMA crosses slow EMA down → SHORT
        elif self.fast_previous >= self.slow_previous and current_fast < current_slow:
            signal = 'short'

        self.fast_previous = current_fast
        self.slow_previous = current_slow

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
# All trades: 849
# Win: 219 (25.80%)
# Loss: 630 (74.20%)
# Total profit from win trades: $15787.67
# Total loss from loss trades: $16878.51
# Total PnL: $-1090.84
# Average profit per trade: $72.09
# Average loss per trade: $26.79
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   short: entry $87680.43, exit $88136.46, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88123.21, exit $89427.18, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89508.65, exit $89043.29, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $89057.39, exit $89520.58, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $89677.97, exit $89211.74, PnL: $-26.96 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $63949.99, exit $63617.52, PnL: $-23.77 (-0.54%), reason: stop_loss
#   long: entry $63843.88, exit $64788.58, PnL: $64.10 (1.46%), reason: take_profit
#   long: entry $64889.29, exit $64551.93, PnL: $-28.66 (-0.54%), reason: stop_loss
#   short: entry $64185.78, exit $63235.64, PnL: $64.39 (1.46%), reason: take_profit
#   short: entry $63185.68, exit $62864.09, PnL: $26.06 (0.49%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 427
# Win Rate: 23.89%
# Profit Factor: 0.84
# Sharpe Ratio: -1.50
# Calmar Ratio: -1.05
# Omega Ratio: 0.85
# 📈 Total long return: -1394.42
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 422
# Win Rate: 27.73%
# Profit Factor: 1.04
# Sharpe Ratio: 0.27
# Calmar Ratio: 0.23
# Omega Ratio: 1.03
# 📈 Total short return: 303.58
#
#
# 📊 Total statistic:
# Total trades: 849 (427 longs + 422 shorts)
# Sharpe Ratio: -0.84
# Calmar Ratio: -0.41
# Omega Ratio: 0.94
# Max Drawdown: -1339.89 (-13.24%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,909.16
# Total return: -10.91%