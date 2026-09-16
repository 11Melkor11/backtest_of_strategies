import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class ZLMAStrategy:
    """ZLMA strategy — price crossover Zero Lag MA

    ZLMA = 2×EMA1 - EMA2 (similar to DEMA).
    Attempts to remove lag from moving average.

    Signal: price crosses ZLMA.
    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 length: int = 50,
                 mamode: str = "ema",
                 use_trend_filter: bool = True,
                 trend_ema_period: int = 200,
                 min_bars_between: int = 60,
                 cooldown_after_loss: int = 120,
                 atr_period: int = 14,
                 sl_atr_mult: float = 1.0,  # RR 1:3
                 tp_atr_mult: float = 3.0,  # RR 1:3
                 min_sl_pct: float = 0.005,
                 min_tp_pct: float = 0.015,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.60,
                 max_capital_multiple: float = 2.0,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True,
                 initial_capital: float = 10000):
        """Strategy initialization"""
        self.length = length
        self.mamode = mamode
        self.use_trend_filter = use_trend_filter
        self.trend_ema_period = trend_ema_period
        self.min_bars_between = min_bars_between
        self.cooldown_after_loss = cooldown_after_loss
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
        self.zlma_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.price_previous = None
        self.zlma_previous = None
        self.has_open_position = False
        self.current_capital = None
        self.last_trade_bar = -999999
        self.last_close_bar = -999999
        self._current_bar = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute ZLMA + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        zlma_result = ta.zlma(
            close=data['close'],
            length=self.length,
            mamode=self.mamode
        )

        if zlma_result is not None and len(zlma_result) > 0:
            self.zlma_series = zlma_result.values
            valid = int(np.sum(~np.isnan(self.zlma_series)))
            print(f"  ✅ ZLMA({self.length}, {self.mamode}): {valid} valid values")
        else:
            print("  ❌ ZLMA calculation failed")
            self.zlma_series = np.full(len(data), np.nan)

        atr_result = ta.atr(high=data['high'], low=data['low'], close=data['close'],
                            length=self.atr_period)
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        if self.use_trend_filter:
            ema_result = ta.ema(close=data['close'], length=self.trend_ema_period)
            self.trend_ema_series = ema_result.values if ema_result is not None else np.full(len(data), np.nan)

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
        self.last_close_bar = self._current_bar
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — price crossover ZLMA"""
        self._current_bar = kline_index

        if self.zlma_series is None:
            return None
        if kline_index >= len(self.zlma_series):
            return None

        current_zlma = self.zlma_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_zlma):
            return None

        if self.has_open_position:
            self.price_previous = price
            self.zlma_previous = current_zlma
            return None

        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if self.price_previous is None or self.zlma_previous is None:
            self.price_previous = price
            self.zlma_previous = current_zlma
            return None

        signal = None
        if self.price_previous <= self.zlma_previous and price > current_zlma:
            signal = 'long'
        elif self.price_previous >= self.zlma_previous and price < current_zlma:
            signal = 'short'

        self.price_previous = price
        self.zlma_previous = current_zlma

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
        self.last_trade_bar = kline_index
        return position



# 🔍 TRADES DEBUG:
# All trades: 753
# Win: 200 (26.56%)
# Loss: 553 (73.44%)
# Total profit from win trades: $14995.22
# Total loss from loss trades: $15637.36
# Total PnL: $-642.14
# Average profit per trade: $74.98
# Average loss per trade: $28.28
# Profit/loss ratio: 2.65
#
# 📋 FIRST 5 TRADES:
#   short: entry $87749.72, exit $88206.11, PnL: $-27.00 (-0.54%), reason: stop_loss
#   long: entry $88365.14, exit $89672.67, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89852.48, exit $89385.34, PnL: $-32.54 (-0.54%), reason: stop_loss
#   long: entry $89524.25, exit $89058.81, PnL: $-27.03 (-0.54%), reason: stop_loss
#   long: entry $89962.30, exit $89494.58, PnL: $-26.96 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64090.21, exit $65038.56, PnL: $67.50 (1.46%), reason: take_profit
#   long: entry $65026.50, exit $64688.43, PnL: $-30.18 (-0.54%), reason: stop_loss
#   long: entry $64874.09, exit $64536.81, PnL: $-25.07 (-0.54%), reason: stop_loss
#   short: entry $64326.57, exit $63374.34, PnL: $67.62 (1.46%), reason: take_profit
#   short: entry $63203.68, exit $62864.09, PnL: $28.96 (0.52%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 388
# Win Rate: 23.71%
# Profit Factor: 0.83
# Sharpe Ratio: -1.52
# Calmar Ratio: -1.09
# Omega Ratio: 0.84
# 📈 Total long return: -1402.69
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 365
# Win Rate: 29.59%
# Profit Factor: 1.10
# Sharpe Ratio: 1.03
# Calmar Ratio: 0.59
# Omega Ratio: 1.13
# 📈 Total short return: 760.55
#
#
# 📊 Total statistic:
# Total trades: 753 (388 longs + 365 shorts)
# Sharpe Ratio: -0.31
# Calmar Ratio: -0.25
# Omega Ratio: 0.97
# Max Drawdown: -1348.16 (-12.86%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,357.86
# Total return: -6.42%