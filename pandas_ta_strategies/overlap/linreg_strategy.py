import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class LINREGStrategy:
    """LINREG strategy — price crossover linear regression

    Linear Regression = line of best fit over N bars.
    Less lag than EMA, smoother than price.

    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 length: int = 50,
                 tsf: bool = True,  # Time Series Forecast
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
        self.tsf = tsf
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
        self.linreg_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.price_previous = None
        self.linreg_previous = None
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
        """Precompute LINREG + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        linreg_result = ta.linreg(
            close=data['close'],
            length=self.length,
            tsf=self.tsf
        )

        if linreg_result is not None and len(linreg_result) > 0:
            self.linreg_series = linreg_result.values
            valid = int(np.sum(~np.isnan(self.linreg_series)))
            print(f"  ✅ LINREG({self.length}): {valid} valid values")
        else:
            print("  ❌ LINREG calculation failed")
            self.linreg_series = np.full(len(data), np.nan)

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
        """Generate signal — price crossover LINREG"""
        self._current_bar = kline_index

        if self.linreg_series is None:
            return None
        if kline_index >= len(self.linreg_series):
            return None

        current_linreg = self.linreg_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_linreg):
            return None

        if self.has_open_position:
            self.price_previous = price
            self.linreg_previous = current_linreg
            return None

        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if self.price_previous is None or self.linreg_previous is None:
            self.price_previous = price
            self.linreg_previous = current_linreg
            return None

        signal = None
        if self.price_previous <= self.linreg_previous and price > current_linreg:
            signal = 'long'
        elif self.price_previous >= self.linreg_previous and price < current_linreg:
            signal = 'short'

        self.price_previous = price
        self.linreg_previous = current_linreg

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
# All trades: 747
# Win: 194 (25.97%)
# Loss: 553 (74.03%)
# Total profit from win trades: $14059.92
# Total loss from loss trades: $14976.88
# Total PnL: $-916.96
# Average profit per trade: $72.47
# Average loss per trade: $27.08
# Profit/loss ratio: 2.68
#
# 📋 FIRST 5 TRADES:
#   short: entry $87903.11, exit $88360.30, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88334.13, exit $89641.21, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89730.37, exit $89263.86, PnL: $-32.54 (-0.54%), reason: stop_loss
#   long: entry $89600.56, exit $90926.38, PnL: $73.08 (1.46%), reason: take_profit
#   long: entry $91264.53, exit $92614.97, PnL: $88.34 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $63603.94, exit $63934.74, PnL: $-24.20 (-0.54%), reason: stop_loss
#   short: entry $63593.34, exit $63924.09, PnL: $-24.13 (-0.54%), reason: stop_loss
#   long: entry $64174.62, exit $65124.21, PnL: $65.04 (1.46%), reason: take_profit
#   short: entry $64273.17, exit $63321.74, PnL: $78.65 (1.46%), reason: take_profit
#   short: entry $63203.68, exit $62864.09, PnL: $28.10 (0.52%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 375
# Win Rate: 24.53%
# Profit Factor: 0.86
# Sharpe Ratio: -1.10
# Calmar Ratio: -0.78
# Omega Ratio: 0.88
# 📈 Total long return: -1066.73
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 372
# Win Rate: 27.42%
# Profit Factor: 1.02
# Sharpe Ratio: 0.12
# Calmar Ratio: 0.11
# Omega Ratio: 1.01
# 📈 Total short return: 149.77
#
#
# 📊 Total statistic:
# Total trades: 747 (375 longs + 372 shorts)
# Sharpe Ratio: -0.68
# Calmar Ratio: -0.33
# Omega Ratio: 0.95
# Max Drawdown: -1398.83 (-13.64%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,083.04
# Total return: -9.17%