import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class SMAStrategy:
    """SMA strategy — price crossover simple MA

    SMA = equal-weighted MA. Slowest but most predictable.
    Signal: price crosses SMA.
    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 length: int = 50,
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
        self.sma_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.price_previous = None
        self.sma_previous = None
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
        """Precompute SMA + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        sma_result = ta.sma(close=data['close'], length=self.length)

        if sma_result is not None and len(sma_result) > 0:
            self.sma_series = sma_result.values
            valid = int(np.sum(~np.isnan(self.sma_series)))
            print(f"  ✅ SMA({self.length}): {valid} valid values")
        else:
            print("  ❌ SMA calculation failed")
            self.sma_series = np.full(len(data), np.nan)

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
        """Generate signal — price crossover SMA"""
        self._current_bar = kline_index

        if self.sma_series is None:
            return None
        if kline_index >= len(self.sma_series):
            return None

        current_sma = self.sma_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_sma):
            return None

        if self.has_open_position:
            self.price_previous = price
            self.sma_previous = current_sma
            return None

        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if self.price_previous is None or self.sma_previous is None:
            self.price_previous = price
            self.sma_previous = current_sma
            return None

        signal = None
        if self.price_previous <= self.sma_previous and price > current_sma:
            signal = 'long'
        elif self.price_previous >= self.sma_previous and price < current_sma:
            signal = 'short'

        self.price_previous = price
        self.sma_previous = current_sma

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
# All trades: 712
# Win: 200 (28.09%)
# Loss: 512 (71.91%)
# Total profit from win trades: $15581.26
# Total loss from loss trades: $14991.56
# Total PnL: $589.70
# Average profit per trade: $77.91
# Average loss per trade: $29.28
# Profit/loss ratio: 2.66
#
# 📋 FIRST 5 TRADES:
#   short: entry $87836.12, exit $88292.95, PnL: $-27.00 (-0.54%), reason: stop_loss
#   long: entry $88323.03, exit $89629.95, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89666.97, exit $89200.79, PnL: $-32.54 (-0.54%), reason: stop_loss
#   long: entry $89600.56, exit $90926.38, PnL: $73.08 (1.46%), reason: take_profit
#   long: entry $91067.01, exit $92414.53, PnL: $88.34 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $63766.52, exit $64098.17, PnL: $-28.29 (-0.54%), reason: stop_loss
#   long: entry $64191.82, exit $65141.67, PnL: $76.24 (1.46%), reason: take_profit
#   short: entry $64260.57, exit $63309.33, PnL: $92.20 (1.46%), reason: take_profit
#   short: entry $62645.03, exit $62970.86, PnL: $-34.40 (-0.54%), reason: stop_loss
#   short: entry $62985.60, exit $62864.09, PnL: $9.15 (0.17%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 357
# Win Rate: 26.05%
# Profit Factor: 0.95
# Sharpe Ratio: -0.41
# Calmar Ratio: -0.56
# Omega Ratio: 0.95
# 📈 Total long return: -395.46
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 355
# Win Rate: 30.14%
# Profit Factor: 1.13
# Sharpe Ratio: 1.21
# Calmar Ratio: 1.39
# Omega Ratio: 1.16
# 📈 Total short return: 985.16
#
#
# 📊 Total statistic:
# Total trades: 712 (357 longs + 355 shorts)
# Sharpe Ratio: 0.59
# Calmar Ratio: 0.42
# Omega Ratio: 1.05
# Max Drawdown: -740.64 (-7.05%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,589.70
# Total return: 5.90%