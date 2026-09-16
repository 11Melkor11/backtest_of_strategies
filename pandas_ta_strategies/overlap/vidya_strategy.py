import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class VIDYAStrategy:
    """VIDYA strategy — price crossover Variable Index Dynamic Average

    VIDYA = adaptive MA using CMO as volatility index.
    - Fast in trends (high CMO)
    - Slow in ranges (low CMO)

    Signal: price crosses VIDYA.
    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 length: int = 14,
                 drift: int = 1,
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
        self.drift = drift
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
        self.vidya_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.price_previous = None
        self.vidya_previous = None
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
        """Precompute VIDYA + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        vidya_result = ta.vidya(
            close=data['close'],
            length=self.length,
            drift=self.drift,
            mamode=self.mamode
        )

        if vidya_result is not None and len(vidya_result) > 0:
            self.vidya_series = vidya_result.values
            valid = int(np.sum(~np.isnan(self.vidya_series)))
            print(f"  ✅ VIDYA({self.length}, {self.mamode}): {valid} valid values")
        else:
            print("  ❌ VIDYA calculation failed")
            self.vidya_series = np.full(len(data), np.nan)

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
        """Generate signal — price crossover VIDYA"""
        self._current_bar = kline_index

        if self.vidya_series is None:
            return None
        if kline_index >= len(self.vidya_series):
            return None

        current_vidya = self.vidya_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_vidya):
            return None

        if self.has_open_position:
            self.price_previous = price
            self.vidya_previous = current_vidya
            return None

        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if self.price_previous is None or self.vidya_previous is None:
            self.price_previous = price
            self.vidya_previous = current_vidya
            return None

        signal = None
        if self.price_previous <= self.vidya_previous and price > current_vidya:
            signal = 'long'
        elif self.price_previous >= self.vidya_previous and price < current_vidya:
            signal = 'short'

        self.price_previous = price
        self.vidya_previous = current_vidya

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
# All trades: 710
# Win: 196 (27.61%)
# Loss: 514 (72.39%)
# Total profit from win trades: $14743.72
# Total loss from loss trades: $14432.09
# Total PnL: $311.63
# Average profit per trade: $75.22
# Average loss per trade: $28.08
# Profit/loss ratio: 2.68
#
# 📋 FIRST 5 TRADES:
#   short: entry $87842.61, exit $88299.49, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88147.11, exit $89451.42, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89666.97, exit $89200.79, PnL: $-32.54 (-0.54%), reason: stop_loss
#   long: entry $89600.56, exit $90926.38, PnL: $73.08 (1.46%), reason: take_profit
#   long: entry $91164.72, exit $92513.68, PnL: $88.34 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $64103.71, exit $65052.25, PnL: $74.59 (1.46%), reason: take_profit
#   long: entry $64773.28, exit $64436.53, PnL: $-33.35 (-0.54%), reason: stop_loss
#   short: entry $64317.47, exit $63365.38, PnL: $74.92 (1.46%), reason: take_profit
#   short: entry $62625.34, exit $62951.05, PnL: $-33.50 (-0.54%), reason: stop_loss
#   short: entry $62988.70, exit $62864.09, PnL: $9.16 (0.18%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 357
# Win Rate: 26.61%
# Profit Factor: 0.98
# Sharpe Ratio: -0.17
# Calmar Ratio: -0.12
# Omega Ratio: 0.98
# 📈 Total long return: -126.46
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 353
# Win Rate: 28.61%
# Profit Factor: 1.06
# Sharpe Ratio: 0.59
# Calmar Ratio: 0.42
# Omega Ratio: 1.07
# 📈 Total short return: 438.09
#
#
# 📊 Total statistic:
# Total trades: 710 (357 longs + 353 shorts)
# Sharpe Ratio: 0.30
# Calmar Ratio: 0.15
# Omega Ratio: 1.03
# Max Drawdown: -1072.55 (-10.44%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,311.63
# Total return: 3.12%