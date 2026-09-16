import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class HMAStrategy:
    """HMA strategy — price crossover with trend filter

    HMA = Hull Moving Average — minimal lag + high smoothness.
    Signal: price crosses HMA.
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
                 max_position_size_pct: float = 0.95,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True):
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
        self.pyramid_multiplier = pyramid_multiplier
        self.reset_after_loss = reset_after_loss

        # Precomputed arrays
        self.hma_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.price_previous = None
        self.hma_previous = None
        self.has_open_position = False
        self.current_capital = None
        self.trades_count = 0
        self.last_trade_bar = -999999
        self.last_close_bar = -999999
        self._current_bar = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute HMA + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # HMA via pandas_ta
        hma_result = ta.hma(close=data['close'], length=self.length)
        if hma_result is not None and len(hma_result) > 0:
            self.hma_series = hma_result.values
            valid = int(np.sum(~np.isnan(self.hma_series)))
            print(f"  ✅ HMA({self.length}): {valid} valid values")
        else:
            print("  ❌ HMA calculation failed")
            self.hma_series = np.full(len(data), np.nan)

        # ATR
        atr_result = ta.atr(
            high=data['high'], low=data['low'], close=data['close'],
            length=self.atr_period
        )
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA200
        if self.use_trend_filter:
            trend_result = ta.ema(close=data['close'], length=self.trend_ema_period)
            self.trend_ema_series = trend_result.values if trend_result is not None else np.full(len(data), np.nan)

        print(f"✅ Precomputed {len(data)} bars")

    def calculate_position_size(self, current_capital: float, price: float) -> float:
        """Anti-martingale sizing"""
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
        return current_capital * self.current_position_pct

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
        """Generate signal — price crossover HMA"""
        self._current_bar = kline_index

        if self.hma_series is None:
            return None
        if kline_index >= len(self.hma_series):
            return None

        current_hma = self.hma_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_hma):
            return None

        if self.has_open_position:
            self.price_previous = price
            self.hma_previous = current_hma
            return None

        # FILTER 1: Min bars between trades
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # FILTER 2: Cooldown after loss
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if self.price_previous is None or self.hma_previous is None:
            self.price_previous = price
            self.hma_previous = current_hma
            return None

        signal = None

        # Price crossover HMA
        if self.price_previous <= self.hma_previous and price > current_hma:
            signal = 'long'
        elif self.price_previous >= self.hma_previous and price < current_hma:
            signal = 'short'

        self.price_previous = price
        self.hma_previous = current_hma

        if signal is None:
            return None

        # FILTER 3: Trend filter (EMA200)
        if self.use_trend_filter and self.trend_ema_series is not None:
            current_trend = self.trend_ema_series[kline_index]
            if not np.isnan(current_trend):
                if signal == 'long' and price < current_trend:
                    return None
                if signal == 'short' and price > current_trend:
                    return None

        # Build position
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
        self.trades_count += 1
        self.last_trade_bar = kline_index
        return position


# 🔍 TRADES DEBUG:
# All trades: 786
# Win: 205 (26.08%)
# Loss: 581 (73.92%)
# Total profit from win trades: $16063.26
# Total loss from loss trades: $17031.23
# Total PnL: $-967.98
# Average profit per trade: $78.36
# Average loss per trade: $29.31
# Profit/loss ratio: 2.67
#
# 📋 FIRST 5 TRADES:
#   short: entry $87903.11, exit $88360.30, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88339.43, exit $89646.59, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89822.28, exit $89355.29, PnL: $-40.68 (-0.54%), reason: stop_loss
#   long: entry $89452.04, exit $88986.98, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $90013.70, exit $89545.72, PnL: $-26.94 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $63806.68, exit $63474.95, PnL: $-23.95 (-0.54%), reason: stop_loss
#   long: entry $63962.60, exit $63630.06, PnL: $-23.89 (-0.54%), reason: stop_loss
#   long: entry $64210.12, exit $65160.24, PnL: $64.41 (1.46%), reason: take_profit
#   short: entry $64509.05, exit $63554.12, PnL: $97.37 (1.46%), reason: take_profit
#   short: entry $63206.68, exit $62864.09, PnL: $44.57 (0.52%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 411
# Win Rate: 23.60%
# Profit Factor: 0.83
# Sharpe Ratio: -1.61
# Calmar Ratio: -0.94
# Omega Ratio: 0.84
# 📈 Total long return: -1502.92
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 375
# Win Rate: 28.80%
# Profit Factor: 1.07
# Sharpe Ratio: 0.71
# Calmar Ratio: 0.34
# Omega Ratio: 1.09
# 📈 Total short return: 534.94
#
#
# 📊 Total statistic:
# Total trades: 786 (411 longs + 375 shorts)
# Sharpe Ratio: -0.62
# Calmar Ratio: -0.30
# Omega Ratio: 0.95
# Max Drawdown: -1623.59 (-15.87%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,032.02
# Total return: -9.68%