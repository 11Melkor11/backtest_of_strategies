import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class FWMAStrategy:
    """FWMA strategy — price crossover with trend filter

    FWMA = Fibonacci-weighted MA — faster but noisier than EMA.
    Signal: price crosses FWMA.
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
        self.fwma_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.price_previous = None
        self.fwma_previous = None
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
        """Precompute FWMA + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # FWMA via pandas_ta
        fwma_result = ta.fwma(close=data['close'], length=self.length)
        if fwma_result is not None and len(fwma_result) > 0:
            self.fwma_series = fwma_result.values
            valid = int(np.sum(~np.isnan(self.fwma_series)))
            print(f"  ✅ FWMA({self.length}): {valid} valid values")
        else:
            print("  ❌ FWMA calculation failed")
            self.fwma_series = np.full(len(data), np.nan)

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
        """Generate signal — price crossover FWMA"""
        self._current_bar = kline_index

        if self.fwma_series is None:
            return None
        if kline_index >= len(self.fwma_series):
            return None

        current_fwma = self.fwma_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_fwma):
            return None

        if self.has_open_position:
            self.price_previous = price
            self.fwma_previous = current_fwma
            return None

        # FILTER 1: Min bars between trades
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # FILTER 2: Cooldown after loss
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if self.price_previous is None or self.fwma_previous is None:
            self.price_previous = price
            self.fwma_previous = current_fwma
            return None

        signal = None

        # Price crossover FWMA
        if self.price_previous <= self.fwma_previous and price > current_fwma:
            signal = 'long'
        elif self.price_previous >= self.fwma_previous and price < current_fwma:
            signal = 'short'

        self.price_previous = price
        self.fwma_previous = current_fwma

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
# All trades: 778
# Win: 202 (25.96%)
# Loss: 576 (74.04%)
# Total profit from win trades: $15706.02
# Total loss from loss trades: $16898.04
# Total PnL: $-1192.02
# Average profit per trade: $77.75
# Average loss per trade: $29.34
# Profit/loss ratio: 2.65
#
# 📋 FIRST 5 TRADES:
#   short: entry $87744.02, exit $88200.38, PnL: $-27.00 (-0.54%), reason: stop_loss
#   long: entry $88139.51, exit $89443.71, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89384.94, exit $88920.23, PnL: $-40.68 (-0.54%), reason: stop_loss
#   long: entry $90016.60, exit $89548.60, PnL: $-27.01 (-0.54%), reason: stop_loss
#   short: entry $89731.33, exit $90198.02, PnL: $-26.95 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64103.71, exit $65052.25, PnL: $63.48 (1.46%), reason: take_profit
#   long: entry $65033.90, exit $64695.79, PnL: $-35.48 (-0.54%), reason: stop_loss
#   long: entry $64899.59, exit $64562.17, PnL: $-23.56 (-0.54%), reason: stop_loss
#   short: entry $64350.06, exit $63397.49, PnL: $63.54 (1.46%), reason: take_profit
#   short: entry $63282.27, exit $62864.09, PnL: $42.13 (0.64%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 390
# Win Rate: 23.85%
# Profit Factor: 0.84
# Sharpe Ratio: -1.45
# Calmar Ratio: -0.82
# Omega Ratio: 0.85
# 📈 Total long return: -1382.60
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 388
# Win Rate: 28.09%
# Profit Factor: 1.02
# Sharpe Ratio: 0.43
# Calmar Ratio: 0.11
# Omega Ratio: 1.05
# 📈 Total short return: 190.58
#
#
# 📊 Total statistic:
# Total trades: 778 (390 longs + 388 shorts)
# Sharpe Ratio: -0.69
# Calmar Ratio: -0.35
# Omega Ratio: 0.95
# Max Drawdown: -1718.28 (-16.78%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,807.98
# Total return: -11.92%