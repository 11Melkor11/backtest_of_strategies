import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class NVIStrategy:
    """NVI strategy — EMA crossover on Negative Volume Index

    NVI tracks "smart money" — changes only when volume decreases.
    - NVI crosses above EMA → LONG (smart money buying)
    - NVI crosses below EMA → SHORT (smart money selling)

    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 length: int = 1,
                 ema_length: int = 255,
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
        self.length = length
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
        """Precompute NVI + EMA + ATR vectorized"""
        print("🔧 Precomputing indicators...")

        nvi_result = ta.nvi(
            close=data['close'],
            volume=data['volume'],
            length=self.length
        )

        if nvi_result is not None and len(nvi_result) > 0:
            self.nvi_series = nvi_result.values
            valid = int(np.sum(~np.isnan(self.nvi_series)))
            print(f"  ✅ NVI({self.length}): {valid} valid values")

            valid_nvi = self.nvi_series[~np.isnan(self.nvi_series)]
            if len(valid_nvi) > 0:
                print(f"📊 NVI stats: min={valid_nvi.min():.2e}, max={valid_nvi.max():.2e}")
        else:
            print("  ❌ NVI calculation failed")
            self.nvi_series = np.full(len(data), np.nan)

        # EMA on NVI
        nvi_pd = pd.Series(self.nvi_series)
        ema_result = ta.ema(nvi_pd, length=self.ema_length)
        self.ema_series = ema_result.values if ema_result is not None else np.full(len(data), np.nan)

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
# All trades: 750
# Win: 209 (27.87%)
# Loss: 541 (72.13%)
# Total profit from win trades: $15837.03
# Total loss from loss trades: $15383.11
# Total PnL: $453.91
# Average profit per trade: $75.78
# Average loss per trade: $28.43
# Profit/loss ratio: 2.66
#
# 📋 FIRST 5 TRADES:
#   short: entry $87600.64, exit $88056.25, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88115.51, exit $89419.36, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89443.34, exit $88978.33, PnL: $-32.54 (-0.54%), reason: stop_loss
#   long: entry $89398.34, exit $88933.56, PnL: $-27.03 (-0.54%), reason: stop_loss
#   long: entry $89978.30, exit $89510.50, PnL: $-26.96 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $63418.16, exit $63747.99, PnL: $-27.90 (-0.54%), reason: stop_loss
#   long: entry $64131.21, exit $65080.16, PnL: $75.20 (1.46%), reason: take_profit
#   long: entry $64801.08, exit $64464.18, PnL: $-33.62 (-0.54%), reason: stop_loss
#   short: entry $64321.97, exit $63369.81, PnL: $75.54 (1.46%), reason: take_profit
#   short: entry $63206.68, exit $62864.09, PnL: $32.64 (0.52%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 365
# Win Rate: 26.58%
# Profit Factor: 0.96
# Sharpe Ratio: -0.17
# Calmar Ratio: -0.41
# Omega Ratio: 0.98
# 📈 Total long return: -284.01
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 385
# Win Rate: 29.09%
# Profit Factor: 1.10
# Sharpe Ratio: 0.85
# Calmar Ratio: 1.05
# Omega Ratio: 1.10
# 📈 Total short return: 737.93
#
#
# 📊 Total statistic:
# Total trades: 750 (365 longs + 385 shorts)
# Sharpe Ratio: 0.50
# Calmar Ratio: 0.32
# Omega Ratio: 1.04
# Max Drawdown: -700.66 (-6.97%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,453.91
# Total return: 4.54%