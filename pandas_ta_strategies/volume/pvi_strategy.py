import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class PVIStrategy:
    """PVI strategy — EMA crossover on Positive Volume Index

    PVI tracks "crowd" — changes only when volume increases.
    - PVI crosses above EMA → LONG (crowd buying)
    - PVI crosses below EMA → SHORT (crowd selling)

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
        self.pvi_series = None
        self.ema_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.pvi_previous = None
        self.ema_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute PVI + EMA + ATR vectorized"""
        print("🔧 Precomputing indicators...")

        pvi_result = ta.pvi(
            close=data['close'],
            volume=data['volume'],
            length=self.ema_length,  # ← EMA period (255 default)
            mamode="ema"
        )

        if pvi_result is not None and len(pvi_result) > 0:
            cols = pvi_result.columns.tolist()
            print(f"  📋 PVI columns: {cols}")

            # Column 0 = PVI, Column 1 = signal EMA
            pvi_col = [c for c in cols if c == 'PVI']
            signal_col = [c for c in cols if c.startswith('PVI') and c != 'PVI']

            if pvi_col:
                self.pvi_series = pvi_result[pvi_col[0]].values
            else:
                self.pvi_series = pvi_result.iloc[:, 0].values

            if signal_col:
                self.ema_series = pvi_result[signal_col[0]].values
                print(f"  ✅ Using built-in signal: {signal_col[0]}")
            else:
                # Fallback: manual EMA
                pvi_pd = pd.Series(self.pvi_series)
                ema_result = ta.ema(pvi_pd, length=self.ema_length)
                self.ema_series = ema_result.values if ema_result is not None else np.full(len(data), np.nan)

            valid = int(np.sum(~np.isnan(self.pvi_series)))
            print(f"  ✅ PVI({self.ema_length}): {valid} valid values")

            valid_pvi = self.pvi_series[~np.isnan(self.pvi_series)]
            if len(valid_pvi) > 0:
                print(f"📊 PVI stats: min={valid_pvi.min():.2e}, max={valid_pvi.max():.2e}")

            valid_ema = self.ema_series[~np.isnan(self.ema_series)]
            if len(valid_ema) > 0:
                print(f"📊 PVI signal stats: min={valid_ema.min():.2e}, max={valid_ema.max():.2e}")
        else:
            print("  ❌ PVI calculation failed")
            self.pvi_series = np.full(len(data), np.nan)
            self.ema_series = np.full(len(data), np.nan)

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
        """Generate signal — PVI vs EMA crossover"""
        if self.pvi_series is None or self.ema_series is None:
            return None
        if kline_index >= len(self.pvi_series):
            return None

        current_pvi = self.pvi_series[kline_index]
        current_ema = self.ema_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_pvi) or pd.isna(current_ema):
            return None

        if self.has_open_position:
            self.pvi_previous = current_pvi
            self.ema_previous = current_ema
            return None

        if self.pvi_previous is None or self.ema_previous is None:
            self.pvi_previous = current_pvi
            self.ema_previous = current_ema
            return None

        signal = None

        # PVI crosses above EMA → LONG
        if self.pvi_previous <= self.ema_previous and current_pvi > current_ema:
            signal = 'long'
        # PVI crosses below EMA → SHORT
        elif self.pvi_previous >= self.ema_previous and current_pvi < current_ema:
            signal = 'short'

        self.pvi_previous = current_pvi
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
# All trades: 1322
# Win: 337 (25.49%)
# Loss: 985 (74.51%)
# Total profit from win trades: $23245.69
# Total loss from loss trades: $25273.09
# Total PnL: $-2027.40
# Average profit per trade: $68.98
# Average loss per trade: $25.66
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   short: entry $87605.34, exit $88060.98, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88152.01, exit $89456.40, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89574.56, exit $89108.86, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $89082.09, exit $89545.41, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $89716.47, exit $89250.03, PnL: $-26.96 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64929.09, exit $64591.53, PnL: $-21.33 (-0.54%), reason: stop_loss
#   short: entry $64541.95, exit $63586.53, PnL: $57.53 (1.46%), reason: take_profit
#   short: entry $63627.24, exit $62685.37, PnL: $69.53 (1.46%), reason: take_profit
#   short: entry $62616.04, exit $62941.70, PnL: $-25.94 (-0.54%), reason: stop_loss
#   long: entry $62950.49, exit $62851.51, PnL: $-7.07 (-0.18%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 617
# Win Rate: 23.99%
# Profit Factor: 0.85
# Sharpe Ratio: -1.72
# Calmar Ratio: -0.77
# Omega Ratio: 0.86
# 📈 Total long return: -1760.22
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 705
# Win Rate: 26.81%
# Profit Factor: 0.98
# Sharpe Ratio: -0.13
# Calmar Ratio: -0.12
# Omega Ratio: 0.99
# 📈 Total short return: -267.18
#
#
# 📊 Total statistic:
# Total trades: 1322 (617 longs + 705 shorts)
# Sharpe Ratio: -1.25
# Calmar Ratio: -0.44
# Omega Ratio: 0.93
# Max Drawdown: -2304.41 (-22.77%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $7,972.60
# Total return: -20.27%