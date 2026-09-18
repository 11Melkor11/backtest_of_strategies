import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class AroonStrategy:
    """Aroon strategy — Aroon Up/Down crossover

    No min_bars_between, no cooldown.
    Natural filtering via signal quality only.

    Signal: Aroon Up crosses Aroon Down.
    - Up crosses Down up → LONG
    - Up crosses Down down → SHORT

    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 length: int = 14,
                 use_trend_filter: bool = True,
                 trend_ema_period: int = 200,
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
        self.aroon_up_series = None
        self.aroon_down_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.up_previous = None
        self.down_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute Aroon + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        aroon_result = ta.aroon(
            high=data['high'],
            low=data['low'],
            length=self.length
        )

        if aroon_result is not None and len(aroon_result) > 0:
            cols = aroon_result.columns.tolist()
            print(f"  📋 Aroon columns: {cols}")

            up_col = [c for c in cols if 'AROONU' in c]
            down_col = [c for c in cols if 'AROOND' in c]

            if up_col:
                self.aroon_up_series = aroon_result[up_col[0]].values
            if down_col:
                self.aroon_down_series = aroon_result[down_col[0]].values

            valid_up = int(np.sum(~np.isnan(self.aroon_up_series))) if self.aroon_up_series is not None else 0
            print(f"  ✅ Aroon: {valid_up} valid Up values")
        else:
            print("  ❌ Aroon calculation failed")
            self.aroon_up_series = np.full(len(data), np.nan)
            self.aroon_down_series = np.full(len(data), np.nan)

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
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — Aroon Up/Down crossover"""
        if self.aroon_up_series is None or self.aroon_down_series is None:
            return None
        if kline_index >= len(self.aroon_up_series):
            return None

        current_up = self.aroon_up_series[kline_index]
        current_down = self.aroon_down_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_up) or pd.isna(current_down):
            return None

        if self.has_open_position:
            self.up_previous = current_up
            self.down_previous = current_down
            return None

        if self.up_previous is None or self.down_previous is None:
            self.up_previous = current_up
            self.down_previous = current_down
            return None

        signal = None

        # Aroon Up crosses Down up → LONG
        if self.up_previous <= self.down_previous and current_up > current_down:
            signal = 'long'
        # Aroon Up crosses Down down → SHORT
        elif self.up_previous >= self.down_previous and current_up < current_down:
            signal = 'short'

        self.up_previous = current_up
        self.down_previous = current_down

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
# All trades: 1072
# Win: 277 (25.84%)
# Loss: 795 (74.16%)
# Total profit from win trades: $18788.38
# Total loss from loss trades: $20059.71
# Total PnL: $-1271.33
# Average profit per trade: $67.83
# Average loss per trade: $25.23
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   long: entry $87723.17, exit $89021.22, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89042.80, exit $88579.87, PnL: $-32.63 (-0.54%), reason: stop_loss
#   short: entry $88576.14, exit $89036.82, PnL: $-27.11 (-0.54%), reason: stop_loss
#   long: entry $89001.80, exit $88539.09, PnL: $-27.03 (-0.54%), reason: stop_loss
#   short: entry $89304.37, exit $89768.85, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64332.23, exit $65284.16, PnL: $63.31 (1.46%), reason: take_profit
#   long: entry $65171.42, exit $64832.60, PnL: $-28.31 (-0.54%), reason: stop_loss
#   short: entry $64410.36, exit $63456.90, PnL: $63.59 (1.46%), reason: take_profit
#   short: entry $62577.44, exit $62902.91, PnL: $-28.43 (-0.54%), reason: stop_loss
#   long: entry $63071.71, exit $62851.51, PnL: $-16.14 (-0.37%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 523
# Win Rate: 24.28%
# Profit Factor: 0.87
# Sharpe Ratio: -1.42
# Calmar Ratio: -0.75
# Omega Ratio: 0.87
# 📈 Total long return: -1334.93
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 549
# Win Rate: 27.32%
# Profit Factor: 1.01
# Sharpe Ratio: 0.16
# Calmar Ratio: 0.04
# Omega Ratio: 1.02
# 📈 Total short return: 63.60
#
#
# 📊 Total statistic:
# Total trades: 1072 (523 longs + 549 shorts)
# Sharpe Ratio: -0.85
# Calmar Ratio: -0.36
# Omega Ratio: 0.94
# Max Drawdown: -1796.43 (-17.75%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,728.67
# Total return: -12.71%