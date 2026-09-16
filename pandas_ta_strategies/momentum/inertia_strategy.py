import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class InertiaStrategy:
    """Inertia strategy — precomputed (fast)

    Signal logic:
    - Inertia crosses above 50 → LONG
    - Inertia crosses below 50 → SHORT

    No look-ahead: ta.inertia() is causal (uses only past data).
    Precompute gives 100x speedup without violating no-look-ahead.
    """

    def __init__(self,
                 length: int = 20,
                 rvi_length: int = 14,
                 threshold: float = 50.0,
                 atr_period: int = 14,
                 sl_atr_mult: float = 2.0,
                 tp_atr_mult: float = 4.0,
                 min_sl_pct: float = 0.004,
                 min_tp_pct: float = 0.006,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.95,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True):
        """Strategy initialization"""
        self.length = length
        self.rvi_length = rvi_length
        self.threshold = threshold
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
        self.inertia_series = None
        self.atr_series = None

        # State
        self.inertia_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute Inertia + ATR vectorized (causal, no look-ahead)"""
        print("🔧 Precomputing indicators...")

        # Inertia — vectorized
        inertia_result = ta.inertia(
            close=data['close'],
            high=data['high'],
            low=data['low'],
            length=self.length,
            rvi_length=self.rvi_length
        )
        if inertia_result is not None and len(inertia_result) > 0:
            self.inertia_series = inertia_result.values
            valid = int(np.sum(~np.isnan(self.inertia_series)))
            print(f"  ✅ Inertia computed: {valid} valid values out of {len(self.inertia_series)}")
        else:
            self.inertia_series = np.full(len(data), np.nan)
            print("  ❌ Inertia calculation failed")

        # ATR — vectorized
        atr_result = ta.atr(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            length=self.atr_period
        )
        if atr_result is not None:
            self.atr_series = atr_result.values
        else:
            self.atr_series = np.full(len(data), np.nan)

        # Stats
        valid_inertia = self.inertia_series[~np.isnan(self.inertia_series)]
        if len(valid_inertia) > 0:
            print(f"📊 Inertia stats:")
            print(f"  Range: min={valid_inertia.min():.2f}, max={valid_inertia.max():.2f}")
            print(f"  Mean={valid_inertia.mean():.2f}, std={valid_inertia.std():.2f}")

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
        """ATR-based TP"""
        if atr is not None and atr > 0 and not np.isnan(atr):
            tp_distance = atr * self.tp_atr_mult
            tp_pct = tp_distance / price
            if tp_pct < self.min_tp_pct:
                tp_distance = price * self.min_tp_pct
            return round(price + tp_distance, 2) if signal == 'long' else round(price - tp_distance, 2)
        return round(price * 1.02, 2) if signal == 'long' else round(price * 0.98, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        """ATR-based SL"""
        if atr is not None and atr > 0 and not np.isnan(atr):
            sl_distance = atr * self.sl_atr_mult
            sl_pct = sl_distance / price
            if sl_pct < self.min_sl_pct:
                sl_distance = price * self.min_sl_pct
            return round(price - sl_distance, 2) if signal == 'long' else round(price + sl_distance, 2)
        return round(price * 0.99, 2) if signal == 'long' else round(price * 1.01, 2)

    def on_position_closed(self, pnl: float = None):
        """Called when position closed"""
        self.has_open_position = False
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — O(1) array lookups"""
        if self.inertia_series is None:
            return None
        if kline_index >= len(self.inertia_series):
            return None

        current_inertia = self.inertia_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_inertia):
            return None

        if self.has_open_position:
            self.inertia_previous = current_inertia
            return None

        if self.inertia_previous is None:
            self.inertia_previous = current_inertia
            return None

        signal = None

        # Crossover 50 line
        if self.inertia_previous <= self.threshold and current_inertia > self.threshold:
            signal = 'long'
        elif self.inertia_previous >= self.threshold and current_inertia < self.threshold:
            signal = 'short'

        self.inertia_previous = current_inertia

        if signal is None:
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
# All trades: 2409
# Win: 1004 (41.68%)
# Loss: 1405 (58.32%)
# Total profit from win trades: $35039.05
# Total loss from loss trades: $36606.42
# Total PnL: $-1567.37
# Average profit per trade: $34.90
# Average loss per trade: $26.05
# Profit/loss ratio: 1.34
#
# 📋 FIRST 5 TRADES:
#   long: entry $87775.28, exit $88284.27, PnL: $27.99 (0.56%), reason: take_profit
#   long: entry $88428.04, exit $88056.71, PnL: $-33.09 (-0.44%), reason: stop_loss
#   long: entry $88108.71, exit $88619.64, PnL: $27.98 (0.56%), reason: take_profit
#   short: entry $88696.93, exit $89069.53, PnL: $-33.08 (-0.44%), reason: stop_loss
#   short: entry $88867.11, exit $89240.42, PnL: $-21.98 (-0.44%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $63219.32, exit $62953.85, PnL: $-18.49 (-0.44%), reason: stop_loss
#   short: entry $62868.81, exit $62504.10, PnL: $23.50 (0.56%), reason: take_profit
#   long: entry $62649.96, exit $63013.26, PnL: $35.33 (0.56%), reason: take_profit
#   short: entry $62997.50, exit $63262.15, PnL: $-35.32 (-0.44%), reason: stop_loss
#   short: entry $63169.88, exit $62864.09, PnL: $19.52 (0.46%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 1272
# Win Rate: 40.57%
# Profit Factor: 0.92
# Sharpe Ratio: -1.44
# Calmar Ratio: -0.81
# Omega Ratio: 0.92
# 📈 Total long return: -1622.70
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 1137
# Win Rate: 42.92%
# Profit Factor: 1.00
# Sharpe Ratio: 0.04
# Calmar Ratio: 0.03
# Omega Ratio: 1.00
# 📈 Total short return: 55.33
#
#
# 📊 Total statistic:
# Total trades: 2409 (1272 longs + 1137 shorts)
# Sharpe Ratio: -1.02
# Calmar Ratio: -0.39
# Omega Ratio: 0.96
# Max Drawdown: -2035.79 (-19.90%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,432.63
# Total return: -15.67%