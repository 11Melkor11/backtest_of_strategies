import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class KSTStrategy:
    """KST (Know Sure Thing) strategy — crossover signal line

    Signal logic:
    - KST crosses above Signal → LONG
    - KST crosses below Signal → SHORT

    For 1m crypto: use shorter ROC periods than Pring's classic (10/15/20/30).
    """

    def __init__(self,
                 roc1: int = 3,  # Shorter for 1m
                 roc2: int = 5,
                 roc3: int = 7,
                 roc4: int = 10,
                 sma1: int = 3,
                 sma2: int = 3,
                 sma3: int = 3,
                 sma4: int = 5,
                 signal: int = 9,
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
        self.roc1 = roc1
        self.roc2 = roc2
        self.roc3 = roc3
        self.roc4 = roc4
        self.sma1 = sma1
        self.sma2 = sma2
        self.sma3 = sma3
        self.sma4 = sma4
        self.signal = signal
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
        self.kst_series = None
        self.signal_series = None
        self.atr_series = None

        # State
        self.kst_previous = None
        self.signal_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute KST + ATR vectorized (causal, no look-ahead)"""
        print("🔧 Precomputing indicators...")

        # KST via pandas_ta
        try:
            kst_result = ta.kst(
                close=data['close'],
                roc1=self.roc1, roc2=self.roc2,
                roc3=self.roc3, roc4=self.roc4,
                sma1=self.sma1, sma2=self.sma2,
                sma3=self.sma3, sma4=self.sma4,
                signal=self.signal
            )
        except Exception:
            kst_result = None

        if kst_result is not None and len(kst_result) > 0:
            # pandas_ta kst returns DataFrame with KST and signal columns
            cols = kst_result.columns.tolist()
            kst_col = [c for c in cols if 'KST' in c and 's' not in c.lower()]
            sig_col = [c for c in cols if 's' in c.lower() or 'sig' in c.lower()]

            if kst_col:
                self.kst_series = kst_result[kst_col[0]].values
            if sig_col:
                self.signal_series = kst_result[sig_col[0]].values

            if self.kst_series is None:
                # Fallback: assume 2 columns
                self.kst_series = kst_result.iloc[:, 0].values
                self.signal_series = kst_result.iloc[:, 1].values if len(cols) > 1 else self.kst_series

            valid_kst = self.kst_series[~np.isnan(self.kst_series)]
            print(f"  ✅ KST computed: {len(valid_kst)} valid values")
        else:
            self.kst_series = np.full(len(data), np.nan)
            self.signal_series = np.full(len(data), np.nan)
            print("  ❌ KST calculation failed")

        # ATR
        atr_result = ta.atr(
            high=data['high'], low=data['low'], close=data['close'],
            length=self.atr_period
        )
        if atr_result is not None:
            self.atr_series = atr_result.values
        else:
            self.atr_series = np.full(len(data), np.nan)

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
        """Generate signal — KST crossover Signal Line"""
        if self.kst_series is None:
            return None
        if kline_index >= len(self.kst_series):
            return None

        current_kst = self.kst_series[kline_index]
        current_signal = self.signal_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_kst) or pd.isna(current_signal):
            return None

        if self.has_open_position:
            self.kst_previous = current_kst
            self.signal_previous = current_signal
            return None

        # Need previous for crossover
        if self.kst_previous is None or self.signal_previous is None:
            self.kst_previous = current_kst
            self.signal_previous = current_signal
            return None

        signal = None

        # Crossover KST vs Signal
        if self.kst_previous <= self.signal_previous and current_kst > current_signal:
            signal = 'long'
        elif self.kst_previous >= self.signal_previous and current_kst < current_signal:
            signal = 'short'

        # Update previous
        self.kst_previous = current_kst
        self.signal_previous = current_signal

        if signal is None:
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
        return position

# 🔍 TRADES DEBUG:
# All trades: 2826
# Win: 1123 (39.74%)
# Loss: 1703 (60.26%)
# Total profit from win trades: $30525.71
# Total loss from loss trades: $35211.11
# Total PnL: $-4685.41
# Average profit per trade: $27.18
# Average loss per trade: $20.68
# Profit/loss ratio: 1.31
#
# 📋 FIRST 5 TRADES:
#   short: entry $87715.13, exit $88083.61, PnL: $-22.00 (-0.44%), reason: stop_loss
#   long: entry $88152.01, exit $88663.19, PnL: $27.93 (0.56%), reason: take_profit
#   long: entry $88588.86, exit $89102.57, PnL: $42.02 (0.56%), reason: take_profit
#   short: entry $89115.99, exit $89490.35, PnL: $-42.01 (-0.44%), reason: stop_loss
#   long: entry $89700.37, exit $89323.70, PnL: $-22.01 (-0.44%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $63633.46, exit $63366.25, PnL: $-17.64 (-0.44%), reason: stop_loss
#   long: entry $63271.73, exit $63006.04, PnL: $-11.72 (-0.44%), reason: stop_loss
#   long: entry $62768.98, exit $62499.72, PnL: $-11.94 (-0.45%), reason: stop_loss
#   long: entry $62564.66, exit $62927.46, PnL: $14.85 (0.56%), reason: take_profit
#   long: entry $62943.39, exit $62851.51, PnL: $-6.62 (-0.17%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 1461
# Win Rate: 38.47%
# Profit Factor: 0.84
# Sharpe Ratio: -2.79
# Calmar Ratio: -0.62
# Omega Ratio: 0.86
# 📈 Total long return: -2946.57
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 1365
# Win Rate: 41.10%
# Profit Factor: 0.90
# Sharpe Ratio: -1.34
# Calmar Ratio: -0.37
# Omega Ratio: 0.93
# 📈 Total short return: -1738.83
#
#
# 📊 Total statistic:
# Total trades: 2826 (1461 longs + 1365 shorts)
# Sharpe Ratio: -2.94
# Calmar Ratio: -0.49
# Omega Ratio: 0.89
# Max Drawdown: -4759.25 (-47.37%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $5,314.59
# Total return: -46.85%