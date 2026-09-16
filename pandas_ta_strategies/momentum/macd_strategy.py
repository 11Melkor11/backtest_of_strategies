import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict

class MACDStrategy:
    """MACD strategy — histogram reversal with zero-line filter

    Signal logic:
    - LONG: histogram turns positive (reversal up) AND MACD > 0 (bull trend)
    - SHORT: histogram turns negative (reversal down) AND MACD < 0 (bear trend)

    Uses histogram reversal (not crossover) — fewer false signals on 1m.
    """

    def __init__(self,
                 fast: int = 12,
                 slow: int = 26,
                 signal: int = 9,
                 use_zero_filter: bool = True,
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
        self.fast = fast
        self.slow = slow
        self.signal = signal
        self.use_zero_filter = use_zero_filter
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
        self.macd_series = None
        self.signal_series = None
        self.hist_series = None
        self.atr_series = None

        # State
        self.hist_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute MACD + ATR vectorized (causal, no look-ahead)"""
        print("🔧 Precomputing indicators...")

        # MACD via pandas_ta
        macd_result = ta.macd(
            close=data['close'],
            fast=self.fast,
            slow=self.slow,
            signal=self.signal
        )

        if macd_result is not None and len(macd_result) > 0:
            # Columns: MACD_*, MACDh_*, MACDs_*
            cols = macd_result.columns.tolist()
            macd_col = [c for c in cols if c.startswith('MACD_')][0]
            hist_col = [c for c in cols if c.startswith('MACDh_')][0]
            sig_col = [c for c in cols if c.startswith('MACDs_')][0]

            self.macd_series = macd_result[macd_col].values
            self.hist_series = macd_result[hist_col].values
            self.signal_series = macd_result[sig_col].values

            valid = self.hist_series[~np.isnan(self.hist_series)]
            print(f"  ✅ MACD computed: {len(valid)} valid histogram values")
        else:
            print("  ❌ MACD calculation failed")
            self.macd_series = np.full(len(data), np.nan)
            self.hist_series = np.full(len(data), np.nan)
            self.signal_series = np.full(len(data), np.nan)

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
        """Generate signal — histogram reversal with zero-line filter"""
        if self.hist_series is None:
            return None
        if kline_index >= len(self.hist_series):
            return None

        current_hist = self.hist_series[kline_index]
        current_macd = self.macd_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_hist) or pd.isna(current_macd):
            return None

        if self.has_open_position:
            self.hist_previous = current_hist
            return None

        if self.hist_previous is None:
            self.hist_previous = current_hist
            return None

        signal = None

        # Histogram reversal
        if self.hist_previous <= 0 and current_hist > 0:
            # Histogram turned positive → LONG
            if not self.use_zero_filter or current_macd > 0:
                signal = 'long'
        elif self.hist_previous >= 0 and current_hist < 0:
            # Histogram turned negative → SHORT
            if not self.use_zero_filter or current_macd < 0:
                signal = 'short'

        # Update previous
        self.hist_previous = current_hist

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
# All trades: 2047
# Win: 779 (38.06%)
# Loss: 1268 (61.94%)
# Total profit from win trades: $21532.16
# Total loss from loss trades: $26580.18
# Total PnL: $-5048.02
# Average profit per trade: $27.64
# Average loss per trade: $20.96
# Profit/loss ratio: 1.32
#
# 📋 FIRST 5 TRADES:
#   long: entry $87726.77, exit $88235.49, PnL: $27.99 (0.56%), reason: take_profit
#   short: entry $88065.79, exit $88435.74, PnL: $-33.10 (-0.44%), reason: stop_loss
#   long: entry $88555.35, exit $89068.87, PnL: $27.98 (0.56%), reason: take_profit
#   long: entry $89120.41, exit $89637.21, PnL: $42.09 (0.56%), reason: take_profit
#   short: entry $89380.06, exit $88861.56, PnL: $53.56 (0.56%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $63945.10, exit $63574.15, PnL: $20.60 (0.56%), reason: take_profit
#   short: entry $63076.19, exit $62710.27, PnL: $26.21 (0.56%), reason: take_profit
#   short: entry $62577.14, exit $62840.01, PnL: $-20.70 (-0.44%), reason: stop_loss
#   long: entry $62879.89, exit $63244.51, PnL: $13.80 (0.56%), reason: take_profit
#   short: entry $63002.70, exit $62864.09, PnL: $7.42 (0.20%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 1015
# Win Rate: 36.06%
# Profit Factor: 0.74
# Sharpe Ratio: -4.49
# Calmar Ratio: -0.69
# Omega Ratio: 0.75
# 📈 Total long return: -3618.07
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 1032
# Win Rate: 40.02%
# Profit Factor: 0.89
# Sharpe Ratio: -2.01
# Calmar Ratio: -0.27
# Omega Ratio: 0.88
# 📈 Total short return: -1429.94
#
#
# 📊 Total statistic:
# Total trades: 2047 (1015 longs + 1032 shorts)
# Sharpe Ratio: -4.57
# Calmar Ratio: -0.48
# Omega Ratio: 0.81
# Max Drawdown: -5339.34 (-52.19%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $4,951.98
# Total return: -50.48%