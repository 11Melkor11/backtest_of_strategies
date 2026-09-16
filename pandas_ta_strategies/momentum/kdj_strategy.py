import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class KDJStrategy:
    """KDJ strategy via pandas_ta — J-extreme signals

    Uses ta.kdj() precomputed once (causal, no look-ahead).
    signal_generator uses only current + previous values.

    Signal logic:
    - LONG: J <= rolling_p_buy (percentile of past J values)
    - SHORT: J >= rolling_p_sell
    """

    def __init__(self,
                 length: int = 7,
                 signal: int = 3,
                 buy_percentile: float = 10.0,
                 sell_percentile: float = 90.0,
                 lookback_bars: int = 425,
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
        self.signal = signal
        self.buy_percentile = buy_percentile
        self.sell_percentile = sell_percentile
        self.lookback_bars = lookback_bars
        self.atr_period = atr_period
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.min_sl_pct = min_sl_pct
        self.min_tp_pct = min_tp_pct
        self.base_position_size_pct = base_position_size_pct
        self.max_position_size_pct = max_position_size_pct
        self.pyramid_multiplier = pyramid_multiplier
        self.reset_after_loss = reset_after_loss

        # Precomputed arrays (filled in precompute)
        self.k_series = None
        self.d_series = None
        self.j_series = None
        self.atr_series = None

        # Rolling J history for percentile calibration
        self.j_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute KDJ + ATR via pandas_ta (causal, no look-ahead)"""
        print("🔧 Precomputing indicators via pandas_ta...")

        # KDJ via pandas_ta
        kdj_result = ta.kdj(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            length=self.length,
            signal=self.signal
        )

        if kdj_result is not None and len(kdj_result) > 0:
            # pandas_ta returns DataFrame with columns: K_*, D_*, J_*
            cols = kdj_result.columns.tolist()
            k_col = [c for c in cols if c.startswith('K_')][0]
            d_col = [c for c in cols if c.startswith('D_')][0]
            j_col = [c for c in cols if c.startswith('J_')][0]

            self.k_series = kdj_result[k_col].values
            self.d_series = kdj_result[d_col].values
            self.j_series = kdj_result[j_col].values

            valid_j = self.j_series[~np.isnan(self.j_series)]
            print(f"  ✅ KDJ computed: {len(valid_j)} valid J values")
            if len(valid_j) > 0:
                print(f"📊 J stats: min={valid_j.min():.2f}, max={valid_j.max():.2f}, "
                      f"mean={valid_j.mean():.2f}, std={valid_j.std():.2f}")
        else:
            print("  ❌ KDJ calculation failed")
            self.k_series = np.full(len(data), np.nan)
            self.d_series = np.full(len(data), np.nan)
            self.j_series = np.full(len(data), np.nan)

        # ATR via pandas_ta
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
        """Generate signal — incremental use of precomputed KDJ"""
        if self.j_series is None:
            return None
        if kline_index >= len(self.j_series):
            return None

        current_j = self.j_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_j):
            return None

        # Add J to rolling history
        self.j_history.append(current_j)

        if self.has_open_position:
            return None

        # Need enough history for percentile
        if len(self.j_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds (from PAST J values only)
        j_array = np.array(self.j_history)
        buy_threshold = float(np.percentile(j_array, self.buy_percentile))
        sell_threshold = float(np.percentile(j_array, self.sell_percentile))

        signal = None

        # J-extreme signals
        if current_j <= buy_threshold:
            signal = 'long'
        elif current_j >= sell_threshold:
            signal = 'short'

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
# All trades: 2838
# Win: 1133 (39.92%)
# Loss: 1705 (60.08%)
# Total profit from win trades: $35179.22
# Total loss from loss trades: $39540.18
# Total PnL: $-4360.96
# Average profit per trade: $31.05
# Average loss per trade: $23.19
# Profit/loss ratio: 1.34
#
# 📋 FIRST 5 TRADES:
#   short: entry $87615.84, exit $87983.90, PnL: $-22.00 (-0.44%), reason: stop_loss
#   long: entry $87937.49, exit $88447.42, PnL: $27.93 (0.56%), reason: take_profit
#   short: entry $88451.75, exit $88823.32, PnL: $-33.03 (-0.44%), reason: stop_loss
#   short: entry $88808.42, exit $89181.49, PnL: $-21.94 (-0.44%), reason: stop_loss
#   long: entry $89126.51, exit $89643.34, PnL: $27.86 (0.56%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $64271.47, exit $63898.62, PnL: $23.45 (0.56%), reason: take_profit
#   short: entry $63916.91, exit $63546.11, PnL: $29.83 (0.56%), reason: take_profit
#   long: entry $62881.39, exit $62617.34, PnL: $-23.55 (-0.44%), reason: stop_loss
#   long: entry $62628.56, exit $63010.15, PnL: $16.54 (0.59%), reason: take_profit
#   short: entry $63026.50, exit $62864.09, PnL: $10.03 (0.24%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 1410
# Win Rate: 39.01%
# Profit Factor: 0.87
# Sharpe Ratio: -2.51
# Calmar Ratio: -0.56
# Omega Ratio: 0.87
# 📈 Total long return: -2580.14
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 1428
# Win Rate: 40.83%
# Profit Factor: 0.91
# Sharpe Ratio: -1.30
# Calmar Ratio: -0.39
# Omega Ratio: 0.93
# 📈 Total short return: -1780.83
#
#
# 📊 Total statistic:
# Total trades: 2838 (1410 longs + 1428 shorts)
# Sharpe Ratio: -2.69
# Calmar Ratio: -0.48
# Omega Ratio: 0.90
# Max Drawdown: -4637.69 (-45.54%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $5,639.04
# Total return: -43.61%