import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class PVOStrategy:
    """PVO strategy — volume momentum (for testing only)

    WARNING: PVO alone is a CONFIRMATION tool, not a signal [citation:2][citation:4].
    Using zero-line crossover as standalone signal is NOT recommended by research.
    This is a test to see if volume momentum has any edge on 1m.
    """

    def __init__(self,
                 fast: int = 12,
                 slow: int = 26,
                 signal: int = 9,
                 use_histogram: bool = True,  # Use histogram reversal vs zero-line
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
        self.fast = fast
        self.slow = slow
        self.signal = signal
        self.use_histogram = use_histogram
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
        self.pvo_series = None
        self.signal_series = None
        self.hist_series = None
        self.atr_series = None

        # State
        self.pvo_previous = None
        self.hist_previous = None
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
        """Precompute PVO + ATR vectorized"""
        print("🔧 Precomputing indicators...")

        # PVO via pandas_ta
        pvo_result = ta.pvo(
            volume=data['volume'],
            fast=self.fast,
            slow=self.slow,
            signal=self.signal
        )

        if pvo_result is not None and len(pvo_result) > 0:
            cols = pvo_result.columns.tolist()
            pvo_col = [c for c in cols if c.startswith('PVO_')][0]
            hist_col = [c for c in cols if c.startswith('PVOh_')][0]
            sig_col = [c for c in cols if c.startswith('PVOs_')][0]

            self.pvo_series = pvo_result[pvo_col].values
            self.hist_series = pvo_result[hist_col].values
            self.signal_series = pvo_result[sig_col].values

            valid = int(np.sum(~np.isnan(self.pvo_series)))
            print(f"  ✅ PVO: {valid} valid values")

            valid_pvo = self.pvo_series[~np.isnan(self.pvo_series)]
            if len(valid_pvo) > 0:
                print(f"📊 PVO stats: min={valid_pvo.min():.2f}, max={valid_pvo.max():.2f}, "
                      f"mean={valid_pvo.mean():.2f}, std={valid_pvo.std():.2f}")
        else:
            print("  ❌ PVO calculation failed")
            self.pvo_series = np.full(len(data), np.nan)
            self.hist_series = np.full(len(data), np.nan)
            self.signal_series = np.full(len(data), np.nan)

        # ATR
        atr_result = ta.atr(
            high=data['high'], low=data['low'], close=data['close'],
            length=self.atr_period
        )
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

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
        """Generate signal — PVO histogram reversal or zero-line crossover"""
        self._current_bar = kline_index

        if self.pvo_series is None:
            return None
        if kline_index >= len(self.pvo_series):
            return None

        current_pvo = self.pvo_series[kline_index]
        current_hist = self.hist_series[kline_index] if self.hist_series is not None else None
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_pvo):
            return None

        if self.has_open_position:
            self.pvo_previous = current_pvo
            if current_hist is not None:
                self.hist_previous = current_hist
            return None

        # === FILTER 1: Min bars between trades ===
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # === FILTER 2: Cooldown after loss ===
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        signal = None

        # === SIGNAL LOGIC ===
        if self.use_histogram and current_hist is not None:
            # Histogram reversal
            if self.hist_previous is not None:
                if self.hist_previous <= 0 and current_hist > 0:
                    signal = 'long'
                elif self.hist_previous >= 0 and current_hist < 0:
                    signal = 'short'
            self.hist_previous = current_hist
        else:
            # Zero-line crossover
            if self.pvo_previous is not None:
                if self.pvo_previous <= 0 and current_pvo > 0:
                    signal = 'long'
                elif self.pvo_previous >= 0 and current_pvo < 0:
                    signal = 'short'

        self.pvo_previous = current_pvo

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
        self.trades_count += 1
        self.last_trade_bar = kline_index
        return position

# 🔍 TRADES DEBUG:
# All trades: 750
# Win: 192 (25.60%)
# Loss: 558 (74.40%)
# Total profit from win trades: $14843.82
# Total loss from loss trades: $16351.78
# Total PnL: $-1507.96
# Average profit per trade: $77.31
# Average loss per trade: $29.30
# Profit/loss ratio: 2.64
#
# 📋 FIRST 5 TRADES:
#   short: entry $87704.73, exit $88160.89, PnL: $-27.01 (-0.54%), reason: stop_loss
#   short: entry $88082.69, exit $88540.81, PnL: $-26.93 (-0.54%), reason: stop_loss
#   long: entry $88673.37, exit $89985.47, PnL: $72.59 (1.46%), reason: take_profit
#   short: entry $89737.03, exit $90203.75, PnL: $-40.58 (-0.54%), reason: stop_loss
#   short: entry $90246.07, exit $90715.45, PnL: $-26.95 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $64802.22, exit $65139.25, PnL: $-22.97 (-0.54%), reason: stop_loss
#   short: entry $64204.68, exit $63254.25, PnL: $61.94 (1.46%), reason: take_profit
#   long: entry $63198.32, exit $62869.75, PnL: $-34.60 (-0.54%), reason: stop_loss
#   short: entry $62745.32, exit $63071.67, PnL: $-22.98 (-0.54%), reason: stop_loss
#   short: entry $62942.31, exit $62864.09, PnL: $4.43 (0.10%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 251
# Win Rate: 23.90%
# Profit Factor: 0.83
# Sharpe Ratio: -1.15
# Calmar Ratio: -0.53
# Omega Ratio: 0.85
# 📈 Total long return: -909.23
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 499
# Win Rate: 26.45%
# Profit Factor: 0.94
# Sharpe Ratio: -0.35
# Calmar Ratio: -0.35
# Omega Ratio: 0.97
# 📈 Total short return: -598.73
#
#
# 📊 Total statistic:
# Total trades: 750 (251 longs + 499 shorts)
# Sharpe Ratio: -0.94
# Calmar Ratio: -0.44
# Omega Ratio: 0.93
# Max Drawdown: -1732.05 (-16.96%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,492.04
# Total return: -15.08%