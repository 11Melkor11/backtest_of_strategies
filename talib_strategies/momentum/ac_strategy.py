import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class ACStrategy:
    """AC (Accelerator/Decelerator Oscillator) strategy

    TA-Lib AC = AO - SMA(AO, signal).
    Bill Williams' rules:
    - BUY: AC > 0 + 2 consecutive green bars
    - SELL: AC < 0 + 2 consecutive red bars

    Uses TA-Lib for computation, compatible with existing backtest engine.
    """

    def __init__(self,
                 fast_period: int = 5,
                 slow_period: int = 34,
                 signal_period: int = 5,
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
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.signal_period = signal_period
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
        self.ac_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State (for bar-to-bar comparison)
        self.ac_previous = None
        self.ac_prev_prev = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute AC + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        # TA-Lib requires numpy arrays
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)

        # AC (Accelerator/Decelerator Oscillator)
        ac_result = talib.AC(high, low, fastperiod=self.fast_period,
                             slowperiod=self.slow_period, signalperiod=self.signal_period)

        if ac_result is not None and len(ac_result) > 0:
            self.ac_series = ac_result
            valid = int(np.sum(~np.isnan(self.ac_series)))
            print(f"  ✅ AC({self.fast_period}/{self.slow_period}/{self.signal_period}): {valid} valid values")
        else:
            print("  ❌ AC calculation failed")
            self.ac_series = np.full(len(data), np.nan)

        # ATR (TA-Lib)
        atr_result = talib.ATR(high, low, close, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA (TA-Lib)
        if self.use_trend_filter:
            ema_result = talib.EMA(close, timeperiod=self.trend_ema_period)
            self.trend_ema_series = ema_result if ema_result is not None else np.full(len(data), np.nan)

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
        """Generate signal — AC 2-bar confirmation"""
        if self.ac_series is None:
            return None
        if kline_index >= len(self.ac_series):
            return None

        current_ac = self.ac_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_ac):
            return None

        # Need previous AC value for bar-to-bar comparison
        if self.ac_previous is None:
            self.ac_previous = current_ac
            return None

        if self.has_open_position:
            self.ac_prev_prev = self.ac_previous
            self.ac_previous = current_ac
            return None

        signal = None

        # Current bar direction
        current_rising = current_ac > self.ac_previous
        current_falling = current_ac < self.ac_previous

        # Bill Williams' rules:
        # BUY: AC > 0 + 2 consecutive rising bars (green)
        # SELL: AC < 0 + 2 consecutive falling bars (red)

        if current_ac > 0 and current_rising:
            # Check if previous bar was also rising (need ac_prev_prev)
            if self.ac_prev_prev is not None and self.ac_previous > self.ac_prev_prev:
                signal = 'long'

        elif current_ac < 0 and current_falling:
            # Check if previous bar was also falling
            if self.ac_prev_prev is not None and self.ac_previous < self.ac_prev_prev:
                signal = 'short'

        # Update history
        self.ac_prev_prev = self.ac_previous
        self.ac_previous = current_ac

        if signal is None:
            return None

        # Trend filter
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
# All trades: 1257
# Win: 324 (25.78%)
# Loss: 933 (74.22%)
# Total profit from win trades: $22130.00
# Total loss from loss trades: $23811.05
# Total PnL: $-1681.05
# Average profit per trade: $68.30
# Average loss per trade: $25.52
# Profit/loss ratio: 2.68
#
# 📋 FIRST 5 TRADES:
#   long: entry $87719.27, exit $89017.26, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89082.01, exit $88618.87, PnL: $-32.63 (-0.54%), reason: stop_loss
#   short: entry $88600.44, exit $89061.26, PnL: $-27.11 (-0.54%), reason: stop_loss
#   long: entry $89084.41, exit $88621.26, PnL: $-27.03 (-0.54%), reason: stop_loss
#   short: entry $88501.15, exit $88961.45, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $63487.65, exit $63817.85, PnL: $-22.25 (-0.54%), reason: stop_loss
#   long: entry $63854.68, exit $64799.54, PnL: $59.97 (1.46%), reason: take_profit
#   long: entry $64825.38, exit $64488.36, PnL: $-26.81 (-0.54%), reason: stop_loss
#   short: entry $64410.36, exit $63456.90, PnL: $60.24 (1.46%), reason: take_profit
#   short: entry $62980.60, exit $62864.09, PnL: $8.23 (0.17%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 604
# Win Rate: 24.50%
# Profit Factor: 0.86
# Sharpe Ratio: -1.42
# Calmar Ratio: -0.75
# Omega Ratio: 0.88
# 📈 Total long return: -1594.81
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 653
# Win Rate: 26.95%
# Profit Factor: 0.99
# Sharpe Ratio: -0.11
# Calmar Ratio: -0.04
# Omega Ratio: 0.99
# 📈 Total short return: -86.24
#
#
# 📊 Total statistic:
# Total trades: 1257 (604 longs + 653 shorts)
# Sharpe Ratio: -1.05
# Calmar Ratio: -0.40
# Omega Ratio: 0.94
# Max Drawdown: -2127.80 (-21.12%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,318.95
# Total return: -16.81%