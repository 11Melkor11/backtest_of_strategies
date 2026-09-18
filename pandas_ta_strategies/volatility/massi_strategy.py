import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class MassIndexStrategy:
    """Mass Index strategy — bulge detection with direction filter

    Mass Index predicts trend reversals via volatility bulge.
    - Bulge (MASSI > threshold) → reversal forming
    - Drop below threshold → reversal confirmed

    Direction: use price action vs EMA200 for direction.
    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 fast: int = 9,
                 slow: int = 9,
                 length: int = 25,
                 bulge_percentile: float = 90.0,  # Rolling percentile for bulge
                 lookback_bars: int = 425,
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
        self.fast = fast
        self.slow = slow
        self.length = length
        self.bulge_percentile = bulge_percentile
        self.lookback_bars = lookback_bars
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
        self.massi_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling Mass Index history
        self.massi_history = deque(maxlen=lookback_bars)

        # State
        self.massi_previous = None
        self.bulge_active = False
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute Mass Index + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        massi_result = ta.massi(
            high=data['high'],
            low=data['low'],
            fast=self.fast,
            slow=self.slow,
            length=self.length
        )

        if massi_result is not None and len(massi_result) > 0:
            self.massi_series = massi_result.values
            valid = int(np.sum(~np.isnan(self.massi_series)))
            print(f"  ✅ Mass Index({self.fast}/{self.slow}/{self.length}): {valid} valid values")

            valid_massi = self.massi_series[~np.isnan(self.massi_series)]
            if len(valid_massi) > 0:
                print(f"📊 MASSI stats: min={valid_massi.min():.2f}, max={valid_massi.max():.2f}, "
                      f"mean={valid_massi.mean():.2f}")
        else:
            print("  ❌ Mass Index calculation failed")
            self.massi_series = np.full(len(data), np.nan)

        # ATR
        atr_result = ta.atr(high=data['high'], low=data['low'], close=data['close'],
                            length=self.atr_period)
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA200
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
        self.bulge_active = False
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — Mass Index bulge detection"""
        if self.massi_series is None:
            return None
        if kline_index >= len(self.massi_series):
            return None

        current_massi = self.massi_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_massi):
            return None

        # Add to rolling history
        self.massi_history.append(current_massi)

        if self.has_open_position:
            self.massi_previous = current_massi
            return None

        if len(self.massi_history) < self.lookback_bars:
            self.massi_previous = current_massi
            return None

        # Rolling percentile threshold
        massi_array = np.array(self.massi_history)
        bulge_threshold = float(np.percentile(massi_array, self.bulge_percentile))

        signal = None

        # Detect bulge state
        is_bulge = current_massi >= bulge_threshold
        was_bulge = self.massi_previous is not None and self.massi_previous >= bulge_threshold

        # Bulge forming → arm reversal detection
        if is_bulge and not self.bulge_active:
            self.bulge_active = True

        # Bulge ending (drop below) → reversal confirmed → TRADE
        if self.bulge_active and not is_bulge:
            # Use trend filter for direction
            # If price above EMA → we expect reversal DOWN → SHORT
            # If price below EMA → we expect reversal UP → LONG
            if self.trend_ema_series is not None:
                current_ema = self.trend_ema_series[kline_index]
                if not np.isnan(current_ema):
                    if price > current_ema:
                        signal = 'short'  # Reversal down from uptrend
                    else:
                        signal = 'long'  # Reversal up from downtrend

            self.bulge_active = False

        self.massi_previous = current_massi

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
# All trades: 915
# Win: 232 (25.36%)
# Loss: 683 (74.64%)
# Total profit from win trades: $16171.05
# Total loss from loss trades: $17657.02
# Total PnL: $-1485.97
# Average profit per trade: $69.70
# Average loss per trade: $25.85
# Profit/loss ratio: 2.70
#
# 📋 FIRST 5 TRADES:
#   long: entry $87615.36, exit $88911.81, PnL: $72.99 (1.46%), reason: take_profit
#   short: entry $88824.52, exit $89286.50, PnL: $-32.64 (-0.54%), reason: stop_loss
#   short: entry $89147.68, exit $89611.34, PnL: $-27.11 (-0.54%), reason: stop_loss
#   short: entry $89460.95, exit $89926.24, PnL: $-27.04 (-0.54%), reason: stop_loss
#   short: entry $90506.65, exit $90977.38, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $64755.92, exit $65092.72, PnL: $-22.97 (-0.54%), reason: stop_loss
#   short: entry $65067.49, exit $64104.30, PnL: $61.95 (1.46%), reason: take_profit
#   long: entry $64038.50, exit $63705.57, PnL: $-27.68 (-0.54%), reason: stop_loss
#   long: entry $63687.67, exit $63356.55, PnL: $-23.00 (-0.54%), reason: stop_loss
#   long: entry $62563.06, exit $62851.51, PnL: $18.74 (0.44%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 474
# Win Rate: 23.84%
# Profit Factor: 0.85
# Sharpe Ratio: -1.63
# Calmar Ratio: -0.65
# Omega Ratio: 0.84
# 📈 Total long return: -1373.89
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 441
# Win Rate: 26.98%
# Profit Factor: 0.99
# Sharpe Ratio: -0.01
# Calmar Ratio: -0.05
# Omega Ratio: 1.00
# 📈 Total short return: -112.08
#
#
# 📊 Total statistic:
# Total trades: 915 (474 longs + 441 shorts)
# Sharpe Ratio: -1.15
# Calmar Ratio: -0.35
# Omega Ratio: 0.92
# Max Drawdown: -2212.43 (-21.10%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,514.03
# Total return: -14.86%