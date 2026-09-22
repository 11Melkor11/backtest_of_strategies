import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict
from collections import deque


class MARKETFIStrategy:
    """MARKETFI (Market Facilitation Index) strategy using TA-Lib

    MARKETFI = (high - low) / volume — price efficiency per volume.
    4 states: Green, Fade, Fake, Squat.

    Signal: Squat-to-Green reversal (Bill Williams).
    - Squat bar (MFI ↓, Vol ↑) → energy building
    - Green bar (MFI ↑, Vol ↑) within 3 bars → direction confirmed
    """

    def __init__(self,
                 lookback_bars: int = 425,
                 squat_percentile: float = 20.0,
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
        self.lookback_bars = lookback_bars
        self.squat_percentile = squat_percentile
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
        self.marketfi_series = None
        self.volume_series = None
        self.high_array = None
        self.low_array = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling history
        self.marketfi_history = deque(maxlen=lookback_bars)
        self.volume_history = deque(maxlen=lookback_bars)

        # Squat detection state
        self.squat_bar_high = None
        self.squat_bar_low = None
        self.squat_bar_index = None
        self.squat_active = False

        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute MARKETFI + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)
        volume = data['volume'].values.astype(np.float64)

        # Store for later use
        self.high_array = high
        self.low_array = low
        self.volume_series = volume

        # MARKETFI
        marketfi_result = talib.MARKETFI(high, low, volume)

        if marketfi_result is not None:
            self.marketfi_series = marketfi_result
            valid = int(np.sum(~np.isnan(self.marketfi_series)))
            print(f"  ✅ MARKETFI: {valid} valid values")

            valid_mfi = self.marketfi_series[~np.isnan(self.marketfi_series)]
            if len(valid_mfi) > 0:
                print(f"📊 MARKETFI stats: min={valid_mfi.min():.6e}, max={valid_mfi.max():.6e}, "
                      f"mean={valid_mfi.mean():.6e}")
        else:
            print("  ❌ MARKETFI calculation failed")
            self.marketfi_series = np.full(len(data), np.nan)

        # ATR
        atr_result = talib.ATR(high, low, close, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA
        if self.use_trend_filter:
            ema_result = talib.EMA(close, timeperiod=self.trend_ema_period)
            self.trend_ema_series = ema_result if ema_result is not None else np.full(len(data), np.nan)

        print(f"✅ Precomputed {len(data)} bars")

    def calculate_position_size(self, current_capital: float, price: float) -> float:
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
        if atr is not None and atr > 0 and not np.isnan(atr):
            tp_distance = atr * self.tp_atr_mult
            tp_pct = tp_distance / price
            if tp_pct < self.min_tp_pct:
                tp_distance = price * self.min_tp_pct
            return round(price + tp_distance, 2) if signal == 'long' else round(price - tp_distance, 2)
        return round(price * 1.015, 2) if signal == 'long' else round(price * 0.985, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        if atr is not None and atr > 0 and not np.isnan(atr):
            sl_distance = atr * self.sl_atr_mult
            sl_pct = sl_distance / price
            if sl_pct < self.min_sl_pct:
                sl_distance = price * self.min_sl_pct
            return round(price - sl_distance, 2) if signal == 'long' else round(price + sl_distance, 2)
        return round(price * 0.995, 2) if signal == 'long' else round(price * 1.005, 2)

    def on_position_closed(self, pnl: float = None):
        self.has_open_position = False
        self.squat_active = False
        self.squat_bar_high = None
        self.squat_bar_low = None
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None,
                         volume: float = None) -> Optional[Dict]:
        """Generate signal — Squat-to-Green detection"""
        if self.marketfi_series is None:
            return None
        if kline_index >= len(self.marketfi_series):
            return None

        current_marketfi = self.marketfi_series[kline_index]
        current_volume = self.volume_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_marketfi) or pd.isna(current_volume):
            return None

        # Add to rolling history
        self.marketfi_history.append(current_marketfi)
        self.volume_history.append(current_volume)

        if self.has_open_position:
            return None

        if len(self.marketfi_history) < self.lookback_bars:
            return None

        # Need previous bar for state comparison
        if len(self.marketfi_history) < 2 or len(self.volume_history) < 2:
            return None

        prev_marketfi = self.marketfi_history[-2]
        prev_volume = self.volume_history[-2]

        # === DETECT CURRENT BAR STATE ===
        marketfi_rising = current_marketfi > prev_marketfi
        volume_rising = current_volume > prev_volume

        is_green = marketfi_rising and volume_rising
        is_squat = (not marketfi_rising) and volume_rising  # MFI falling, volume rising

        signal = None

        # === SQUAT-TO-GREEN SEQUENCE ===
        # Step 1: Detect squat bar (energy building)
        if is_squat and not self.squat_active:
            self.squat_active = True
            self.squat_bar_high = high
            self.squat_bar_low = low
            self.squat_bar_index = kline_index

        # Step 2: Green bar within 3 bars → direction confirmed
        if self.squat_active and is_green:
            bars_since_squat = kline_index - self.squat_bar_index

            if 1 <= bars_since_squat <= 3:
                # Direction: Green bar closes above squat high (LONG) or below squat low (SHORT)
                if self.squat_bar_high is not None and high is not None:
                    if price > self.squat_bar_high:
                        signal = 'long'
                    elif price < self.squat_bar_low:
                        signal = 'short'

            # Reset squat state after processing
            self.squat_active = False
            self.squat_bar_high = None
            self.squat_bar_low = None

        # Reset squat if too much time passed (> 5 bars)
        if self.squat_active and kline_index - self.squat_bar_index > 5:
            self.squat_active = False
            self.squat_bar_high = None
            self.squat_bar_low = None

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
# All trades: 961
# Win: 244 (25.39%)
# Loss: 717 (74.61%)
# Total profit from win trades: $16262.37
# Total loss from loss trades: $17972.30
# Total PnL: $-1709.93
# Average profit per trade: $66.65
# Average loss per trade: $25.07
# Profit/loss ratio: 2.66
#
# 📋 FIRST 5 TRADES:
#   short: entry $87565.74, exit $88021.17, PnL: $-27.00 (-0.54%), reason: stop_loss
#   long: entry $87967.50, exit $89269.15, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89187.02, exit $88723.34, PnL: $-32.54 (-0.54%), reason: stop_loss
#   long: entry $89284.33, exit $90605.47, PnL: $73.08 (1.46%), reason: take_profit
#   long: entry $90434.44, exit $89964.27, PnL: $-32.67 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $63398.06, exit $63727.79, PnL: $-22.15 (-0.54%), reason: stop_loss
#   long: entry $63749.57, exit $64692.88, PnL: $59.71 (1.46%), reason: take_profit
#   long: entry $64806.48, exit $64469.55, PnL: $-26.70 (-0.54%), reason: stop_loss
#   short: entry $64274.57, exit $63323.11, PnL: $59.98 (1.46%), reason: take_profit
#   short: entry $63076.19, exit $62864.09, PnL: $15.70 (0.32%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 475
# Win Rate: 23.58%
# Profit Factor: 0.83
# Sharpe Ratio: -1.75
# Calmar Ratio: -0.74
# Omega Ratio: 0.83
# 📈 Total long return: -1554.82
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 486
# Win Rate: 27.16%
# Profit Factor: 0.98
# Sharpe Ratio: 0.01
# Calmar Ratio: -0.07
# Omega Ratio: 1.00
# 📈 Total short return: -155.11
#
#
# 📊 Total statistic:
# Total trades: 961 (475 longs + 486 shorts)
# Sharpe Ratio: -1.19
# Calmar Ratio: -0.41
# Omega Ratio: 0.92
# Max Drawdown: -2137.22 (-21.01%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,290.07
# Total return: -17.10%