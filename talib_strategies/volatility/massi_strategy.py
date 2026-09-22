import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict
from collections import deque


class MASSIStrategy:
    """MASSI (Mass Index) strategy using TA-Lib

    MASSI = SUM(EMA1/EMA2, 25) — volatility bulge reversal predictor.
    - Bulge > 27 → reversal forming
    - Drop below 26.5 → reversal confirmed

    Signal: percentile-based bulge detection (contrarian).
    """

    def __init__(self,
                 timeperiod: int = 25,
                 bulge_percentile: float = 90.0,
                 lookback_bars: int = 425,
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
        self.timeperiod = timeperiod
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

        # Rolling MASSI history
        self.massi_history = deque(maxlen=lookback_bars)

        # State for bulge detection
        self.bulge_active = False
        self.massi_previous = None

        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute MASSI + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)

        # MASSI — TA-Lib uses fastperiod/slowperiod
        massi_result = talib.MASSI(
            high, low,
            fastperiod=9,  # EMA period (default)
            slowperiod=self.timeperiod  # SUM period (25 default)
        )

        if massi_result is not None:
            self.massi_series = massi_result
            valid = int(np.sum(~np.isnan(self.massi_series)))
            print(f"  ✅ MASSI(9/{self.timeperiod}): {valid} valid values")

            valid_massi = self.massi_series[~np.isnan(self.massi_series)]
            if len(valid_massi) > 0:
                print(f"📊 MASSI stats: min={valid_massi.min():.4f}, max={valid_massi.max():.4f}, "
                      f"mean={valid_massi.mean():.4f}")
        else:
            print("  ❌ MASSI calculation failed")
            self.massi_series = np.full(len(data), np.nan)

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
        self.bulge_active = False
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — MASSI bulge detection (contrarian)"""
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

        # Bulge detection:
        # 1. MASSI enters bulge zone (>= threshold) → arm reversal
        # 2. MASSI exits bulge (drops below threshold) → confirmed reversal
        is_bulge = current_massi >= bulge_threshold

        if is_bulge and not self.bulge_active:
            self.bulge_active = True

        # Bulge ending → trade
        if self.bulge_active and not is_bulge:
            # Contrarian: direction depends on trend
            # If price above EMA → expect reversal DOWN → SHORT
            # If price below EMA → expect reversal UP → LONG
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
# All trades: 770
# Win: 187 (24.29%)
# Loss: 583 (75.71%)
# Total profit from win trades: $13799.00
# Total loss from loss trades: $15866.34
# Total PnL: $-2067.34
# Average profit per trade: $73.79
# Average loss per trade: $27.21
# Profit/loss ratio: 2.71
#
# 📋 FIRST 5 TRADES:
#   short: entry $87686.03, exit $88142.08, PnL: $-27.00 (-0.54%), reason: stop_loss
#   short: entry $88293.37, exit $88752.58, PnL: $-26.93 (-0.54%), reason: stop_loss
#   long: entry $88419.04, exit $89727.38, PnL: $72.59 (1.46%), reason: take_profit
#   short: entry $89868.41, exit $88538.09, PnL: $87.78 (1.46%), reason: take_profit
#   long: entry $89151.51, exit $90470.69, PnL: $88.51 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $65051.69, exit $64088.74, PnL: $57.88 (1.46%), reason: take_profit
#   long: entry $63953.39, exit $63620.90, PnL: $-25.87 (-0.54%), reason: stop_loss
#   long: entry $63673.57, exit $63342.53, PnL: $-21.49 (-0.54%), reason: stop_loss
#   long: entry $63286.43, exit $62957.40, PnL: $-21.43 (-0.54%), reason: stop_loss
#   long: entry $62589.96, exit $62851.51, PnL: $15.75 (0.40%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 399
# Win Rate: 23.56%
# Profit Factor: 0.82
# Sharpe Ratio: -1.65
# Calmar Ratio: -0.52
# Omega Ratio: 0.83
# 📈 Total long return: -1464.10
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 371
# Win Rate: 25.07%
# Profit Factor: 0.92
# Sharpe Ratio: -0.86
# Calmar Ratio: -0.22
# Omega Ratio: 0.90
# 📈 Total short return: -603.24
#
#
# 📊 Total statistic:
# Total trades: 770 (399 longs + 371 shorts)
# Sharpe Ratio: -1.78
# Calmar Ratio: -0.37
# Omega Ratio: 0.87
# Max Drawdown: -2992.72 (-27.78%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $7,932.66
# Total return: -20.67%