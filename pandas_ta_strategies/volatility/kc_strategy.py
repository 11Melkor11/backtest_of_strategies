import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class KeltnerStrategy:
    """Keltner Channel strategy — breakout with prev-bar channels

    Keltner Channels = EMA ± scalar × ATR.
    - Price > prev Upper → LONG
    - Price < prev Lower → SHORT

    Uses PREVIOUS bar channels for valid breakout detection.
    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 length: int = 20,
                 scalar: float = 2.0,
                 mamode: str = "ema",
                 atr_length: int = 10,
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
        self.scalar = scalar
        self.mamode = mamode
        self.atr_length = atr_length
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
        self.upper_series = None
        self.middle_series = None
        self.lower_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute Keltner + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        kc_result = ta.kc(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            length=self.length,
            scalar=self.scalar,
            mamode=self.mamode,
            atr_length=self.atr_length
        )

        if kc_result is not None and len(kc_result) > 0:
            cols = kc_result.columns.tolist()
            print(f"  📋 Keltner columns: {cols}")

            lower_col = [c for c in cols if 'KCLe' in c or 'KCL' in c]
            middle_col = [c for c in cols if 'KCBe' in c or 'KCB' in c]
            upper_col = [c for c in cols if 'KCUe' in c or 'KCU' in c]

            if lower_col:
                self.lower_series = kc_result[lower_col[0]].values
            if middle_col:
                self.middle_series = kc_result[middle_col[0]].values
            if upper_col:
                self.upper_series = kc_result[upper_col[0]].values

            valid = int(np.sum(~np.isnan(self.upper_series))) if self.upper_series is not None else 0
            print(f"  ✅ Keltner: {valid} valid values")

            # Sanity check
            if self.upper_series is not None and self.lower_series is not None:
                sample_idx = 1000
                if sample_idx < len(self.upper_series):
                    print(f"  📊 Sample: UPPER={self.upper_series[sample_idx]:.2f}, "
                          f"MIDDLE={self.middle_series[sample_idx]:.2f}, "
                          f"LOWER={self.lower_series[sample_idx]:.2f}")
        else:
            print("  ❌ Keltner calculation failed")
            self.upper_series = np.full(len(data), np.nan)
            self.middle_series = np.full(len(data), np.nan)
            self.lower_series = np.full(len(data), np.nan)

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
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — Keltner breakout (prev bar)"""
        if self.upper_series is None or self.lower_series is None:
            return None
        if kline_index < 1:
            return None
        if kline_index >= len(self.upper_series):
            return None

        # Use PREVIOUS bar's channels — price can break them
        prev_upper = self.upper_series[kline_index - 1]
        prev_lower = self.lower_series[kline_index - 1]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(prev_upper) or pd.isna(prev_lower):
            return None

        if self.has_open_position:
            return None

        signal = None

        # Breakout above PREVIOUS upper → LONG
        if price > prev_upper:
            signal = 'long'
        # Breakout below PREVIOUS lower → SHORT
        elif price < prev_lower:
            signal = 'short'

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
# All trades: 1274
# Win: 338 (26.53%)
# Loss: 936 (73.47%)
# Total profit from win trades: $24360.72
# Total loss from loss trades: $25229.40
# Total PnL: $-868.68
# Average profit per trade: $72.07
# Average loss per trade: $26.95
# Profit/loss ratio: 2.67
#
# 📋 FIRST 5 TRADES:
#   long: entry $87775.28, exit $89074.09, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89107.91, exit $88644.63, PnL: $-32.63 (-0.54%), reason: stop_loss
#   short: entry $88501.15, exit $88961.45, PnL: $-27.11 (-0.54%), reason: stop_loss
#   long: entry $89339.03, exit $88874.56, PnL: $-27.03 (-0.54%), reason: stop_loss
#   long: entry $89462.45, exit $90786.22, PnL: $72.88 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $64818.62, exit $63859.11, PnL: $66.05 (1.46%), reason: take_profit
#   short: entry $63837.42, exit $62892.43, PnL: $79.84 (1.46%), reason: take_profit
#   short: entry $62868.81, exit $63195.80, PnL: $-29.79 (-0.54%), reason: stop_loss
#   long: entry $63206.12, exit $62877.51, PnL: $-24.73 (-0.54%), reason: stop_loss
#   short: entry $62798.12, exit $62864.09, PnL: $-5.71 (-0.13%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 619
# Win Rate: 25.20%
# Profit Factor: 0.90
# Sharpe Ratio: -1.02
# Calmar Ratio: -0.89
# Omega Ratio: 0.91
# 📈 Total long return: -1190.24
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 655
# Win Rate: 27.79%
# Profit Factor: 1.03
# Sharpe Ratio: 0.45
# Calmar Ratio: 0.24
# Omega Ratio: 1.04
# 📈 Total short return: 321.56
#
#
# 📊 Total statistic:
# Total trades: 1274 (619 longs + 655 shorts)
# Sharpe Ratio: -0.37
# Calmar Ratio: -0.32
# Omega Ratio: 0.98
# Max Drawdown: -1358.96 (-13.32%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,131.32
# Total return: -8.69%