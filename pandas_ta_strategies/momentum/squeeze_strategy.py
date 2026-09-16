import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class SqueezeStrategy:
    """TTM Squeeze strategy — fire signal with momentum direction

    Squeeze ON = BB inside KC (low volatility, coil)
    Squeeze OFF (fire) = BB outside KC (volatility release)

    Signal logic:
    - LONG: squeeze fires (ON→OFF) AND momentum histogram > 0
    - SHORT: squeeze fires (ON→OFF) AND momentum histogram < 0
    """

    def __init__(self,
                 bb_length: int = 20,
                 bb_std: float = 2.0,
                 kc_length: int = 20,
                 kc_scalar: float = 1.5,
                 mom_length: int = 12,
                 mom_smooth: int = 6,
                 lazybear: bool = False,  # Carter's vs LazyBear
                 use_momentum_sign: bool = True,  # Require momentum > 0 for long
                 min_squeeze_bars: int = 4,  # Min bars in squeeze before fire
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
        self.bb_length = bb_length
        self.bb_std = bb_std
        self.kc_length = kc_length
        self.kc_scalar = kc_scalar
        self.mom_length = mom_length
        self.mom_smooth = mom_smooth
        self.lazybear = lazybear
        self.use_momentum_sign = use_momentum_sign
        self.min_squeeze_bars = min_squeeze_bars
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
        self.squeeze_on_series = None
        self.squeeze_off_series = None
        self.mom_series = None
        self.atr_series = None

        # State
        self.squeeze_on_previous = False
        self.squeeze_bars_count = 0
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
        """Precompute Squeeze + ATR vectorized"""
        print("🔧 Precomputing indicators...")

        # Squeeze via pandas_ta
        squeeze_result = ta.squeeze(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            bb_length=self.bb_length,
            bb_std=self.bb_std,
            kc_length=self.kc_length,
            kc_scalar=self.kc_scalar,
            mom_length=self.mom_length,
            mom_smooth=self.mom_smooth,
            lazybear=self.lazybear
        )

        if squeeze_result is not None and len(squeeze_result) > 0:
            cols = squeeze_result.columns.tolist()
            print(f"  📋 Squeeze columns: {cols}")

            # Extract SQZ_ON, SQZ_OFF, and momentum (SQZ)
            sqz_on_col = [c for c in cols if 'SQZ_ON' in c]
            sqz_off_col = [c for c in cols if 'SQZ_OFF' in c]
            sqz_col = [c for c in cols if c == 'SQZ' or 'SQZ_' in c and 'ON' not in c and 'OFF' not in c]

            if sqz_on_col and sqz_off_col:
                self.squeeze_on_series = squeeze_result[sqz_on_col[0]].values
                self.squeeze_off_series = squeeze_result[sqz_off_col[0]].values
                print(f"  ✅ SQZ_ON / SQZ_OFF extracted")

            if sqz_col:
                self.mom_series = squeeze_result[sqz_col[0]].values
                print(f"  ✅ Momentum (SQZ) extracted")
            elif len(cols) > 0:
                # Fallback: last column might be momentum
                self.mom_series = squeeze_result[cols[-1]].values
                print(f"  ⚠️ Using last column as momentum: {cols[-1]}")

            valid = int(np.sum(~np.isnan(self.mom_series))) if self.mom_series is not None else 0
            print(f"  ✅ Squeeze: {valid} valid momentum values")
        else:
            print("  ❌ Squeeze calculation failed")
            self.squeeze_on_series = np.zeros(len(data), dtype=bool)
            self.squeeze_off_series = np.ones(len(data), dtype=bool)
            self.mom_series = np.full(len(data), np.nan)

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
        """Generate signal — squeeze fire with momentum direction"""
        self._current_bar = kline_index

        if self.mom_series is None or self.squeeze_on_series is None:
            return None
        if kline_index >= len(self.mom_series):
            return None

        current_mom = self.mom_series[kline_index]
        current_on = self.squeeze_on_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_mom):
            return None

        # Track squeeze bars count
        if current_on:
            self.squeeze_bars_count += 1
        else:
            # Squeeze just fired (was ON, now OFF)
            fired = self.squeeze_on_previous and not current_on
            squeeze_duration = self.squeeze_bars_count
            self.squeeze_bars_count = 0

            self.squeeze_on_previous = current_on

            if self.has_open_position:
                return None

            if not fired:
                return None

            # Require minimum squeeze duration
            if squeeze_duration < self.min_squeeze_bars:
                return None

            # FILTER 1: Min bars between trades
            if kline_index - self.last_trade_bar < self.min_bars_between:
                return None

            # FILTER 2: Cooldown after loss
            if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
                return None

            # === SIGNAL: momentum direction ===
            signal = None
            if current_mom > 0:
                signal = 'long'
            elif current_mom < 0:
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
            self.trades_count += 1
            self.last_trade_bar = kline_index
            return position

        self.squeeze_on_previous = current_on
        return None

# 🔍 TRADES DEBUG:
# All trades: 623
# Win: 166 (26.65%)
# Loss: 457 (73.35%)
# Total profit from win trades: $13621.34
# Total loss from loss trades: $13952.76
# Total PnL: $-331.41
# Average profit per trade: $82.06
# Average loss per trade: $30.53
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   short: entry $87930.21, exit $88387.54, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88499.95, exit $89809.49, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89488.95, exit $89023.70, PnL: $-40.68 (-0.54%), reason: stop_loss
#   short: entry $90171.08, exit $90640.06, PnL: $-27.02 (-0.54%), reason: stop_loss
#   short: entry $91145.78, exit $91619.83, PnL: $-26.95 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64026.50, exit $63693.63, PnL: $-25.87 (-0.54%), reason: stop_loss
#   long: entry $64131.21, exit $65080.16, PnL: $69.76 (1.46%), reason: take_profit
#   short: entry $64720.43, exit $65057.04, PnL: $-39.00 (-0.54%), reason: stop_loss
#   short: entry $64410.36, exit $63456.90, PnL: $70.01 (1.46%), reason: take_profit
#   long: entry $62750.17, exit $62851.51, PnL: $10.25 (0.14%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 305
# Win Rate: 23.28%
# Profit Factor: 0.79
# Sharpe Ratio: -1.63
# Calmar Ratio: -1.08
# Omega Ratio: 0.81
# 📈 Total long return: -1513.58
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 318
# Win Rate: 29.87%
# Profit Factor: 1.18
# Sharpe Ratio: 1.12
# Calmar Ratio: 0.84
# Omega Ratio: 1.15
# 📈 Total short return: 1182.17
#
#
# 📊 Total statistic:
# Total trades: 623 (305 longs + 318 shorts)
# Sharpe Ratio: -0.26
# Calmar Ratio: -0.12
# Omega Ratio: 0.98
# Max Drawdown: -1473.98 (-13.95%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,668.59
# Total return: -3.31%