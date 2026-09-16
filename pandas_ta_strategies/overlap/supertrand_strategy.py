import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class SupertrendStrategy:
    """Supertrend strategy — flip signal with trend filter

    Uses pandas_ta ta.supertrend() which returns 4 columns:
    - SUPERT: trend line
    - SUPERTd: direction (1 = up, -1 = down)
    - SUPERTl: long band
    - SUPERTs: short band

    Signal: direction flip.
    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 length: int = 7,
                 multiplier: float = 3.0,
                 atr_mamode: str = "rma",
                 use_trend_filter: bool = True,
                 trend_ema_period: int = 200,
                 min_bars_between: int = 60,
                 cooldown_after_loss: int = 120,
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
        self.multiplier = multiplier
        self.atr_mamode = atr_mamode
        self.use_trend_filter = use_trend_filter
        self.trend_ema_period = trend_ema_period
        self.min_bars_between = min_bars_between
        self.cooldown_after_loss = cooldown_after_loss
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
        self.dir_series = None  # Direction (1 = up, -1 = down)
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.dir_previous = None
        self.has_open_position = False
        self.current_capital = None
        self.last_trade_bar = -999999
        self.last_close_bar = -999999
        self._current_bar = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute Supertrend + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        st_result = ta.supertrend(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            length=self.length,
            multiplier=self.multiplier,
            atr_mamode=self.atr_mamode
        )

        if st_result is not None and len(st_result) > 0:
            cols = st_result.columns.tolist()
            print(f"  📋 Supertrend columns: {cols}")

            # Extract direction column (SUPERTd_*)
            dir_col = [c for c in cols if c.startswith('SUPERTd')]
            if dir_col:
                self.dir_series = st_result[dir_col[0]].values
                valid = int(np.sum(~np.isnan(self.dir_series)))
                print(f"  ✅ Direction from column: {dir_col[0]}, {valid} valid values")
            else:
                print("  ❌ Direction column SUPERTd not found")
                self.dir_series = np.full(len(data), np.nan)
        else:
            print("  ❌ Supertrend calculation failed")
            self.dir_series = np.full(len(data), np.nan)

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
        self.last_close_bar = self._current_bar
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — Supertrend direction flip"""
        self._current_bar = kline_index

        if self.dir_series is None:
            return None
        if kline_index >= len(self.dir_series):
            return None

        current_dir = self.dir_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_dir):
            return None

        if self.has_open_position:
            self.dir_previous = current_dir
            return None

        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if self.dir_previous is None:
            self.dir_previous = current_dir
            return None

        signal = None
        # Flip to up → LONG
        if self.dir_previous < 0 and current_dir > 0:
            signal = 'long'
        # Flip to down → SHORT
        elif self.dir_previous > 0 and current_dir < 0:
            signal = 'short'

        self.dir_previous = current_dir

        if signal is None:
            return None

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
        self.last_trade_bar = kline_index
        return position


# 🔍 TRADES DEBUG:
# All trades: 675
# Win: 187 (27.70%)
# Loss: 488 (72.30%)
# Total profit from win trades: $14324.39
# Total loss from loss trades: $14135.97
# Total PnL: $188.42
# Average profit per trade: $76.60
# Average loss per trade: $28.97
# Profit/loss ratio: 2.64
#
# 📋 FIRST 5 TRADES:
#   short: entry $87680.43, exit $88136.46, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88135.51, exit $89439.66, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89531.75, exit $89066.28, PnL: $-32.54 (-0.54%), reason: stop_loss
#   long: entry $89962.30, exit $89494.58, PnL: $-27.03 (-0.54%), reason: stop_loss
#   long: entry $89722.57, exit $91050.19, PnL: $72.88 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $64090.21, exit $65038.56, PnL: $73.74 (1.46%), reason: take_profit
#   long: entry $64773.28, exit $64436.53, PnL: $-32.97 (-0.54%), reason: stop_loss
#   short: entry $64243.48, exit $63292.48, PnL: $74.07 (1.46%), reason: take_profit
#   short: entry $62772.62, exit $63099.10, PnL: $-33.11 (-0.54%), reason: stop_loss
#   short: entry $62918.21, exit $62864.09, PnL: $3.36 (0.07%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 343
# Win Rate: 25.95%
# Profit Factor: 0.94
# Sharpe Ratio: -0.44
# Calmar Ratio: -0.39
# Omega Ratio: 0.95
# 📈 Total long return: -435.95
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 332
# Win Rate: 29.52%
# Profit Factor: 1.09
# Sharpe Ratio: 0.92
# Calmar Ratio: 0.56
# Omega Ratio: 1.12
# 📈 Total short return: 624.38
#
#
# 📊 Total statistic:
# Total trades: 675 (343 longs + 332 shorts)
# Sharpe Ratio: 0.35
# Calmar Ratio: 0.08
# Omega Ratio: 1.03
# Max Drawdown: -1205.00 (-11.08%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,188.42
# Total return: 1.88%