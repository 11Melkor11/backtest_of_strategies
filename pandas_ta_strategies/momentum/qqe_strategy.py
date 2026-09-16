import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class QQEStrategy:
    """QQE strategy — zero-line crossover (QQE vs 50)

    pandas_ta qqe() returns 3 columns:
    - QQE line (smoothed RSI, oscillates around 50)
    - Long trailing line
    - Short trailing line

    Using zero-line crossover (QQE vs 50) — simpler and more reliable
    than trailing line crossover, which rarely triggers in pandas_ta.
    """

    def __init__(self,
                 length: int = 14,
                 smooth: int = 5,
                 factor: float = 4.236,
                 mamode: str = "ema",
                 use_trend_filter: bool = True,
                 trend_ema_period: int = 200,
                 min_bars_between: int = 60,
                 cooldown_after_loss: int = 120,
                 atr_period: int = 14,
                 sl_atr_mult: float = 1.0,
                 tp_atr_mult: float = 3.0,
                 min_sl_pct: float = 0.005,
                 min_tp_pct: float = 0.015,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.95,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True):
        """Strategy initialization"""
        self.length = length
        self.smooth = smooth
        self.factor = factor
        self.mamode = mamode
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
        self.pyramid_multiplier = pyramid_multiplier
        self.reset_after_loss = reset_after_loss

        # Precomputed arrays
        self.qqe_series = None
        self.ema_series = None
        self.atr_series = None

        # State
        self.qqe_previous = None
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
        """Precompute QQE + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # QQE
        qqe_result = ta.qqe(
            close=data['close'],
            length=self.length,
            smooth=self.smooth,
            factor=self.factor,
            mamode=self.mamode
        )

        if qqe_result is not None and len(qqe_result) > 0:
            cols = qqe_result.columns.tolist()
            # First column = QQE line
            self.qqe_series = qqe_result[cols[0]].values

            valid = int(np.sum(~np.isnan(self.qqe_series)))
            print(f"  ✅ QQE: {valid} valid values")
        else:
            print("  ❌ QQE calculation failed")
            self.qqe_series = np.full(len(data), np.nan)

        # ATR
        atr_result = ta.atr(
            high=data['high'], low=data['low'], close=data['close'],
            length=self.atr_period
        )
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        # EMA200
        if self.use_trend_filter:
            ema_result = ta.ema(close=data['close'], length=self.trend_ema_period)
            self.ema_series = ema_result.values if ema_result is not None else np.full(len(data), np.nan)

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
        """Generate signal — QQE zero-line crossover (vs 50)"""
        self._current_bar = kline_index

        if self.qqe_series is None:
            return None
        if kline_index >= len(self.qqe_series):
            return None

        current_qqe = self.qqe_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_qqe):
            return None

        if self.has_open_position:
            self.qqe_previous = current_qqe
            return None

        # FILTER 1: Min bars between trades
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # FILTER 2: Cooldown after loss
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if self.qqe_previous is None:
            self.qqe_previous = current_qqe
            return None

        signal = None

        # === SIGNAL LOGIC: zero-line crossover (50) ===
        if self.qqe_previous <= 50 and current_qqe > 50:
            signal = 'long'
        elif self.qqe_previous >= 50 and current_qqe < 50:
            signal = 'short'

        self.qqe_previous = current_qqe

        if signal is None:
            return None

        # FILTER 3: Trend filter (EMA200)
        if self.use_trend_filter and self.ema_series is not None:
            current_ema = self.ema_series[kline_index]
            if not np.isnan(current_ema):
                if signal == 'long' and price < current_ema:
                    return None
                if signal == 'short' and price > current_ema:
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
# All trades: 680
# Win: 175 (25.74%)
# Loss: 505 (74.26%)
# Total profit from win trades: $13536.09
# Total loss from loss trades: $14943.00
# Total PnL: $-1406.91
# Average profit per trade: $77.35
# Average loss per trade: $29.59
# Profit/loss ratio: 2.61
#
# 📋 FIRST 5 TRADES:
#   short: entry $87793.02, exit $88249.63, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88147.11, exit $89451.42, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89733.77, exit $89267.25, PnL: $-40.68 (-0.54%), reason: stop_loss
#   long: entry $89670.17, exit $90997.02, PnL: $73.02 (1.46%), reason: take_profit
#   long: entry $91259.23, exit $92609.59, PnL: $110.33 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $63883.49, exit $64828.78, PnL: $62.28 (1.46%), reason: take_profit
#   long: entry $64908.89, exit $64571.43, PnL: $-34.81 (-0.54%), reason: stop_loss
#   short: entry $64243.48, exit $63292.48, PnL: $62.51 (1.46%), reason: take_profit
#   short: entry $62741.93, exit $63068.25, PnL: $-34.93 (-0.54%), reason: stop_loss
#   short: entry $62946.30, exit $62864.09, PnL: $4.75 (0.11%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 351
# Win Rate: 23.93%
# Profit Factor: 0.83
# Sharpe Ratio: -1.34
# Calmar Ratio: -0.79
# Omega Ratio: 0.85
# 📈 Total long return: -1301.21
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 329
# Win Rate: 27.66%
# Profit Factor: 0.99
# Sharpe Ratio: 0.18
# Calmar Ratio: -0.06
# Omega Ratio: 1.02
# 📈 Total short return: -105.70
#
#
# 📊 Total statistic:
# Total trades: 680 (351 longs + 329 shorts)
# Sharpe Ratio: -0.81
# Calmar Ratio: -0.43
# Omega Ratio: 0.93
# Max Drawdown: -1676.90 (-16.42%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,593.09
# Total return: -14.07%