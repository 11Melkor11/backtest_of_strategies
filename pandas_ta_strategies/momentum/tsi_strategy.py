import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class TSIStrategy:
    """TSI strategy — crossover Signal with zero-line regime filter

    TSI = double-smoothed momentum (Blau).
    - Less whipsaws than RSI/Stochastic
    - Zero-line regime filter is mandatory
    - Crossover TSI vs Signal is primary entry
    """

    def __init__(self,
                 fast: int = 13,  # Fast EMA
                 slow: int = 25,  # Slow EMA
                 signal_length: int = 13,  # Signal line
                 use_zero_regime: bool = True,  # Zero-line filter
                 use_trend_filter: bool = True,  # EMA200
                 trend_ema_period: int = 200,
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
        self.signal_length = signal_length
        self.use_zero_regime = use_zero_regime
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
        self.tsi_series = None
        self.signal_series = None
        self.ema_series = None
        self.atr_series = None

        # State
        self.tsi_previous = None
        self.signal_previous = None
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
        """Precompute TSI + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # TSI via pandas_ta
        tsi_result = ta.tsi(
            close=data['close'],
            fast=self.fast,
            slow=self.slow,
            signal=self.signal_length
        )

        if tsi_result is not None and len(tsi_result) > 0:
            cols = tsi_result.columns.tolist()
            print(f"  📋 TSI columns: {cols}")

            if len(cols) >= 2:
                self.tsi_series = tsi_result[cols[0]].values
                self.signal_series = tsi_result[cols[1]].values
            elif len(cols) == 1:
                self.tsi_series = tsi_result[cols[0]].values
                # Compute Signal manually
                tsi_pd = pd.Series(self.tsi_series)
                sig_result = ta.ema(tsi_pd, length=self.signal_length)
                self.signal_series = sig_result.values if sig_result is not None else self.tsi_series.copy()

            valid = int(np.sum(~np.isnan(self.tsi_series)))
            print(f"  ✅ TSI: {valid} valid values")

            valid_tsi = self.tsi_series[~np.isnan(self.tsi_series)]
            if len(valid_tsi) > 0:
                print(f"📊 TSI stats: min={valid_tsi.min():.2f}, max={valid_tsi.max():.2f}, "
                      f"mean={valid_tsi.mean():.2f}, std={valid_tsi.std():.2f}")
        else:
            print("  ❌ TSI calculation failed")
            self.tsi_series = np.full(len(data), np.nan)
            self.signal_series = np.full(len(data), np.nan)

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
        """Generate signal — TSI crossover Signal with zero-line filter"""
        self._current_bar = kline_index

        if self.tsi_series is None or self.signal_series is None:
            return None
        if kline_index >= len(self.tsi_series):
            return None

        current_tsi = self.tsi_series[kline_index]
        current_signal = self.signal_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_tsi) or pd.isna(current_signal):
            return None

        if self.has_open_position:
            self.tsi_previous = current_tsi
            self.signal_previous = current_signal
            return None

        # FILTER 1: Min bars between trades
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # FILTER 2: Cooldown after loss
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if self.tsi_previous is None or self.signal_previous is None:
            self.tsi_previous = current_tsi
            self.signal_previous = current_signal
            return None

        signal = None

        # Crossover TSI vs Signal
        if self.tsi_previous <= self.signal_previous and current_tsi > current_signal:
            signal = 'long'
        elif self.tsi_previous >= self.signal_previous and current_tsi < current_signal:
            signal = 'short'

        self.tsi_previous = current_tsi
        self.signal_previous = current_signal

        if signal is None:
            return None

        # FILTER 3: Zero-line regime filter
        if self.use_zero_regime:
            if signal == 'long' and current_tsi < 0:
                return None
            if signal == 'short' and current_tsi > 0:
                return None

        # FILTER 4: Trend filter (EMA200)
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
# All trades: 718
# Win: 182 (25.35%)
# Loss: 536 (74.65%)
# Total profit from win trades: $13758.18
# Total loss from loss trades: $15321.52
# Total PnL: $-1563.33
# Average profit per trade: $75.59
# Average loss per trade: $28.58
# Profit/loss ratio: 2.64
#
# 📋 FIRST 5 TRADES:
#   long: entry $87739.77, exit $89038.06, PnL: $72.98 (1.46%), reason: take_profit
#   long: entry $89075.01, exit $88611.91, PnL: $-40.79 (-0.54%), reason: stop_loss
#   long: entry $89001.80, exit $88539.09, PnL: $-27.08 (-0.54%), reason: stop_loss
#   long: entry $90332.53, exit $89862.89, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $89942.29, exit $89474.68, PnL: $-26.94 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $64062.09, exit $64395.28, PnL: $-22.81 (-0.54%), reason: stop_loss
#   long: entry $64855.68, exit $64518.50, PnL: $-22.74 (-0.54%), reason: stop_loss
#   short: entry $64264.57, exit $63313.27, PnL: $61.34 (1.46%), reason: take_profit
#   short: entry $62603.84, exit $62929.44, PnL: $-34.28 (-0.54%), reason: stop_loss
#   short: entry $63002.70, exit $62864.09, PnL: $8.43 (0.20%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 353
# Win Rate: 22.66%
# Profit Factor: 0.77
# Sharpe Ratio: -1.94
# Calmar Ratio: -0.97
# Omega Ratio: 0.79
# 📈 Total long return: -1796.63
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 365
# Win Rate: 27.95%
# Profit Factor: 1.03
# Sharpe Ratio: 0.33
# Calmar Ratio: 0.13
# Omega Ratio: 1.04
# 📈 Total short return: 233.30
#
#
# 📊 Total statistic:
# Total trades: 718 (353 longs + 365 shorts)
# Sharpe Ratio: -1.07
# Calmar Ratio: -0.42
# Omega Ratio: 0.91
# Max Drawdown: -1869.85 (-18.46%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,436.67
# Total return: -15.63%