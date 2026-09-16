import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class TRIXStrategy:
    """TRIX strategy — crossover Signal with zero-line regime filter

    TRIX = triple-smoothed EMA rate of change.
    - Low noise, but significant lag
    - Zero-line regime filter: never trade against it
    - Crossover TRIX vs Signal is the primary entry
    """

    def __init__(self,
                 length: int = 18,  # Classic TRIX
                 signal_length: int = 9,  # Signal line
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
        self.length = length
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
        self.trix_series = None
        self.signal_series = None
        self.ema_series = None
        self.atr_series = None

        # State
        self.trix_previous = None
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
        """Precompute TRIX + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # TRIX via pandas_ta
        trix_result = ta.trix(
            close=data['close'],
            length=self.length,
            signal=self.signal_length
        )

        if trix_result is not None and len(trix_result) > 0:
            cols = trix_result.columns.tolist()
            print(f"  📋 TRIX columns: {cols}")

            # First column = TRIX, second = Signal
            if len(cols) >= 2:
                self.trix_series = trix_result[cols[0]].values
                self.signal_series = trix_result[cols[1]].values
            elif len(cols) == 1:
                self.trix_series = trix_result[cols[0]].values
                # Compute Signal manually
                trix_pd = pd.Series(self.trix_series)
                sig_result = ta.ema(trix_pd, length=self.signal_length)
                self.signal_series = sig_result.values if sig_result is not None else self.trix_series.copy()

            valid = int(np.sum(~np.isnan(self.trix_series)))
            print(f"  ✅ TRIX: {valid} valid values")

            valid_trix = self.trix_series[~np.isnan(self.trix_series)]
            if len(valid_trix) > 0:
                print(f"📊 TRIX stats: min={valid_trix.min():.4f}, max={valid_trix.max():.4f}, "
                      f"mean={valid_trix.mean():.4f}, std={valid_trix.std():.4f}")
        else:
            print("  ❌ TRIX calculation failed")
            self.trix_series = np.full(len(data), np.nan)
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
        """Generate signal — TRIX crossover Signal with zero-line filter"""
        self._current_bar = kline_index

        if self.trix_series is None or self.signal_series is None:
            return None
        if kline_index >= len(self.trix_series):
            return None

        current_trix = self.trix_series[kline_index]
        current_signal = self.signal_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_trix) or pd.isna(current_signal):
            return None

        if self.has_open_position:
            self.trix_previous = current_trix
            self.signal_previous = current_signal
            return None

        # FILTER 1: Min bars between trades
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # FILTER 2: Cooldown after loss
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if self.trix_previous is None or self.signal_previous is None:
            self.trix_previous = current_trix
            self.signal_previous = current_signal
            return None

        signal = None

        # Crossover TRIX vs Signal
        if self.trix_previous <= self.signal_previous and current_trix > current_signal:
            signal = 'long'
        elif self.trix_previous >= self.signal_previous and current_trix < current_signal:
            signal = 'short'

        self.trix_previous = current_trix
        self.signal_previous = current_signal

        if signal is None:
            return None

        # FILTER 3: Zero-line regime filter
        if self.use_zero_regime:
            if signal == 'long' and current_trix < 0:
                return None
            if signal == 'short' and current_trix > 0:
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
# All trades: 683
# Win: 183 (26.79%)
# Loss: 500 (73.21%)
# Total profit from win trades: $15909.71
# Total loss from loss trades: $16521.21
# Total PnL: $-611.50
# Average profit per trade: $86.94
# Average loss per trade: $33.04
# Profit/loss ratio: 2.63
#
# 📋 FIRST 5 TRADES:
#   long: entry $87755.87, exit $89054.40, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $88957.39, exit $90273.70, PnL: $110.28 (1.46%), reason: take_profit
#   long: entry $90571.96, exit $90101.08, PnL: $-52.23 (-0.54%), reason: stop_loss
#   long: entry $90070.51, exit $89602.23, PnL: $-27.35 (-0.54%), reason: stop_loss
#   long: entry $89983.50, exit $91314.99, PnL: $73.74 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $64065.59, exit $64398.80, PnL: $-25.39 (-0.54%), reason: stop_loss
#   short: entry $64661.93, exit $64998.24, PnL: $-25.32 (-0.54%), reason: stop_loss
#   short: entry $64185.78, exit $63235.64, PnL: $68.26 (1.46%), reason: take_profit
#   short: entry $62616.14, exit $62941.80, PnL: $-38.15 (-0.54%), reason: stop_loss
#   short: entry $62997.40, exit $62864.09, PnL: $8.99 (0.19%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 336
# Win Rate: 25.00%
# Profit Factor: 0.93
# Sharpe Ratio: -0.84
# Calmar Ratio: -0.34
# Omega Ratio: 0.90
# 📈 Total long return: -601.06
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 347
# Win Rate: 28.53%
# Profit Factor: 1.00
# Sharpe Ratio: 0.55
# Calmar Ratio: -0.01
# Omega Ratio: 1.07
# 📈 Total short return: -10.44
#
#
# 📊 Total statistic:
# Total trades: 683 (336 longs + 347 shorts)
# Sharpe Ratio: -0.18
# Calmar Ratio: -0.17
# Omega Ratio: 0.98
# Max Drawdown: -2010.02 (-17.69%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,388.50
# Total return: -6.12%
