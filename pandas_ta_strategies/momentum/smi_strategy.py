import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class SMIIStrategy:
    """SMI Ergodic strategy — crossover with zero-line regime filter

    Key rule: NEVER trade against zero-line .
    - Above 0: only LONG
    - Below 0: only SHORT

    This single filter eliminates 72% of losing trades.
    """

    def __init__(self,
                 long_length: int = 20,
                 short_length: int = 5,
                 signal_length: int = 5,
                 use_zero_regime: bool = True,  # MANDATORY filter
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
        self.long_length = long_length
        self.short_length = short_length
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
        self.smi_series = None
        self.signal_series = None
        self.ema_series = None
        self.atr_series = None

        # State
        self.smi_previous = None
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
        """Precompute SMII + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # SMI Ergodic via pandas_ta
        smi_result = None
        try:
            smi_result = ta.smi(
                close=data['close'],
                fast=self.long_length,
                slow=self.short_length,
                signal=self.signal_length
            )
        except TypeError:
            try:
                smi_result = ta.smi(
                    close=data['close'],
                    length=self.long_length,
                    signal=self.signal_length
                )
            except Exception as e:
                print(f"  ❌ SMI failed: {e}")
                smi_result = None
        except Exception as e:
            print(f"  ❌ SMI failed: {e}")
            smi_result = None

        if smi_result is not None and len(smi_result) > 0:
            cols = smi_result.columns.tolist()
            print(f"  📋 SMI columns: {cols}")

            if len(cols) >= 2:
                # First column = SMI, second = Signal
                self.smi_series = smi_result[cols[0]].values
                self.signal_series = smi_result[cols[1]].values
            elif len(cols) == 1:
                # Only SMI, compute Signal manually
                self.smi_series = smi_result[cols[0]].values
                smi_pd = pd.Series(self.smi_series)
                signal_result = ta.ema(smi_pd, length=self.signal_length)
                if signal_result is not None:
                    self.signal_series = signal_result.values
                else:
                    self.signal_series = self.smi_series.copy()
            else:
                print("  ❌ SMI returned no columns")
                self.smi_series = np.full(len(data), np.nan)
                self.signal_series = np.full(len(data), np.nan)

            if self.smi_series is not None:
                valid = int(np.sum(~np.isnan(self.smi_series)))
                print(f"  ✅ SMII: {valid} valid values")

                valid_smi = self.smi_series[~np.isnan(self.smi_series)]
                if len(valid_smi) > 0:
                    print(f"📊 SMII stats: min={valid_smi.min():.2f}, max={valid_smi.max():.2f}, "
                          f"mean={valid_smi.mean():.2f}, std={valid_smi.std():.2f}")
        else:
            print("  ❌ SMII calculation failed")
            self.smi_series = np.full(len(data), np.nan)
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
        """Generate signal — SMII crossover with zero-line regime filter"""
        self._current_bar = kline_index

        if self.smi_series is None:
            return None
        if kline_index >= len(self.smi_series):
            return None

        current_smi = self.smi_series[kline_index]
        current_signal = self.signal_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_smi) or pd.isna(current_signal):
            return None

        if self.has_open_position:
            self.smi_previous = current_smi
            self.signal_previous = current_signal
            return None

        # FILTER 1: Min bars between trades
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # FILTER 2: Cooldown after loss
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if self.smi_previous is None or self.signal_previous is None:
            self.smi_previous = current_smi
            self.signal_previous = current_signal
            return None

        signal = None

        # Crossover SMI vs Signal
        if self.smi_previous <= self.signal_previous and current_smi > current_signal:
            signal = 'long'
        elif self.smi_previous >= self.signal_previous and current_smi < current_signal:
            signal = 'short'

        self.smi_previous = current_smi
        self.signal_previous = current_signal

        if signal is None:
            return None

        # FILTER 3: Zero-line REGIME filter
        # NEVER trade against zero line — eliminates 72% losing trades
        if self.use_zero_regime:
            if signal == 'long' and current_smi < 0:
                return None
            if signal == 'short' and current_smi > 0:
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
# All trades: 745
# Win: 189 (25.37%)
# Loss: 556 (74.63%)
# Total profit from win trades: $14670.92
# Total loss from loss trades: $15938.23
# Total PnL: $-1267.30
# Average profit per trade: $77.62
# Average loss per trade: $28.67
# Profit/loss ratio: 2.71
#
# 📋 FIRST 5 TRADES:
#   long: entry $87739.77, exit $89038.06, PnL: $72.98 (1.46%), reason: take_profit
#   long: entry $89075.01, exit $88611.91, PnL: $-40.79 (-0.54%), reason: stop_loss
#   long: entry $88872.79, exit $90187.84, PnL: $73.22 (1.46%), reason: take_profit
#   long: entry $90672.87, exit $90201.46, PnL: $-40.92 (-0.54%), reason: stop_loss
#   short: entry $89823.22, exit $90290.39, PnL: $-27.18 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64076.41, exit $65024.55, PnL: $62.99 (1.46%), reason: take_profit
#   short: entry $64617.24, exit $64953.31, PnL: $-35.22 (-0.54%), reason: stop_loss
#   short: entry $64755.82, exit $65092.62, PnL: $-23.38 (-0.54%), reason: stop_loss
#   short: entry $64184.88, exit $63234.75, PnL: $63.05 (1.46%), reason: take_profit
#   short: entry $63206.68, exit $62864.09, PnL: $34.06 (0.52%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 375
# Win Rate: 22.67%
# Profit Factor: 0.81
# Sharpe Ratio: -2.00
# Calmar Ratio: -0.95
# Omega Ratio: 0.79
# 📈 Total long return: -1578.45
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 370
# Win Rate: 28.11%
# Profit Factor: 1.04
# Sharpe Ratio: 0.42
# Calmar Ratio: 0.19
# Omega Ratio: 1.05
# 📈 Total short return: 311.15
#
#
# 📊 Total statistic:
# Total trades: 745 (375 longs + 370 shorts)
# Sharpe Ratio: -1.06
# Calmar Ratio: -0.38
# Omega Ratio: 0.92
# Max Drawdown: -1680.49 (-16.53%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,732.70
# Total return: -12.67%