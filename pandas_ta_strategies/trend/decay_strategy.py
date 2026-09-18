import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class CMODecayStrategy:
    """CMO strategy with Decay filter

    CMO gives oversold/overbought signals.
    Decay filters out stale signals — only fresh CMO extremes trigger trades.

    Logic:
    - Raw signal: 1 when CMO <= buy_threshold (fresh oversold)
    - Decay: smooths signal over time
    - Trade only when decay > threshold (signal is fresh)
    """

    def __init__(self,
                 cmo_period: int = 14,
                 buy_percentile: float = 5.0,
                 sell_percentile: float = 95.0,
                 lookback_bars: int = 425,
                 decay_length: int = 5,
                 decay_mode: str = "linear",
                 decay_threshold: float = 0.5,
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
        self.cmo_period = cmo_period
        self.buy_percentile = buy_percentile
        self.sell_percentile = sell_percentile
        self.lookback_bars = lookback_bars
        self.decay_length = decay_length
        self.decay_mode = decay_mode
        self.decay_threshold = decay_threshold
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
        self.cmo_series = None
        self.decay_long_series = None
        self.decay_short_series = None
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
        """Precompute CMO + Decay + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # CMO
        cmo_result = ta.cmo(close=data['close'], length=self.cmo_period)
        if cmo_result is not None and len(cmo_result) > 0:
            self.cmo_series = cmo_result.values
            valid = int(np.sum(~np.isnan(self.cmo_series)))
            print(f"  ✅ CMO({self.cmo_period}): {valid} valid values")
        else:
            print("  ❌ CMO calculation failed")
            self.cmo_series = np.full(len(data), np.nan)
            return

        # Calibrate thresholds using rolling percentiles
        cmo_pd = pd.Series(self.cmo_series)
        buy_threshold_series = cmo_pd.rolling(window=self.lookback_bars).quantile(self.buy_percentile / 100)
        sell_threshold_series = cmo_pd.rolling(window=self.lookback_bars).quantile(self.sell_percentile / 100)

        # Raw signals (binary)
        long_signal = (cmo_pd <= buy_threshold_series).astype(float)
        short_signal = (cmo_pd >= sell_threshold_series).astype(float)

        # Decay of both signals
        decay_long = ta.decay(close=long_signal, length=self.decay_length, mode=self.decay_mode)
        decay_short = ta.decay(close=short_signal, length=self.decay_length, mode=self.decay_mode)

        if decay_long is not None:
            self.decay_long_series = decay_long.values
            valid_dl = int(np.sum(~np.isnan(self.decay_long_series)))
            print(f"  ✅ Decay LONG({self.decay_length}, {self.decay_mode}): {valid_dl} valid values")

        if decay_short is not None:
            self.decay_short_series = decay_short.values
            valid_ds = int(np.sum(~np.isnan(self.decay_short_series)))
            print(f"  ✅ Decay SHORT({self.decay_length}, {self.decay_mode}): {valid_ds} valid values")

        # ATR
        atr_result = ta.atr(high=data['high'], low=data['low'], close=data['close'],
                            length=self.atr_period)
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA200
        if self.use_trend_filter:
            ema_result = ta.ema(close=data['close'], length=self.trend_ema_period)
            self.trend_ema_series = ema_result.values if ema_result is not None else np.full(len(data), np.nan)

        print(f"✅ Precomputed {len(data)} bars")

    def calculate_position_size(self, current_capital: float, price: float,
                                decay_strength: float = 1.0) -> float:
        """
        Anti-martingale + position cap + decay-based sizing

        Position size scales with decay strength:
        - Fresh signal (decay ≈ 1.0) → full position
        - Fading signal (decay ≈ 0.5) → half position
        """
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

        # Scale by decay strength
        raw_position_value *= decay_strength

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
        """Generate signal — CMO + Decay filter"""
        if self.cmo_series is None:
            return None
        if kline_index >= len(self.cmo_series):
            return None

        current_cmo = self.cmo_series[kline_index]
        current_decay_long = self.decay_long_series[kline_index] if self.decay_long_series is not None else 0
        current_decay_short = self.decay_short_series[kline_index] if self.decay_short_series is not None else 0
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_cmo):
            return None

        if self.has_open_position:
            return None

        signal = None
        decay_strength = 1.0

        # LONG: CMO oversold AND decay_long > threshold (fresh signal)
        if not pd.isna(current_decay_long) and current_decay_long >= self.decay_threshold:
            signal = 'long'
            decay_strength = current_decay_long

        # SHORT: CMO overbought AND decay_short > threshold (fresh signal)
        elif not pd.isna(current_decay_short) and current_decay_short >= self.decay_threshold:
            signal = 'short'
            decay_strength = current_decay_short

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

        position_value = self.calculate_position_size(
            current_capital, price, decay_strength
        ) if current_capital else None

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
# All trades: 621
# Win: 165 (26.57%)
# Loss: 456 (73.43%)
# Total profit from win trades: $12458.88
# Total loss from loss trades: $12637.57
# Total PnL: $-178.69
# Average profit per trade: $75.51
# Average loss per trade: $27.71
# Profit/loss ratio: 2.72
#
# 📋 FIRST 5 TRADES:
#   long: entry $87769.48, exit $89068.20, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89568.86, exit $89103.19, PnL: $-32.63 (-0.54%), reason: stop_loss
#   short: entry $89133.69, exit $89597.27, PnL: $-16.27 (-0.54%), reason: stop_loss
#   long: entry $90149.11, exit $89680.43, PnL: $-16.24 (-0.54%), reason: stop_loss
#   long: entry $90049.10, exit $89580.94, PnL: $-27.02 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $63355.26, exit $63684.78, PnL: $-26.63 (-0.54%), reason: stop_loss
#   long: entry $63784.38, exit $63452.76, PnL: $-26.55 (-0.54%), reason: stop_loss
#   long: entry $64553.85, exit $64218.24, PnL: $-26.48 (-0.54%), reason: stop_loss
#   short: entry $63733.43, exit $62789.98, PnL: $71.42 (1.46%), reason: take_profit
#   short: entry $62843.62, exit $63170.47, PnL: $-31.93 (-0.54%), reason: stop_loss
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 297
# Win Rate: 25.93%
# Profit Factor: 0.95
# Sharpe Ratio: -0.42
# Calmar Ratio: -0.28
# Omega Ratio: 0.95
# 📈 Total long return: -285.81
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 324
# Win Rate: 27.16%
# Profit Factor: 1.02
# Sharpe Ratio: 0.07
# Calmar Ratio: 0.10
# Omega Ratio: 1.01
# 📈 Total short return: 107.12
#
#
# 📊 Total statistic:
# Total trades: 621 (297 longs + 324 shorts)
# Sharpe Ratio: -0.24
# Calmar Ratio: -0.09
# Omega Ratio: 0.98
# Max Drawdown: -1110.34 (-10.22%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,821.31
# Total return: -1.79%