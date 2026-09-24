import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class AccelerationBandsStrategy:
    """Acceleration Bands (ACCBANDS) strategy using TA-Lib

    ACCBANDS is a volatility envelope:
        middle = SMA(close, period)
        upper  = SMA(high, period) + factor * (SMA(high, period) - SMA(low, period))
        lower  = SMA(low, period)  - factor * (SMA(high, period) - SMA(low, period))

    Note: TA-Lib's ACCBANDS uses internal factor = 4.0 (too wide for 1m).
    We compute bands manually to control `factor`.

    Signal: breakout-retest
    - Detect close breakout above upper / below lower band.
    - Wait for retest within `retest_window` bars.
    - Enter on retest with ATR-based TP/SL.
    - Optional volatility regime filter: bands must be expanding.
    """

    def __init__(self,
                 period: int = 20,
                 factor: float = 1.5,
                 retest_window: int = 5,
                 min_band_expansion: float = 0.0,
                 use_trend_filter: bool = False,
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
        self.period = period
        self.factor = factor
        self.retest_window = retest_window
        self.min_band_expansion = min_band_expansion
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
        self.band_width_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.prev_close = None
        self.breakout_direction = None
        self.bars_since_breakout = 0
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute ACCBANDS + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)

        # Acceleration Bands computed manually to control `factor`
        sma_high = talib.SMA(high, timeperiod=self.period)
        sma_low = talib.SMA(low, timeperiod=self.period)
        sma_close = talib.SMA(close, timeperiod=self.period)

        band_width = (sma_high - sma_low) * self.factor
        self.upper_series = sma_high + band_width
        self.lower_series = sma_low - band_width
        self.middle_series = sma_close
        self.band_width_series = self.upper_series - self.lower_series

        valid = int(np.sum(~np.isnan(self.upper_series)))
        print(f"  ✅ ACCBANDS(period={self.period}, factor={self.factor}): {valid} valid values")

        valid_upper = self.upper_series[~np.isnan(self.upper_series)]
        if len(valid_upper) > 0:
            valid_width = self.band_width_series[~np.isnan(self.band_width_series)]
            print(f"📊 Band width stats: min={valid_width.min():.2f}, "
                  f"max={valid_width.max():.2f}, mean={valid_width.mean():.2f}")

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
        self.breakout_direction = None
        self.bars_since_breakout = 0
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — ACCBANDS breakout + retest"""
        if self.upper_series is None:
            return None
        if kline_index >= len(self.upper_series):
            return None

        upper = self.upper_series[kline_index]
        middle = self.middle_series[kline_index]
        lower = self.lower_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(upper) or pd.isna(middle) or pd.isna(lower):
            return None

        # Track previous close for breakout detection
        if self.prev_close is None:
            self.prev_close = price
            return None

        # Volatility regime filter: bands must be expanding
        band_expanding = True
        if kline_index > 0:
            prev_width = self.band_width_series[kline_index - 1]
            curr_width = self.band_width_series[kline_index]
            if not np.isnan(prev_width) and not np.isnan(curr_width):
                band_expanding = (curr_width - prev_width) >= self.min_band_expansion

        if self.has_open_position:
            self.prev_close = price
            return None

        signal = None

        # --- Retest handling: LONG ---
        if self.breakout_direction == 'long':
            self.bars_since_breakout += 1
            if self.bars_since_breakout <= self.retest_window:
                if lower <= price <= upper and price >= middle and band_expanding:
                    signal = 'long'
            if signal is None:
                if self.bars_since_breakout > self.retest_window or price < middle:
                    self.breakout_direction = None
                    self.bars_since_breakout = 0

        # --- Retest handling: SHORT ---
        elif self.breakout_direction == 'short':
            self.bars_since_breakout += 1
            if self.bars_since_breakout <= self.retest_window:
                if lower <= price <= upper and price <= middle and band_expanding:
                    signal = 'short'
            if signal is None:
                if self.bars_since_breakout > self.retest_window or price > middle:
                    self.breakout_direction = None
                    self.bars_since_breakout = 0

        # --- Detect new breakout if no signal yet ---
        if signal is None and self.breakout_direction is None:
            if self.prev_close <= upper and price > upper:
                self.breakout_direction = 'long'
                self.bars_since_breakout = 0
            elif self.prev_close >= lower and price < lower:
                self.breakout_direction = 'short'
                self.bars_since_breakout = 0

        self.prev_close = price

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
        self.breakout_direction = None
        self.bars_since_breakout = 0
        return position


# 🔍 TRADES DEBUG:
# All trades: 1049
# Win: 260 (24.79%)
# Loss: 789 (75.21%)
# Total profit from win trades: $17481.97
# Total loss from loss trades: $19917.25
# Total PnL: $-2435.28
# Average profit per trade: $67.24
# Average loss per trade: $25.24
# Profit/loss ratio: 2.66
#
# 📋 FIRST 5 TRADES:
#   short: entry $87690.63, exit $88146.71, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88393.74, exit $89701.70, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89714.37, exit $89247.94, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $88568.04, exit $89028.68, PnL: $-27.04 (-0.54%), reason: stop_loss
#   short: entry $89372.26, exit $89837.09, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $63999.00, exit $63666.27, PnL: $-20.15 (-0.54%), reason: stop_loss
#   long: entry $63737.37, exit $64680.49, PnL: $54.33 (1.46%), reason: take_profit
#   long: entry $64769.98, exit $64433.24, PnL: $-24.29 (-0.54%), reason: stop_loss
#   short: entry $64381.16, exit $63428.13, PnL: $54.57 (1.46%), reason: take_profit
#   short: entry $63392.36, exit $62864.09, PnL: $36.74 (0.81%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 524
# Win Rate: 23.66%
# Profit Factor: 0.83
# Sharpe Ratio: -1.79
# Calmar Ratio: -0.63
# Omega Ratio: 0.84
# 📈 Total long return: -1716.82
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 525
# Win Rate: 25.90%
# Profit Factor: 0.93
# Sharpe Ratio: -0.61
# Calmar Ratio: -0.27
# Omega Ratio: 0.94
# 📈 Total short return: -718.46
#
#
# 📊 Total statistic:
# Total trades: 1049 (524 longs + 525 shorts)
# Sharpe Ratio: -1.68
# Calmar Ratio: -0.45
# Omega Ratio: 0.89
# Max Drawdown: -2750.47 (-26.98%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $7,564.72
# Total return: -24.35%