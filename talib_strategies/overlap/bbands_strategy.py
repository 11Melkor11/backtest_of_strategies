import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class BollingerBandsStrategy:
    """Bollinger Bands (BBANDS) mean-reversion strategy using TA-Lib

    BBANDS = SMA(close, period) ± k × StdDev(close, period).

    Signal: band touch + bandwidth filter + RSI confirmation.
    - LONG: close <= lower band, RSI < rsi_oversold, bandwidth < threshold
    - SHORT: close >= upper band, RSI > rsi_overbought, bandwidth < threshold

    Guards against zero-bandwidth edge case (flat 1m windows).
    """

    def __init__(self,
                 period: int = 20,
                 stddev: float = 2.0,
                 squeeze_lookback: int = 200,
                 squeeze_threshold: float = 50.0,
                 use_rsi_filter: bool = True,
                 rsi_period: int = 14,
                 rsi_oversold: float = 35.0,
                 rsi_overbought: float = 65.0,
                 cooldown_bars: int = 8,
                 use_trend_filter: bool = False,
                 trend_ema_period: int = 200,
                 atr_period: int = 14,
                 sl_atr_mult: float = 1.0,
                 tp_atr_mult: float = 1.2,
                 min_sl_pct: float = 0.004,
                 min_tp_pct: float = 0.005,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.60,
                 max_capital_multiple: float = 2.0,
                 pyramid_multiplier: float = 1.0,
                 reset_after_loss: bool = True,
                 initial_capital: float = 10000):
        """Strategy initialization"""
        self.period = period
        self.stddev = stddev
        self.squeeze_lookback = squeeze_lookback
        self.squeeze_threshold = squeeze_threshold
        self.use_rsi_filter = use_rsi_filter
        self.rsi_period = rsi_period
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.cooldown_bars = cooldown_bars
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
        self.bandwidth_series = None
        self.bandwidth_percentile_series = None
        self.rsi_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.has_open_position = False
        self.current_capital = None
        self.cooldown_counter = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute BBANDS + bandwidth percentile + RSI + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        # BBANDS
        upper, middle, lower = talib.BBANDS(
            close,
            timeperiod=self.period,
            nbdevup=self.stddev,
            nbdevdn=self.stddev,
            matype=0
        )

        self.upper_series = upper
        self.middle_series = middle
        self.lower_series = lower

        valid = int(np.sum(~np.isnan(upper)))
        print(f"  ✅ BBANDS({self.period}, {self.stddev}): {valid} valid values")

        # Bandwidth
        self.bandwidth_series = np.full(len(data), np.nan)
        valid_mask = ~np.isnan(middle) & (middle > 0)
        self.bandwidth_series[valid_mask] = (
            (upper[valid_mask] - lower[valid_mask]) / middle[valid_mask]
        )

        # Guard against zero / negative bandwidth (flat 1m windows)
        zero_bw_mask = self.bandwidth_series <= 0
        self.bandwidth_series[zero_bw_mask] = np.nan

        valid_bw = self.bandwidth_series[~np.isnan(self.bandwidth_series)]
        if len(valid_bw) > 0:
            print(f"📊 Bandwidth stats: min={valid_bw.min():.6f}, "
                  f"max={valid_bw.max():.6f}, mean={valid_bw.mean():.6f}")
        else:
            print("⚠️  No valid bandwidth values")

        # Rolling percentile of bandwidth
        self.bandwidth_percentile_series = np.full(len(data), np.nan)
        for i in range(len(data)):
            if i < self.squeeze_lookback:
                continue
            window = self.bandwidth_series[i - self.squeeze_lookback:i]
            window_valid = window[~np.isnan(window)]
            if len(window_valid) < self.squeeze_lookback // 2:
                continue
            current_bw = self.bandwidth_series[i]
            if np.isnan(current_bw):
                continue
            self.bandwidth_percentile_series[i] = (
                np.sum(window_valid < current_bw) / len(window_valid) * 100
            )

        valid_pct = self.bandwidth_percentile_series[~np.isnan(self.bandwidth_percentile_series)]
        if len(valid_pct) > 0:
            below = int(np.sum(valid_pct < self.squeeze_threshold))
            print(f"📊 Bandwidth percentile: mean={valid_pct.mean():.1f}%, "
                  f"below threshold (<{self.squeeze_threshold}%)={below}")

        # RSI
        if self.use_rsi_filter:
            self.rsi_series = talib.RSI(close, timeperiod=self.rsi_period)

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
        return round(price * 1.005, 2) if signal == 'long' else round(price * 0.995, 2)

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
        if pnl is not None:
            self.last_trade_won = pnl > 0
            if pnl <= 0:
                self.cooldown_counter = self.cooldown_bars

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — BBANDS mean-reversion with bandwidth + RSI confirmation"""
        if self.upper_series is None:
            return None
        if kline_index >= len(self.upper_series):
            return None

        upper = self.upper_series[kline_index]
        middle = self.middle_series[kline_index]
        lower = self.lower_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None
        bw_pct = self.bandwidth_percentile_series[kline_index]

        if pd.isna(upper) or pd.isna(middle) or pd.isna(lower):
            return None

        # Guard against zero / negative bandwidth
        if upper - lower <= 0:
            return None

        # Cooldown
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            return None

        if self.has_open_position:
            return None

        # Bandwidth filter
        if pd.isna(bw_pct) or bw_pct >= self.squeeze_threshold:
            return None

        signal = None
        if price <= lower:
            signal = 'long'
        elif price >= upper:
            signal = 'short'

        if signal is None:
            return None

        # RSI confirmation
        if self.use_rsi_filter and self.rsi_series is not None:
            current_rsi = self.rsi_series[kline_index]
            if not np.isnan(current_rsi):
                if signal == 'long' and current_rsi > self.rsi_oversold:
                    return None
                if signal == 'short' and current_rsi < self.rsi_overbought:
                    return None

        # Trend filter (optional)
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
# All trades: 1478
# Win: 681 (46.08%)
# Loss: 797 (53.92%)
# Total profit from win trades: $14440.61
# Total loss from loss trades: $16177.99
# Total PnL: $-1737.38
# Average profit per trade: $21.21
# Average loss per trade: $20.30
# Profit/loss ratio: 1.04
#
# 📋 FIRST 5 TRADES:
#   long: entry $87860.19, exit $88281.83, PnL: $23.00 (0.46%), reason: take_profit
#   long: entry $88058.91, exit $88481.50, PnL: $23.05 (0.46%), reason: take_profit
#   short: entry $88521.15, exit $88893.01, PnL: $-22.11 (-0.44%), reason: stop_loss
#   long: entry $88596.86, exit $89022.04, PnL: $23.05 (0.46%), reason: take_profit
#   long: entry $88677.77, exit $89103.33, PnL: $23.10 (0.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $64848.11, exit $65120.53, PnL: $-18.37 (-0.44%), reason: stop_loss
#   long: entry $64286.03, exit $64016.08, PnL: $-18.32 (-0.44%), reason: stop_loss
#   long: entry $63850.18, exit $63582.06, PnL: $-18.28 (-0.44%), reason: stop_loss
#   short: entry $62843.62, exit $63107.61, PnL: $-18.25 (-0.44%), reason: stop_loss
#   long: entry $63041.10, exit $62851.51, PnL: $-13.27 (-0.32%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 742
# Win Rate: 43.40%
# Profit Factor: 0.80
# Sharpe Ratio: -3.01
# Calmar Ratio: -0.88
# Omega Ratio: 0.80
# 📈 Total long return: -1724.36
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 736
# Win Rate: 48.78%
# Profit Factor: 1.00
# Sharpe Ratio: -0.06
# Calmar Ratio: -0.01
# Omega Ratio: 1.00
# 📈 Total short return: -13.02
#
#
# 📊 Total statistic:
# Total trades: 1478 (742 longs + 736 shorts)
# Sharpe Ratio: -2.16
# Calmar Ratio: -0.44
# Omega Ratio: 0.89
# Max Drawdown: -1993.11 (-19.53%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,262.62
# Total return: -17.37%