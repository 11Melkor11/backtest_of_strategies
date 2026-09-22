import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict
from collections import deque


class CCIStrategy:
    """CCI (Commodity Channel Index) strategy using TA-Lib

    CCI measures price deviation from SMA, normalized by mean deviation.
    - CCI <= rolling p5 → extreme oversold → LONG
    - CCI >= rolling p95 → extreme overbought → SHORT

    Uses percentile-based thresholds for universal adaptation.
    """

    def __init__(self,
                 timeperiod: int = 14,
                 buy_percentile: float = 5.0,
                 sell_percentile: float = 95.0,
                 lookback_bars: int = 425,
                 use_trend_filter: bool = True,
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
        self.timeperiod = timeperiod
        self.buy_percentile = buy_percentile
        self.sell_percentile = sell_percentile
        self.lookback_bars = lookback_bars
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
        self.cci_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling CCI history
        self.cci_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute CCI + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)

        # CCI
        cci_result = talib.CCI(high, low, close, timeperiod=self.timeperiod)

        if cci_result is not None:
            self.cci_series = cci_result
            valid = int(np.sum(~np.isnan(self.cci_series)))
            print(f"  ✅ CCI({self.timeperiod}): {valid} valid values")

            valid_cci = self.cci_series[~np.isnan(self.cci_series)]
            if len(valid_cci) > 0:
                print(f"📊 CCI stats: min={valid_cci.min():.2f}, max={valid_cci.max():.2f}, "
                      f"mean={valid_cci.mean():.2f}")
        else:
            print("  ❌ CCI calculation failed")
            self.cci_series = np.full(len(data), np.nan)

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
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — percentile-based CCI"""
        if self.cci_series is None:
            return None
        if kline_index >= len(self.cci_series):
            return None

        current_cci = self.cci_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_cci):
            return None

        # Add to rolling history
        self.cci_history.append(current_cci)

        if self.has_open_position:
            return None

        if len(self.cci_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        cci_array = np.array(self.cci_history)
        buy_threshold = float(np.percentile(cci_array, self.buy_percentile))
        sell_threshold = float(np.percentile(cci_array, self.sell_percentile))

        signal = None

        # Mean-reversion:
        # CCI <= p5 → extreme oversold → LONG
        # CCI >= p95 → extreme overbought → SHORT
        if current_cci <= buy_threshold:
            signal = 'long'
        elif current_cci >= sell_threshold:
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
# All trades: 872
# Win: 238 (27.29%)
# Loss: 634 (72.71%)
# Total profit from win trades: $18313.78
# Total loss from loss trades: $18039.40
# Total PnL: $274.38
# Average profit per trade: $76.95
# Average loss per trade: $28.45
# Profit/loss ratio: 2.70
#
# 📋 FIRST 5 TRADES:
#   long: entry $87788.78, exit $89087.79, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89122.11, exit $88658.76, PnL: $-32.63 (-0.54%), reason: stop_loss
#   long: entry $90223.02, exit $89753.95, PnL: $-27.10 (-0.54%), reason: stop_loss
#   short: entry $89818.42, exit $90285.57, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $90148.51, exit $89679.83, PnL: $-26.96 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $63881.29, exit $64826.54, PnL: $74.53 (1.46%), reason: take_profit
#   long: entry $64812.58, exit $64475.62, PnL: $-33.32 (-0.54%), reason: stop_loss
#   short: entry $64271.47, exit $63320.06, PnL: $74.86 (1.46%), reason: take_profit
#   short: entry $62653.63, exit $62979.50, PnL: $-33.47 (-0.54%), reason: stop_loss
#   long: entry $63080.51, exit $62851.51, PnL: $-19.71 (-0.38%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 416
# Win Rate: 25.24%
# Profit Factor: 0.91
# Sharpe Ratio: -0.81
# Calmar Ratio: -0.66
# Omega Ratio: 0.91
# 📈 Total long return: -753.34
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 456
# Win Rate: 29.17%
# Profit Factor: 1.11
# Sharpe Ratio: 1.02
# Calmar Ratio: 0.90
# Omega Ratio: 1.11
# 📈 Total short return: 1027.72
#
#
# 📊 Total statistic:
# Total trades: 872 (416 longs + 456 shorts)
# Sharpe Ratio: 0.20
# Calmar Ratio: 0.12
# Omega Ratio: 1.02
# Max Drawdown: -1203.12 (-11.38%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,274.38
# Total return: 2.74%