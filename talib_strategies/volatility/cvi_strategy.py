import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict
from collections import deque


class CVIStrategy:
    """CVI (Chaikin's Volatility) strategy using TA-Lib

    CVI = % ROC of EMA(high - low) — rate of volatility change.
    Contrarian interpretation:
    - Sharp rise → panic bottom → LONG
    - Slow fall → maturing top → SHORT

    Signal: percentile-based extremes (contrarian).
    """

    def __init__(self,
                 timeperiod: int = 10,
                 roc_period: int = 10,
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
        self.roc_period = roc_period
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
        self.cvi_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling CVI history
        self.cvi_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute CVI + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)

        # CVI
        cvi_result = talib.CVI(high, low, timeperiod=self.timeperiod, rocperiod=self.roc_period)

        if cvi_result is not None:
            self.cvi_series = cvi_result
            valid = int(np.sum(~np.isnan(self.cvi_series)))
            print(f"  ✅ CVI({self.timeperiod}/{self.roc_period}): {valid} valid values")

            valid_cvi = self.cvi_series[~np.isnan(self.cvi_series)]
            if len(valid_cvi) > 0:
                print(f"📊 CVI stats: min={valid_cvi.min():.2f}%, max={valid_cvi.max():.2f}%, "
                      f"mean={valid_cvi.mean():.2f}%")
        else:
            print("  ❌ CVI calculation failed")
            self.cvi_series = np.full(len(data), np.nan)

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
        """Generate signal — percentile-based CVI (contrarian)"""
        if self.cvi_series is None:
            return None
        if kline_index >= len(self.cvi_series):
            return None

        current_cvi = self.cvi_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_cvi):
            return None

        # Add to rolling history
        self.cvi_history.append(current_cvi)

        if self.has_open_position:
            return None

        if len(self.cvi_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        cvi_array = np.array(self.cvi_history)
        buy_threshold = float(np.percentile(cvi_array, self.buy_percentile))
        sell_threshold = float(np.percentile(cvi_array, self.sell_percentile))

        signal = None

        # Contrarian (Chaikin's interpretation):
        # CVI <= p5 → extreme negative ROC → panic bottom → LONG
        # CVI >= p95 → extreme positive ROC → volatility spike → SHORT
        if current_cvi <= buy_threshold:
            signal = 'long'
        elif current_cvi >= sell_threshold:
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
# All trades: 910
# Win: 226 (24.84%)
# Loss: 684 (75.16%)
# Total profit from win trades: $15410.86
# Total loss from loss trades: $17376.61
# Total PnL: $-1965.75
# Average profit per trade: $68.19
# Average loss per trade: $25.40
# Profit/loss ratio: 2.68
#
# 📋 FIRST 5 TRADES:
#   short: entry $87590.74, exit $88046.30, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88108.71, exit $89412.46, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89591.36, exit $89125.58, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $88770.62, exit $89232.32, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $90484.55, exit $90014.12, PnL: $-26.96 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64081.41, exit $65029.62, PnL: $58.26 (1.46%), reason: take_profit
#   long: entry $64873.99, exit $64536.71, PnL: $-26.05 (-0.54%), reason: stop_loss
#   short: entry $64324.67, exit $63372.47, PnL: $58.51 (1.46%), reason: take_profit
#   short: entry $62616.04, exit $62941.70, PnL: $-26.16 (-0.54%), reason: stop_loss
#   long: entry $63029.20, exit $62851.51, PnL: $-12.15 (-0.30%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 459
# Win Rate: 22.44%
# Profit Factor: 0.78
# Sharpe Ratio: -2.32
# Calmar Ratio: -0.95
# Omega Ratio: 0.78
# 📈 Total long return: -1969.22
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 451
# Win Rate: 27.27%
# Profit Factor: 1.00
# Sharpe Ratio: 0.13
# Calmar Ratio: 0.00
# Omega Ratio: 1.01
# 📈 Total short return: 3.47
#
#
# 📊 Total statistic:
# Total trades: 910 (459 longs + 451 shorts)
# Sharpe Ratio: -1.49
# Calmar Ratio: -0.48
# Omega Ratio: 0.89
# Max Drawdown: -2063.95 (-20.55%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,034.25
# Total return: -19.66%