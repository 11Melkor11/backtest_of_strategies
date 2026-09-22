import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict
from collections import deque


class CMOUStrategy:
    """CMOU (Chande Momentum Oscillator Unsmoothed) strategy using TA-Lib

    CMOU = 100 * (gains - losses) / (gains + losses) with plain sums.
    - Faster than CMO (no Wilder smoothing)
    - Noisier than CMO
    - Default in pandas_ta, TradingView, QuantConnect

    Signal: percentile-based extreme reversal.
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
        self.cmou_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling CMOU history
        self.cmou_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute CMOU + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        # CMOU — unsmoothed version
        cmou_result = talib.CMOU(close, timeperiod=self.timeperiod)

        if cmou_result is not None:
            self.cmou_series = cmou_result
            valid = int(np.sum(~np.isnan(self.cmou_series)))
            print(f"  ✅ CMOU({self.timeperiod}): {valid} valid values")

            valid_cmou = self.cmou_series[~np.isnan(self.cmou_series)]
            if len(valid_cmou) > 0:
                print(f"📊 CMOU stats: min={valid_cmou.min():.2f}, max={valid_cmou.max():.2f}, "
                      f"mean={valid_cmou.mean():.2f}, std={valid_cmou.std():.2f}")
        else:
            print("  ❌ CMOU calculation failed")
            self.cmou_series = np.full(len(data), np.nan)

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
        """Generate signal — percentile-based CMOU"""
        if self.cmou_series is None:
            return None
        if kline_index >= len(self.cmou_series):
            return None

        current_cmou = self.cmou_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_cmou):
            return None

        # Add to rolling history
        self.cmou_history.append(current_cmou)

        if self.has_open_position:
            return None

        if len(self.cmou_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        cmou_array = np.array(self.cmou_history)
        buy_threshold = float(np.percentile(cmou_array, self.buy_percentile))
        sell_threshold = float(np.percentile(cmou_array, self.sell_percentile))

        signal = None

        # Mean-reversion:
        # CMOU <= p5 → extreme oversold → LONG
        # CMOU >= p95 → extreme overbought → SHORT
        if current_cmou <= buy_threshold:
            signal = 'long'
        elif current_cmou >= sell_threshold:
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
# All trades: 800
# Win: 211 (26.38%)
# Loss: 589 (73.62%)
# Total profit from win trades: $16914.24
# Total loss from loss trades: $17498.34
# Total PnL: $-584.10
# Average profit per trade: $80.16
# Average loss per trade: $29.71
# Profit/loss ratio: 2.70
#
# 📋 FIRST 5 TRADES:
#   long: entry $87788.78, exit $89087.79, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89145.21, exit $88681.75, PnL: $-32.63 (-0.54%), reason: stop_loss
#   long: entry $90411.94, exit $89941.89, PnL: $-27.10 (-0.54%), reason: stop_loss
#   long: entry $90118.81, exit $89650.28, PnL: $-27.03 (-0.54%), reason: stop_loss
#   short: entry $89516.95, exit $89982.53, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64227.02, exit $63893.11, PnL: $-25.51 (-0.54%), reason: stop_loss
#   long: entry $64540.85, exit $64205.31, PnL: $-25.44 (-0.54%), reason: stop_loss
#   short: entry $64366.86, exit $63414.04, PnL: $68.63 (1.46%), reason: take_profit
#   short: entry $62702.73, exit $63028.84, PnL: $-30.68 (-0.54%), reason: stop_loss
#   long: entry $63122.81, exit $62851.51, PnL: $-21.22 (-0.45%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 386
# Win Rate: 24.87%
# Profit Factor: 0.90
# Sharpe Ratio: -0.96
# Calmar Ratio: -0.52
# Omega Ratio: 0.90
# 📈 Total long return: -870.94
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 414
# Win Rate: 27.78%
# Profit Factor: 1.03
# Sharpe Ratio: 0.33
# Calmar Ratio: 0.17
# Omega Ratio: 1.04
# 📈 Total short return: 286.84
#
#
# 📊 Total statistic:
# Total trades: 800 (386 longs + 414 shorts)
# Sharpe Ratio: -0.41
# Calmar Ratio: -0.17
# Omega Ratio: 0.97
# Max Drawdown: -1873.00 (-16.62%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,415.90
# Total return: -5.84%