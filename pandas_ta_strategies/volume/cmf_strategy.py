import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class CMFStrategy:
    """CMF strategy — percentile-based Chaikin Money Flow

    CMF = SUM(CLV × volume, length) / SUM(volume, length).
    Normalized in -1..+1 — universal.
    - CMF <= p5 → extreme distribution → LONG (mean reversion)
    - CMF >= p95 → extreme accumulation → SHORT (mean reversion)

    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 length: int = 20,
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
        self.length = length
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
        self.cmf_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling CMF history
        self.cmf_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute CMF + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        cmf_result = ta.cmf(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            volume=data['volume'],
            length=self.length
        )

        if cmf_result is not None and len(cmf_result) > 0:
            self.cmf_series = cmf_result.values
            valid = int(np.sum(~np.isnan(self.cmf_series)))
            print(f"  ✅ CMF({self.length}): {valid} valid values")

            valid_cmf = self.cmf_series[~np.isnan(self.cmf_series)]
            if len(valid_cmf) > 0:
                print(f"📊 CMF stats: min={valid_cmf.min():.4f}, max={valid_cmf.max():.4f}, "
                      f"mean={valid_cmf.mean():.4f}, std={valid_cmf.std():.4f}")
        else:
            print("  ❌ CMF calculation failed")
            self.cmf_series = np.full(len(data), np.nan)

        # ATR
        atr_result = ta.atr(high=data['high'], low=data['low'], close=data['close'],
                            length=self.atr_period)
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA200
        if self.use_trend_filter:
            ema_result = ta.ema(close=data['close'], length=self.trend_ema_period)
            self.trend_ema_series = ema_result.values if ema_result is not None else np.full(len(data), np.nan)

        print(f"✅ Precomputed {len(data)} bars")

    def calculate_position_size(self, current_capital: float, price: float) -> float:
        """Anti-martingale + position cap"""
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
        """Generate signal — percentile-based CMF"""
        if self.cmf_series is None:
            return None
        if kline_index >= len(self.cmf_series):
            return None

        current_cmf = self.cmf_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_cmf):
            return None

        # Add to rolling history
        self.cmf_history.append(current_cmf)

        if self.has_open_position:
            return None

        if len(self.cmf_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        cmf_array = np.array(self.cmf_history)
        buy_threshold = float(np.percentile(cmf_array, self.buy_percentile))
        sell_threshold = float(np.percentile(cmf_array, self.sell_percentile))

        signal = None

        # Mean-reversion:
        # CMF <= p5 → extreme distribution → LONG
        # CMF >= p95 → extreme accumulation → SHORT
        if current_cmf <= buy_threshold:
            signal = 'long'
        elif current_cmf >= sell_threshold:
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
# All trades: 699
# Win: 181 (25.89%)
# Loss: 518 (74.11%)
# Total profit from win trades: $13639.18
# Total loss from loss trades: $14579.90
# Total PnL: $-940.72
# Average profit per trade: $75.35
# Average loss per trade: $28.15
# Profit/loss ratio: 2.68
#
# 📋 FIRST 5 TRADES:
#   long: entry $87796.58, exit $89095.71, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89180.82, exit $88717.17, PnL: $-32.63 (-0.54%), reason: stop_loss
#   long: entry $90318.23, exit $89848.66, PnL: $-27.10 (-0.54%), reason: stop_loss
#   long: entry $90157.91, exit $89689.19, PnL: $-27.03 (-0.54%), reason: stop_loss
#   short: entry $89492.95, exit $89958.40, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64133.41, exit $65082.39, PnL: $65.69 (1.46%), reason: take_profit
#   short: entry $64686.93, exit $65023.37, PnL: $-29.38 (-0.54%), reason: stop_loss
#   short: entry $64345.86, exit $63393.36, PnL: $65.99 (1.46%), reason: take_profit
#   short: entry $62706.03, exit $63032.16, PnL: $-29.50 (-0.54%), reason: stop_loss
#   long: entry $63041.10, exit $62851.51, PnL: $-14.55 (-0.32%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 326
# Win Rate: 24.23%
# Profit Factor: 0.86
# Sharpe Ratio: -1.15
# Calmar Ratio: -0.66
# Omega Ratio: 0.87
# 📈 Total long return: -937.19
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 373
# Win Rate: 27.35%
# Profit Factor: 1.00
# Sharpe Ratio: 0.13
# Calmar Ratio: -0.00
# Omega Ratio: 1.02
# 📈 Total short return: -3.53
#
#
# 📊 Total statistic:
# Total trades: 699 (326 longs + 373 shorts)
# Sharpe Ratio: -0.67
# Calmar Ratio: -0.33
# Omega Ratio: 0.94
# Max Drawdown: -1471.30 (-14.05%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,059.28
# Total return: -9.41%