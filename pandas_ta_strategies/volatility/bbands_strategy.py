import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class BollingerBandsStrategy:
    """Bollinger Bands strategy — %B percentile-based

    Bollinger Bands = SMA ± k × StdDev.
    Signal: %B percentile extremes (mean reversion).

    - LONG: %B <= p_buy (price near lower band)
    - SHORT: %B >= p_sell (price near upper band)

    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 length: int = 20,
                 std: float = 2.0,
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
        self.std = std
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
        self.upper_series = None
        self.middle_series = None
        self.lower_series = None
        self.bbp_series = None  # %B
        self.bbb_series = None  # Bandwidth
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling %B history
        self.bbp_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute Bollinger Bands + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        bbands_result = ta.bbands(
            close=data['close'],
            length=self.length,
            std=self.std
        )

        if bbands_result is not None and len(bbands_result) > 0:
            cols = bbands_result.columns.tolist()
            print(f"  📋 Bollinger columns: {cols}")

            lower_col = [c for c in cols if 'BBL' in c]
            middle_col = [c for c in cols if 'BBM' in c]
            upper_col = [c for c in cols if 'BBU' in c]
            bbb_col = [c for c in cols if 'BBB' in c]
            bbp_col = [c for c in cols if 'BBP' in c]

            if lower_col:
                self.lower_series = bbands_result[lower_col[0]].values
            if middle_col:
                self.middle_series = bbands_result[middle_col[0]].values
            if upper_col:
                self.upper_series = bbands_result[upper_col[0]].values
            if bbb_col:
                self.bbb_series = bbands_result[bbb_col[0]].values
            if bbp_col:
                self.bbp_series = bbands_result[bbp_col[0]].values

            valid = int(np.sum(~np.isnan(self.upper_series))) if self.upper_series is not None else 0
            print(f"  ✅ Bollinger Bands: {valid} valid values")
        else:
            print("  ❌ Bollinger Bands calculation failed")
            self.upper_series = np.full(len(data), np.nan)
            self.middle_series = np.full(len(data), np.nan)
            self.lower_series = np.full(len(data), np.nan)
            self.bbp_series = np.full(len(data), np.nan)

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
        """Generate signal — Bollinger %B percentile-based"""
        if self.bbp_series is None:
            return None
        if kline_index >= len(self.bbp_series):
            return None

        current_bbp = self.bbp_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_bbp):
            return None

        # Add to rolling history
        self.bbp_history.append(current_bbp)

        if self.has_open_position:
            return None

        if len(self.bbp_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        bbp_array = np.array(self.bbp_history)
        buy_threshold = float(np.percentile(bbp_array, self.buy_percentile))
        sell_threshold = float(np.percentile(bbp_array, self.sell_percentile))

        signal = None

        # Mean-reversion:
        # %B <= p5 → price near lower band → LONG
        # %B >= p95 → price near upper band → SHORT
        if current_bbp <= buy_threshold:
            signal = 'long'
        elif current_bbp >= sell_threshold:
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
# All trades: 842
# Win: 216 (25.65%)
# Loss: 626 (74.35%)
# Total profit from win trades: $15848.48
# Total loss from loss trades: $17009.87
# Total PnL: $-1161.40
# Average profit per trade: $73.37
# Average loss per trade: $27.17
# Profit/loss ratio: 2.70
#
# 📋 FIRST 5 TRADES:
#   long: entry $87788.78, exit $89087.79, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89122.11, exit $88658.76, PnL: $-32.63 (-0.54%), reason: stop_loss
#   long: entry $90372.04, exit $89902.19, PnL: $-27.10 (-0.54%), reason: stop_loss
#   short: entry $89926.31, exit $90394.02, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $90210.92, exit $89741.91, PnL: $-26.96 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $64017.90, exit $64350.85, PnL: $-23.97 (-0.54%), reason: stop_loss
#   long: entry $64553.85, exit $64218.24, PnL: $-23.89 (-0.54%), reason: stop_loss
#   short: entry $64307.77, exit $63355.82, PnL: $64.45 (1.46%), reason: take_profit
#   short: entry $62698.53, exit $63024.62, PnL: $-28.81 (-0.54%), reason: stop_loss
#   long: entry $63137.31, exit $62809.06, PnL: $-23.92 (-0.54%), reason: stop_loss
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 406
# Win Rate: 23.15%
# Profit Factor: 0.81
# Sharpe Ratio: -1.83
# Calmar Ratio: -1.17
# Omega Ratio: 0.81
# 📈 Total long return: -1570.95
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 436
# Win Rate: 27.98%
# Profit Factor: 1.05
# Sharpe Ratio: 0.45
# Calmar Ratio: 0.30
# Omega Ratio: 1.05
# 📈 Total short return: 409.55
#
#
# 📊 Total statistic:
# Total trades: 842 (406 longs + 436 shorts)
# Sharpe Ratio: -0.90
# Calmar Ratio: -0.43
# Omega Ratio: 0.93
# Max Drawdown: -1361.36 (-13.42%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,838.60
# Total return: -11.61%