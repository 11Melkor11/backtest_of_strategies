import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class PDISTStrategy:
    """PDIST strategy — percentile-based Z-score

    PDIST = (close - SMA) / ATR — Z-score of price from MA.
    Not ta.pdist() — that gives unsigned magnitude.

    Signal:
    - LONG: PDIST <= p_buy (price far below MA)
    - SHORT: PDIST >= p_sell (price far above MA)
    """

    def __init__(self,
                 length: int = 20,
                 atr_length: int = 14,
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
        self.atr_length = atr_length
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
        self.pdist_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling PDIST history
        self.pdist_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute PDIST Z-score + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # Manual PDIST = (close - SMA) / ATR
        sma = ta.sma(close=data['close'], length=self.length)
        atr_for_pdist = ta.atr(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            length=self.atr_length
        )

        if sma is not None and atr_for_pdist is not None:
            atr_safe = atr_for_pdist.replace(0, np.nan)
            pdist_zscore = (data['close'] - sma) / atr_safe
            self.pdist_series = pdist_zscore.values

            valid = int(np.sum(~np.isnan(self.pdist_series)))
            print(f"  ✅ PDIST Z-score ({self.length}/{self.atr_length}): {valid} valid values")

            valid_pdist = self.pdist_series[~np.isnan(self.pdist_series)]
            if len(valid_pdist) > 0:
                print(f"📊 PDIST stats: min={valid_pdist.min():.4f}, max={valid_pdist.max():.4f}, "
                      f"mean={valid_pdist.mean():.4f}, std={valid_pdist.std():.4f}")
        else:
            print("  ❌ PDIST calculation failed")
            self.pdist_series = np.full(len(data), np.nan)

        # ATR
        atr_result = ta.atr(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            length=self.atr_period
        )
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
        """Generate signal — percentile-based PDIST Z-score"""
        if self.pdist_series is None:
            return None
        if kline_index >= len(self.pdist_series):
            return None

        current_pdist = self.pdist_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_pdist):
            return None

        # Add to rolling history
        self.pdist_history.append(current_pdist)

        if self.has_open_position:
            return None

        if len(self.pdist_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        pdist_array = np.array(self.pdist_history)
        buy_threshold = float(np.percentile(pdist_array, self.buy_percentile))
        sell_threshold = float(np.percentile(pdist_array, self.sell_percentile))

        signal = None

        # Mean-reversion:
        # PDIST <= p5 → price far below MA → LONG
        # PDIST >= p95 → price far above MA → SHORT
        if current_pdist <= buy_threshold:
            signal = 'long'
        elif current_pdist >= sell_threshold:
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
# All trades: 647
# Win: 181 (27.98%)
# Loss: 466 (72.02%)
# Total profit from win trades: $14654.93
# Total loss from loss trades: $14012.90
# Total PnL: $642.03
# Average profit per trade: $80.97
# Average loss per trade: $30.07
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   long: entry $87788.78, exit $89087.79, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89601.76, exit $89135.93, PnL: $-32.63 (-0.54%), reason: stop_loss
#   long: entry $90095.01, exit $89626.61, PnL: $-27.10 (-0.54%), reason: stop_loss
#   short: entry $89698.83, exit $90165.36, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $90059.01, exit $91391.61, PnL: $72.88 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $64160.72, exit $65110.10, PnL: $77.20 (1.46%), reason: take_profit
#   long: entry $64918.79, exit $64581.28, PnL: $-34.52 (-0.54%), reason: stop_loss
#   short: entry $64374.46, exit $63421.53, PnL: $77.55 (1.46%), reason: take_profit
#   short: entry $62702.73, exit $63028.84, PnL: $-34.67 (-0.54%), reason: stop_loss
#   long: entry $63094.51, exit $62851.51, PnL: $-21.60 (-0.41%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 316
# Win Rate: 26.58%
# Profit Factor: 0.97
# Sharpe Ratio: -0.16
# Calmar Ratio: -0.30
# Omega Ratio: 0.98
# 📈 Total long return: -183.89
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 331
# Win Rate: 29.31%
# Profit Factor: 1.12
# Sharpe Ratio: 0.91
# Calmar Ratio: 1.36
# Omega Ratio: 1.12
# 📈 Total short return: 825.92
#
#
# 📊 Total statistic:
# Total trades: 647 (316 longs + 331 shorts)
# Sharpe Ratio: 0.55
# Calmar Ratio: 0.53
# Omega Ratio: 1.05
# Max Drawdown: -670.38 (-6.05%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,642.03
# Total return: 6.42%