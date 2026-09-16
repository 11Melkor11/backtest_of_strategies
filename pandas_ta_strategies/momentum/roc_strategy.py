import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class ROCStrategy:
    """ROC strategy — percentile-based extremes

    ROC = 100 × (close - close[N]) / close[N]

    Signal logic:
    - LONG: ROC <= rolling_p_buy (extreme negative momentum)
    - SHORT: ROC >= rolling_p_sell (extreme positive momentum)

    ROC is normalized (%) — works on any asset without adaptation.
    """

    def __init__(self,
                 length: int = 10,
                 buy_percentile: float = 5.0,  # Stricter for quality
                 sell_percentile: float = 95.0,  # Stricter
                 lookback_bars: int = 425,
                 use_trend_filter: bool = True,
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
        self.length = length
        self.buy_percentile = buy_percentile
        self.sell_percentile = sell_percentile
        self.lookback_bars = lookback_bars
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
        self.roc_series = None
        self.ema_series = None
        self.atr_series = None

        # Rolling ROC history
        self.roc_history = deque(maxlen=lookback_bars)

        # State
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
        """Precompute ROC + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # ROC via pandas_ta
        roc_result = ta.roc(close=data['close'], length=self.length)
        if roc_result is not None and len(roc_result) > 0:
            self.roc_series = roc_result.values
            valid = int(np.sum(~np.isnan(self.roc_series)))
            print(f"  ✅ ROC: {valid} valid values")

            valid_roc = self.roc_series[~np.isnan(self.roc_series)]
            if len(valid_roc) > 0:
                print(f"📊 ROC stats: min={valid_roc.min():.3f}%, max={valid_roc.max():.3f}%, "
                      f"mean={valid_roc.mean():.3f}%, std={valid_roc.std():.3f}%")
        else:
            print("  ❌ ROC calculation failed")
            self.roc_series = np.full(len(data), np.nan)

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
        """Generate signal — percentile-based ROC"""
        self._current_bar = kline_index

        if self.roc_series is None:
            return None
        if kline_index >= len(self.roc_series):
            return None

        current_roc = self.roc_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_roc):
            return None

        # Add to rolling history
        self.roc_history.append(current_roc)

        if self.has_open_position:
            return None

        # FILTER 1: Min bars between trades
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # FILTER 2: Cooldown after loss
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if len(self.roc_history) < self.lookback_bars:
            return None

        # Rolling percentile
        roc_array = np.array(self.roc_history)
        buy_threshold = float(np.percentile(roc_array, self.buy_percentile))
        sell_threshold = float(np.percentile(roc_array, self.sell_percentile))

        signal = None

        if current_roc <= buy_threshold:
            signal = 'long'
        elif current_roc >= sell_threshold:
            signal = 'short'

        if signal is None:
            return None

        # FILTER 3: Trend filter (EMA200)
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
# All trades: 590
# Win: 163 (27.63%)
# Loss: 427 (72.37%)
# Total profit from win trades: $14299.96
# Total loss from loss trades: $14048.84
# Total PnL: $251.12
# Average profit per trade: $87.73
# Average loss per trade: $32.90
# Profit/loss ratio: 2.67
#
# 📋 FIRST 5 TRADES:
#   long: entry $87801.98, exit $89101.19, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89147.31, exit $88683.84, PnL: $-40.79 (-0.54%), reason: stop_loss
#   long: entry $90225.32, exit $89756.24, PnL: $-27.08 (-0.54%), reason: stop_loss
#   long: entry $90188.42, exit $89719.53, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $90059.01, exit $91391.61, PnL: $72.83 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $63831.62, exit $64163.61, PnL: $-27.73 (-0.54%), reason: stop_loss
#   long: entry $64806.58, exit $64469.65, PnL: $-27.64 (-0.54%), reason: stop_loss
#   short: entry $63973.60, exit $63026.60, PnL: $74.57 (1.46%), reason: take_profit
#   short: entry $62607.54, exit $62933.16, PnL: $-41.67 (-0.54%), reason: stop_loss
#   short: entry $62938.61, exit $62864.09, PnL: $5.04 (0.10%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 260
# Win Rate: 28.08%
# Profit Factor: 1.05
# Sharpe Ratio: 0.38
# Calmar Ratio: 0.37
# Omega Ratio: 1.06
# 📈 Total long return: 312.99
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 330
# Win Rate: 27.27%
# Profit Factor: 0.99
# Sharpe Ratio: 0.04
# Calmar Ratio: -0.07
# Omega Ratio: 1.00
# 📈 Total short return: -61.88
#
#
# 📊 Total statistic:
# Total trades: 590 (260 longs + 330 shorts)
# Sharpe Ratio: 0.29
# Calmar Ratio: 0.15
# Omega Ratio: 1.03
# Max Drawdown: -914.92 (-8.35%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,251.12
# Total return: 2.51%