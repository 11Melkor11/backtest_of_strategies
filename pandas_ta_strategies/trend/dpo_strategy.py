import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class DPOStrategy:
    """DPO strategy — percentile-based Detrended Price Oscillator

    DPO removes trend to isolate cycles.
    centered=False to avoid data leak.

    Signal:
    - LONG: DPO <= rolling_p_buy (cycle trough)
    - SHORT: DPO >= rolling_p_sell (cycle peak)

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
        self.dpo_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling DPO history for percentile
        self.dpo_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute DPO + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # DPO — centered=False to avoid data leak
        dpo_result = ta.dpo(
            close=data['close'],
            length=self.length,
            centered=False
        )

        if dpo_result is not None and len(dpo_result) > 0:
            self.dpo_series = dpo_result.values
            valid = int(np.sum(~np.isnan(self.dpo_series)))
            print(f"  ✅ DPO({self.length}, centered=False): {valid} valid values")
        else:
            print("  ❌ DPO calculation failed")
            self.dpo_series = np.full(len(data), np.nan)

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
        """Generate signal — percentile-based DPO"""
        if self.dpo_series is None:
            return None
        if kline_index >= len(self.dpo_series):
            return None

        current_dpo = self.dpo_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_dpo):
            return None

        # Add to rolling history
        self.dpo_history.append(current_dpo)

        if self.has_open_position:
            return None

        if len(self.dpo_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        dpo_array = np.array(self.dpo_history)
        buy_threshold = float(np.percentile(dpo_array, self.buy_percentile))
        sell_threshold = float(np.percentile(dpo_array, self.sell_percentile))

        signal = None

        # DPO <= p5 → cycle trough → LONG
        if current_dpo <= buy_threshold:
            signal = 'long'
        # DPO >= p95 → cycle peak → SHORT
        elif current_dpo >= sell_threshold:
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
# All trades: 520
# Win: 143 (27.50%)
# Loss: 377 (72.50%)
# Total profit from win trades: $11323.45
# Total loss from loss trades: $11133.37
# Total PnL: $190.08
# Average profit per trade: $79.18
# Average loss per trade: $29.53
# Profit/loss ratio: 2.68
#
# 📋 FIRST 5 TRADES:
#   long: entry $87837.68, exit $89137.42, PnL: $72.98 (1.46%), reason: take_profit
#   long: entry $89597.36, exit $89131.55, PnL: $-32.63 (-0.54%), reason: stop_loss
#   short: entry $89133.69, exit $89597.27, PnL: $-27.11 (-0.54%), reason: stop_loss
#   short: entry $90058.39, exit $90526.79, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $90526.45, exit $91865.97, PnL: $72.88 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $63932.91, exit $64265.43, PnL: $-33.18 (-0.54%), reason: stop_loss
#   long: entry $64109.71, exit $63776.40, PnL: $-27.55 (-0.54%), reason: stop_loss
#   long: entry $64843.38, exit $64506.27, PnL: $-27.47 (-0.54%), reason: stop_loss
#   short: entry $63740.03, exit $62796.48, PnL: $74.10 (1.46%), reason: take_profit
#   short: entry $62764.92, exit $63091.37, PnL: $-33.13 (-0.54%), reason: stop_loss
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 234
# Win Rate: 27.35%
# Profit Factor: 1.01
# Sharpe Ratio: 0.12
# Calmar Ratio: 0.07
# Omega Ratio: 1.02
# 📈 Total long return: 44.43
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 286
# Win Rate: 27.62%
# Profit Factor: 1.02
# Sharpe Ratio: 0.23
# Calmar Ratio: 0.22
# Omega Ratio: 1.03
# 📈 Total short return: 145.65
#
#
# 📊 Total statistic:
# Total trades: 520 (234 longs + 286 shorts)
# Sharpe Ratio: 0.25
# Calmar Ratio: 0.14
# Omega Ratio: 1.03
# Max Drawdown: -724.73 (-6.69%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,190.08
# Total return: 1.90%