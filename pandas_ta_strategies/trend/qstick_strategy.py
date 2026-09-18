import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class QStickStrategy:
    """Q Stick strategy — percentile-based

    Q Stick = SMA(close - open, length) — average candle body.
    - Positive: buyers dominate
    - Negative: sellers dominate

    Signal:
    - LONG: Q Stick <= rolling_p_buy (extreme negative body)
    - SHORT: Q Stick >= rolling_p_sell (extreme positive body)
    """

    def __init__(self,
                 length: int = 10,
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
        self.qstick_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling Q Stick history
        self.qstick_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute Q Stick + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # Q Stick
        qstick_result = ta.qstick(
            open_=data['open'],
            close=data['close'],
            length=self.length
        )

        if qstick_result is not None and len(qstick_result) > 0:
            self.qstick_series = qstick_result.values
            valid = int(np.sum(~np.isnan(self.qstick_series)))
            print(f"  ✅ Q Stick({self.length}): {valid} valid values")

            valid_qs = self.qstick_series[~np.isnan(self.qstick_series)]
            if len(valid_qs) > 0:
                print(f"📊 Q Stick stats: min={valid_qs.min():.2f}, max={valid_qs.max():.2f}, "
                      f"mean={valid_qs.mean():.2f}, std={valid_qs.std():.2f}")
        else:
            print("  ❌ Q Stick calculation failed")
            self.qstick_series = np.full(len(data), np.nan)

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
        """Generate signal — percentile-based Q Stick"""
        if self.qstick_series is None:
            return None
        if kline_index >= len(self.qstick_series):
            return None

        current_qstick = self.qstick_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_qstick):
            return None

        # Add to rolling history
        self.qstick_history.append(current_qstick)

        if self.has_open_position:
            return None

        if len(self.qstick_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        qstick_array = np.array(self.qstick_history)
        buy_threshold = float(np.percentile(qstick_array, self.buy_percentile))
        sell_threshold = float(np.percentile(qstick_array, self.sell_percentile))

        signal = None

        # Extreme negative body → LONG (bearish exhaustion)
        if current_qstick <= buy_threshold:
            signal = 'long'
        # Extreme positive body → SHORT (bullish exhaustion)
        elif current_qstick >= sell_threshold:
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
# All trades: 821
# Win: 230 (28.01%)
# Loss: 591 (71.99%)
# Total profit from win trades: $18704.59
# Total loss from loss trades: $18074.92
# Total PnL: $629.66
# Average profit per trade: $81.32
# Average loss per trade: $30.58
# Profit/loss ratio: 2.66
#
# 📋 FIRST 5 TRADES:
#   long: entry $87801.98, exit $89101.19, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89147.31, exit $88683.84, PnL: $-32.63 (-0.54%), reason: stop_loss
#   short: entry $89061.69, exit $89524.90, PnL: $-27.11 (-0.54%), reason: stop_loss
#   long: entry $89536.05, exit $89070.55, PnL: $-27.03 (-0.54%), reason: stop_loss
#   long: entry $89402.84, exit $90725.74, PnL: $72.88 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $63831.62, exit $64163.61, PnL: $-28.73 (-0.54%), reason: stop_loss
#   long: entry $64864.29, exit $64527.06, PnL: $-28.64 (-0.54%), reason: stop_loss
#   short: entry $64364.46, exit $63411.68, PnL: $77.26 (1.46%), reason: take_profit
#   short: entry $62607.54, exit $62933.16, PnL: $-34.54 (-0.54%), reason: stop_loss
#   short: entry $62938.61, exit $62864.09, PnL: $5.23 (0.10%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 371
# Win Rate: 28.03%
# Profit Factor: 1.04
# Sharpe Ratio: 0.44
# Calmar Ratio: 0.49
# Omega Ratio: 1.05
# 📈 Total long return: 320.01
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 450
# Win Rate: 28.00%
# Profit Factor: 1.03
# Sharpe Ratio: 0.37
# Calmar Ratio: 0.47
# Omega Ratio: 1.04
# 📈 Total short return: 309.65
#
#
# 📊 Total statistic:
# Total trades: 821 (371 longs + 450 shorts)
# Sharpe Ratio: 0.57
# Calmar Ratio: 0.48
# Omega Ratio: 1.05
# Max Drawdown: -722.81 (-6.51%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,629.66
# Total return: 6.30%