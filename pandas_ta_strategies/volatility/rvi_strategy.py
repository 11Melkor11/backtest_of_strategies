import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class RVIStrategy:
    """RVI strategy — percentile-based Relative Volatility Index

    RVI = RSI on StdDev — measures volatility direction.
    - RVI > 50 → volatility rising on up moves (bullish)
    - RVI < 50 → volatility rising on down moves (bearish)

    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 length: int = 14,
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
        self.rvi_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling RVI history
        self.rvi_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute RVI + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        rvi_result = ta.rvi(
            close=data['close'],
            length=self.length
        )

        if rvi_result is not None and len(rvi_result) > 0:
            self.rvi_series = rvi_result.values
            valid = int(np.sum(~np.isnan(self.rvi_series)))
            print(f"  ✅ RVI({self.length}): {valid} valid values")

            valid_rvi = self.rvi_series[~np.isnan(self.rvi_series)]
            if len(valid_rvi) > 0:
                print(f"📊 RVI stats: min={valid_rvi.min():.2f}, max={valid_rvi.max():.2f}, "
                      f"mean={valid_rvi.mean():.2f}, std={valid_rvi.std():.2f}")
        else:
            print("  ❌ RVI calculation failed")
            self.rvi_series = np.full(len(data), np.nan)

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
        """Generate signal — percentile-based RVI"""
        if self.rvi_series is None:
            return None
        if kline_index >= len(self.rvi_series):
            return None

        current_rvi = self.rvi_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_rvi):
            return None

        # Add to rolling history
        self.rvi_history.append(current_rvi)

        if self.has_open_position:
            return None

        if len(self.rvi_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        rvi_array = np.array(self.rvi_history)
        buy_threshold = float(np.percentile(rvi_array, self.buy_percentile))
        sell_threshold = float(np.percentile(rvi_array, self.sell_percentile))

        signal = None

        # RVI <= p5 → extreme low → LONG (volatility reversing up)
        # RVI >= p95 → extreme high → SHORT (volatility reversing down)
        if current_rvi <= buy_threshold:
            signal = 'long'
        elif current_rvi >= sell_threshold:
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
# All trades: 857
# Win: 237 (27.65%)
# Loss: 620 (72.35%)
# Total profit from win trades: $18782.86
# Total loss from loss trades: $18557.41
# Total PnL: $225.45
# Average profit per trade: $79.25
# Average loss per trade: $29.93
# Profit/loss ratio: 2.65
#
# 📋 FIRST 5 TRADES:
#   short: entry $87622.04, exit $88077.76, PnL: $-27.00 (-0.54%), reason: stop_loss
#   long: entry $88330.33, exit $89637.36, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89601.76, exit $89135.93, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $88878.31, exit $89340.57, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $90008.80, exit $89540.85, PnL: $-26.96 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64256.43, exit $63922.36, PnL: $-27.62 (-0.54%), reason: stop_loss
#   short: entry $63983.70, exit $64316.48, PnL: $-27.56 (-0.54%), reason: stop_loss
#   long: entry $64551.35, exit $64215.76, PnL: $-27.47 (-0.54%), reason: stop_loss
#   short: entry $64307.77, exit $63355.82, PnL: $74.10 (1.46%), reason: take_profit
#   short: entry $62901.51, exit $62864.09, PnL: $2.42 (0.04%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 408
# Win Rate: 26.47%
# Profit Factor: 0.96
# Sharpe Ratio: -0.24
# Calmar Ratio: -0.36
# Omega Ratio: 0.97
# 📈 Total long return: -330.69
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 449
# Win Rate: 28.73%
# Profit Factor: 1.06
# Sharpe Ratio: 0.73
# Calmar Ratio: 0.60
# Omega Ratio: 1.08
# 📈 Total short return: 556.14
#
#
# 📊 Total statistic:
# Total trades: 857 (408 longs + 449 shorts)
# Sharpe Ratio: 0.37
# Calmar Ratio: 0.12
# Omega Ratio: 1.03
# Max Drawdown: -1031.12 (-9.22%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,225.45
# Total return: 2.25%