import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class ADStrategy:
    """Accumulation/Distribution strategy — EMA crossover

    AD = cumulative(CLV × volume) — money flow.
    - AD crosses above its EMA → LONG (accumulation)
    - AD crosses below its EMA → SHORT (distribution)

    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 fast_length: int = 10,
                 slow_length: int = 30,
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
        self.fast_length = fast_length
        self.slow_length = slow_length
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
        self.ad_series = None
        self.fast_ema_series = None
        self.slow_ema_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.ad_previous = None
        self.fast_previous = None
        self.slow_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute AD + EMAs + ATR vectorized"""
        print("🔧 Precomputing indicators...")

        # AD = cumulative money flow
        ad_result = ta.ad(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            volume=data['volume']
        )

        if ad_result is not None and len(ad_result) > 0:
            self.ad_series = ad_result.values
            valid = int(np.sum(~np.isnan(self.ad_series)))
            print(f"  ✅ AD: {valid} valid values")

            valid_ad = self.ad_series[~np.isnan(self.ad_series)]
            if len(valid_ad) > 0:
                print(f"📊 AD stats: min={valid_ad.min():.2e}, max={valid_ad.max():.2e}, "
                      f"mean={valid_ad.mean():.2e}")
        else:
            print("  ❌ AD calculation failed")
            self.ad_series = np.full(len(data), np.nan)

        # Fast EMA of AD
        ad_pd = pd.Series(self.ad_series)
        fast_ema = ta.ema(ad_pd, length=self.fast_length)
        self.fast_ema_series = fast_ema.values if fast_ema is not None else np.full(len(data), np.nan)

        # Slow EMA of AD
        slow_ema = ta.ema(ad_pd, length=self.slow_length)
        self.slow_ema_series = slow_ema.values if slow_ema is not None else np.full(len(data), np.nan)

        # ATR (on price)
        atr_result = ta.atr(high=data['high'], low=data['low'], close=data['close'],
                            length=self.atr_period)
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA200 (on price)
        if self.use_trend_filter:
            trend_ema = ta.ema(close=data['close'], length=self.trend_ema_period)
            self.trend_ema_series = trend_ema.values if trend_ema is not None else np.full(len(data), np.nan)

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
        """Generate signal — AD vs EMA crossover"""
        if self.fast_ema_series is None or self.slow_ema_series is None:
            return None
        if kline_index >= len(self.fast_ema_series):
            return None

        current_fast = self.fast_ema_series[kline_index]
        current_slow = self.slow_ema_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_fast) or pd.isna(current_slow):
            return None

        if self.has_open_position:
            self.fast_previous = current_fast
            self.slow_previous = current_slow
            return None

        if self.fast_previous is None or self.slow_previous is None:
            self.fast_previous = current_fast
            self.slow_previous = current_slow
            return None

        signal = None

        # AD fast EMA crosses slow EMA up → LONG (accumulation growing)
        if self.fast_previous <= self.slow_previous and current_fast > current_slow:
            signal = 'long'
        # AD fast EMA crosses slow EMA down → SHORT (distribution growing)
        elif self.fast_previous >= self.slow_previous and current_fast < current_slow:
            signal = 'short'

        self.fast_previous = current_fast
        self.slow_previous = current_slow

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
# All trades: 879
# Win: 228 (25.94%)
# Loss: 651 (74.06%)
# Total profit from win trades: $16653.93
# Total loss from loss trades: $17816.51
# Total PnL: $-1162.59
# Average profit per trade: $73.04
# Average loss per trade: $27.37
# Profit/loss ratio: 2.67
#
# 📋 FIRST 5 TRADES:
#   short: entry $87691.53, exit $88147.61, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88142.01, exit $89446.25, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89508.75, exit $89043.39, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $88896.71, exit $89359.07, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $89600.56, exit $90926.38, PnL: $72.88 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $64252.22, exit $63918.18, PnL: $-23.79 (-0.54%), reason: stop_loss
#   short: entry $63953.00, exit $64285.63, PnL: $-23.74 (-0.54%), reason: stop_loss
#   long: entry $64613.06, exit $64277.14, PnL: $-23.67 (-0.54%), reason: stop_loss
#   short: entry $64243.48, exit $63292.48, PnL: $63.84 (1.46%), reason: take_profit
#   short: entry $63243.97, exit $62864.09, PnL: $30.68 (0.58%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 440
# Win Rate: 23.64%
# Profit Factor: 0.84
# Sharpe Ratio: -1.66
# Calmar Ratio: -1.00
# Omega Ratio: 0.84
# 📈 Total long return: -1460.57
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 439
# Win Rate: 28.25%
# Profit Factor: 1.03
# Sharpe Ratio: 0.53
# Calmar Ratio: 0.21
# Omega Ratio: 1.06
# 📈 Total short return: 297.98
#
#
# 📊 Total statistic:
# Total trades: 879 (440 longs + 439 shorts)
# Sharpe Ratio: -0.76
# Calmar Ratio: -0.40
# Omega Ratio: 0.94
# Max Drawdown: -1478.54 (-14.47%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,837.41
# Total return: -11.63%