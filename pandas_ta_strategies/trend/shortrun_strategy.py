import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class ShortRunStrategy:
    """Short Run strategy — trend flip via short_run

    Short Run is a binary trend filter (1 if fast < slow stably).
    Signal: short_run flip 0 → 1 for SHORT, long_run flip for LONG.

    Uses both short_run and long_run for complete picture.
    """

    def __init__(self,
                 fast: int = 8,
                 slow: int = 21,
                 lookback: int = 2,
                 mamode: str = "ema",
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
        self.fast = fast
        self.slow = slow
        self.lookback = lookback
        self.mamode = mamode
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
        self.short_run_series = None
        self.long_run_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.short_run_previous = None
        self.long_run_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute Short Run + Long Run + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # Fast MA
        fast_ma = ta.ma(self.mamode, data['close'], length=self.fast)

        # Slow MA
        slow_ma = ta.ma(self.mamode, data['close'], length=self.slow)

        if fast_ma is not None and slow_ma is not None:
            # Short run — fast < slow stably
            short_run = ta.short_run(fast_ma, slow_ma, length=self.lookback)
            if short_run is not None:
                self.short_run_series = short_run.values
                valid_sr = int(np.sum(self.short_run_series == 1))
                print(f"  ✅ Short Run({self.lookback}): {valid_sr} True values")

            # Long run — fast > slow stably
            long_run = ta.long_run(fast_ma, slow_ma, length=self.lookback)
            if long_run is not None:
                self.long_run_series = long_run.values
                valid_lr = int(np.sum(self.long_run_series == 1))
                print(f"  ✅ Long Run({self.lookback}): {valid_lr} True values")
        else:
            print("  ❌ MA calculation failed")
            return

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
        """Generate signal — Short Run flip"""
        if self.short_run_series is None or self.long_run_series is None:
            return None
        if kline_index >= len(self.short_run_series):
            return None

        current_sr = self.short_run_series[kline_index]
        current_lr = self.long_run_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_sr) or pd.isna(current_lr):
            return None

        if self.has_open_position:
            self.short_run_previous = current_sr
            self.long_run_previous = current_lr
            return None

        if self.short_run_previous is None or self.long_run_previous is None:
            self.short_run_previous = current_sr
            self.long_run_previous = current_lr
            return None

        signal = None

        # Short Run flip 0 → 1 → SHORT (bearish regime confirmed)
        if self.short_run_previous == 0 and current_sr == 1:
            signal = 'short'
        # Long Run flip 0 → 1 → LONG (bullish regime confirmed)
        elif self.long_run_previous == 0 and current_lr == 1:
            signal = 'long'

        self.short_run_previous = current_sr
        self.long_run_previous = current_lr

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
# All trades: 1169
# Win: 289 (24.72%)
# Loss: 880 (75.28%)
# Total profit from win trades: $19664.61
# Total loss from loss trades: $22184.02
# Total PnL: $-2519.42
# Average profit per trade: $68.04
# Average loss per trade: $25.21
# Profit/loss ratio: 2.70
#
# 📋 FIRST 5 TRADES:
#   long: entry $87723.17, exit $89021.22, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89001.90, exit $88539.19, PnL: $-32.63 (-0.54%), reason: stop_loss
#   long: entry $88780.58, exit $90094.27, PnL: $73.28 (1.46%), reason: take_profit
#   long: entry $90524.75, exit $90054.11, PnL: $-32.76 (-0.54%), reason: stop_loss
#   long: entry $90219.02, exit $89749.97, PnL: $-27.21 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $65139.21, exit $64800.56, PnL: $-24.04 (-0.54%), reason: stop_loss
#   short: entry $64522.35, exit $63567.23, PnL: $54.01 (1.46%), reason: take_profit
#   short: entry $63627.24, exit $62685.37, PnL: $65.29 (1.46%), reason: take_profit
#   short: entry $62607.34, exit $62932.96, PnL: $-24.36 (-0.54%), reason: stop_loss
#   long: entry $63033.00, exit $62851.51, PnL: $-11.54 (-0.31%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 566
# Win Rate: 23.14%
# Profit Factor: 0.81
# Sharpe Ratio: -2.14
# Calmar Ratio: -0.74
# Omega Ratio: 0.82
# 📈 Total long return: -2042.17
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 603
# Win Rate: 26.20%
# Profit Factor: 0.96
# Sharpe Ratio: -0.45
# Calmar Ratio: -0.17
# Omega Ratio: 0.96
# 📈 Total short return: -477.25
#
#
# 📊 Total statistic:
# Total trades: 1169 (566 longs + 603 shorts)
# Sharpe Ratio: -1.78
# Calmar Ratio: -0.46
# Omega Ratio: 0.89
# Max Drawdown: -2779.17 (-27.39%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $7,480.58
# Total return: -25.19%