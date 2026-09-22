import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class VHFStrategy:
    """VHF (Vertical Horizontal Filter) strategy using TA-Lib

    VHF measures trendiness (0-1).
    - VHF > threshold → trending → use EMA crossover
    - VHF < threshold → ranging → skip

    VHF does NOT give direction — only regime.
    """

    def __init__(self,
                 vhf_timeperiod: int = 28,
                 vhf_threshold: float = 0.3,
                 fast_ema: int = 21,
                 slow_ema: int = 50,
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
        self.vhf_timeperiod = vhf_timeperiod
        self.vhf_threshold = vhf_threshold
        self.fast_ema = fast_ema
        self.slow_ema = slow_ema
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

        self.vhf_series = None
        self.fast_ema_series = None
        self.slow_ema_series = None
        self.trend_ema_series = None
        self.atr_series = None

        self.fast_previous = None
        self.slow_previous = None
        self.has_open_position = False
        self.current_capital = None

        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute VHF + EMAs + ATR using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        # VHF
        vhf_result = talib.VHF(close, timeperiod=self.vhf_timeperiod)

        if vhf_result is not None:
            self.vhf_series = vhf_result
            valid = int(np.sum(~np.isnan(self.vhf_series)))
            print(f"  ✅ VHF({self.vhf_timeperiod}): {valid} valid values")

            valid_vhf = self.vhf_series[~np.isnan(self.vhf_series)]
            if len(valid_vhf) > 0:
                print(f"📊 VHF stats: min={valid_vhf.min():.4f}, max={valid_vhf.max():.4f}, "
                      f"mean={valid_vhf.mean():.4f}, std={valid_vhf.std():.4f}")
        else:
            print("  ❌ VHF calculation failed")
            self.vhf_series = np.full(len(data), np.nan)

        # Fast EMA
        fast_result = talib.EMA(close, timeperiod=self.fast_ema)
        self.fast_ema_series = fast_result if fast_result is not None else np.full(len(data), np.nan)

        # Slow EMA
        slow_result = talib.EMA(close, timeperiod=self.slow_ema)
        self.slow_ema_series = slow_result if slow_result is not None else np.full(len(data), np.nan)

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
        """Generate signal — VHF regime filter + EMA crossover"""
        if self.vhf_series is None or self.fast_ema_series is None or self.slow_ema_series is None:
            return None
        if kline_index >= len(self.vhf_series):
            return None

        current_vhf = self.vhf_series[kline_index]
        current_fast = self.fast_ema_series[kline_index]
        current_slow = self.slow_ema_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_vhf) or pd.isna(current_fast) or pd.isna(current_slow):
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
        if self.fast_previous <= self.slow_previous and current_fast > current_slow:
            signal = 'long'
        elif self.fast_previous >= self.slow_previous and current_fast < current_slow:
            signal = 'short'

        self.fast_previous = current_fast
        self.slow_previous = current_slow

        if signal is None:
            return None

        # VHF filter — only trade when trending
        if current_vhf < self.vhf_threshold:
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
# All trades: 600
# Win: 171 (28.50%)
# Loss: 429 (71.50%)
# Total profit from win trades: $14162.36
# Total loss from loss trades: $13225.87
# Total PnL: $936.49
# Average profit per trade: $82.82
# Average loss per trade: $30.83
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   short: entry $87619.54, exit $88075.25, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88177.92, exit $89482.69, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89716.47, exit $89250.03, PnL: $-32.54 (-0.54%), reason: stop_loss
#   long: entry $89446.64, exit $90770.19, PnL: $73.08 (1.46%), reason: take_profit
#   long: entry $90060.21, exit $89591.98, PnL: $-32.67 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64079.61, exit $65027.80, PnL: $78.44 (1.46%), reason: take_profit
#   short: entry $64746.52, exit $65083.27, PnL: $-35.08 (-0.54%), reason: stop_loss
#   short: entry $64805.12, exit $63845.81, PnL: $78.79 (1.46%), reason: take_profit
#   short: entry $63611.44, exit $62669.80, PnL: $95.23 (1.46%), reason: take_profit
#   long: entry $63106.31, exit $62851.51, PnL: $-27.88 (-0.42%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 311
# Win Rate: 26.69%
# Profit Factor: 0.96
# Sharpe Ratio: -0.12
# Calmar Ratio: -0.32
# Omega Ratio: 0.99
# 📈 Total long return: -270.67
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 289
# Win Rate: 30.45%
# Profit Factor: 1.19
# Sharpe Ratio: 1.27
# Calmar Ratio: 1.42
# Omega Ratio: 1.18
# 📈 Total short return: 1207.16
#
#
# 📊 Total statistic:
# Total trades: 600 (311 longs + 289 shorts)
# Sharpe Ratio: 0.82
# Calmar Ratio: 0.55
# Omega Ratio: 1.08
# Max Drawdown: -979.71 (-8.44%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,936.49
# Total return: 9.36%