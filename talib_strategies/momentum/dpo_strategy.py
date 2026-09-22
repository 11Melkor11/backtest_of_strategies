import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict
from collections import deque


class DPOStrategy:
    """DPO (Detrended Price Oscillator) strategy using TA-Lib

    DPO = close - SMA(close, period).shift(period//2 + 1).
    Detrended oscillator for cycle analysis.

    - DPO <= rolling p5 → cycle trough → LONG
    - DPO >= rolling p95 → cycle peak → SHORT
    """

    def __init__(self,
                 timeperiod: int = 14,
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
        self.timeperiod = timeperiod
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

        # Rolling DPO history
        self.dpo_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute DPO + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        # DPO
        dpo_result = talib.DPO(close, timeperiod=self.timeperiod)

        if dpo_result is not None:
            self.dpo_series = dpo_result
            valid = int(np.sum(~np.isnan(self.dpo_series)))
            print(f"  ✅ DPO({self.timeperiod}): {valid} valid values")

            valid_dpo = self.dpo_series[~np.isnan(self.dpo_series)]
            if len(valid_dpo) > 0:
                print(f"📊 DPO stats: min={valid_dpo.min():.2f}, max={valid_dpo.max():.2f}, "
                      f"mean={valid_dpo.mean():.2f}, std={valid_dpo.std():.2f}")
        else:
            print("  ❌ DPO calculation failed")
            self.dpo_series = np.full(len(data), np.nan)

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

        # Mean-reversion:
        # DPO <= p5 → cycle trough → LONG
        # DPO >= p95 → cycle peak → SHORT
        if current_dpo <= buy_threshold:
            signal = 'long'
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
# All trades: 1189
# Win: 310 (26.07%)
# Loss: 879 (73.93%)
# Total profit from win trades: $22326.75
# Total loss from loss trades: $23676.51
# Total PnL: $-1349.76
# Average profit per trade: $72.02
# Average loss per trade: $26.94
# Profit/loss ratio: 2.67
#
# 📋 FIRST 5 TRADES:
#   long: entry $87727.77, exit $89025.88, PnL: $72.98 (1.46%), reason: take_profit
#   long: entry $89018.30, exit $88555.49, PnL: $-32.63 (-0.54%), reason: stop_loss
#   long: entry $88980.20, exit $88517.59, PnL: $-27.10 (-0.54%), reason: stop_loss
#   short: entry $88517.55, exit $88977.93, PnL: $-27.04 (-0.54%), reason: stop_loss
#   short: entry $89021.60, exit $89484.60, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $65265.43, exit $64926.12, PnL: $-27.78 (-0.54%), reason: stop_loss
#   short: entry $64555.44, exit $63599.83, PnL: $62.41 (1.46%), reason: take_profit
#   short: entry $63553.54, exit $62612.76, PnL: $75.44 (1.46%), reason: take_profit
#   short: entry $62554.64, exit $62879.99, PnL: $-28.15 (-0.54%), reason: stop_loss
#   long: entry $62948.19, exit $62851.51, PnL: $-7.51 (-0.17%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 578
# Win Rate: 23.70%
# Profit Factor: 0.83
# Sharpe Ratio: -1.83
# Calmar Ratio: -1.23
# Omega Ratio: 0.84
# 📈 Total long return: -2049.68
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 611
# Win Rate: 28.31%
# Profit Factor: 1.06
# Sharpe Ratio: 0.72
# Calmar Ratio: 0.42
# Omega Ratio: 1.07
# 📈 Total short return: 699.92
#
#
# 📊 Total statistic:
# Total trades: 1189 (578 longs + 611 shorts)
# Sharpe Ratio: -0.70
# Calmar Ratio: -0.41
# Omega Ratio: 0.95
# Max Drawdown: -1692.14 (-16.58%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,650.24
# Total return: -13.50%