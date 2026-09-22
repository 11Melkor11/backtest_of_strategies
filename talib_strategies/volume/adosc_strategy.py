import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict
from collections import deque


class ADOSCStrategy:
    """ADOSC (Chaikin A/D Oscillator) strategy using TA-Lib

    ADOSC = EMA(AD, fast) - EMA(AD, slow) — momentum of money flow.
    Range around 0 — need normalization for percentile.

    Signal: percentile-based extremes (mean-reversion).
    """

    def __init__(self,
                 fast_period: int = 3,
                 slow_period: int = 10,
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
        self.fast_period = fast_period
        self.slow_period = slow_period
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
        self.adosc_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling ADOSC history
        self.adosc_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute ADOSC + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)
        volume = data['volume'].values.astype(np.float64)

        # ADOSC
        adosc_result = talib.ADOSC(
            high, low, close, volume,
            fastperiod=self.fast_period,
            slowperiod=self.slow_period
        )

        if adosc_result is not None:
            self.adosc_series = adosc_result
            valid = int(np.sum(~np.isnan(self.adosc_series)))
            print(f"  ✅ ADOSC({self.fast_period}/{self.slow_period}): {valid} valid values")

            valid_adosc = self.adosc_series[~np.isnan(self.adosc_series)]
            if len(valid_adosc) > 0:
                print(f"📊 ADOSC stats: min={valid_adosc.min():.2e}, max={valid_adosc.max():.2e}, "
                      f"mean={valid_adosc.mean():.2e}")
        else:
            print("  ❌ ADOSC calculation failed")
            self.adosc_series = np.full(len(data), np.nan)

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
        """Generate signal — percentile-based ADOSC"""
        if self.adosc_series is None:
            return None
        if kline_index >= len(self.adosc_series):
            return None

        current_adosc = self.adosc_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_adosc):
            return None

        # Add to rolling history
        self.adosc_history.append(current_adosc)

        if self.has_open_position:
            return None

        if len(self.adosc_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        adosc_array = np.array(self.adosc_history)
        buy_threshold = float(np.percentile(adosc_array, self.buy_percentile))
        sell_threshold = float(np.percentile(adosc_array, self.sell_percentile))

        signal = None

        # Mean-reversion:
        # ADOSC <= p5 → extreme negative flow → LONG
        # ADOSC >= p95 → extreme positive flow → SHORT
        if current_adosc <= buy_threshold:
            signal = 'long'
        elif current_adosc >= sell_threshold:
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
# All trades: 757
# Win: 212 (28.01%)
# Loss: 545 (71.99%)
# Total profit from win trades: $16511.56
# Total loss from loss trades: $15964.09
# Total PnL: $547.47
# Average profit per trade: $77.88
# Average loss per trade: $29.29
# Profit/loss ratio: 2.66
#
# 📋 FIRST 5 TRADES:
#   long: entry $87842.18, exit $89141.98, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89089.01, exit $88625.84, PnL: $-32.63 (-0.54%), reason: stop_loss
#   short: entry $88849.31, exit $89311.42, PnL: $-27.11 (-0.54%), reason: stop_loss
#   short: entry $89133.69, exit $89597.27, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $89390.14, exit $88925.40, PnL: $-26.96 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $64017.90, exit $64350.85, PnL: $-34.30 (-0.54%), reason: stop_loss
#   long: entry $64399.44, exit $64064.63, PnL: $-28.48 (-0.54%), reason: stop_loss
#   short: entry $63685.63, exit $62742.89, PnL: $76.83 (1.46%), reason: take_profit
#   short: entry $62761.32, exit $63087.75, PnL: $-34.35 (-0.54%), reason: stop_loss
#   long: entry $63041.10, exit $62851.51, PnL: $-16.94 (-0.32%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 335
# Win Rate: 27.16%
# Profit Factor: 0.99
# Sharpe Ratio: 0.08
# Calmar Ratio: -0.08
# Omega Ratio: 1.01
# 📈 Total long return: -61.27
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 422
# Win Rate: 28.67%
# Profit Factor: 1.07
# Sharpe Ratio: 0.75
# Calmar Ratio: 0.76
# Omega Ratio: 1.09
# 📈 Total short return: 608.74
#
#
# 📊 Total statistic:
# Total trades: 757 (335 longs + 422 shorts)
# Sharpe Ratio: 0.62
# Calmar Ratio: 0.34
# Omega Ratio: 1.05
# Max Drawdown: -836.69 (-7.93%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,547.47
# Total return: 5.47%