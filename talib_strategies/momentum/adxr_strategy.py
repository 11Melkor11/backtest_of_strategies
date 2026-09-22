import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class ADXRStrategy:
    """ADXR (Average Directional Movement Index Rating) strategy using TA-Lib

    ADXR = smoothed ADX — more stable trend strength filter.
    Signal: DMP/DMN crossover filtered by ADXR strength.

    - LONG: DMP crosses above DMN AND ADXR > threshold
    - SHORT: DMN crosses above DMP AND ADXR > threshold
    """

    def __init__(self,
                 timeperiod: int = 14,
                 adxr_threshold: float = 25.0,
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
        self.adxr_threshold = adxr_threshold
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
        self.adxr_series = None
        self.dmp_series = None
        self.dmn_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.dmp_previous = None
        self.dmn_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute ADXR + DMP + DMN + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)

        # ADXR
        adxr_result = talib.ADXR(high, low, close, timeperiod=self.timeperiod)

        # DMP / DMN
        dmp_result = talib.PLUS_DI(high, low, close, timeperiod=self.timeperiod)
        dmn_result = talib.MINUS_DI(high, low, close, timeperiod=self.timeperiod)

        if adxr_result is not None:
            self.adxr_series = adxr_result
            self.dmp_series = dmp_result
            self.dmn_series = dmn_result
            valid = int(np.sum(~np.isnan(self.adxr_series)))
            print(f"  ✅ ADXR({self.timeperiod}): {valid} valid values")

            valid_adxr = self.adxr_series[~np.isnan(self.adxr_series)]
            if len(valid_adxr) > 0:
                print(f"📊 ADXR stats: min={valid_adxr.min():.2f}, max={valid_adxr.max():.2f}, "
                      f"mean={valid_adxr.mean():.2f}")
        else:
            print("  ❌ ADXR calculation failed")
            self.adxr_series = np.full(len(data), np.nan)
            self.dmp_series = np.full(len(data), np.nan)
            self.dmn_series = np.full(len(data), np.nan)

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
        """Generate signal — DMP/DMN crossover with ADXR filter"""
        if self.adxr_series is None or self.dmp_series is None or self.dmn_series is None:
            return None
        if kline_index >= len(self.adxr_series):
            return None

        current_adxr = self.adxr_series[kline_index]
        current_dmp = self.dmp_series[kline_index]
        current_dmn = self.dmn_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_adxr) or pd.isna(current_dmp) or pd.isna(current_dmn):
            return None

        if self.has_open_position:
            self.dmp_previous = current_dmp
            self.dmn_previous = current_dmn
            return None

        if self.dmp_previous is None or self.dmn_previous is None:
            self.dmp_previous = current_dmp
            self.dmn_previous = current_dmn
            return None

        signal = None

        # DMP crosses DMN up → LONG
        if self.dmp_previous <= self.dmn_previous and current_dmp > current_dmn:
            signal = 'long'
        # DMN crosses DMP up → SHORT
        elif self.dmp_previous >= self.dmn_previous and current_dmp < current_dmn:
            signal = 'short'

        self.dmp_previous = current_dmp
        self.dmn_previous = current_dmn

        if signal is None:
            return None

        # ADXR filter — only trade when trend is strong enough
        if current_adxr < self.adxr_threshold:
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
# All trades: 803
# Win: 220 (27.40%)
# Loss: 583 (72.60%)
# Total profit from win trades: $16642.75
# Total loss from loss trades: $16555.33
# Total PnL: $87.42
# Average profit per trade: $75.65
# Average loss per trade: $28.40
# Profit/loss ratio: 2.66
#
# 📋 FIRST 5 TRADES:
#   short: entry $87842.11, exit $88298.98, PnL: $-27.00 (-0.54%), reason: stop_loss
#   long: entry $88308.83, exit $89615.54, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89680.87, exit $89214.62, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $89304.37, exit $89768.85, PnL: $-27.04 (-0.54%), reason: stop_loss
#   short: entry $89291.07, exit $89755.47, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $63994.80, exit $64327.64, PnL: $-27.33 (-0.54%), reason: stop_loss
#   long: entry $64563.46, exit $64227.80, PnL: $-27.24 (-0.54%), reason: stop_loss
#   short: entry $64367.26, exit $63414.43, PnL: $73.49 (1.46%), reason: take_profit
#   short: entry $62649.73, exit $62975.58, PnL: $-32.86 (-0.54%), reason: stop_loss
#   long: entry $63071.71, exit $62851.51, PnL: $-18.65 (-0.37%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 382
# Win Rate: 24.87%
# Profit Factor: 0.88
# Sharpe Ratio: -0.95
# Calmar Ratio: -0.99
# Omega Ratio: 0.90
# 📈 Total long return: -972.79
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 421
# Win Rate: 29.69%
# Profit Factor: 1.13
# Sharpe Ratio: 1.20
# Calmar Ratio: 1.08
# Omega Ratio: 1.14
# 📈 Total short return: 1060.21
#
#
# 📊 Total statistic:
# Total trades: 803 (382 longs + 421 shorts)
# Sharpe Ratio: 0.26
# Calmar Ratio: 0.04
# Omega Ratio: 1.02
# Max Drawdown: -992.19 (-9.78%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,087.42
# Total return: 0.87%