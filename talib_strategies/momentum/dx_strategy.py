import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class DXStrategy:
    """DX (Directional Movement Index) strategy using TA-Lib

    DX = raw (unsmoothed) ADX — faster trend strength.
    Signal: DMP/DMN crossover filtered by DX strength.

    - LONG: DMP crosses above DMN AND DX > threshold
    - SHORT: DMN crosses above DMP AND DX > threshold
    """

    def __init__(self,
                 timeperiod: int = 14,
                 dx_threshold: float = 20.0,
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
        self.dx_threshold = dx_threshold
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
        self.dx_series = None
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
        """Precompute DX + DMP + DMN + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)

        # DX
        dx_result = talib.DX(high, low, close, timeperiod=self.timeperiod)
        # DMP / DMN
        dmp_result = talib.PLUS_DI(high, low, close, timeperiod=self.timeperiod)
        dmn_result = talib.MINUS_DI(high, low, close, timeperiod=self.timeperiod)

        if dx_result is not None:
            self.dx_series = dx_result
            self.dmp_series = dmp_result
            self.dmn_series = dmn_result
            valid = int(np.sum(~np.isnan(self.dx_series)))
            print(f"  ✅ DX({self.timeperiod}): {valid} valid values")

            valid_dx = self.dx_series[~np.isnan(self.dx_series)]
            if len(valid_dx) > 0:
                print(f"📊 DX stats: min={valid_dx.min():.2f}, max={valid_dx.max():.2f}, "
                      f"mean={valid_dx.mean():.2f}")
        else:
            print("  ❌ DX calculation failed")
            self.dx_series = np.full(len(data), np.nan)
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
        """Generate signal — DMP/DMN crossover with DX filter"""
        if self.dx_series is None or self.dmp_series is None or self.dmn_series is None:
            return None
        if kline_index >= len(self.dx_series):
            return None

        current_dx = self.dx_series[kline_index]
        current_dmp = self.dmp_series[kline_index]
        current_dmn = self.dmn_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_dx) or pd.isna(current_dmp) or pd.isna(current_dmn):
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

        # DX filter — only trade when strength is enough
        if current_dx < self.dx_threshold:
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
# All trades: 435
# Win: 109 (25.06%)
# Loss: 326 (74.94%)
# Total profit from win trades: $7953.94
# Total loss from loss trades: $8887.58
# Total PnL: $-933.63
# Average profit per trade: $72.97
# Average loss per trade: $27.26
# Profit/loss ratio: 2.68
#
# 📋 FIRST 5 TRADES:
#   short: entry $87612.14, exit $88067.81, PnL: $-27.00 (-0.54%), reason: stop_loss
#   short: entry $88576.14, exit $89036.82, PnL: $-26.93 (-0.54%), reason: stop_loss
#   long: entry $89187.02, exit $88723.34, PnL: $-26.85 (-0.54%), reason: stop_loss
#   long: entry $89908.59, exit $89441.15, PnL: $-26.78 (-0.54%), reason: stop_loss
#   short: entry $89863.31, exit $90330.69, PnL: $-26.71 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64647.26, exit $64311.17, PnL: $-24.49 (-0.54%), reason: stop_loss
#   short: entry $64074.59, exit $64407.84, PnL: $-24.44 (-0.54%), reason: stop_loss
#   long: entry $64613.46, exit $64277.53, PnL: $-24.36 (-0.54%), reason: stop_loss
#   short: entry $63675.53, exit $62732.94, PnL: $65.71 (1.46%), reason: take_profit
#   short: entry $62885.91, exit $62864.09, PnL: $0.80 (0.01%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 212
# Win Rate: 26.42%
# Profit Factor: 0.98
# Sharpe Ratio: -0.19
# Calmar Ratio: -0.07
# Omega Ratio: 0.97
# 📈 Total long return: -97.73
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 223
# Win Rate: 23.77%
# Profit Factor: 0.82
# Sharpe Ratio: -1.25
# Calmar Ratio: -0.60
# Omega Ratio: 0.83
# 📈 Total short return: -835.91
#
#
# 📊 Total statistic:
# Total trades: 435 (212 longs + 223 shorts)
# Sharpe Ratio: -1.01
# Calmar Ratio: -0.34
# Omega Ratio: 0.90
# Max Drawdown: -1419.20 (-13.79%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,066.37
# Total return: -9.34%