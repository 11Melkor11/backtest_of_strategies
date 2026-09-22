import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class ERIStrategy:
    """ERI (Elder Ray Index) strategy using TA-Lib

    ERI = Bull Power (high - EMA) + Bear Power (low - EMA).
    Elder's logic:
    - LONG: EMA rising + Bear Power negative but rising
    - SHORT: EMA falling + Bull Power positive but falling
    """

    def __init__(self,
                 timeperiod: int = 13,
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
        self.bull_power_series = None
        self.bear_power_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.bull_previous = None
        self.bear_previous = None
        self.ema_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute ERI + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)

        # ERI returns 2 arrays: Bull Power, Bear Power
        bull_power, bear_power = talib.ERI(high, low, close, timeperiod=self.timeperiod)

        if bull_power is not None and bear_power is not None:
            self.bull_power_series = bull_power
            self.bear_power_series = bear_power
            valid = int(np.sum(~np.isnan(self.bull_power_series)))
            print(f"  ✅ ERI({self.timeperiod}): {valid} valid values")

            valid_bull = self.bull_power_series[~np.isnan(self.bull_power_series)]
            if len(valid_bull) > 0:
                print(f"📊 Bull Power stats: min={valid_bull.min():.2f}, max={valid_bull.max():.2f}")
        else:
            print("  ❌ ERI calculation failed")
            self.bull_power_series = np.full(len(data), np.nan)
            self.bear_power_series = np.full(len(data), np.nan)

        # EMA of close (for trend direction)
        ema_result = talib.EMA(close, timeperiod=self.timeperiod)
        self.ema_series = ema_result if ema_result is not None else np.full(len(data), np.nan)

        # ATR
        atr_result = talib.ATR(high, low, close, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA200
        if self.use_trend_filter:
            trend_ema = talib.EMA(close, timeperiod=self.trend_ema_period)
            self.trend_ema_series = trend_ema if trend_ema is not None else np.full(len(data), np.nan)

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
        """Generate signal — Elder's ERI logic"""
        if self.bull_power_series is None or self.bear_power_series is None:
            return None
        if kline_index >= len(self.bull_power_series):
            return None

        current_bull = self.bull_power_series[kline_index]
        current_bear = self.bear_power_series[kline_index]
        current_ema = self.ema_series[kline_index] if self.ema_series is not None else None
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_bull) or pd.isna(current_bear):
            return None

        if self.has_open_position:
            self.bull_previous = current_bull
            self.bear_previous = current_bear
            self.ema_previous = current_ema
            return None

        if self.bull_previous is None or self.ema_previous is None:
            self.bull_previous = current_bull
            self.bear_previous = current_bear
            self.ema_previous = current_ema
            return None

        signal = None

        # EMA slope
        ema_rising = current_ema > self.ema_previous
        ema_falling = current_ema < self.ema_previous

        # Elder's LONG: EMA rising + Bear Power negative but rising
        if ema_rising and current_bear < 0 and current_bear > self.bear_previous:
            signal = 'long'
        # Elder's SHORT: EMA falling + Bull Power positive but falling
        elif ema_falling and current_bull > 0 and current_bull < self.bull_previous:
            signal = 'short'

        self.bull_previous = current_bull
        self.bear_previous = current_bear
        self.ema_previous = current_ema

        if signal is None:
            return None

        # Trend filter
        if self.use_trend_filter and self.trend_ema_series is not None:
            current_trend_ema = self.trend_ema_series[kline_index]
            if not np.isnan(current_trend_ema):
                if signal == 'long' and price < current_trend_ema:
                    return None
                if signal == 'short' and price > current_trend_ema:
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
# All trades: 1110
# Win: 279 (25.14%)
# Loss: 831 (74.86%)
# Total profit from win trades: $19885.03
# Total loss from loss trades: $21986.01
# Total PnL: $-2100.99
# Average profit per trade: $71.27
# Average loss per trade: $26.46
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   short: entry $87691.53, exit $88147.61, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88346.63, exit $89653.90, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89666.97, exit $89200.79, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $88836.42, exit $89298.46, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $89598.56, exit $89132.74, PnL: $-26.96 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $65134.81, exit $64796.18, PnL: $-25.62 (-0.54%), reason: stop_loss
#   short: entry $64514.55, exit $63559.54, PnL: $57.56 (1.46%), reason: take_profit
#   short: entry $62611.84, exit $62937.48, PnL: $-25.73 (-0.54%), reason: stop_loss
#   long: entry $63148.31, exit $62820.01, PnL: $-21.37 (-0.54%), reason: stop_loss
#   short: entry $62959.90, exit $62864.09, PnL: $5.22 (0.13%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 529
# Win Rate: 23.82%
# Profit Factor: 0.85
# Sharpe Ratio: -1.71
# Calmar Ratio: -0.73
# Omega Ratio: 0.85
# 📈 Total long return: -1640.66
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 581
# Win Rate: 26.33%
# Profit Factor: 0.96
# Sharpe Ratio: -0.43
# Calmar Ratio: -0.20
# Omega Ratio: 0.96
# 📈 Total short return: -460.33
#
#
# 📊 Total statistic:
# Total trades: 1110 (529 longs + 581 shorts)
# Sharpe Ratio: -1.48
# Calmar Ratio: -0.47
# Omega Ratio: 0.90
# Max Drawdown: -2268.14 (-22.41%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $7,899.01
# Total return: -21.01%