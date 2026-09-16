import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class VWAPStrategy:
    """VWAP strategy — price crossover Volume Weighted Average Price

    VWAP = cumulative volume-weighted average from session start.
    Resets daily (or with anchor parameter).

    Signal: price crosses VWAP.
    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 anchor: str = "D",  # Daily reset
                 use_trend_filter: bool = True,
                 trend_ema_period: int = 200,
                 min_bars_between: int = 60,
                 cooldown_after_loss: int = 120,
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
        self.anchor = anchor
        self.use_trend_filter = use_trend_filter
        self.trend_ema_period = trend_ema_period
        self.min_bars_between = min_bars_between
        self.cooldown_after_loss = cooldown_after_loss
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
        self.vwap_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.price_previous = None
        self.vwap_previous = None
        self.has_open_position = False
        self.current_capital = None
        self.last_trade_bar = -999999
        self.last_close_bar = -999999
        self._current_bar = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute VWAP + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # VWAP requires DatetimeIndex for anchor='D'
        data_with_dt = data.copy()
        data_with_dt.index = pd.to_datetime(data_with_dt['timestamp'])

        vwap_result = ta.vwap(
            high=data_with_dt['high'],
            low=data_with_dt['low'],
            close=data_with_dt['close'],
            volume=data_with_dt['volume'],
            anchor=self.anchor
        )

        if vwap_result is not None and len(vwap_result) > 0:
            self.vwap_series = vwap_result.values
            valid = int(np.sum(~np.isnan(self.vwap_series)))
            print(f"  ✅ VWAP(anchor={self.anchor}): {valid} valid values")
        else:
            print("  ❌ VWAP calculation failed")
            self.vwap_series = np.full(len(data), np.nan)

        atr_result = ta.atr(high=data['high'], low=data['low'], close=data['close'],
                            length=self.atr_period)
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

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
        self.last_close_bar = self._current_bar
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — price crossover VWAP"""
        self._current_bar = kline_index

        if self.vwap_series is None:
            return None
        if kline_index >= len(self.vwap_series):
            return None

        current_vwap = self.vwap_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_vwap):
            return None

        if self.has_open_position:
            self.price_previous = price
            self.vwap_previous = current_vwap
            return None

        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if self.price_previous is None or self.vwap_previous is None:
            self.price_previous = price
            self.vwap_previous = current_vwap
            return None

        signal = None
        if self.price_previous <= self.vwap_previous and price > current_vwap:
            signal = 'long'
        elif self.price_previous >= self.vwap_previous and price < current_vwap:
            signal = 'short'

        self.price_previous = price
        self.vwap_previous = current_vwap

        if signal is None:
            return None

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
        self.last_trade_bar = kline_index
        return position

# 🔍 TRADES DEBUG:
# All trades: 484
# Win: 127 (26.24%)
# Loss: 357 (73.76%)
# Total profit from win trades: $9488.61
# Total loss from loss trades: $10010.15
# Total PnL: $-521.54
# Average profit per trade: $74.71
# Average loss per trade: $28.04
# Profit/loss ratio: 2.66
#
# 📋 FIRST 5 TRADES:
#   short: entry $87680.43, exit $88136.46, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88688.77, exit $90001.10, PnL: $72.79 (1.46%), reason: take_profit
#   short: entry $89496.55, exit $89962.03, PnL: $-32.55 (-0.54%), reason: stop_loss
#   long: entry $90051.90, exit $89583.73, PnL: $-27.03 (-0.54%), reason: stop_loss
#   long: entry $89812.58, exit $91141.53, PnL: $72.88 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $64011.50, exit $63678.70, PnL: $-25.44 (-0.54%), reason: stop_loss
#   long: entry $64292.33, exit $63958.07, PnL: $-25.37 (-0.54%), reason: stop_loss
#   long: entry $64090.21, exit $65038.56, PnL: $68.40 (1.46%), reason: take_profit
#   short: entry $64773.52, exit $65110.41, PnL: $-30.59 (-0.54%), reason: stop_loss
#   short: entry $64204.68, exit $63254.25, PnL: $68.71 (1.46%), reason: take_profit
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 243
# Win Rate: 24.69%
# Profit Factor: 0.87
# Sharpe Ratio: -0.83
# Calmar Ratio: -0.64
# Omega Ratio: 0.89
# 📈 Total long return: -640.69
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 241
# Win Rate: 27.80%
# Profit Factor: 1.02
# Sharpe Ratio: 0.28
# Calmar Ratio: 0.12
# Omega Ratio: 1.04
# 📈 Total short return: 119.14
#
#
# 📊 Total statistic:
# Total trades: 484 (243 longs + 241 shorts)
# Sharpe Ratio: -0.38
# Calmar Ratio: -0.26
# Omega Ratio: 0.96
# Max Drawdown: -1025.78 (-9.96%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,478.46
# Total return: -5.22%