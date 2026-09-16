import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class MidpriceStrategy:
    """Midprice strategy — price crossover range midprice

    Midprice = (Highest High + Lowest Low) / 2 — rolling range midpoint.
    Signal: price crosses midprice.

    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 length: int = 50,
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
        self.length = length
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
        self.midprice_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.price_previous = None
        self.midprice_previous = None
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
        """Precompute Midprice + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # Midprice via pandas_ta — (Highest High + Lowest Low) / 2
        midprice_result = ta.midprice(
            high=data['high'],
            low=data['low'],
            length=self.length
        )

        if midprice_result is not None and len(midprice_result) > 0:
            self.midprice_series = midprice_result.values
            valid = int(np.sum(~np.isnan(self.midprice_series)))
            print(f"  ✅ Midprice({self.length}): {valid} valid values")
        else:
            print("  ❌ Midprice calculation failed")
            self.midprice_series = np.full(len(data), np.nan)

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
        self.last_close_bar = self._current_bar
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — price crossover Midprice"""
        self._current_bar = kline_index

        if self.midprice_series is None:
            return None
        if kline_index >= len(self.midprice_series):
            return None

        current_midprice = self.midprice_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_midprice):
            return None

        if self.has_open_position:
            self.price_previous = price
            self.midprice_previous = current_midprice
            return None

        # FILTER 1: Min bars between trades
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # FILTER 2: Cooldown after loss
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if self.price_previous is None or self.midprice_previous is None:
            self.price_previous = price
            self.midprice_previous = current_midprice
            return None

        signal = None
        if self.price_previous <= self.midprice_previous and price > current_midprice:
            signal = 'long'
        elif self.price_previous >= self.midprice_previous and price < current_midprice:
            signal = 'short'

        self.price_previous = price
        self.midprice_previous = current_midprice

        if signal is None:
            return None

        # FILTER 3: Trend filter (EMA200)
        if self.use_trend_filter and self.trend_ema_series is not None:
            current_ema = self.trend_ema_series[kline_index]
            if not np.isnan(current_ema):
                if signal == 'long' and price < current_ema:
                    return None
                if signal == 'short' and price > current_ema:
                    return None

        # Build position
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
# All trades: 734
# Win: 191 (26.02%)
# Loss: 543 (73.98%)
# Total profit from win trades: $13976.96
# Total loss from loss trades: $14757.80
# Total PnL: $-780.84
# Average profit per trade: $73.18
# Average loss per trade: $27.18
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   short: entry $87842.11, exit $88298.98, PnL: $-27.00 (-0.54%), reason: stop_loss
#   long: entry $88284.93, exit $89591.28, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89680.87, exit $89214.62, PnL: $-32.54 (-0.54%), reason: stop_loss
#   long: entry $89600.56, exit $90926.38, PnL: $73.08 (1.46%), reason: take_profit
#   long: entry $91112.51, exit $92460.70, PnL: $88.34 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $63766.52, exit $64098.17, PnL: $-24.63 (-0.54%), reason: stop_loss
#   long: entry $64191.82, exit $65141.67, PnL: $66.39 (1.46%), reason: take_profit
#   short: entry $64317.47, exit $63365.38, PnL: $80.29 (1.46%), reason: take_profit
#   short: entry $62581.54, exit $62907.03, PnL: $-29.96 (-0.54%), reason: stop_loss
#   short: entry $62951.90, exit $62864.09, PnL: $5.51 (0.12%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 371
# Win Rate: 24.53%
# Profit Factor: 0.89
# Sharpe Ratio: -1.10
# Calmar Ratio: -0.71
# Omega Ratio: 0.88
# 📈 Total long return: -818.10
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 363
# Win Rate: 27.55%
# Profit Factor: 1.01
# Sharpe Ratio: 0.15
# Calmar Ratio: 0.03
# Omega Ratio: 1.02
# 📈 Total short return: 37.26
#
#
# 📊 Total statistic:
# Total trades: 734 (371 longs + 363 shorts)
# Sharpe Ratio: -0.66
# Calmar Ratio: -0.34
# Omega Ratio: 0.95
# Max Drawdown: -1166.22 (-11.46%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,219.16
# Total return: -7.81%