import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class HWMAStrategy:
    """HWMA strategy — price crossover with trend filter

    HWMA = Holt-Winter MA — triple exponential smoothing.
    Three parameters: na (level), nb (trend), nc (seasonality).

    Signal: price crosses HWMA.
    """

    def __init__(self,
                 na: float = 0.2,  # Level smoothing
                 nb: float = 0.1,  # Trend smoothing
                 nc: float = 0.1,  # Seasonality smoothing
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
                 max_position_size_pct: float = 0.95,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True):
        """Strategy initialization"""
        self.na = na
        self.nb = nb
        self.nc = nc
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
        self.pyramid_multiplier = pyramid_multiplier
        self.reset_after_loss = reset_after_loss

        # Precomputed arrays
        self.hwma_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.price_previous = None
        self.hwma_previous = None
        self.has_open_position = False
        self.current_capital = None
        self.trades_count = 0
        self.last_trade_bar = -999999
        self.last_close_bar = -999999
        self._current_bar = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute HWMA + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # HWMA via pandas_ta
        hwma_result = ta.hwma(
            close=data['close'],
            na=self.na,
            nb=self.nb,
            nc=self.nc
        )

        if hwma_result is not None and len(hwma_result) > 0:
            self.hwma_series = hwma_result.values
            valid = int(np.sum(~np.isnan(self.hwma_series)))
            print(f"  ✅ HWMA(na={self.na}, nb={self.nb}, nc={self.nc}): {valid} valid values")
        else:
            print("  ❌ HWMA calculation failed")
            self.hwma_series = np.full(len(data), np.nan)

        # ATR
        atr_result = ta.atr(
            high=data['high'], low=data['low'], close=data['close'],
            length=self.atr_period
        )
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA200
        if self.use_trend_filter:
            trend_result = ta.ema(close=data['close'], length=self.trend_ema_period)
            self.trend_ema_series = trend_result.values if trend_result is not None else np.full(len(data), np.nan)

        print(f"✅ Precomputed {len(data)} bars")

    def calculate_position_size(self, current_capital: float, price: float) -> float:
        """Anti-martingale sizing"""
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
        return current_capital * self.current_position_pct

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
        """Generate signal — price crossover HWMA"""
        self._current_bar = kline_index

        if self.hwma_series is None:
            return None
        if kline_index >= len(self.hwma_series):
            return None

        current_hwma = self.hwma_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_hwma):
            return None

        if self.has_open_position:
            self.price_previous = price
            self.hwma_previous = current_hwma
            return None

        # FILTER 1: Min bars between trades
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # FILTER 2: Cooldown after loss
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if self.price_previous is None or self.hwma_previous is None:
            self.price_previous = price
            self.hwma_previous = current_hwma
            return None

        signal = None

        # Price crossover HWMA
        if self.price_previous <= self.hwma_previous and price > current_hwma:
            signal = 'long'
        elif self.price_previous >= self.hwma_previous and price < current_hwma:
            signal = 'short'

        self.price_previous = price
        self.hwma_previous = current_hwma

        if signal is None:
            return None

        # FILTER 3: Trend filter (EMA200)
        if self.use_trend_filter and self.trend_ema_series is not None:
            current_trend = self.trend_ema_series[kline_index]
            if not np.isnan(current_trend):
                if signal == 'long' and price < current_trend:
                    return None
                if signal == 'short' and price > current_trend:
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
        self.trades_count += 1
        self.last_trade_bar = kline_index
        return position


# 🔍 TRADES DEBUG:
# All trades: 730
# Win: 186 (25.48%)
# Loss: 544 (74.52%)
# Total profit from win trades: $15167.77
# Total loss from loss trades: $16573.16
# Total PnL: $-1405.39
# Average profit per trade: $81.55
# Average loss per trade: $30.47
# Profit/loss ratio: 2.68
#
# 📋 FIRST 5 TRADES:
#   long: entry $87654.96, exit $88951.99, PnL: $72.98 (1.46%), reason: take_profit
#   long: entry $89001.90, exit $88539.19, PnL: $-40.79 (-0.54%), reason: stop_loss
#   long: entry $88905.39, exit $90220.93, PnL: $73.22 (1.46%), reason: take_profit
#   long: entry $90419.64, exit $89949.55, PnL: $-40.92 (-0.54%), reason: stop_loss
#   short: entry $89862.41, exit $90329.79, PnL: $-27.18 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64103.71, exit $65052.25, PnL: $61.92 (1.46%), reason: take_profit
#   short: entry $64698.13, exit $65034.62, PnL: $-34.62 (-0.54%), reason: stop_loss
#   long: entry $64934.59, exit $64597.00, PnL: $-22.98 (-0.54%), reason: stop_loss
#   short: entry $64326.57, exit $63374.34, PnL: $61.98 (1.46%), reason: take_profit
#   short: entry $63310.87, exit $62864.09, PnL: $43.97 (0.69%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 363
# Win Rate: 23.14%
# Profit Factor: 0.82
# Sharpe Ratio: -1.74
# Calmar Ratio: -0.76
# Omega Ratio: 0.81
# 📈 Total long return: -1512.43
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 367
# Win Rate: 27.79%
# Profit Factor: 1.01
# Sharpe Ratio: 0.29
# Calmar Ratio: 0.05
# Omega Ratio: 1.03
# 📈 Total short return: 107.04
#
#
# 📊 Total statistic:
# Total trades: 730 (363 longs + 367 shorts)
# Sharpe Ratio: -0.98
# Calmar Ratio: -0.35
# Omega Ratio: 0.92
# Max Drawdown: -2093.91 (-19.89%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,594.61
# Total return: -14.05%