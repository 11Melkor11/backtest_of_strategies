import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class DEMAStrategy:
    """DEMA strategy — price crossover with trend filter

    DEMA = 2*EMA - EMA(EMA) — less lag than standard EMA.
    Signal: price crosses DEMA.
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
                 max_position_size_pct: float = 0.95,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True):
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
        self.pyramid_multiplier = pyramid_multiplier
        self.reset_after_loss = reset_after_loss

        # Precomputed arrays
        self.dema_series = None
        self.ema_series = None
        self.atr_series = None

        # State
        self.price_previous = None
        self.dema_previous = None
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
        """Precompute DEMA + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # DEMA via pandas_ta
        dema_result = ta.dema(close=data['close'], length=self.length)

        if dema_result is not None and len(dema_result) > 0:
            self.dema_series = dema_result.values
            valid = int(np.sum(~np.isnan(self.dema_series)))
            print(f"  ✅ DEMA: {valid} valid values")

            valid_dema = self.dema_series[~np.isnan(self.dema_series)]
            if len(valid_dema) > 0:
                print(f"📊 DEMA stats: min={valid_dema.min():.2f}, max={valid_dema.max():.2f}")
        else:
            print("  ❌ DEMA calculation failed")
            self.dema_series = np.full(len(data), np.nan)

        # ATR
        atr_result = ta.atr(
            high=data['high'], low=data['low'], close=data['close'],
            length=self.atr_period
        )
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        # EMA200
        if self.use_trend_filter:
            ema_result = ta.ema(close=data['close'], length=self.trend_ema_period)
            self.ema_series = ema_result.values if ema_result is not None else np.full(len(data), np.nan)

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
        """Generate signal — price crossover DEMA"""
        self._current_bar = kline_index

        if self.dema_series is None:
            return None
        if kline_index >= len(self.dema_series):
            return None

        current_dema = self.dema_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_dema):
            return None

        if self.has_open_position:
            self.price_previous = price
            self.dema_previous = current_dema
            return None

        # FILTER 1: Min bars between trades
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # FILTER 2: Cooldown after loss
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if self.price_previous is None or self.dema_previous is None:
            self.price_previous = price
            self.dema_previous = current_dema
            return None

        signal = None

        # Price crossover DEMA
        if self.price_previous <= self.dema_previous and price > current_dema:
            signal = 'long'
        elif self.price_previous >= self.dema_previous and price < current_dema:
            signal = 'short'

        self.price_previous = price
        self.dema_previous = current_dema

        if signal is None:
            return None

        # FILTER 3: Trend filter (EMA200)
        if self.use_trend_filter and self.ema_series is not None:
            current_ema = self.ema_series[kline_index]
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
        self.trades_count += 1
        self.last_trade_bar = kline_index
        return position

# 🔍 TRADES DEBUG:
# All trades: 769
# Win: 198 (25.75%)
# Loss: 571 (74.25%)
# Total profit from win trades: $15009.11
# Total loss from loss trades: $16254.61
# Total PnL: $-1245.50
# Average profit per trade: $75.80
# Average loss per trade: $28.47
# Profit/loss ratio: 2.66
#
# 📋 FIRST 5 TRADES:
#   short: entry $87890.01, exit $88347.12, PnL: $-27.00 (-0.54%), reason: stop_loss
#   long: entry $88339.43, exit $89646.59, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89495.45, exit $89030.17, PnL: $-40.68 (-0.54%), reason: stop_loss
#   long: entry $90013.70, exit $89545.72, PnL: $-27.01 (-0.54%), reason: stop_loss
#   short: entry $89692.03, exit $90158.51, PnL: $-26.95 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64103.71, exit $65052.25, PnL: $63.60 (1.46%), reason: take_profit
#   long: entry $64773.28, exit $64436.53, PnL: $-35.54 (-0.54%), reason: stop_loss
#   short: entry $64317.47, exit $63365.38, PnL: $63.83 (1.46%), reason: take_profit
#   short: entry $62484.25, exit $62809.23, PnL: $-35.67 (-0.54%), reason: stop_loss
#   long: entry $63071.71, exit $62851.51, PnL: $-16.19 (-0.37%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 384
# Win Rate: 23.18%
# Profit Factor: 0.80
# Sharpe Ratio: -1.76
# Calmar Ratio: -1.13
# Omega Ratio: 0.82
# 📈 Total long return: -1692.48
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 385
# Win Rate: 28.31%
# Profit Factor: 1.06
# Sharpe Ratio: 0.57
# Calmar Ratio: 0.30
# Omega Ratio: 1.07
# 📈 Total short return: 446.97
#
#
# 📊 Total statistic:
# Total trades: 769 (384 longs + 385 shorts)
# Sharpe Ratio: -0.79
# Calmar Ratio: -0.42
# Omega Ratio: 0.94
# Max Drawdown: -1497.52 (-14.86%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,754.50
# Total return: -12.46%