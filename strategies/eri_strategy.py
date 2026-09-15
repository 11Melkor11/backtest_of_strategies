import pandas as pd
import numpy as np
from typing import Optional, Dict
from collections import deque


class ERIStrategy:
    """Elder Ray Index strategy — Elder's original logic

    Based on Dr. Alexander Elder's Triple Screen system:
    - Trend: EMA slope direction
    - Signal: Bull/Bear Power weakening

    Key principles:
    - INCREMENTAL, no look-ahead
    - ATR-based SL/TP
    - Anti-martingale position sizing
    """

    def __init__(self,
                 eri_period: int = 13,
                 ema_period: int = 13,
                 atr_period: int = 14,
                 sl_atr_mult: float = 2.0,
                 tp_atr_mult: float = 4.0,
                 min_sl_pct: float = 0.004,
                 min_tp_pct: float = 0.006,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.95,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True):
        """Strategy initialization"""
        self.eri_period = eri_period
        self.ema_period = ema_period
        self.atr_period = atr_period
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.min_sl_pct = min_sl_pct
        self.min_tp_pct = min_tp_pct
        self.base_position_size_pct = base_position_size_pct
        self.max_position_size_pct = max_position_size_pct
        self.pyramid_multiplier = pyramid_multiplier
        self.reset_after_loss = reset_after_loss

        # Incremental state
        self.ema = None
        self.ema_previous = None
        self.ema_alpha = 2.0 / (ema_period + 1)
        self.ema_count = 0

        # ATR state
        self.prev_close_atr = None
        self.tr_history = deque(maxlen=atr_period)

        # Previous ERI values for "weakening" detection
        self.bull_previous = None
        self.bear_previous = None

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def _update_ema_incremental(self, close: float) -> float:
        """Incremental EMA update"""
        self.ema_count += 1
        if self.ema is None:
            self.ema = close
        else:
            self.ema = (close - self.ema) * self.ema_alpha + self.ema
        return self.ema

    def _update_atr_incremental(self, high: float, low: float, close: float) -> Optional[float]:
        """Incremental ATR update"""
        if self.prev_close_atr is None:
            tr = high - low
            self.prev_close_atr = close
        else:
            tr = max(
                high - low,
                abs(high - self.prev_close_atr),
                abs(low - self.prev_close_atr)
            )
            self.prev_close_atr = close

        self.tr_history.append(tr)
        if len(self.tr_history) < self.atr_period:
            return None
        return sum(self.tr_history) / len(self.tr_history)

    def calculate_position_size(self, current_capital: float, price: float) -> float:
        """Anti-martingale position sizing"""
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
        """ATR-based TP"""
        if atr is not None and atr > 0 and not np.isnan(atr):
            tp_distance = atr * self.tp_atr_mult
            tp_pct = tp_distance / price
            if tp_pct < self.min_tp_pct:
                tp_distance = price * self.min_tp_pct
            return round(price + tp_distance, 2) if signal == 'long' else round(price - tp_distance, 2)
        return round(price * 1.02, 2) if signal == 'long' else round(price * 0.98, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        """ATR-based SL"""
        if atr is not None and atr > 0 and not np.isnan(atr):
            sl_distance = atr * self.sl_atr_mult
            sl_pct = sl_distance / price
            if sl_pct < self.min_sl_pct:
                sl_distance = price * self.min_sl_pct
            return round(price - sl_distance, 2) if signal == 'long' else round(price + sl_distance, 2)
        return round(price * 0.99, 2) if signal == 'long' else round(price * 1.01, 2)

    def on_position_closed(self, pnl: float = None):
        self.has_open_position = False
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — Elder's logic: trend + weakening opposite force"""
        if high is None:
            high = price
        if low is None:
            low = price

        # Update EMA
        self.ema = self._update_ema_incremental(price)

        # Update ATR
        current_atr = self._update_atr_incremental(high, low, price)

        if self.has_open_position:
            return None

        # Need previous EMA for slope
        if self.ema_previous is None:
            self.ema_previous = self.ema
            return None

        # === ELDER'S LOGIC ===

        # Bull Power = high - EMA
        # Bear Power = low - EMA
        bull_power = high - self.ema
        bear_power = low - self.ema

        # EMA slope
        ema_rising = self.ema > self.ema_previous
        ema_falling = self.ema < self.ema_previous

        signal = None

        # LONG: EMA rising + Bear Power negative but rising (bears weakening)
        if ema_rising and self.bear_previous is not None:
            if bear_power < 0 and bear_power > self.bear_previous:
                signal = 'long'

        # SHORT: EMA falling + Bull Power positive but falling (bulls weakening)
        elif ema_falling and self.bull_previous is not None:
            if bull_power > 0 and bull_power < self.bull_previous:
                signal = 'short'

        # Update previous
        self.ema_previous = self.ema
        self.bull_previous = bull_power
        self.bear_previous = bear_power

        if signal is None:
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
        return position

# 🔍 TRADES DEBUG:
# All trades: 2449
# Win: 995 (40.63%)
# Loss: 1454 (59.37%)
# Total profit from win trades: $47979.51
# Total loss from loss trades: $44732.97
# Total PnL: $3246.54
# Average profit per trade: $48.22
# Average loss per trade: $30.77
# Profit/loss ratio: 1.57
#
# 📋 FIRST 5 TRADES:
#   short: entry $87700.21, exit $88051.19, PnL: $-20.02 (-0.40%), reason: stop_loss
#   short: entry $87954.61, exit $88306.61, PnL: $-19.98 (-0.40%), reason: stop_loss
#   short: entry $88322.51, exit $88675.98, PnL: $-19.94 (-0.40%), reason: stop_loss
#   long: entry $88687.79, exit $89219.74, PnL: $29.80 (0.60%), reason: take_profit
#   short: entry $89144.31, exit $89501.07, PnL: $-29.94 (-0.40%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $64017.04, exit $63633.06, PnL: $39.61 (0.60%), reason: take_profit
#   long: entry $63694.06, exit $63439.16, PnL: $-39.80 (-0.40%), reason: stop_loss
#   long: entry $62622.16, exit $63006.01, PnL: $40.48 (0.61%), reason: take_profit
#   short: entry $63003.74, exit $63255.88, PnL: $-39.80 (-0.40%), reason: stop_loss
#   short: entry $63165.74, exit $62857.86, PnL: $32.19 (0.49%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 1245
# Win Rate: 39.12%
# Profit Factor: 1.03
# Sharpe Ratio: 0.70
# Calmar Ratio: 0.60
# Omega Ratio: 1.04
# 📈 Total long return: 603.69
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 1204
# Win Rate: 42.19%
# Profit Factor: 1.12
# Sharpe Ratio: 2.42
# Calmar Ratio: 2.64
# Omega Ratio: 1.16
# 📈 Total short return: 2642.85
#
#
# 📊 Total statistic:
# Total trades: 2449 (1245 longs + 1204 shorts)
# Sharpe Ratio: 2.19
# Calmar Ratio: 1.62
# Omega Ratio: 1.10
# Max Drawdown: -1027.51 (-9.96%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $13,246.54
# Total return: 32.47%