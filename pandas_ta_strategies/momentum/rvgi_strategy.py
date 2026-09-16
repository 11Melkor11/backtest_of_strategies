import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class RVGIStrategy:
    """RVGI strategy — zero-line crossover with trend filter

    RVGI measures conviction: close-to-open relative to high-low range.
    Works ONLY in trending markets — trend filter is mandatory [citation:16].

    Signal logic:
    - LONG: RVGI crosses above 0 AND price > EMA200
    - SHORT: RVGI crosses below 0 AND price < EMA200
    """

    def __init__(self,
                 length: int = 14,
                 swma_length: int = 4,
                 use_trend_filter: bool = True,
                 trend_ema_period: int = 200,
                 min_bars_between: int = 60,
                 cooldown_after_loss: int = 120,
                 atr_period: int = 14,
                 sl_atr_mult: float = 1.0,
                 tp_atr_mult: float = 3.0,
                 min_sl_pct: float = 0.005,
                 min_tp_pct: float = 0.015,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.95,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True):
        """Strategy initialization"""
        self.length = length
        self.swma_length = swma_length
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
        self.rvgi_series = None
        self.signal_series = None
        self.ema_series = None
        self.atr_series = None

        # State
        self.rvgi_previous = None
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
        """Precompute RVGI + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # RVGI via pandas_ta
        rvgi_result = ta.rvgi(
            open_=data['open'],
            high=data['high'],
            low=data['low'],
            close=data['close'],
            length=self.length,
            swma_length=self.swma_length
        )

        if rvgi_result is not None and len(rvgi_result) > 0:
            cols = rvgi_result.columns.tolist()
            self.rvgi_series = rvgi_result[cols[0]].values
            self.signal_series = rvgi_result[cols[1]].values if len(cols) > 1 else self.rvgi_series

            valid = int(np.sum(~np.isnan(self.rvgi_series)))
            print(f"  ✅ RVGI: {valid} valid values")

            valid_rvgi = self.rvgi_series[~np.isnan(self.rvgi_series)]
            if len(valid_rvgi) > 0:
                print(f"📊 RVGI stats: min={valid_rvgi.min():.3f}, max={valid_rvgi.max():.3f}, "
                      f"mean={valid_rvgi.mean():.3f}, std={valid_rvgi.std():.3f}")
        else:
            print("  ❌ RVGI calculation failed")
            self.rvgi_series = np.full(len(data), np.nan)
            self.signal_series = np.full(len(data), np.nan)

        # ATR
        atr_result = ta.atr(
            high=data['high'], low=data['low'], close=data['close'],
            length=self.atr_period
        )
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        # EMA200 (trend filter)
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
        """Generate signal — RVGI zero-line crossover with trend filter"""
        self._current_bar = kline_index

        if self.rvgi_series is None:
            return None
        if kline_index >= len(self.rvgi_series):
            return None

        current_rvgi = self.rvgi_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_rvgi):
            return None

        if self.has_open_position:
            self.rvgi_previous = current_rvgi
            return None

        # FILTER 1: Min bars between trades
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # FILTER 2: Cooldown after loss
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if self.rvgi_previous is None:
            self.rvgi_previous = current_rvgi
            return None

        signal = None

        # Zero-line crossover
        if self.rvgi_previous <= 0 and current_rvgi > 0:
            signal = 'long'
        elif self.rvgi_previous >= 0 and current_rvgi < 0:
            signal = 'short'

        self.rvgi_previous = current_rvgi

        if signal is None:
            return None

        # FILTER 3: Trend filter (EMA200) — MANDATORY for RVGI [citation:16]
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
# All trades: 733
# Win: 191 (26.06%)
# Loss: 542 (73.94%)
# Total profit from win trades: $13894.57
# Total loss from loss trades: $14935.15
# Total PnL: $-1040.58
# Average profit per trade: $72.75
# Average loss per trade: $27.56
# Profit/loss ratio: 2.64
#
# 📋 FIRST 5 TRADES:
#   short: entry $87687.33, exit $88143.39, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88128.91, exit $89432.96, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89682.07, exit $89215.81, PnL: $-40.68 (-0.54%), reason: stop_loss
#   long: entry $89527.25, exit $90851.98, PnL: $73.02 (1.46%), reason: take_profit
#   long: entry $91152.11, exit $92500.89, PnL: $110.33 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $64103.71, exit $65052.25, PnL: $64.91 (1.46%), reason: take_profit
#   long: entry $64773.28, exit $64436.53, PnL: $-36.28 (-0.54%), reason: stop_loss
#   short: entry $64363.96, exit $63411.18, PnL: $65.15 (1.46%), reason: take_profit
#   short: entry $62628.34, exit $62954.06, PnL: $-36.41 (-0.54%), reason: stop_loss
#   short: entry $62988.70, exit $62864.09, PnL: $7.96 (0.18%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 373
# Win Rate: 24.13%
# Profit Factor: 0.85
# Sharpe Ratio: -1.29
# Calmar Ratio: -0.57
# Omega Ratio: 0.86
# 📈 Total long return: -1175.90
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 360
# Win Rate: 28.06%
# Profit Factor: 1.02
# Sharpe Ratio: 0.37
# Calmar Ratio: 0.07
# Omega Ratio: 1.04
# 📈 Total short return: 135.32
#
#
# 📊 Total statistic:
# Total trades: 733 (373 longs + 360 shorts)
# Sharpe Ratio: -0.64
# Calmar Ratio: -0.25
# Omega Ratio: 0.95
# Max Drawdown: -2099.43 (-20.56%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,959.42
# Total return: -10.41%