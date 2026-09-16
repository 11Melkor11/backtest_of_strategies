import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class PGOStrategy:
    """Pretty Good Oscillator — quality-focused (no hard trade limit)

    Philosophy: fewer but higher-quality signals via natural filters.

    Johnson's breakout logic + quality filters:
    - Stricter PGO thresholds (±3.5 instead of ±3.0)
    - Trend filter (EMA200)
    - RSI confirmation
    - Min bars between trades
    - Cooldown after loss
    """

    def __init__(self,
                 length: int = 14,
                 buy_threshold: float = 3.5,  # Stricter (was 3.0)
                 sell_threshold: float = -3.5,  # Stricter
                 use_trend_filter: bool = True,  # NEW
                 trend_ema_period: int = 200,
                 use_rsi_filter: bool = True,  # NEW
                 rsi_period: int = 14,
                 rsi_overbought: float = 70.0,
                 rsi_oversold: float = 30.0,
                 min_bars_between: int = 60,  # NEW: 1 hour
                 cooldown_after_loss: int = 120,  # NEW: 2 hours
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
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold
        self.use_trend_filter = use_trend_filter
        self.trend_ema_period = trend_ema_period
        self.use_rsi_filter = use_rsi_filter
        self.rsi_period = rsi_period
        self.rsi_overbought = rsi_overbought
        self.rsi_oversold = rsi_oversold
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
        self.pgo_series = None
        self.atr_series = None
        self.ema_series = None
        self.rsi_series = None

        # State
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
        """Precompute PGO + ATR + EMA + RSI vectorized"""
        print("🔧 Precomputing indicators...")

        # PGO
        pgo_result = ta.pgo(
            high=data['high'], low=data['low'], close=data['close'],
            length=self.length
        )
        if pgo_result is not None and len(pgo_result) > 0:
            self.pgo_series = pgo_result.values
            valid = int(np.sum(~np.isnan(self.pgo_series)))
            print(f"  ✅ PGO: {valid} valid values")
            valid_pgo = self.pgo_series[~np.isnan(self.pgo_series)]
            if len(valid_pgo) > 0:
                print(f"📊 PGO stats: min={valid_pgo.min():.2f}, max={valid_pgo.max():.2f}, "
                      f"mean={valid_pgo.mean():.2f}, std={valid_pgo.std():.2f}")
                print(f"  Bars with PGO > +3.5: {int(np.sum(valid_pgo > 3.5))}")
                print(f"  Bars with PGO < -3.5: {int(np.sum(valid_pgo < -3.5))}")
        else:
            self.pgo_series = np.full(len(data), np.nan)
            print("  ❌ PGO calculation failed")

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

        # RSI (confirmation)
        if self.use_rsi_filter:
            rsi_result = ta.rsi(close=data['close'], length=self.rsi_period)
            self.rsi_series = rsi_result.values if rsi_result is not None else np.full(len(data), np.nan)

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
        """Generate signal — PGO breakout with quality filters"""
        self._current_bar = kline_index

        if self.pgo_series is None:
            return None
        if kline_index >= len(self.pgo_series):
            return None

        current_pgo = self.pgo_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_pgo):
            return None

        if self.has_open_position:
            return None

        # === FILTER 1: Min bars between trades ===
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # === FILTER 2: Cooldown after loss ===
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        signal = None

        # Johnson's breakout logic (stricter thresholds)
        if current_pgo > self.buy_threshold:
            signal = 'long'
        elif current_pgo < self.sell_threshold:
            signal = 'short'

        if signal is None:
            return None

        # === FILTER 3: Trend filter (EMA200) ===
        if self.use_trend_filter and self.ema_series is not None:
            current_ema = self.ema_series[kline_index]
            if not np.isnan(current_ema):
                if signal == 'long' and price < current_ema:
                    return None
                if signal == 'short' and price > current_ema:
                    return None

        # === FILTER 4: RSI confirmation ===
        if self.use_rsi_filter and self.rsi_series is not None:
            current_rsi = self.rsi_series[kline_index]
            if not np.isnan(current_rsi):
                if signal == 'long' and current_rsi > self.rsi_overbought:
                    return None
                if signal == 'short' and current_rsi < self.rsi_oversold:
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
# All trades: 368
# Win: 106 (28.80%)
# Loss: 262 (71.20%)
# Total profit from win trades: $9375.49
# Total loss from loss trades: $8533.13
# Total PnL: $842.36
# Average profit per trade: $88.45
# Average loss per trade: $32.57
# Profit/loss ratio: 2.72
#
# 📋 FIRST 5 TRADES:
#   long: entry $87936.39, exit $89237.59, PnL: $72.98 (1.46%), reason: take_profit
#   long: entry $89384.54, exit $88919.83, PnL: $-40.79 (-0.54%), reason: stop_loss
#   long: entry $90070.51, exit $89602.23, PnL: $-27.08 (-0.54%), reason: stop_loss
#   long: entry $89791.98, exit $91120.63, PnL: $73.02 (1.46%), reason: take_profit
#   long: entry $91223.32, exit $92573.15, PnL: $110.33 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $64919.89, exit $64582.37, PnL: $-44.10 (-0.54%), reason: stop_loss
#   long: entry $64420.04, exit $64085.12, PnL: $-29.28 (-0.54%), reason: stop_loss
#   short: entry $63606.44, exit $62664.88, PnL: $78.99 (1.46%), reason: take_profit
#   long: entry $63151.41, exit $62823.09, PnL: $-44.13 (-0.54%), reason: stop_loss
#   long: entry $62964.90, exit $62851.51, PnL: $-10.86 (-0.20%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 199
# Win Rate: 25.63%
# Profit Factor: 0.91
# Sharpe Ratio: -0.41
# Calmar Ratio: -0.44
# Omega Ratio: 0.94
# 📈 Total long return: -439.85
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 169
# Win Rate: 32.54%
# Profit Factor: 1.35
# Sharpe Ratio: 1.53
# Calmar Ratio: 1.29
# Omega Ratio: 1.30
# 📈 Total short return: 1282.21
#
#
# 📊 Total statistic:
# Total trades: 368 (199 longs + 169 shorts)
# Sharpe Ratio: 0.78
# Calmar Ratio: 0.42
# Omega Ratio: 1.10
# Max Drawdown: -1020.19 (-9.92%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,842.36
# Total return: 8.42%