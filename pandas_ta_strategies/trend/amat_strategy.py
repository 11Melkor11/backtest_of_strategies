import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class AMATStrategy:
    """AMAT strategy — Archer Moving Averages Trends

    Signal: LR and SR trend confirmation.
    - LONG: LR=1 AND SR=1 (both trends up)
    - SHORT: LR=0 AND SR=0 (both trends down)

    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 fast: int = 8,
                 slow: int = 21,
                 lookback: int = 2,
                 mamode: str = "ema",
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
        self.fast = fast
        self.slow = slow
        self.lookback = lookback
        self.mamode = mamode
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
        self.lr_series = None
        self.sr_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.lr_previous = None
        self.sr_previous = None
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
        """Precompute AMAT + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        amat_result = ta.amat(
            close=data['close'],
            fast=self.fast,
            slow=self.slow,
            lookback=self.lookback,
            mamode=self.mamode
        )

        if amat_result is not None and len(amat_result) > 0:
            cols = amat_result.columns.tolist()
            print(f"  📋 AMAT columns: {cols}")

            lr_col = [c for c in cols if 'LR' in c]
            sr_col = [c for c in cols if 'SR' in c]

            if lr_col:
                self.lr_series = amat_result[lr_col[0]].values
            if sr_col:
                self.sr_series = amat_result[sr_col[0]].values

            valid_lr = int(np.sum(~np.isnan(self.lr_series))) if self.lr_series is not None else 0
            print(f"  ✅ AMAT: {valid_lr} valid LR values")
        else:
            print("  ❌ AMAT calculation failed")
            self.lr_series = np.full(len(data), np.nan)
            self.sr_series = np.full(len(data), np.nan)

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
        """Generate signal — AMAT flip"""
        self._current_bar = kline_index

        if self.lr_series is None or self.sr_series is None:
            return None
        if kline_index >= len(self.lr_series):
            return None

        current_lr = self.lr_series[kline_index]
        current_sr = self.sr_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_lr) or pd.isna(current_sr):
            return None

        if self.has_open_position:
            self.lr_previous = current_lr
            self.sr_previous = current_sr
            return None

        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if self.lr_previous is None or self.sr_previous is None:
            self.lr_previous = current_lr
            self.sr_previous = current_sr
            return None

        signal = None

        # LR flips to 1 (fast > slow now confirmed) → LONG
        # LR flips to 0 (fast < slow now confirmed) → SHORT
        lr_flip_up = self.lr_previous == 0 and current_lr == 1
        lr_flip_down = self.lr_previous == 1 and current_lr == 0

        if lr_flip_up:
            signal = 'long'
        elif lr_flip_down:
            signal = 'short'

        self.lr_previous = current_lr
        self.sr_previous = current_sr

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
# All trades: 796
# Win: 212 (26.63%)
# Loss: 584 (73.37%)
# Total profit from win trades: $15482.66
# Total loss from loss trades: $16134.46
# Total PnL: $-651.80
# Average profit per trade: $73.03
# Average loss per trade: $27.63
# Profit/loss ratio: 2.64
#
# 📋 FIRST 5 TRADES:
#   long: entry $87723.17, exit $89021.22, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89001.90, exit $88539.19, PnL: $-32.63 (-0.54%), reason: stop_loss
#   long: entry $88872.79, exit $90187.84, PnL: $73.28 (1.46%), reason: take_profit
#   long: entry $90524.75, exit $90054.11, PnL: $-32.76 (-0.54%), reason: stop_loss
#   short: entry $89929.61, exit $90397.33, PnL: $-27.22 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $65035.20, exit $64697.09, PnL: $-30.31 (-0.54%), reason: stop_loss
#   long: entry $64874.09, exit $64536.81, PnL: $-25.18 (-0.54%), reason: stop_loss
#   short: entry $64363.86, exit $63411.09, PnL: $67.92 (1.46%), reason: take_profit
#   short: entry $62607.34, exit $62932.96, PnL: $-30.36 (-0.54%), reason: stop_loss
#   short: entry $62997.40, exit $62864.09, PnL: $8.95 (0.19%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 403
# Win Rate: 24.07%
# Profit Factor: 0.84
# Sharpe Ratio: -1.37
# Calmar Ratio: -1.20
# Omega Ratio: 0.86
# 📈 Total long return: -1339.64
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 393
# Win Rate: 29.26%
# Profit Factor: 1.09
# Sharpe Ratio: 0.92
# Calmar Ratio: 0.62
# Omega Ratio: 1.11
# 📈 Total short return: 687.84
#
#
# 📊 Total statistic:
# Total trades: 796 (403 longs + 393 shorts)
# Sharpe Ratio: -0.28
# Calmar Ratio: -0.29
# Omega Ratio: 0.98
# Max Drawdown: -1135.17 (-11.08%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,348.20
# Total return: -6.52%