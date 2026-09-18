import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class AOBVStrategy:
    """AOBV strategy — long_run / short_run flip detection

    AOBV = smoothed OBV with dual EMA + trend detector.
    - AOBV_LR flips 0→1 → LONG (accumulation confirmed)
    - AOBV_SR flips 0→1 → SHORT (distribution confirmed)

    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 fast: int = 4,
                 slow: int = 12,
                 max_lookback: int = 2,
                 min_lookback: int = 2,
                 mamode: str = "ema",
                 run_length: int = 2,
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
        self.fast = fast
        self.slow = slow
        self.max_lookback = max_lookback
        self.min_lookback = min_lookback
        self.mamode = mamode
        self.run_length = run_length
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
        self.lr_series = None
        self.sr_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.lr_previous = None
        self.sr_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute AOBV + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        aobv_result = ta.aobv(
            close=data['close'],
            volume=data['volume'],
            fast=self.fast,
            slow=self.slow,
            max_lookback=self.max_lookback,
            min_lookback=self.min_lookback,
            mamode=self.mamode,
            run_length=self.run_length
        )

        if aobv_result is not None and len(aobv_result) > 0:
            cols = aobv_result.columns.tolist()
            print(f"  📋 AOBV columns: {cols}")

            lr_col = [c for c in cols if 'AOBV_LR' in c]
            sr_col = [c for c in cols if 'AOBV_SR' in c]

            if lr_col:
                self.lr_series = aobv_result[lr_col[0]].values
            if sr_col:
                self.sr_series = aobv_result[sr_col[0]].values

            valid_lr = int(np.sum(self.lr_series == 1)) if self.lr_series is not None else 0
            valid_sr = int(np.sum(self.sr_series == 1)) if self.sr_series is not None else 0
            print(f"  ✅ AOBV: LR={valid_lr}, SR={valid_sr} True values")
        else:
            print("  ❌ AOBV calculation failed")
            self.lr_series = np.full(len(data), np.nan)
            self.sr_series = np.full(len(data), np.nan)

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
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — AOBV LR/SR flip"""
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

        if self.lr_previous is None or self.sr_previous is None:
            self.lr_previous = current_lr
            self.sr_previous = current_sr
            return None

        signal = None

        # LR flip 0→1 → LONG (accumulation confirmed)
        if self.lr_previous == 0 and current_lr == 1:
            signal = 'long'
        # SR flip 0→1 → SHORT (distribution confirmed)
        elif self.sr_previous == 0 and current_sr == 1:
            signal = 'short'

        self.lr_previous = current_lr
        self.sr_previous = current_sr

        if signal is None:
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
# All trades: 1232
# Win: 305 (24.76%)
# Loss: 927 (75.24%)
# Total profit from win trades: $19681.29
# Total loss from loss trades: $22315.91
# Total PnL: $-2634.61
# Average profit per trade: $64.53
# Average loss per trade: $24.07
# Profit/loss ratio: 2.68
#
# 📋 FIRST 5 TRADES:
#   long: entry $87702.97, exit $89000.71, PnL: $72.98 (1.46%), reason: take_profit
#   long: entry $89016.90, exit $88554.10, PnL: $-32.63 (-0.54%), reason: stop_loss
#   short: entry $88628.24, exit $89089.20, PnL: $-27.11 (-0.54%), reason: stop_loss
#   long: entry $89107.91, exit $88644.63, PnL: $-27.03 (-0.54%), reason: stop_loss
#   short: entry $88501.15, exit $88961.45, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $63398.06, exit $63727.79, PnL: $-19.65 (-0.54%), reason: stop_loss
#   long: entry $63749.57, exit $64692.88, PnL: $52.97 (1.46%), reason: take_profit
#   long: entry $64768.88, exit $64432.15, PnL: $-23.68 (-0.54%), reason: stop_loss
#   short: entry $64321.67, exit $63369.52, PnL: $53.20 (1.46%), reason: take_profit
#   short: entry $63243.97, exit $62864.09, PnL: $25.57 (0.58%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 602
# Win Rate: 23.59%
# Profit Factor: 0.82
# Sharpe Ratio: -1.96
# Calmar Ratio: -0.69
# Omega Ratio: 0.84
# 📈 Total long return: -1949.40
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 630
# Win Rate: 25.87%
# Profit Factor: 0.94
# Sharpe Ratio: -0.70
# Calmar Ratio: -0.24
# Omega Ratio: 0.94
# 📈 Total short return: -685.21
#
#
# 📊 Total statistic:
# Total trades: 1232 (602 longs + 630 shorts)
# Sharpe Ratio: -1.85
# Calmar Ratio: -0.47
# Omega Ratio: 0.89
# Max Drawdown: -2838.61 (-28.18%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $7,365.39
# Total return: -26.35%