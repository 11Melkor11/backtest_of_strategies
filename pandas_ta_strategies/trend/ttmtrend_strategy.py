import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class TTMTrendStrategy:
    """TTM Trend strategy — flip detection

    TTM Trend is a BINARY trend indicator (1 = bullish, -1 = bearish).
    Signal: flip detection.
    - Flip -1 → +1 → LONG
    - Flip +1 → -1 → SHORT

    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 length: int = 6,
                 use_trend_filter: bool = True,
                 trend_ema_period: int = 200,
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
        self.ttm_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.ttm_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute TTM Trend + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # TTM Trend — requires high, low, close
        ttm_result = ta.ttm_trend(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            length=self.length
        )

        if ttm_result is not None and len(ttm_result) > 0:
            cols = ttm_result.columns.tolist()
            print(f"  📋 TTM Trend columns: {cols}")

            # Extract TTM_TRND (trend direction: 1 or -1)
            trnd_col = [c for c in cols if 'TTM_TRND' in c]
            if trnd_col:
                self.ttm_series = ttm_result[trnd_col[0]].values
                valid = int(np.sum(~np.isnan(self.ttm_series)))
                print(f"  ✅ TTM Trend({self.length}): {valid} valid values")

                valid_ttm = self.ttm_series[~np.isnan(self.ttm_series)]
                if len(valid_ttm) > 0:
                    unique_vals = np.unique(valid_ttm)
                    print(f"📊 TTM Trend unique values: {unique_vals}")
            else:
                print("  ❌ TTM_TRND column not found")
                self.ttm_series = np.full(len(data), np.nan)
        else:
            print("  ❌ TTM Trend calculation failed")
            self.ttm_series = np.full(len(data), np.nan)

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
        """Generate signal — TTM Trend flip detection"""
        if self.ttm_series is None:
            return None
        if kline_index >= len(self.ttm_series):
            return None

        current_ttm = self.ttm_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_ttm):
            return None

        if self.has_open_position:
            self.ttm_previous = current_ttm
            return None

        if self.ttm_previous is None:
            self.ttm_previous = current_ttm
            return None

        signal = None

        # Flip detection — trade only on CHANGE
        # TTM Trend flips from -1 to 1 → LONG
        if self.ttm_previous < 0 and current_ttm > 0:
            signal = 'long'
        # TTM Trend flips from 1 to -1 → SHORT
        elif self.ttm_previous > 0 and current_ttm < 0:
            signal = 'short'

        self.ttm_previous = current_ttm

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
# Total profit from win trades: $20354.21
# Total loss from loss trades: $22972.28
# Total PnL: $-2618.07
# Average profit per trade: $66.74
# Average loss per trade: $24.78
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   long: entry $87717.87, exit $89015.84, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89001.90, exit $88539.19, PnL: $-32.63 (-0.54%), reason: stop_loss
#   short: entry $88634.24, exit $89095.23, PnL: $-27.11 (-0.54%), reason: stop_loss
#   long: entry $89070.01, exit $88606.93, PnL: $-27.03 (-0.54%), reason: stop_loss
#   short: entry $89133.69, exit $89597.27, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $65029.40, exit $64691.32, PnL: $-23.87 (-0.54%), reason: stop_loss
#   short: entry $64678.53, exit $65014.92, PnL: $-19.84 (-0.54%), reason: stop_loss
#   long: entry $64861.39, exit $64524.18, PnL: $-19.77 (-0.54%), reason: stop_loss
#   short: entry $64514.55, exit $63559.54, PnL: $53.34 (1.46%), reason: take_profit
#   short: entry $63206.68, exit $62864.09, PnL: $23.05 (0.52%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 593
# Win Rate: 23.44%
# Profit Factor: 0.83
# Sharpe Ratio: -2.02
# Calmar Ratio: -0.68
# Omega Ratio: 0.83
# 📈 Total long return: -1891.23
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 639
# Win Rate: 25.98%
# Profit Factor: 0.94
# Sharpe Ratio: -0.63
# Calmar Ratio: -0.26
# Omega Ratio: 0.95
# 📈 Total short return: -726.84
#
#
# 📊 Total statistic:
# Total trades: 1232 (593 longs + 639 shorts)
# Sharpe Ratio: -1.84
# Calmar Ratio: -0.47
# Omega Ratio: 0.89
# Max Drawdown: -2808.56 (-27.88%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $7,381.93
# Total return: -26.18%