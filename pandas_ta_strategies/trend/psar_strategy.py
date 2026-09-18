import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class PSARStrategy:
    """PSAR strategy — flip detection with trend filter

    PSAR flips from below to above price (and vice versa).
    Signal: SAR flip.
    - Flip to up → LONG
    - Flip to down → SHORT

    No min_bars_between, no cooldown.
    Natural filtering via PSAR flip (rare event).
    """

    def __init__(self,
                 af0: float = 0.02,
                 af: float = 0.02,
                 max_af: float = 0.2,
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
        self.af0 = af0
        self.af = af
        self.max_af = max_af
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
        self.psar_series = None
        self.psar_long_series = None
        self.psar_short_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.psar_previous = None
        self.trend_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute PSAR + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        psar_result = ta.psar(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            af0=self.af0,
            af=self.af,
            max_af=self.max_af
        )

        if psar_result is not None and len(psar_result) > 0:
            cols = psar_result.columns.tolist()
            print(f"  📋 PSAR columns: {cols}")

            # PSAR returns: PSARl (long), PSARs (short), PSARaf (AF), PSARr (reversal)
            long_col = [c for c in cols if 'PSARl' in c]
            short_col = [c for c in cols if 'PSARs' in c]

            if long_col:
                self.psar_long_series = psar_result[long_col[0]].values
            if short_col:
                self.psar_short_series = psar_result[short_col[0]].values

            valid_long = int(np.sum(~np.isnan(self.psar_long_series))) if self.psar_long_series is not None else 0
            valid_short = int(np.sum(~np.isnan(self.psar_short_series))) if self.psar_short_series is not None else 0
            print(f"  ✅ PSAR: {valid_long} long, {valid_short} short values")
        else:
            print("  ❌ PSAR calculation failed")
            self.psar_long_series = np.full(len(data), np.nan)
            self.psar_short_series = np.full(len(data), np.nan)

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
        """Generate signal — PSAR flip"""
        if self.psar_long_series is None or self.psar_short_series is None:
            return None
        if kline_index >= len(self.psar_long_series):
            return None

        current_long = self.psar_long_series[kline_index]
        current_short = self.psar_short_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        # Determine current trend direction
        if not pd.isna(current_long):
            current_trend = 'up'
        elif not pd.isna(current_short):
            current_trend = 'down'
        else:
            return None

        if self.has_open_position:
            self.trend_previous = current_trend
            return None

        if self.trend_previous is None:
            self.trend_previous = current_trend
            return None

        signal = None

        # Flip detection
        if self.trend_previous == 'down' and current_trend == 'up':
            signal = 'long'
        elif self.trend_previous == 'up' and current_trend == 'down':
            signal = 'short'

        self.trend_previous = current_trend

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
# All trades: 1138
# Win: 294 (25.83%)
# Loss: 844 (74.17%)
# Total profit from win trades: $22170.69
# Total loss from loss trades: $23615.25
# Total PnL: $-1444.56
# Average profit per trade: $75.41
# Average loss per trade: $27.98
# Profit/loss ratio: 2.70
#
# 📋 FIRST 5 TRADES:
#   long: entry $87659.37, exit $88956.46, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $88758.88, exit $90072.24, PnL: $88.22 (1.46%), reason: take_profit
#   long: entry $90109.01, exit $89640.54, PnL: $-32.92 (-0.54%), reason: stop_loss
#   short: entry $89904.41, exit $90372.01, PnL: $-27.35 (-0.54%), reason: stop_loss
#   long: entry $90273.43, exit $89804.10, PnL: $-27.27 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $64678.53, exit $65014.92, PnL: $-27.68 (-0.54%), reason: stop_loss
#   short: entry $64791.82, exit $65128.80, PnL: $-22.99 (-0.54%), reason: stop_loss
#   long: entry $65137.61, exit $64798.96, PnL: $-22.92 (-0.54%), reason: stop_loss
#   short: entry $64455.95, exit $63501.81, PnL: $61.82 (1.46%), reason: take_profit
#   short: entry $63206.68, exit $62864.09, PnL: $26.71 (0.52%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 553
# Win Rate: 24.41%
# Profit Factor: 0.87
# Sharpe Ratio: -1.40
# Calmar Ratio: -0.81
# Omega Ratio: 0.87
# 📈 Total long return: -1527.94
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 585
# Win Rate: 27.18%
# Profit Factor: 1.01
# Sharpe Ratio: 0.03
# Calmar Ratio: 0.04
# Omega Ratio: 1.00
# 📈 Total short return: 83.38
#
#
# 📊 Total statistic:
# Total trades: 1138 (553 longs + 585 shorts)
# Sharpe Ratio: -0.94
# Calmar Ratio: -0.38
# Omega Ratio: 0.94
# Max Drawdown: -1960.49 (-18.80%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,555.44
# Total return: -14.45%