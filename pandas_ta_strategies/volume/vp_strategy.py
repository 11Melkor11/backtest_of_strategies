import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class VPStrategy:
    """Volume Profile strategy — using ta.vp() rolling

    ta.vp(sort=True) returns DataFrame with price bins:
    - low_close, mean_close, high_close
    - pos_volume, neg_volume, neut_volume, total_volume

    We compute rolling VP and extract:
    - POC (Point of Control) = bin with max total_volume
    - VAH (Value Area High) = upper bound of 70% volume area
    - VAL (Value Area Low) = lower bound of 70% volume area

    Signal: breakout above VAH / below VAL.
    """

    def __init__(self,
                 vp_length: int = 500,
                 vp_width: int = 30,
                 value_area_pct: float = 0.70,
                 vp_step: int = 50,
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
        self.vp_length = vp_length
        self.vp_width = vp_width
        self.value_area_pct = value_area_pct
        self.vp_step = vp_step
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
        self.vah_series = None
        self.val_series = None
        self.poc_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.price_previous = None
        self.vah_previous = None
        self.val_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def _compute_vp_levels(self, window_data: pd.DataFrame) -> tuple:
        """Compute VAH/VAL/POC from ta.vp() on window

        Returns:
            (poc, vah, val) or (None, None, None)
        """
        try:
            vp_result = ta.vp(
                close=window_data['close'],
                volume=window_data['volume'],
                width=self.vp_width,
                sort=True  # ← TRUE для настоящего VP
            )

            if vp_result is None or len(vp_result) == 0:
                return None, None, None

            # Find POC = bin with max total_volume
            total_vol_col = [c for c in vp_result.columns if c.startswith('total_')]
            mean_col = [c for c in vp_result.columns if c.startswith('mean_')]
            low_col = [c for c in vp_result.columns if c.startswith('low_')]
            high_col = [c for c in vp_result.columns if c.startswith('high_')]

            if not total_vol_col or not mean_col:
                return None, None, None

            total_col = total_vol_col[0]
            mean_col_name = mean_col[0]
            low_col_name = low_col[0] if low_col else mean_col_name
            high_col_name = high_col[0] if high_col else mean_col_name

            # POC
            poc_idx = vp_result[total_col].idxmax()
            poc = float(vp_result.loc[poc_idx, mean_col_name])

            # Value Area — 70% от общего объёма
            total_volume = vp_result[total_col].sum()
            target_volume = total_volume * self.value_area_pct

            # Sort bins by volume descending, accumulate
            sorted_vp = vp_result.sort_values(total_col, ascending=False)

            cumulative = 0
            included_indices = []
            for idx, row in sorted_vp.iterrows():
                cumulative += row[total_col]
                included_indices.append(idx)
                if cumulative >= target_volume:
                    break

            # VAH = max high among included, VAL = min low among included
            vah = float(vp_result.loc[included_indices, high_col_name].max())
            val = float(vp_result.loc[included_indices, low_col_name].min())

            return poc, vah, val
        except Exception as e:
            return None, None, None

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute rolling VP (VAH/VAL/POC) + ATR + EMA"""
        print("🔧 Precomputing indicators...")
        print(f"  Computing rolling VP with ta.vp(sort=True) (window={self.vp_length}, step={self.vp_step})...")

        n = len(data)
        self.vah_series = np.full(n, np.nan)
        self.val_series = np.full(n, np.nan)
        self.poc_series = np.full(n, np.nan)

        # Last known levels
        last_poc = None
        last_vah = None
        last_val = None

        # Compute VP every VP_STEP bars
        compute_count = 0
        for i in range(self.vp_length, n):
            if (i - self.vp_length) % self.vp_step == 0:
                window_start = i - self.vp_length
                window_data = data.iloc[window_start:i]

                poc, vah, val = self._compute_vp_levels(window_data)

                if poc is not None:
                    last_poc = poc
                    last_vah = vah
                    last_val = val
                    compute_count += 1

            # Use last computed levels
            if last_vah is not None:
                self.vah_series[i] = last_vah
                self.val_series[i] = last_val
                self.poc_series[i] = last_poc

        valid_vah = int(np.sum(~np.isnan(self.vah_series)))
        print(f"  ✅ VP computed {compute_count} times, VAH valid values: {valid_vah}")

        valid_vals = self.vah_series[~np.isnan(self.vah_series)]
        if len(valid_vals) > 0:
            print(f"📊 VAH stats: min={valid_vals.min():.2f}, max={valid_vals.max():.2f}")
            print(f"📊 POC stats: min={np.nanmin(self.poc_series):.2f}, max={np.nanmax(self.poc_series):.2f}")

        # Trend EMA200
        if self.use_trend_filter:
            trend_ema = ta.ema(close=data['close'], length=self.trend_ema_period)
            self.trend_ema_series = trend_ema.values if trend_ema is not None else np.full(n, np.nan)

        # ATR
        atr_result = ta.atr(high=data['high'], low=data['low'], close=data['close'],
                            length=self.atr_period)
        self.atr_series = atr_result.values if atr_result is not None else np.full(n, np.nan)

        print(f"✅ Precomputed {n} bars")

    def calculate_position_size(self, current_capital: float, price: float) -> float:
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
        if atr is not None and atr > 0 and not np.isnan(atr):
            tp_distance = atr * self.tp_atr_mult
            tp_pct = tp_distance / price
            if tp_pct < self.min_tp_pct:
                tp_distance = price * self.min_tp_pct
            return round(price + tp_distance, 2) if signal == 'long' else round(price - tp_distance, 2)
        return round(price * 1.015, 2) if signal == 'long' else round(price * 0.985, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        if atr is not None and atr > 0 and not np.isnan(atr):
            sl_distance = atr * self.sl_atr_mult
            sl_pct = sl_distance / price
            if sl_pct < self.min_sl_pct:
                sl_distance = price * self.min_sl_pct
            return round(price - sl_distance, 2) if signal == 'long' else round(price + sl_distance, 2)
        return round(price * 0.995, 2) if signal == 'long' else round(price * 1.005, 2)

    def on_position_closed(self, pnl: float = None):
        self.has_open_position = False
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — VP breakout from VAH/VAL"""
        if self.vah_series is None or self.val_series is None:
            return None
        if kline_index >= len(self.vah_series):
            return None

        current_vah = self.vah_series[kline_index]
        current_val = self.val_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        # Skip warmup bars (NaN VAH/VAL)
        if pd.isna(current_vah) or pd.isna(current_val):
            self.price_previous = price
            return None

        if self.has_open_position:
            self.price_previous = price
            self.vah_previous = current_vah
            self.val_previous = current_val
            return None

        # Need all previous values to compare
        if self.price_previous is None or self.vah_previous is None or self.val_previous is None:
            self.price_previous = price
            self.vah_previous = current_vah
            self.val_previous = current_val
            return None

        signal = None

        # Breakout above VAH → LONG
        if self.price_previous <= self.vah_previous and price > current_vah:
            signal = 'long'
        # Breakout below VAL → SHORT
        elif self.price_previous >= self.val_previous and price < current_val:
            signal = 'short'

        self.price_previous = price
        self.vah_previous = current_vah
        self.val_previous = current_val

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
# All trades: 797
# Win: 200 (25.09%)
# Loss: 597 (74.91%)
# Total profit from win trades: $13846.74
# Total loss from loss trades: $15486.25
# Total PnL: $-1639.52
# Average profit per trade: $69.23
# Average loss per trade: $25.94
# Profit/loss ratio: 2.67
#
# 📋 FIRST 5 TRADES:
#   long: entry $87934.79, exit $89235.97, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89118.81, exit $88655.48, PnL: $-32.63 (-0.54%), reason: stop_loss
#   short: entry $88725.23, exit $89186.69, PnL: $-27.11 (-0.54%), reason: stop_loss
#   long: entry $89992.60, exit $89524.73, PnL: $-27.03 (-0.54%), reason: stop_loss
#   long: entry $90013.70, exit $89545.72, PnL: $-26.96 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64332.23, exit $65284.16, PnL: $60.00 (1.46%), reason: take_profit
#   long: entry $65064.71, exit $64726.44, PnL: $-26.83 (-0.54%), reason: stop_loss
#   short: entry $64641.24, exit $63684.35, PnL: $60.27 (1.46%), reason: take_profit
#   short: entry $63823.42, exit $62878.64, PnL: $72.85 (1.46%), reason: take_profit
#   short: entry $62506.75, exit $62831.84, PnL: $-27.18 (-0.54%), reason: stop_loss
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 383
# Win Rate: 23.76%
# Profit Factor: 0.84
# Sharpe Ratio: -1.48
# Calmar Ratio: -0.54
# Omega Ratio: 0.84
# 📈 Total long return: -1234.81
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 414
# Win Rate: 26.33%
# Profit Factor: 0.95
# Sharpe Ratio: -0.32
# Calmar Ratio: -0.18
# Omega Ratio: 0.97
# 📈 Total short return: -404.71
#
#
# 📊 Total statistic:
# Total trades: 797 (383 longs + 414 shorts)
# Sharpe Ratio: -1.24
# Calmar Ratio: -0.36
# Omega Ratio: 0.91
# Max Drawdown: -2383.16 (-22.95%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,360.48
# Total return: -16.40%