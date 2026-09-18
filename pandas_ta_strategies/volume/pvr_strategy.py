import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class PVRStrategy:
    """PVR strategy — percentile-based Price Volume Rank

    PVR = (Δclose/close) × volume — volume-confirmed price change.
    - PVR <= p5 → extreme negative → LONG (mean reversion)
    - PVR >= p95 → extreme positive → SHORT (mean reversion)

    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 buy_percentile: float = 5.0,
                 sell_percentile: float = 95.0,
                 lookback_bars: int = 425,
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
        self.buy_percentile = buy_percentile
        self.sell_percentile = sell_percentile
        self.lookback_bars = lookback_bars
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

        self.pvr_series = None
        self.trend_ema_series = None
        self.atr_series = None

        self.pvr_history = deque(maxlen=lookback_bars)

        self.has_open_position = False
        self.current_capital = None

        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute PVR + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        pvr_result = ta.pvr(
            close=data['close'],
            volume=data['volume']
        )

        if pvr_result is not None and len(pvr_result) > 0:
            # Handle both Series and DataFrame
            if hasattr(pvr_result, 'columns'):
                cols = pvr_result.columns.tolist()
                print(f"  📋 PVR columns: {cols}")
                self.pvr_series = pvr_result.iloc[:, 0].values
            else:
                self.pvr_series = pvr_result.values

            valid = int(np.sum(~np.isnan(self.pvr_series)))
            print(f"  ✅ PVR: {valid} valid values")

            valid_pvr = self.pvr_series[~np.isnan(self.pvr_series)]
            if len(valid_pvr) > 0:
                print(f"📊 PVR stats: min={valid_pvr.min():.2e}, max={valid_pvr.max():.2e}, "
                      f"mean={valid_pvr.mean():.2e}, std={valid_pvr.std():.2e}")
        else:
            print("  ❌ PVR calculation failed")
            self.pvr_series = np.full(len(data), np.nan)

        atr_result = ta.atr(high=data['high'], low=data['low'], close=data['close'],
                            length=self.atr_period)
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        if self.use_trend_filter:
            ema_result = ta.ema(close=data['close'], length=self.trend_ema_period)
            self.trend_ema_series = ema_result.values if ema_result is not None else np.full(len(data), np.nan)

        print(f"✅ Precomputed {len(data)} bars")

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
        if self.pvr_series is None:
            return None
        if kline_index >= len(self.pvr_series):
            return None

        current_pvr = self.pvr_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_pvr):
            return None

        self.pvr_history.append(current_pvr)

        if self.has_open_position:
            return None

        if len(self.pvr_history) < self.lookback_bars:
            return None

        pvr_array = np.array(self.pvr_history)
        buy_threshold = float(np.percentile(pvr_array, self.buy_percentile))
        sell_threshold = float(np.percentile(pvr_array, self.sell_percentile))

        signal = None
        if current_pvr <= buy_threshold:
            signal = 'long'
        elif current_pvr >= sell_threshold:
            signal = 'short'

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
        return position


# 🔍 TRADES DEBUG:
# All trades: 1307
# Win: 333 (25.48%)
# Loss: 974 (74.52%)
# Total profit from win trades: $23745.04
# Total loss from loss trades: $25740.67
# Total PnL: $-1995.63
# Average profit per trade: $71.31
# Average loss per trade: $26.43
# Profit/loss ratio: 2.70
#
# 📋 FIRST 5 TRADES:
#   short: entry $87612.04, exit $88067.71, PnL: $-27.00 (-0.54%), reason: stop_loss
#   long: entry $88152.01, exit $89456.40, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89496.25, exit $89030.96, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $88716.03, exit $89177.44, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $89339.03, exit $88874.56, PnL: $-26.96 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64929.09, exit $64591.53, PnL: $-21.41 (-0.54%), reason: stop_loss
#   short: entry $64555.44, exit $63599.83, PnL: $57.75 (1.46%), reason: take_profit
#   short: entry $63620.74, exit $62678.96, PnL: $69.81 (1.46%), reason: take_profit
#   short: entry $62607.74, exit $62933.36, PnL: $-26.05 (-0.54%), reason: stop_loss
#   long: entry $62950.49, exit $62851.51, PnL: $-7.10 (-0.18%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 622
# Win Rate: 23.95%
# Profit Factor: 0.85
# Sharpe Ratio: -1.75
# Calmar Ratio: -0.79
# Omega Ratio: 0.85
# 📈 Total long return: -1844.16
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 685
# Win Rate: 26.86%
# Profit Factor: 0.99
# Sharpe Ratio: -0.10
# Calmar Ratio: -0.06
# Omega Ratio: 0.99
# 📈 Total short return: -151.48
#
#
# 📊 Total statistic:
# Total trades: 1307 (622 longs + 685 shorts)
# Sharpe Ratio: -1.26
# Calmar Ratio: -0.43
# Omega Ratio: 0.92
# Max Drawdown: -2368.05 (-23.33%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,004.37
# Total return: -19.96%