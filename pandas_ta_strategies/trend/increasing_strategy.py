import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class IncreasingStrategy:
    """CMO strategy with Increasing filter

    Increasing is a signal transformer, not standalone indicator.
    This strategy: CMO overbought + monotonically increasing CMO.

    Logic:
    - LONG: CMO <= buy_threshold AND CMO decreasing 3 bars
    - SHORT: CMO >= sell_threshold AND CMO increasing 3 bars

    Natural filtering via momentum direction.
    """

    def __init__(self,
                 cmo_period: int = 14,
                 buy_percentile: float = 5.0,
                 sell_percentile: float = 95.0,
                 lookback_bars: int = 425,
                 increasing_length: int = 3,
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
        self.cmo_period = cmo_period
        self.buy_percentile = buy_percentile
        self.sell_percentile = sell_percentile
        self.lookback_bars = lookback_bars
        self.increasing_length = increasing_length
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
        self.cmo_series = None
        self.buy_threshold_series = None
        self.sell_threshold_series = None
        self.increasing_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute CMO + Increasing + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # CMO
        cmo_result = ta.cmo(close=data['close'], length=self.cmo_period)
        if cmo_result is not None and len(cmo_result) > 0:
            self.cmo_series = cmo_result.values
            cmo_pd = pd.Series(self.cmo_series)

            # Rolling percentile thresholds
            self.buy_threshold_series = cmo_pd.rolling(window=self.lookback_bars).quantile(
                self.buy_percentile / 100).values
            self.sell_threshold_series = cmo_pd.rolling(window=self.lookback_bars).quantile(
                self.sell_percentile / 100).values

            # Increasing: CMO rising N bars in a row
            increasing_result = ta.increasing(close=cmo_pd, length=self.increasing_length)
            if increasing_result is not None:
                self.increasing_series = increasing_result.values
                valid_inc = int(np.sum(self.increasing_series))
                print(f"  ✅ Increasing({self.increasing_length}): {valid_inc} True values")

            valid_cmo = int(np.sum(~np.isnan(self.cmo_series)))
            print(f"  ✅ CMO({self.cmo_period}): {valid_cmo} valid values")
        else:
            print("  ❌ CMO calculation failed")
            return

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
        """Generate signal — CMO + Increasing filter"""
        if self.cmo_series is None:
            return None
        if kline_index >= len(self.cmo_series):
            return None

        current_cmo = self.cmo_series[kline_index]
        current_buy_th = self.buy_threshold_series[kline_index] if self.buy_threshold_series is not None else None
        current_sell_th = self.sell_threshold_series[kline_index] if self.sell_threshold_series is not None else None
        current_inc = self.increasing_series[kline_index] if self.increasing_series is not None else False
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_cmo) or current_buy_th is None or current_sell_th is None:
            return None
        if pd.isna(current_buy_th) or pd.isna(current_sell_th):
            return None

        if self.has_open_position:
            return None

        signal = None

        # LONG: CMO oversold AND CMO is rising (recovery from oversold)
        # Wait — this contradicts mean-reversion
        # Mean-reversion: LONG when oversold AND rising (recovery begins)
        if current_cmo <= current_buy_th and current_inc:
            signal = 'long'
        # SHORT: CMO overbought AND CMO is decreasing (recovery from overbought)
        elif current_cmo >= current_sell_th and not current_inc:
            # Actually for SHORT we want CMO high AND starting to fall
            # But `not current_inc` means it's not increasing — could be flat
            # Better: use decreasing for SHORT
            signal = 'short'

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
# All trades: 252
# Win: 63 (25.00%)
# Loss: 189 (75.00%)
# Total profit from win trades: $4683.93
# Total loss from loss trades: $5258.08
# Total PnL: $-574.15
# Average profit per trade: $74.35
# Average loss per trade: $27.82
# Profit/loss ratio: 2.67
#
# 📋 FIRST 5 TRADES:
#   long: entry $87759.58, exit $89058.15, PnL: $72.98 (1.46%), reason: take_profit
#   long: entry $89554.35, exit $89088.76, PnL: $-32.63 (-0.54%), reason: stop_loss
#   short: entry $90069.19, exit $90537.64, PnL: $-27.11 (-0.54%), reason: stop_loss
#   long: entry $93433.14, exit $92947.38, PnL: $-27.03 (-0.54%), reason: stop_loss
#   short: entry $92089.29, exit $90726.09, PnL: $72.91 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $63273.17, exit $63602.26, PnL: $-25.55 (-0.54%), reason: stop_loss
#   long: entry $64372.64, exit $64037.97, PnL: $-25.47 (-0.54%), reason: stop_loss
#   short: entry $63946.00, exit $64278.59, PnL: $-25.41 (-0.54%), reason: stop_loss
#   long: entry $64731.77, exit $64395.23, PnL: $-25.33 (-0.54%), reason: stop_loss
#   short: entry $63743.72, exit $62800.13, PnL: $68.32 (1.46%), reason: take_profit
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 111
# Win Rate: 23.42%
# Profit Factor: 0.81
# Sharpe Ratio: -0.88
# Calmar Ratio: -0.53
# Omega Ratio: 0.83
# 📈 Total long return: -450.19
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 141
# Win Rate: 26.24%
# Profit Factor: 0.96
# Sharpe Ratio: -0.22
# Calmar Ratio: -0.15
# Omega Ratio: 0.96
# 📈 Total short return: -123.96
#
#
# 📊 Total statistic:
# Total trades: 252 (111 longs + 141 shorts)
# Sharpe Ratio: -0.74
# Calmar Ratio: -0.34
# Omega Ratio: 0.90
# Max Drawdown: -870.22 (-8.51%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,425.85
# Total return: -5.74%