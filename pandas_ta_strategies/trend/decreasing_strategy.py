import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class DecreasingStrategy:
    """CMO strategy with Decreasing filter

    Decreasing is a signal transformer, not standalone indicator.
    This strategy: CMO oversold + monotonically decreasing CMO.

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
                 decreasing_length: int = 3,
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
        self.decreasing_length = decreasing_length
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
        self.decreasing_series = None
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
        """Precompute CMO + Decreasing + ATR + EMA vectorized"""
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

            # Decreasing: CMO falling N bars in a row
            decreasing_result = ta.decreasing(close=cmo_pd, length=self.decreasing_length)
            if decreasing_result is not None:
                self.decreasing_series = decreasing_result.values
                valid_dec = int(np.sum(self.decreasing_series))
                print(f"  ✅ Decreasing({self.decreasing_length}): {valid_dec} True values")

            # Increasing: CMO rising N bars in a row
            increasing_result = ta.increasing(close=cmo_pd, length=self.decreasing_length)
            if increasing_result is not None:
                self.increasing_series = increasing_result.values
                valid_inc = int(np.sum(self.increasing_series))
                print(f"  ✅ Increasing({self.decreasing_length}): {valid_inc} True values")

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
        """Generate signal — CMO + Decreasing filter"""
        if self.cmo_series is None:
            return None
        if kline_index >= len(self.cmo_series):
            return None

        current_cmo = self.cmo_series[kline_index]
        current_buy_th = self.buy_threshold_series[kline_index] if self.buy_threshold_series is not None else None
        current_sell_th = self.sell_threshold_series[kline_index] if self.sell_threshold_series is not None else None
        current_dec = self.decreasing_series[kline_index] if self.decreasing_series is not None else False
        current_inc = self.increasing_series[kline_index] if self.increasing_series is not None else False
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_cmo) or current_buy_th is None or current_sell_th is None:
            return None
        if pd.isna(current_buy_th) or pd.isna(current_sell_th):
            return None

        if self.has_open_position:
            return None

        signal = None

        # LONG: CMO oversold AND CMO is falling (decreasing)
        if current_cmo <= current_buy_th and current_dec:
            signal = 'long'
        # SHORT: CMO overbought AND CMO is rising (increasing)
        elif current_cmo >= current_sell_th and current_inc:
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
# All trades: 546
# Win: 150 (27.47%)
# Loss: 396 (72.53%)
# Total profit from win trades: $12127.89
# Total loss from loss trades: $11913.10
# Total PnL: $214.79
# Average profit per trade: $80.85
# Average loss per trade: $30.08
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   long: entry $87769.48, exit $89068.20, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89568.86, exit $89103.19, PnL: $-32.63 (-0.54%), reason: stop_loss
#   long: entry $90049.10, exit $89580.94, PnL: $-27.10 (-0.54%), reason: stop_loss
#   short: entry $89622.44, exit $90088.57, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $90030.00, exit $91362.18, PnL: $72.88 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $63355.26, exit $63684.78, PnL: $-27.70 (-0.54%), reason: stop_loss
#   long: entry $63784.38, exit $63452.76, PnL: $-27.61 (-0.54%), reason: stop_loss
#   long: entry $64553.85, exit $64218.24, PnL: $-27.54 (-0.54%), reason: stop_loss
#   short: entry $63733.43, exit $62789.98, PnL: $74.28 (1.46%), reason: take_profit
#   short: entry $62843.62, exit $63170.47, PnL: $-33.21 (-0.54%), reason: stop_loss
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 268
# Win Rate: 27.24%
# Profit Factor: 1.01
# Sharpe Ratio: 0.09
# Calmar Ratio: 0.07
# Omega Ratio: 1.01
# 📈 Total long return: 69.28
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 278
# Win Rate: 27.70%
# Profit Factor: 1.02
# Sharpe Ratio: 0.26
# Calmar Ratio: 0.14
# Omega Ratio: 1.04
# 📈 Total short return: 145.50
#
#
# 📊 Total statistic:
# Total trades: 546 (268 longs + 278 shorts)
# Sharpe Ratio: 0.25
# Calmar Ratio: 0.11
# Omega Ratio: 1.02
# Max Drawdown: -1138.81 (-10.17%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,214.79
# Total return: 2.15%