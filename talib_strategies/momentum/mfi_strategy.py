import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict
from collections import deque


class MFIStrategy:
    """MFI (Money Flow Index) strategy using TA-Lib

    MFI = RSI weighted by volume — money flow oscillator (0-100).
    - MFI <= rolling p5 → extreme oversold → LONG
    - MFI >= rolling p95 → extreme overbought → SHORT
    """

    def __init__(self,
                 timeperiod: int = 14,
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
        self.timeperiod = timeperiod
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

        self.mfi_series = None
        self.trend_ema_series = None
        self.atr_series = None

        self.mfi_history = deque(maxlen=lookback_bars)

        self.has_open_position = False
        self.current_capital = None

        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute MFI + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)
        volume = data['volume'].values.astype(np.float64)

        # MFI
        mfi_result = talib.MFI(high, low, close, volume, timeperiod=self.timeperiod)

        if mfi_result is not None:
            self.mfi_series = mfi_result
            valid = int(np.sum(~np.isnan(self.mfi_series)))
            print(f"  ✅ MFI({self.timeperiod}): {valid} valid values")

            valid_mfi = self.mfi_series[~np.isnan(self.mfi_series)]
            if len(valid_mfi) > 0:
                print(f"📊 MFI stats: min={valid_mfi.min():.2f}, max={valid_mfi.max():.2f}, "
                      f"mean={valid_mfi.mean():.2f}, std={valid_mfi.std():.2f}")
        else:
            print("  ❌ MFI calculation failed")
            self.mfi_series = np.full(len(data), np.nan)

        # ATR
        atr_result = talib.ATR(high, low, close, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA
        if self.use_trend_filter:
            ema_result = talib.EMA(close, timeperiod=self.trend_ema_period)
            self.trend_ema_series = ema_result if ema_result is not None else np.full(len(data), np.nan)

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
        """Generate signal — percentile-based MFI"""
        if self.mfi_series is None:
            return None
        if kline_index >= len(self.mfi_series):
            return None

        current_mfi = self.mfi_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_mfi):
            return None

        self.mfi_history.append(current_mfi)

        if self.has_open_position:
            return None

        if len(self.mfi_history) < self.lookback_bars:
            return None

        mfi_array = np.array(self.mfi_history)
        buy_threshold = float(np.percentile(mfi_array, self.buy_percentile))
        sell_threshold = float(np.percentile(mfi_array, self.sell_percentile))

        signal = None
        if current_mfi <= buy_threshold:
            signal = 'long'
        elif current_mfi >= sell_threshold:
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
# All trades: 720
# Win: 199 (27.64%)
# Loss: 521 (72.36%)
# Total profit from win trades: $16408.87
# Total loss from loss trades: $15973.61
# Total PnL: $435.27
# Average profit per trade: $82.46
# Average loss per trade: $30.66
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   long: entry $87685.17, exit $88982.65, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $88766.88, exit $90080.36, PnL: $88.22 (1.46%), reason: take_profit
#   long: entry $90051.90, exit $89583.73, PnL: $-32.92 (-0.54%), reason: stop_loss
#   short: entry $89698.83, exit $90165.36, PnL: $-27.35 (-0.54%), reason: stop_loss
#   long: entry $90061.91, exit $91394.55, PnL: $73.72 (1.46%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $64214.32, exit $65164.50, PnL: $75.67 (1.46%), reason: take_profit
#   long: entry $64906.49, exit $64569.04, PnL: $-33.83 (-0.54%), reason: stop_loss
#   short: entry $64366.86, exit $63414.04, PnL: $76.01 (1.46%), reason: take_profit
#   short: entry $62691.33, exit $63017.39, PnL: $-33.98 (-0.54%), reason: stop_loss
#   long: entry $63041.10, exit $62851.51, PnL: $-16.76 (-0.32%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 348
# Win Rate: 26.72%
# Profit Factor: 0.98
# Sharpe Ratio: -0.10
# Calmar Ratio: -0.16
# Omega Ratio: 0.99
# 📈 Total long return: -162.36
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 372
# Win Rate: 28.49%
# Profit Factor: 1.07
# Sharpe Ratio: 0.62
# Calmar Ratio: 0.60
# Omega Ratio: 1.08
# 📈 Total short return: 597.62
#
#
# 📊 Total statistic:
# Total trades: 720 (348 longs + 372 shorts)
# Sharpe Ratio: 0.38
# Calmar Ratio: 0.22
# Omega Ratio: 1.03
# Max Drawdown: -1135.88 (-9.87%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,435.27
# Total return: 4.35%