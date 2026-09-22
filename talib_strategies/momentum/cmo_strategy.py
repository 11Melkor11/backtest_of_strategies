import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict
from collections import deque


class CMOStrategy:
    """CMO (Chande Momentum Oscillator) strategy using TA-Lib

    CMO = 100 * (gains - losses) / (gains + losses), range -100..+100.
    - CMO <= rolling p5 → extreme oversold → LONG
    - CMO >= rolling p95 → extreme overbought → SHORT

    Uses percentile-based thresholds for universal adaptation.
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

        # Precomputed arrays
        self.cmo_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling CMO history
        self.cmo_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute CMO + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        # CMO
        cmo_result = talib.CMO(close, timeperiod=self.timeperiod)

        if cmo_result is not None:
            self.cmo_series = cmo_result
            valid = int(np.sum(~np.isnan(self.cmo_series)))
            print(f"  ✅ CMO({self.timeperiod}): {valid} valid values")

            valid_cmo = self.cmo_series[~np.isnan(self.cmo_series)]
            if len(valid_cmo) > 0:
                print(f"📊 CMO stats: min={valid_cmo.min():.2f}, max={valid_cmo.max():.2f}, "
                      f"mean={valid_cmo.mean():.2f}, std={valid_cmo.std():.2f}")
        else:
            print("  ❌ CMO calculation failed")
            self.cmo_series = np.full(len(data), np.nan)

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
        """Generate signal — percentile-based CMO"""
        if self.cmo_series is None:
            return None
        if kline_index >= len(self.cmo_series):
            return None

        current_cmo = self.cmo_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_cmo):
            return None

        # Add to rolling history
        self.cmo_history.append(current_cmo)

        if self.has_open_position:
            return None

        if len(self.cmo_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        cmo_array = np.array(self.cmo_history)
        buy_threshold = float(np.percentile(cmo_array, self.buy_percentile))
        sell_threshold = float(np.percentile(cmo_array, self.sell_percentile))

        signal = None

        # Mean-reversion:
        # CMO <= p5 → extreme oversold → LONG
        # CMO >= p95 → extreme overbought → SHORT
        if current_cmo <= buy_threshold:
            signal = 'long'
        elif current_cmo >= sell_threshold:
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