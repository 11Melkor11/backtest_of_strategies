import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class FOSCStrategy:
    """FOSC (Forecast Oscillator) strategy using TA-Lib

    FOSC = 100 * (close - TSF[t-1]) / close.
    - FOSC > 0 → price above forecast → LONG
    - FOSC < 0 → price below forecast → SHORT

    Signal: zero-line crossover filtered by EMA200.
    """

    def __init__(self,
                 timeperiod: int = 5,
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
        self.fosc_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.fosc_previous = None
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute FOSC + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        # FOSC
        fosc_result = talib.FOSC(close, timeperiod=self.timeperiod)

        if fosc_result is not None:
            self.fosc_series = fosc_result
            valid = int(np.sum(~np.isnan(self.fosc_series)))
            print(f"  ✅ FOSC({self.timeperiod}): {valid} valid values")

            valid_fosc = self.fosc_series[~np.isnan(self.fosc_series)]
            if len(valid_fosc) > 0:
                print(f"📊 FOSC stats: min={valid_fosc.min():.4f}, max={valid_fosc.max():.4f}, "
                      f"mean={valid_fosc.mean():.4f}, std={valid_fosc.std():.4f}")
        else:
            print("  ❌ FOSC calculation failed")
            self.fosc_series = np.full(len(data), np.nan)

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
        """Generate signal — FOSC zero-line crossover"""
        if self.fosc_series is None:
            return None
        if kline_index >= len(self.fosc_series):
            return None

        current_fosc = self.fosc_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_fosc):
            return None

        if self.has_open_position:
            self.fosc_previous = current_fosc
            return None

        if self.fosc_previous is None:
            self.fosc_previous = current_fosc
            return None

        signal = None

        # Zero-line crossover
        if self.fosc_previous <= 0 and current_fosc > 0:
            signal = 'long'
        elif self.fosc_previous >= 0 and current_fosc < 0:
            signal = 'short'

        self.fosc_previous = current_fosc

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
# All trades: 1341
# Win: 322 (24.01%)
# Loss: 1019 (75.99%)
# Total profit from win trades: $20517.74
# Total loss from loss trades: $24087.79
# Total PnL: $-3570.05
# Average profit per trade: $63.72
# Average loss per trade: $23.64
# Profit/loss ratio: 2.70
#
# 📋 FIRST 5 TRADES:
#   short: entry $87655.93, exit $88111.83, PnL: $-27.00 (-0.54%), reason: stop_loss
#   long: entry $88152.01, exit $89456.40, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89574.56, exit $89108.86, PnL: $-32.54 (-0.54%), reason: stop_loss
#   short: entry $88978.70, exit $89441.48, PnL: $-27.04 (-0.54%), reason: stop_loss
#   long: entry $89670.87, exit $89204.67, PnL: $-26.96 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64860.49, exit $64523.28, PnL: $-17.21 (-0.54%), reason: stop_loss
#   short: entry $64509.05, exit $63554.12, PnL: $46.41 (1.46%), reason: take_profit
#   short: entry $63534.45, exit $62593.95, PnL: $56.10 (1.46%), reason: take_profit
#   short: entry $62607.34, exit $62932.96, PnL: $-20.93 (-0.54%), reason: stop_loss
#   long: entry $62998.50, exit $62851.51, PnL: $-8.15 (-0.25%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 640
# Win Rate: 22.34%
# Profit Factor: 0.77
# Sharpe Ratio: -2.79
# Calmar Ratio: -0.72
# Omega Ratio: 0.78
# 📈 Total long return: -2641.97
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 701
# Win Rate: 25.53%
# Profit Factor: 0.93
# Sharpe Ratio: -0.90
# Calmar Ratio: -0.25
# Omega Ratio: 0.93
# 📈 Total short return: -928.08
#
#
# 📊 Total statistic:
# Total trades: 1341 (640 longs + 701 shorts)
# Sharpe Ratio: -2.54
# Calmar Ratio: -0.48
# Omega Ratio: 0.85
# Max Drawdown: -3694.81 (-36.76%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $6,429.95
# Total return: -35.70%