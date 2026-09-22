import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class VWAPStrategy:
    """VWAP (Volume Weighted Average Price) strategy

    VWAP resets each day. Calculated manually since Python TA-Lib has no VWAP.

    Signal logic (mean-reversion + trend filter):
    - Price significantly below daily VWAP -> LONG (discount)
    - Price significantly above daily VWAP -> SHORT (premium)
    - Trend filter via EMA(200) on close to avoid fighting strong trends
    """

    def __init__(self,
                 vwap_deviation_threshold: float = 0.005,  # 0.5% from VWAP
                 use_trend_filter: bool = True,
                 trend_ema_period: int = 200,
                 atr_period: int = 14,
                 sl_atr_mult: float = 1.2,
                 tp_atr_mult: float = 2.0,
                 min_sl_pct: float = 0.003,
                 min_tp_pct: float = 0.006,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.60,
                 max_capital_multiple: float = 2.0,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True,
                 initial_capital: float = 10000):
        """Strategy initialization"""
        self.vwap_deviation_threshold = vwap_deviation_threshold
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
        self.vwap_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

        # Debug
        self.signals_generated = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute VWAP (manual) + ATR + EMA (TA-Lib)"""
        print("Precomputing indicators...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        volume = data['volume'].values.astype(np.float64)
        timestamps = pd.to_datetime(data['timestamp'])

        # ============ VWAP - manual calculation, resets daily ============
        typical_price = (high + low + close) / 3.0
        tpv = typical_price * volume

        # Group by date for daily reset
        dates = timestamps.dt.date
        df_vwap = pd.DataFrame({
            'tpv': tpv,
            'volume': volume,
            'date': dates
        })

        # Cumulative within each day
        df_vwap['cum_tpv'] = df_vwap.groupby('date')['tpv'].cumsum()
        df_vwap['cum_vol'] = df_vwap.groupby('date')['volume'].cumsum()
        vwap = np.where(df_vwap['cum_vol'] > 0,
                        df_vwap['cum_tpv'] / df_vwap['cum_vol'],
                        np.nan)
        self.vwap_series = vwap
        # ==================================================================

        valid = int(np.sum(~np.isnan(self.vwap_series)))
        print(f"  VWAP: {valid} valid values")
        valid_vwap = self.vwap_series[~np.isnan(self.vwap_series)]
        if len(valid_vwap) > 0:
            print(f"VWAP stats: min={valid_vwap.min():.2f}, max={valid_vwap.max():.2f}, "
                  f"mean={valid_vwap.mean():.2f}")

        # ATR - TA-Lib
        atr_result = talib.ATR(high, low, close, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA - TA-Lib
        if self.use_trend_filter:
            ema_result = talib.EMA(close, timeperiod=self.trend_ema_period)
            self.trend_ema_series = ema_result if ema_result is not None else np.full(len(data), np.nan)

        print(f"Precomputed {len(data)} bars")
        print(f"Params: dev_thr={self.vwap_deviation_threshold}, trend_filter={self.use_trend_filter}"
              f"(EMA{self.trend_ema_period})")

    def calculate_position_size(self, current_capital: float, price: float) -> float:
        """Calculate position size with anti-martingale scaling"""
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
        """Calculate take-profit level based on ATR"""
        if atr is not None and atr > 0 and not np.isnan(atr):
            tp_distance = atr * self.tp_atr_mult
            tp_pct = tp_distance / price
            if tp_pct < self.min_tp_pct:
                tp_distance = price * self.min_tp_pct
            return round(price + tp_distance, 2) if signal == 'long' else round(price - tp_distance, 2)
        return round(price * 1.006, 2) if signal == 'long' else round(price * 0.994, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        """Calculate stop-loss level based on ATR"""
        if atr is not None and atr > 0 and not np.isnan(atr):
            sl_distance = atr * self.sl_atr_mult
            sl_pct = sl_distance / price
            if sl_pct < self.min_sl_pct:
                sl_distance = price * self.min_sl_pct
            return round(price - sl_distance, 2) if signal == 'long' else round(price + sl_distance, 2)
        return round(price * 0.997, 2) if signal == 'long' else round(price * 1.003, 2)

    def on_position_closed(self, pnl: float = None):
        """Callback when position is closed by backtest engine"""
        self.has_open_position = False
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal - price deviation from VWAP"""
        if self.vwap_series is None or kline_index >= len(self.vwap_series):
            return None

        current_vwap = self.vwap_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if np.isnan(current_vwap) or current_vwap <= 0:
            return None

        if self.has_open_position:
            return None

        # Deviation from VWAP
        deviation = (price - current_vwap) / current_vwap

        signal = None

        # ============ VWAP mean-reversion signal ============
        # Price significantly below VWAP -> discount -> LONG
        # Price significantly above VWAP -> premium  -> SHORT
        if deviation <= -self.vwap_deviation_threshold:
            signal = 'long'
        elif deviation >= self.vwap_deviation_threshold:
            signal = 'short'
        # ====================================================

        if signal is None:
            return None

        # Trend filter confirmation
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
        self.signals_generated += 1
        return position



# 🔍 TRADES DEBUG:
# All trades: 504
# Win: 164 (32.54%)
# Loss: 340 (67.46%)
# Total profit from win trades: $4392.80
# Total loss from loss trades: $5783.61
# Total PnL: $-1390.81
# Average profit per trade: $26.79
# Average loss per trade: $17.01
# Profit/loss ratio: 1.57
#
# 📋 FIRST 5 TRADES:
#   short: entry $90092.89, exit $89570.25, PnL: $28.01 (0.56%), reason: take_profit
#   short: entry $89979.30, exit $90267.29, PnL: $-20.46 (-0.34%), reason: stop_loss
#   short: entry $90003.90, exit $90291.97, PnL: $-17.02 (-0.34%), reason: stop_loss
#   short: entry $93359.16, exit $93657.97, PnL: $-16.99 (-0.34%), reason: stop_loss
#   short: entry $94110.59, exit $93564.64, PnL: $27.93 (0.56%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   short: entry $64675.83, exit $64882.84, PnL: $-17.70 (-0.34%), reason: stop_loss
#   short: entry $64756.62, exit $64963.89, PnL: $-14.72 (-0.34%), reason: stop_loss
#   long: entry $63843.38, exit $63639.13, PnL: $-14.69 (-0.34%), reason: stop_loss
#   long: entry $63774.98, exit $63570.93, PnL: $-14.67 (-0.34%), reason: stop_loss
#   long: entry $62903.59, exit $62851.51, PnL: $-4.43 (-0.10%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 267
# Win Rate: 29.96%
# Profit Factor: 0.69
# Sharpe Ratio: -2.86
# Calmar Ratio: -0.62
# Omega Ratio: 0.70
# 📈 Total long return: -980.75
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 237
# Win Rate: 35.44%
# Profit Factor: 0.84
# Sharpe Ratio: -1.00
# Calmar Ratio: -0.26
# Omega Ratio: 0.87
# 📈 Total short return: -410.06
#
#
# 📊 Total statistic:
# Total trades: 504 (267 longs + 237 shorts)
# Sharpe Ratio: -2.73
# Calmar Ratio: -0.44
# Omega Ratio: 0.78
# Max Drawdown: -1570.64 (-15.65%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,609.19
# Total return: -13.91%