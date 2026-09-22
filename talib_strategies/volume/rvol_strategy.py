import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict
from collections import deque


class RVOLStrategy:
    """RVOL (Relative Volume) strategy

    RVOL = Volume / SMA(Volume, N) - normalized relative volume.
    RVOL > 1 means volume above average, RVOL < 1 means below average.
    TA-Lib does NOT have RVOL function, calculated manually via rolling mean + shift(1).

    Signal logic (mean-reversion on volume spike):
    - RVOL >= high_threshold + price above EMA -> potential top -> SHORT
    - RVOL >= high_threshold + price below EMA -> potential bottom -> LONG
    """

    def __init__(self,
                 rvol_period: int = 20,
                 high_threshold: float = 5.0,
                 low_threshold: float = 0.5,
                 lookback_bars: int = 240,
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
        self.rvol_period = rvol_period
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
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
        self.rvol_series = None
        self.trend_ema_series = None
        self.atr_series = None
        self.close_series = None

        # Rolling RVOL history
        self.rvol_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

        # Debug counters
        self.signals_generated = 0
        self.signals_blocked_by_history = 0
        self.signals_blocked_by_trend = 0
        self.signals_blocked_by_position = 0
        self.bars_processed = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute RVOL + ATR + EMA"""
        print("Precomputing indicators...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        volume = data['volume'].values.astype(np.float64)

        self.close_series = close

        # ============ RVOL - manual calculation (TA-Lib has no RVOL) ============
        vol_series = pd.Series(volume)
        avg_vol = vol_series.rolling(window=self.rvol_period).mean().shift(1).values
        rvol = np.where(avg_vol > 0, volume / avg_vol, np.nan)
        self.rvol_series = rvol
        # =========================================================================

        valid = int(np.sum(~np.isnan(self.rvol_series)))
        print(f"  RVOL({self.rvol_period}): {valid} valid values")
        valid_rvol = self.rvol_series[~np.isnan(self.rvol_series)]
        if len(valid_rvol) > 0:
            print(f"RVOL stats: min={valid_rvol.min():.2f}, max={valid_rvol.max():.2f}, "
                  f"mean={valid_rvol.mean():.2f}, std={valid_rvol.std():.2f}")

        # ATR - TA-Lib
        atr_result = talib.ATR(high, low, close, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA - TA-Lib
        if self.use_trend_filter:
            ema_result = talib.EMA(close, timeperiod=self.trend_ema_period)
            self.trend_ema_series = ema_result if ema_result is not None else np.full(len(data), np.nan)

        print(f"Precomputed {len(data)} bars")
        print(f"Params: rvol_period={self.rvol_period}, high_thr={self.high_threshold}, "
              f"low_thr={self.low_threshold}, lookback={self.lookback_bars}, "
              f"trend_filter={self.use_trend_filter}(EMA{self.trend_ema_period})")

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
        """Generate signal - RVOL spike + trend direction"""
        if self.rvol_series is None or kline_index >= len(self.rvol_series):
            return None

        self.bars_processed += 1

        current_rvol = self.rvol_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if np.isnan(current_rvol):
            return None

        self.rvol_history.append(current_rvol)

        if self.has_open_position:
            self.signals_blocked_by_position += 1
            return None

        if len(self.rvol_history) < self.lookback_bars:
            self.signals_blocked_by_history += 1
            return None

        signal = None

        # ============ RVOL signal logic ============
        # Spike + reversal direction
        if current_rvol >= self.high_threshold:
            if self.use_trend_filter and self.trend_ema_series is not None:
                current_ema = self.trend_ema_series[kline_index]
                if not np.isnan(current_ema):
                    # Price above EMA + spike -> overbought -> SHORT (mean-reversion)
                    # Price below EMA + spike -> oversold  -> LONG  (mean-reversion)
                    if price > current_ema:
                        signal = 'short'
                    else:
                        signal = 'long'
            else:
                lookback_idx = max(0, kline_index - 10)
                if self.close_series[kline_index] > self.close_series[lookback_idx]:
                    signal = 'short'
                else:
                    signal = 'long'
        # ============================================

        if signal is None:
            return None

        # NOTE: no additional trend filter here - it contradicts mean-reversion logic
        # (long happens below EMA by definition, short happens above EMA)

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
# All trades: 2414
# Win: 890 (36.87%)
# Loss: 1524 (63.13%)
# Total profit from win trades: $24037.32
# Total loss from loss trades: $25263.35
# Total PnL: $-1226.03
# Average profit per trade: $27.01
# Average loss per trade: $16.58
# Profit/loss ratio: 1.63
#
# 📋 FIRST 5 TRADES:
#   long: entry $87600.46, exit $88108.44, PnL: $27.99 (0.56%), reason: take_profit
#   short: entry $88134.39, exit $88416.47, PnL: $-20.46 (-0.34%), reason: stop_loss
#   short: entry $88435.16, exit $88718.20, PnL: $-17.02 (-0.34%), reason: stop_loss
#   short: entry $88640.54, exit $88924.24, PnL: $-16.99 (-0.34%), reason: stop_loss
#   short: entry $88925.81, exit $89210.42, PnL: $-16.96 (-0.34%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64334.53, exit $64128.71, PnL: $-14.93 (-0.34%), reason: stop_loss
#   long: entry $63850.18, exit $63645.90, PnL: $-14.90 (-0.34%), reason: stop_loss
#   long: entry $63566.26, exit $63362.88, PnL: $-14.88 (-0.34%), reason: stop_loss
#   long: entry $62628.56, exit $62991.73, PnL: $24.46 (0.56%), reason: take_profit
#   short: entry $63028.50, exit $62864.09, PnL: $12.66 (0.24%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 1220
# Win Rate: 35.49%
# Profit Factor: 0.90
# Sharpe Ratio: -1.70
# Calmar Ratio: -0.87
# Omega Ratio: 0.90
# 📈 Total long return: -1352.60
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 1194
# Win Rate: 38.27%
# Profit Factor: 1.01
# Sharpe Ratio: 0.30
# Calmar Ratio: 0.08
# Omega Ratio: 1.02
# 📈 Total short return: 126.57
#
#
# 📊 Total statistic:
# Total trades: 2414 (1220 longs + 1194 shorts)
# Sharpe Ratio: -0.99
# Calmar Ratio: -0.40
# Omega Ratio: 0.96
# Max Drawdown: -1546.56 (-15.42%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,773.97
# Total return: -12.26%
