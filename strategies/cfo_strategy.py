import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class CFOStrategy:
    """Chande Forecast Oscillator strategy — universal crypto version

    Universal design principles:
    - Auto-calibrated thresholds (percentile-based, no hardcoded values)
    - ATR-based SL/TP (adapts to any asset volatility)
    - Vectorized precompute (fast on any dataset)
    - No asset-specific assumptions

    Signal logic:
    - LONG: CFO < oversold (auto-calibrated percentile)
    - SHORT: CFO > overbought (auto-calibrated percentile)
    - Optional trend filter via EMA
    """

    def __init__(self,
                 cfo_period: int = 14,
                 cfo_scalar: float = 100,
                 calibration_percentile: float = 5.0,  # Auto-calibration
                 trend_ema_period: int = 200,
                 atr_period: int = 14,
                 sl_atr_mult: float = 2.0,  # Universal ATR-based
                 tp_atr_mult: float = 4.0,  # Universal ATR-based
                 min_sl_pct: float = 0.004,  # Anti-fee floor
                 min_tp_pct: float = 0.006,  # Anti-fee floor
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.95,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True,
                 use_trend_filter: bool = True):
        """
        Strategy initialization

        Args:
            cfo_period: CFO calculation period
            cfo_scalar: CFO scalar multiplier
            calibration_percentile: percentile for auto-calibration (5 = 5th/95th)
            trend_ema_period: EMA period for trend filter
            atr_period: ATR period
            sl_atr_mult: ATR multiplier for stop loss
            tp_atr_mult: ATR multiplier for take profit
            min_sl_pct: minimum SL percentage (fee protection)
            min_tp_pct: minimum TP percentage (fee protection)
            base_position_size_pct: base position size
            max_position_size_pct: maximum position size
            pyramid_multiplier: anti-martingale multiplier
            reset_after_loss: reset position after loss
            use_trend_filter: use EMA trend filter
        """
        self.cfo_period = cfo_period
        self.cfo_scalar = cfo_scalar
        self.calibration_percentile = calibration_percentile
        self.trend_ema_period = trend_ema_period
        self.atr_period = atr_period
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.min_sl_pct = min_sl_pct
        self.min_tp_pct = min_tp_pct
        self.base_position_size_pct = base_position_size_pct
        self.max_position_size_pct = max_position_size_pct
        self.pyramid_multiplier = pyramid_multiplier
        self.reset_after_loss = reset_after_loss
        self.use_trend_filter = use_trend_filter

        # Auto-calibrated thresholds (set in precompute)
        self.cfo_oversold = None
        self.cfo_overbought = None

        # Precomputed arrays (filled in precompute)
        self.cfo_series = None
        self.atr_series = None
        self.ema_series = None

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute all indicators vectorized + auto-calibrate thresholds"""
        print("🔧 Precomputing indicators...")

        # CFO
        self.cfo_series = ta.cfo(
            close=data['close'],
            length=self.cfo_period,
            scalar=self.cfo_scalar
        )
        if self.cfo_series is not None:
            self.cfo_series = self.cfo_series.values
        else:
            self.cfo_series = np.full(len(data), np.nan)

        # ATR
        self.atr_series = ta.atr(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            length=self.atr_period
        )
        if self.atr_series is not None:
            self.atr_series = self.atr_series.values
        else:
            self.atr_series = np.full(len(data), np.nan)

        # EMA
        self.ema_series = ta.ema(
            close=data['close'],
            length=self.trend_ema_period
        )
        if self.ema_series is not None:
            self.ema_series = self.ema_series.values
        else:
            self.ema_series = np.full(len(data), np.nan)

        # AUTO-CALIBRATION: compute thresholds from data percentiles
        valid_cfo = self.cfo_series[~np.isnan(self.cfo_series)]
        if len(valid_cfo) > 100:
            p = self.calibration_percentile
            self.cfo_oversold = float(np.percentile(valid_cfo, p))
            self.cfo_overbought = float(np.percentile(valid_cfo, 100 - p))
        else:
            print("⚠️ Not enough data for auto-calibration")

    def calculate_position_size(self, current_capital: float, price: float) -> float:
        """Calculate position size with anti-martingale"""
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

        return current_capital * self.current_position_pct

    def take_profit(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        """ATR-based TP with minimum % floor"""
        if atr is not None and atr > 0 and not np.isnan(atr):
            tp_distance = atr * self.tp_atr_mult
            tp_pct = tp_distance / price

            if tp_pct < self.min_tp_pct:
                tp_distance = price * self.min_tp_pct

            if signal == 'long':
                return round(price + tp_distance, 2)
            else:
                return round(price - tp_distance, 2)
        else:
            # Fallback: 2% TP
            if signal == 'long':
                return round(price * 1.02, 2)
            else:
                return round(price * 0.98, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        """ATR-based SL with minimum % floor"""
        if atr is not None and atr > 0 and not np.isnan(atr):
            sl_distance = atr * self.sl_atr_mult
            sl_pct = sl_distance / price

            if sl_pct < self.min_sl_pct:
                sl_distance = price * self.min_sl_pct

            if signal == 'long':
                return round(price - sl_distance, 2)
            else:
                return round(price + sl_distance, 2)
        else:
            # Fallback: 1% SL
            if signal == 'long':
                return round(price * 0.99, 2)
            else:
                return round(price * 1.01, 2)

    def on_position_closed(self, pnl: float = None):
        """Called when position closed"""
        self.has_open_position = False
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — universal, no asset-specific logic"""
        if self.has_open_position:
            return None

        if kline_index >= len(self.cfo_series):
            return None

        current_cfo = self.cfo_series[kline_index]
        if pd.isna(current_cfo) or self.cfo_oversold is None:
            return None

        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None
        current_ema = self.ema_series[kline_index] if kline_index < len(self.ema_series) else None

        signal = None

        # Extreme level signals (thresholds auto-calibrated)
        if current_cfo <= self.cfo_oversold:
            if not self.use_trend_filter or (
                    current_ema is not None and not np.isnan(current_ema) and price > current_ema
            ):
                signal = 'long'

        elif current_cfo >= self.cfo_overbought:
            if not self.use_trend_filter or (
                    current_ema is not None and not np.isnan(current_ema) and price < current_ema
            ):
                signal = 'short'

        if signal is not None:
            sl = self.stop_loss(price, signal, current_atr)
            tp = self.take_profit(price, signal, current_atr)

            if current_capital is not None:
                position_value = self.calculate_position_size(current_capital, price)
            else:
                position_value = None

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

        return None

# 🔍 TRADES DEBUG:
# All trades: 2241
# Win: 880 (39.27%)
# Loss: 1361 (60.73%)
# Total profit from win trades: $40415.36
# Total loss from loss trades: $39396.58
# Total PnL: $1018.78
# Average profit per trade: $45.93
# Average loss per trade: $28.95
# Profit/loss ratio: 1.59
#
# 📋 FIRST 5 TRADES:
#   long: entry $88469.29, exit $88999.93, PnL: $29.98 (0.60%), reason: take_profit
#   long: entry $88874.69, exit $89407.76, PnL: $45.10 (0.60%), reason: take_profit
#   long: entry $89736.79, exit $89377.66, PnL: $-38.32 (-0.40%), reason: stop_loss
#   short: entry $88829.91, exit $89185.41, PnL: $-20.09 (-0.40%), reason: stop_loss
#   long: entry $89587.79, exit $89216.70, PnL: $-20.76 (-0.41%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $65157.67, exit $64896.91, PnL: $-21.90 (-0.40%), reason: stop_loss
#   short: entry $64330.14, exit $63944.28, PnL: $32.73 (0.60%), reason: take_profit
#   short: entry $63946.14, exit $63562.58, PnL: $49.24 (0.60%), reason: take_profit
#   short: entry $63727.84, exit $63345.59, PnL: $62.65 (0.60%), reason: take_profit
#   short: entry $62767.54, exit $63019.33, PnL: $-42.17 (-0.40%), reason: stop_loss
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 1075
# Win Rate: 39.07%
# Profit Factor: 1.02
# Sharpe Ratio: 0.60
# Calmar Ratio: 0.33
# Omega Ratio: 1.04
# 📈 Total long return: 319.73
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 1166
# Win Rate: 39.45%
# Profit Factor: 1.03
# Sharpe Ratio: 0.65
# Calmar Ratio: 0.73
# Omega Ratio: 1.04
# 📈 Total short return: 699.05
#
#
# 📊 Total statistic:
# Total trades: 2241 (1075 longs + 1166 shorts)
# Sharpe Ratio: 0.88
# Calmar Ratio: 0.53
# Omega Ratio: 1.04
# Max Drawdown: -1107.55 (-9.58%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $11,018.78
# Total return: 10.19%