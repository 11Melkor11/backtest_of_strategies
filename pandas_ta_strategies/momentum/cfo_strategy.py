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
# Total profit from win trades: $29248.54
# Total loss from loss trades: $32938.29
# Total PnL: $-3689.75
# Average profit per trade: $33.24
# Average loss per trade: $24.20
# Profit/loss ratio: 1.37
#
# 📋 FIRST 5 TRADES:
#   long: entry $88478.05, exit $88991.12, PnL: $27.99 (0.56%), reason: take_profit
#   long: entry $88883.49, exit $89398.91, PnL: $42.11 (0.56%), reason: take_profit
#   long: entry $89745.67, exit $89368.81, PnL: $-42.09 (-0.44%), reason: stop_loss
#   short: entry $88821.12, exit $89194.24, PnL: $-22.07 (-0.44%), reason: stop_loss
#   long: entry $89596.66, exit $89207.87, PnL: $-22.71 (-0.45%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $65164.12, exit $64890.48, PnL: $-13.80 (-0.44%), reason: stop_loss
#   short: entry $64323.77, exit $63950.61, PnL: $17.53 (0.56%), reason: take_profit
#   short: entry $63939.81, exit $63568.88, PnL: $26.37 (0.56%), reason: take_profit
#   short: entry $63721.53, exit $63351.86, PnL: $33.54 (0.56%), reason: take_profit
#   short: entry $62761.32, exit $63025.57, PnL: $-26.55 (-0.44%), reason: stop_loss
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 1075
# Win Rate: 39.07%
# Profit Factor: 0.88
# Sharpe Ratio: -1.78
# Calmar Ratio: -0.50
# Omega Ratio: 0.89
# 📈 Total long return: -1882.78
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 1166
# Win Rate: 39.45%
# Profit Factor: 0.90
# Sharpe Ratio: -1.72
# Calmar Ratio: -0.48
# Omega Ratio: 0.90
# 📈 Total short return: -1806.97
#
#
# 📊 Total statistic:
# Total trades: 2241 (1075 longs + 1166 shorts)
# Sharpe Ratio: -2.47
# Calmar Ratio: -0.49
# Omega Ratio: 0.90
# Max Drawdown: -3810.74 (-37.84%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $6,310.25
# Total return: -36.90%