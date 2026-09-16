import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class CGStrategy:
    """Center of Gravity strategy — universal crypto version

    Key insight from research:
    - CG is a LOW-LAG reversal oscillator for CYCLICAL/RANGING markets
    - FAILS in strong trends (must filter!)
    - Signal-line crossover is the primary entry

    Universal design:
    - Auto-calibrated signal line period
    - ATR-based SL/TP (adapts to any asset)
    - Regime filter: only trade when ADX < threshold (ranging market)
    """

    def __init__(self,
                 cg_period: int = 10,
                 signal_period: int = 3,
                 adx_period: int = 14,
                 adx_threshold: float = 25.0,  # Ranging market filter
                 atr_period: int = 14,
                 sl_atr_mult: float = 2.0,
                 tp_atr_mult: float = 4.0,
                 min_sl_pct: float = 0.004,
                 min_tp_pct: float = 0.006,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.95,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True,
                 use_regime_filter: bool = True):
        """
        Strategy initialization

        Args:
            cg_period: CG calculation period (default 10)
            signal_period: signal line SMA period (default 3)
            adx_period: ADX period for regime filter
            adx_threshold: ADX threshold (below = ranging, trade allowed)
            atr_period: ATR period
            sl_atr_mult: ATR multiplier for stop loss
            tp_atr_mult: ATR multiplier for take profit
            min_sl_pct: minimum SL percentage (fee protection)
            min_tp_pct: minimum TP percentage (fee protection)
            base_position_size_pct: base position size
            max_position_size_pct: maximum position size
            pyramid_multiplier: anti-martingale multiplier
            reset_after_loss: reset position after loss
            use_regime_filter: use ADX regime filter (ranging only)
        """
        self.cg_period = cg_period
        self.signal_period = signal_period
        self.adx_period = adx_period
        self.adx_threshold = adx_threshold
        self.atr_period = atr_period
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.min_sl_pct = min_sl_pct
        self.min_tp_pct = min_tp_pct
        self.base_position_size_pct = base_position_size_pct
        self.max_position_size_pct = max_position_size_pct
        self.pyramid_multiplier = pyramid_multiplier
        self.reset_after_loss = reset_after_loss
        self.use_regime_filter = use_regime_filter

        # Precomputed arrays
        self.cg_series = None
        self.signal_series = None
        self.atr_series = None
        self.adx_series = None

        # State
        self.has_open_position = False
        self.current_capital = None
        self.cg_previous = None
        self.signal_previous = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute all indicators vectorized"""
        print("🔧 Precomputing indicators...")

        # CG
        cg_result = ta.cg(close=data['close'], length=self.cg_period)
        if cg_result is not None and len(cg_result) > 0:
            self.cg_series = cg_result.values
            print(f"  ✅ CG computed: {len(self.cg_series)} values")
        else:
            self.cg_series = np.full(len(data), np.nan)
            print("  ❌ CG calculation failed")

        # Signal line = SMA of CG
        cg_series_pd = pd.Series(self.cg_series)
        signal_result = ta.sma(cg_series_pd, length=self.signal_period)
        if signal_result is not None:
            self.signal_series = signal_result.values
        else:
            self.signal_series = np.full(len(data), np.nan)

        # ATR
        atr_result = ta.atr(
            high=data['high'], low=data['low'], close=data['close'],
            length=self.atr_period
        )
        if atr_result is not None:
            self.atr_series = atr_result.values
        else:
            self.atr_series = np.full(len(data), np.nan)

        # ADX (regime filter)
        adx_result = ta.adx(
            high=data['high'], low=data['low'], close=data['close'],
            length=self.adx_period
        )
        if adx_result is not None and len(adx_result.columns) > 0:
            # ADX is first column
            adx_col = f'ADX_{self.adx_period}'
            if adx_col in adx_result.columns:
                self.adx_series = adx_result[adx_col].values
            else:
                self.adx_series = adx_result.iloc[:, 0].values
        else:
            self.adx_series = np.full(len(data), np.nan)

        # Stats
        valid_cg = self.cg_series[~np.isnan(self.cg_series)]
        if len(valid_cg) > 0:
            print(f"📊 CG stats: min={valid_cg.min():.4f}, max={valid_cg.max():.4f}, "
                  f"mean={valid_cg.mean():.4f}")

        print(f"✅ Precomputed {len(data)} bars")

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
            return round(price * 1.02, 2) if signal == 'long' else round(price * 0.98, 2)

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
            return round(price * 0.99, 2) if signal == 'long' else round(price * 1.01, 2)

    def on_position_closed(self, pnl: float = None):
        """Called when position closed"""
        self.has_open_position = False
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal"""
        # Safety guard
        if self.cg_series is None or self.signal_series is None:
            return None
        if self.has_open_position:
            return None
        if kline_index >= len(self.cg_series):
            return None

        current_cg = self.cg_series[kline_index]
        current_signal = self.signal_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None
        current_adx = self.adx_series[kline_index] if kline_index < len(self.adx_series) else None

        if pd.isna(current_cg) or pd.isna(current_signal):
            return None

        # REGIME FILTER: only trade in ranging markets (ADX < threshold)
        if self.use_regime_filter and current_adx is not None and not np.isnan(current_adx):
            if current_adx >= self.adx_threshold:
                # Strong trend — CG signals are unreliable, skip
                self.cg_previous = current_cg
                self.signal_previous = current_signal
                return None

        signal = None

        # Signal-line crossover (primary signal)
        if self.cg_previous is not None and self.signal_previous is not None:
            # CG crosses ABOVE signal → LONG
            if self.cg_previous <= self.signal_previous and current_cg > current_signal:
                signal = 'long'
            # CG crosses BELOW signal → SHORT
            elif self.cg_previous >= self.signal_previous and current_cg < current_signal:
                signal = 'short'

        # Update previous values
        self.cg_previous = current_cg
        self.signal_previous = current_signal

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
# All trades: 2154
# Win: 869 (40.34%)
# Loss: 1285 (59.66%)
# Total profit from win trades: $26814.87
# Total loss from loss trades: $29953.44
# Total PnL: $-3138.57
# Average profit per trade: $30.86
# Average loss per trade: $23.31
# Profit/loss ratio: 1.32
#
# 📋 FIRST 5 TRADES:
#   long: entry $87810.58, exit $88319.78, PnL: $27.99 (0.56%), reason: take_profit
#   long: entry $88208.92, exit $88720.43, PnL: $42.11 (0.56%), reason: take_profit
#   short: entry $88739.93, exit $89112.71, PnL: $-42.10 (-0.44%), reason: stop_loss
#   long: entry $89058.90, exit $89575.34, PnL: $28.07 (0.56%), reason: take_profit
#   long: entry $89623.16, exit $89246.81, PnL: $-33.18 (-0.44%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $63728.77, exit $63461.16, PnL: $-15.23 (-0.44%), reason: stop_loss
#   short: entry $62628.34, exit $62891.43, PnL: $-15.20 (-0.44%), reason: stop_loss
#   short: entry $62835.22, exit $63099.18, PnL: $-15.17 (-0.44%), reason: stop_loss
#   long: entry $63140.81, exit $62875.67, PnL: $-15.13 (-0.44%), reason: stop_loss
#   short: entry $62873.81, exit $62864.09, PnL: $-0.16 (-0.00%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 1069
# Win Rate: 39.01%
# Profit Factor: 0.82
# Sharpe Ratio: -2.50
# Calmar Ratio: -0.85
# Omega Ratio: 0.86
# 📈 Total long return: -2759.99
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 1085
# Win Rate: 41.66%
# Profit Factor: 0.97
# Sharpe Ratio: -0.96
# Calmar Ratio: -0.12
# Omega Ratio: 0.94
# 📈 Total short return: -378.58
#
#
# 📊 Total statistic:
# Total trades: 2154 (1069 longs + 1085 shorts)
# Sharpe Ratio: -2.44
# Calmar Ratio: -0.48
# Omega Ratio: 0.90
# Max Drawdown: -3246.30 (-32.24%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $6,861.43
# Total return: -31.39%