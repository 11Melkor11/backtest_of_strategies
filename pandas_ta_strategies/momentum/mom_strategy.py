import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class MomentumStrategy:
    """Momentum (MOM) strategy — percentile-based

    MOM = close - close[length] (absolute price change)

    Signal logic:
    - LONG: MOM <= rolling_p_buy (extreme negative change)
    - SHORT: MOM >= rolling_p_sell (extreme positive change)

    Key insight: MOM is absolute ($), so percentiles auto-adapt to any asset.
    """

    def __init__(self,
                 length: int = 10,
                 buy_percentile: float = 10.0,
                 sell_percentile: float = 90.0,
                 lookback_bars: int = 425,
                 atr_period: int = 14,
                 sl_atr_mult: float = 2.0,
                 tp_atr_mult: float = 4.0,
                 min_sl_pct: float = 0.004,
                 min_tp_pct: float = 0.006,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.95,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True):
        """Strategy initialization"""
        self.length = length
        self.buy_percentile = buy_percentile
        self.sell_percentile = sell_percentile
        self.lookback_bars = lookback_bars
        self.atr_period = atr_period
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.min_sl_pct = min_sl_pct
        self.min_tp_pct = min_tp_pct
        self.base_position_size_pct = base_position_size_pct
        self.max_position_size_pct = max_position_size_pct
        self.pyramid_multiplier = pyramid_multiplier
        self.reset_after_loss = reset_after_loss

        # Precomputed arrays
        self.mom_series = None
        self.atr_series = None

        # Rolling MOM history for percentile calibration
        self.mom_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute MOM + ATR vectorized (causal, no look-ahead)"""
        print("🔧 Precomputing indicators...")

        # MOM via pandas_ta
        mom_result = ta.mom(close=data['close'], length=self.length)
        if mom_result is not None and len(mom_result) > 0:
            self.mom_series = mom_result.values
            valid = int(np.sum(~np.isnan(self.mom_series)))
            print(f"  ✅ MOM computed: {valid} valid values")
        else:
            self.mom_series = np.full(len(data), np.nan)
            print("  ❌ MOM calculation failed")

        # ATR
        atr_result = ta.atr(
            high=data['high'], low=data['low'], close=data['close'],
            length=self.atr_period
        )
        if atr_result is not None:
            self.atr_series = atr_result.values
        else:
            self.atr_series = np.full(len(data), np.nan)

        # Stats
        valid_mom = self.mom_series[~np.isnan(self.mom_series)]
        if len(valid_mom) > 0:
            print(f"📊 MOM stats: min={valid_mom.min():.2f}, max={valid_mom.max():.2f}, "
                  f"mean={valid_mom.mean():.2f}, std={valid_mom.std():.2f}")

        print(f"✅ Precomputed {len(data)} bars")

    def calculate_position_size(self, current_capital: float, price: float) -> float:
        """Anti-martingale sizing"""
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
        """ATR-based TP"""
        if atr is not None and atr > 0 and not np.isnan(atr):
            tp_distance = atr * self.tp_atr_mult
            tp_pct = tp_distance / price
            if tp_pct < self.min_tp_pct:
                tp_distance = price * self.min_tp_pct
            return round(price + tp_distance, 2) if signal == 'long' else round(price - tp_distance, 2)
        return round(price * 1.02, 2) if signal == 'long' else round(price * 0.98, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        """ATR-based SL"""
        if atr is not None and atr > 0 and not np.isnan(atr):
            sl_distance = atr * self.sl_atr_mult
            sl_pct = sl_distance / price
            if sl_pct < self.min_sl_pct:
                sl_distance = price * self.min_sl_pct
            return round(price - sl_distance, 2) if signal == 'long' else round(price + sl_distance, 2)
        return round(price * 0.99, 2) if signal == 'long' else round(price * 1.01, 2)

    def on_position_closed(self, pnl: float = None):
        """Called when position closed"""
        self.has_open_position = False
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — percentile-based MOM"""
        if self.mom_series is None:
            return None
        if kline_index >= len(self.mom_series):
            return None

        current_mom = self.mom_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_mom):
            return None

        # Add MOM to rolling history
        self.mom_history.append(current_mom)

        if self.has_open_position:
            return None

        # Need enough history for percentile
        if len(self.mom_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        mom_array = np.array(self.mom_history)
        buy_threshold = float(np.percentile(mom_array, self.buy_percentile))
        sell_threshold = float(np.percentile(mom_array, self.sell_percentile))

        signal = None

        # Extreme negative MOM → LONG (mean reversion)
        if current_mom <= buy_threshold:
            signal = 'long'
        # Extreme positive MOM → SHORT (mean reversion)
        elif current_mom >= sell_threshold:
            signal = 'short'

        if signal is None:
            return None

        # Build position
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
# All trades: 3019
# Win: 1263 (41.84%)
# Loss: 1756 (58.16%)
# Total profit from win trades: $46559.19
# Total loss from loss trades: $47868.97
# Total PnL: $-1309.78
# Average profit per trade: $36.86
# Average loss per trade: $27.26
# Profit/loss ratio: 1.35
#
# 📋 FIRST 5 TRADES:
#   long: entry $87569.76, exit $88077.56, PnL: $27.99 (0.56%), reason: take_profit
#   short: entry $88134.39, exit $88504.62, PnL: $-33.10 (-0.44%), reason: stop_loss
#   short: entry $88517.25, exit $88889.09, PnL: $-21.99 (-0.44%), reason: stop_loss
#   short: entry $88883.01, exit $89256.39, PnL: $-21.94 (-0.44%), reason: stop_loss
#   short: entry $89235.58, exit $89610.44, PnL: $-21.90 (-0.44%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $63566.26, exit $63299.33, PnL: $-28.76 (-0.44%), reason: stop_loss
#   long: entry $63294.93, exit $63029.15, PnL: $-19.11 (-0.44%), reason: stop_loss
#   long: entry $62993.20, exit $62728.68, PnL: $-19.07 (-0.44%), reason: stop_loss
#   long: entry $62628.56, exit $63010.15, PnL: $25.48 (0.59%), reason: take_profit
#   short: entry $63026.50, exit $62864.09, PnL: $15.46 (0.24%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 1580
# Win Rate: 40.51%
# Profit Factor: 0.92
# Sharpe Ratio: -1.14
# Calmar Ratio: -0.61
# Omega Ratio: 0.94
# 📈 Total long return: -1912.46
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 1439
# Win Rate: 43.29%
# Profit Factor: 1.03
# Sharpe Ratio: 0.84
# Calmar Ratio: 0.19
# Omega Ratio: 1.05
# 📈 Total short return: 602.68
#
#
# 📊 Total statistic:
# Total trades: 3019 (1580 longs + 1439 shorts)
# Sharpe Ratio: -0.25
# Calmar Ratio: -0.21
# Omega Ratio: 0.99
# Max Drawdown: -3488.67 (-31.38%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,690.22
# Total return: -13.10%