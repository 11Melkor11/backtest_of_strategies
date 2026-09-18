import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class ADXStrategy:
    """ADX strategy — DMP/DMN crossover with ADX filter

    Signal: DMP/DMN crossover.
    Filter: ADX > threshold (only trade strong trends).

    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 length: int = 14,  # ADX period
                 adx_threshold: float = 20.0,  # Min ADX for signal
                 use_trend_filter: bool = True,
                 trend_ema_period: int = 200,
                 min_bars_between: int = 60,
                 cooldown_after_loss: int = 120,
                 atr_period: int = 14,
                 sl_atr_mult: float = 1.0,  # RR 1:3
                 tp_atr_mult: float = 3.0,  # RR 1:3
                 min_sl_pct: float = 0.005,
                 min_tp_pct: float = 0.015,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.60,
                 max_capital_multiple: float = 2.0,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True,
                 initial_capital: float = 10000):
        """Strategy initialization"""
        self.length = length
        self.adx_threshold = adx_threshold
        self.use_trend_filter = use_trend_filter
        self.trend_ema_period = trend_ema_period
        self.min_bars_between = min_bars_between
        self.cooldown_after_loss = cooldown_after_loss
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
        self.adx_series = None
        self.dmp_series = None
        self.dmn_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.dmp_previous = None
        self.dmn_previous = None
        self.has_open_position = False
        self.current_capital = None
        self.last_trade_bar = -999999
        self.last_close_bar = -999999
        self._current_bar = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute ADX + DMP + DMN + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        adx_result = ta.adx(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            length=self.length
        )

        if adx_result is not None and len(adx_result) > 0:
            cols = adx_result.columns.tolist()
            print(f"  📋 ADX columns: {cols}")

            adx_col = [c for c in cols if c.startswith('ADX_')]
            dmp_col = [c for c in cols if c.startswith('DMP_')]
            dmn_col = [c for c in cols if c.startswith('DMN_')]

            if adx_col:
                self.adx_series = adx_result[adx_col[0]].values
            if dmp_col:
                self.dmp_series = adx_result[dmp_col[0]].values
            if dmn_col:
                self.dmn_series = adx_result[dmn_col[0]].values

            valid_adx = int(np.sum(~np.isnan(self.adx_series))) if self.adx_series is not None else 0
            print(f"  ✅ ADX({self.length}): {valid_adx} valid values")
        else:
            print("  ❌ ADX calculation failed")
            self.adx_series = np.full(len(data), np.nan)
            self.dmp_series = np.full(len(data), np.nan)
            self.dmn_series = np.full(len(data), np.nan)

        atr_result = ta.atr(high=data['high'], low=data['low'], close=data['close'],
                            length=self.atr_period)
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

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
        self.last_close_bar = self._current_bar
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — DMP/DMN crossover with ADX filter"""
        self._current_bar = kline_index

        if self.adx_series is None or self.dmp_series is None or self.dmn_series is None:
            return None
        if kline_index >= len(self.adx_series):
            return None

        current_adx = self.adx_series[kline_index]
        current_dmp = self.dmp_series[kline_index]
        current_dmn = self.dmn_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_adx) or pd.isna(current_dmp) or pd.isna(current_dmn):
            return None

        if self.has_open_position:
            self.dmp_previous = current_dmp
            self.dmn_previous = current_dmn
            return None

        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if self.dmp_previous is None or self.dmn_previous is None:
            self.dmp_previous = current_dmp
            self.dmn_previous = current_dmn
            return None

        signal = None
        # DMP crosses DMN → LONG
        if self.dmp_previous <= self.dmn_previous and current_dmp > current_dmn:
            signal = 'long'
        # DMN crosses DMP → SHORT
        elif self.dmp_previous >= self.dmn_previous and current_dmp < current_dmn:
            signal = 'short'

        self.dmp_previous = current_dmp
        self.dmn_previous = current_dmn

        if signal is None:
            return None

        # ADX filter — only trade when ADX > threshold (strong trend)
        if current_adx < self.adx_threshold:
            return None

        # Trend filter (EMA200)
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
        self.last_trade_bar = kline_index
        return position

# 🔍 TRADES DEBUG:
# All trades: 655
# Win: 163 (24.89%)
# Loss: 492 (75.11%)
# Total profit from win trades: $11603.54
# Total loss from loss trades: $13011.36
# Total PnL: $-1407.82
# Average profit per trade: $71.19
# Average loss per trade: $26.45
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   short: entry $87842.11, exit $88298.98, PnL: $-27.00 (-0.54%), reason: stop_loss
#   long: entry $88308.83, exit $89615.54, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89680.87, exit $89214.62, PnL: $-32.54 (-0.54%), reason: stop_loss
#   long: entry $90174.72, exit $89705.90, PnL: $-27.03 (-0.54%), reason: stop_loss
#   short: entry $89840.72, exit $90307.98, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64132.61, exit $65081.58, PnL: $62.15 (1.46%), reason: take_profit
#   long: entry $64792.48, exit $64455.62, PnL: $-27.79 (-0.54%), reason: stop_loss
#   short: entry $64268.27, exit $63316.91, PnL: $62.43 (1.46%), reason: take_profit
#   short: entry $62649.73, exit $62975.58, PnL: $-27.91 (-0.54%), reason: stop_loss
#   short: entry $62985.60, exit $62864.09, PnL: $7.42 (0.17%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 326
# Win Rate: 22.70%
# Profit Factor: 0.81
# Sharpe Ratio: -1.85
# Calmar Ratio: -0.80
# Omega Ratio: 0.79
# 📈 Total long return: -1265.81
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 329
# Win Rate: 27.05%
# Profit Factor: 0.98
# Sharpe Ratio: -0.06
# Calmar Ratio: -0.09
# Omega Ratio: 0.99
# 📈 Total short return: -142.01
#
#
# 📊 Total statistic:
# Total trades: 655 (326 longs + 329 shorts)
# Sharpe Ratio: -1.31
# Calmar Ratio: -0.45
# Omega Ratio: 0.89
# Max Drawdown: -1589.97 (-15.73%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,592.18
# Total return: -14.08%