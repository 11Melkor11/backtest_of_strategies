import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class PSLStrategy:
    """Psychological Line strategy — QUALITY-FOCUSED

    Philosophy: fewer but higher-quality signals.
    Uses natural filters instead of hard trade count limit.
    """

    def __init__(self,
                 length: int = 12,
                 buy_percentile: float = 5.0,  # Stricter (was 10)
                 sell_percentile: float = 95.0,  # Stricter (was 90)
                 lookback_bars: int = 425,
                 use_trend_filter: bool = True,  # EMA200 filter
                 trend_ema_period: int = 200,
                 use_rsi_filter: bool = True,  # RSI confirmation
                 rsi_period: int = 14,
                 rsi_overbought: float = 70.0,
                 rsi_oversold: float = 30.0,
                 min_bars_between: int = 60,  # Min 1 hour between trades
                 cooldown_after_loss: int = 120,  # 2 hours after loss
                 atr_period: int = 14,
                 sl_atr_mult: float = 1.0,  # RR 1:3
                 tp_atr_mult: float = 3.0,  # RR 1:3
                 min_sl_pct: float = 0.005,
                 min_tp_pct: float = 0.015,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.95,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True):
        """Strategy initialization"""
        self.length = length
        self.buy_percentile = buy_percentile
        self.sell_percentile = sell_percentile
        self.lookback_bars = lookback_bars
        self.use_trend_filter = use_trend_filter
        self.trend_ema_period = trend_ema_period
        self.use_rsi_filter = use_rsi_filter
        self.rsi_period = rsi_period
        self.rsi_overbought = rsi_overbought
        self.rsi_oversold = rsi_oversold
        self.min_bars_between = min_bars_between
        self.cooldown_after_loss = cooldown_after_loss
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
        self.psl_series = None
        self.atr_series = None
        self.ema_series = None
        self.rsi_series = None

        # Rolling PSL history
        self.psl_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None
        self.trades_count = 0
        self.last_trade_bar = -999999
        self.last_close_bar = -999999
        self.last_trade_won = False

        # Money management
        self.current_position_pct = base_position_size_pct
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute PSL + ATR + EMA + RSI vectorized"""
        print("🔧 Precomputing indicators...")

        # PSL
        psl_result = ta.psl(close=data['close'], length=self.length)
        self.psl_series = psl_result.values if psl_result is not None else np.full(len(data), np.nan)

        # ATR
        atr_result = ta.atr(high=data['high'], low=data['low'], close=data['close'], length=self.atr_period)
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        # EMA (trend filter)
        if self.use_trend_filter:
            ema_result = ta.ema(close=data['close'], length=self.trend_ema_period)
            self.ema_series = ema_result.values if ema_result is not None else np.full(len(data), np.nan)

        # RSI (confirmation)
        if self.use_rsi_filter:
            rsi_result = ta.rsi(close=data['close'], length=self.rsi_period)
            self.rsi_series = rsi_result.values if rsi_result is not None else np.full(len(data), np.nan)

        # Stats
        valid_psl = self.psl_series[~np.isnan(self.psl_series)]
        if len(valid_psl) > 0:
            print(f"  ✅ PSL: {len(valid_psl)} valid values, range [{valid_psl.min():.1f}, {valid_psl.max():.1f}]")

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
        """Generate signal — with quality filters"""
        self._current_bar = kline_index

        if self.psl_series is None:
            return None
        if kline_index >= len(self.psl_series):
            return None

        current_psl = self.psl_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_psl):
            return None

        self.psl_history.append(current_psl)

        if self.has_open_position:
            return None

        # === FILTER 1: Min bars between trades ===
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # === FILTER 2: Cooldown after loss ===
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if len(self.psl_history) < self.lookback_bars:
            return None

        # Rolling percentile
        psl_array = np.array(self.psl_history)
        buy_threshold = float(np.percentile(psl_array, self.buy_percentile))
        sell_threshold = float(np.percentile(psl_array, self.sell_percentile))

        signal = None

        if current_psl <= buy_threshold:
            signal = 'long'
        elif current_psl >= sell_threshold:
            signal = 'short'

        if signal is None:
            return None

        # === FILTER 3: Trend filter (EMA200) ===
        if self.use_trend_filter and self.ema_series is not None:
            current_ema = self.ema_series[kline_index]
            if not np.isnan(current_ema):
                if signal == 'long' and price < current_ema:
                    return None
                if signal == 'short' and price > current_ema:
                    return None

        # === FILTER 4: RSI confirmation ===
        if self.use_rsi_filter and self.rsi_series is not None:
            current_rsi = self.rsi_series[kline_index]
            if not np.isnan(current_rsi):
                if signal == 'long' and current_rsi > self.rsi_overbought:
                    return None
                if signal == 'short' and current_rsi < self.rsi_oversold:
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
        self.trades_count += 1
        self.last_trade_bar = kline_index
        return position

# 🔍 TRADES DEBUG:
# All trades: 666
# Win: 190 (28.53%)
# Loss: 476 (71.47%)
# Total profit from win trades: $17772.64
# Total loss from loss trades: $16712.10
# Total PnL: $1060.54
# Average profit per trade: $93.54
# Average loss per trade: $35.11
# Profit/loss ratio: 2.66
#
# 📋 FIRST 5 TRADES:
#   short: entry $87622.04, exit $88077.76, PnL: $-27.00 (-0.54%), reason: stop_loss
#   long: entry $88240.62, exit $89546.32, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89601.76, exit $89135.93, PnL: $-40.68 (-0.54%), reason: stop_loss
#   long: entry $90008.80, exit $89540.85, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $89975.10, exit $89507.32, PnL: $-26.94 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $65003.60, exit $64665.64, PnL: $-44.91 (-0.54%), reason: stop_loss
#   long: entry $64823.38, exit $64486.37, PnL: $-29.82 (-0.54%), reason: stop_loss
#   short: entry $64351.36, exit $63398.77, PnL: $80.44 (1.46%), reason: take_profit
#   short: entry $62672.23, exit $62998.19, PnL: $-44.95 (-0.54%), reason: stop_loss
#   short: entry $62970.50, exit $62864.09, PnL: $8.23 (0.15%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 310
# Win Rate: 26.77%
# Profit Factor: 0.97
# Sharpe Ratio: -0.09
# Calmar Ratio: -0.22
# Omega Ratio: 0.99
# 📈 Total long return: -256.20
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 356
# Win Rate: 30.06%
# Profit Factor: 1.15
# Sharpe Ratio: 1.19
# Calmar Ratio: 1.14
# Omega Ratio: 1.15
# 📈 Total short return: 1316.74
#
#
# 📊 Total statistic:
# Total trades: 666 (310 longs + 356 shorts)
# Sharpe Ratio: 0.82
# Calmar Ratio: 0.46
# Omega Ratio: 1.07
# Max Drawdown: -1436.55 (-11.54%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $11,060.54
# Total return: 10.61%