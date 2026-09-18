import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class EOMStrategy:
    """EOM strategy — percentile-based Ease of Movement

    EOM = distance / box_ratio — ease of price movement.
    - EOM <= p5 → extreme negative ease → LONG (mean reversion)
    - EOM >= p95 → extreme positive ease → SHORT (mean reversion)

    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 length: int = 14,
                 divisor: int = 100000000,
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
        self.length = length
        self.divisor = divisor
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
        self.eom_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling EOM history
        self.eom_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute EOM + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        eom_result = ta.eom(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            volume=data['volume'],
            length=self.length,
            divisor=self.divisor
        )

        if eom_result is not None and len(eom_result) > 0:
            self.eom_series = eom_result.values
            valid = int(np.sum(~np.isnan(self.eom_series)))
            print(f"  ✅ EOM({self.length}): {valid} valid values")

            valid_eom = self.eom_series[~np.isnan(self.eom_series)]
            if len(valid_eom) > 0:
                print(f"📊 EOM stats: min={valid_eom.min():.4e}, max={valid_eom.max():.4e}, "
                      f"mean={valid_eom.mean():.4e}, std={valid_eom.std():.4e}")
        else:
            print("  ❌ EOM calculation failed")
            self.eom_series = np.full(len(data), np.nan)

        # ATR
        atr_result = ta.atr(high=data['high'], low=data['low'], close=data['close'],
                            length=self.atr_period)
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        # Trend EMA200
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
        if pnl is not None:
            self.last_trade_won = pnl > 0

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — percentile-based EOM"""
        if self.eom_series is None:
            return None
        if kline_index >= len(self.eom_series):
            return None

        current_eom = self.eom_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_eom):
            return None

        # Add to rolling history
        self.eom_history.append(current_eom)

        if self.has_open_position:
            return None

        if len(self.eom_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        eom_array = np.array(self.eom_history)
        buy_threshold = float(np.percentile(eom_array, self.buy_percentile))
        sell_threshold = float(np.percentile(eom_array, self.sell_percentile))

        signal = None

        # Mean-reversion:
        # EOM <= p5 → extreme negative ease → LONG
        # EOM >= p95 → extreme positive ease → SHORT
        if current_eom <= buy_threshold:
            signal = 'long'
        elif current_eom >= sell_threshold:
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
# All trades: 778
# Win: 212 (27.25%)
# Loss: 566 (72.75%)
# Total profit from win trades: $16622.40
# Total loss from loss trades: $16627.34
# Total PnL: $-4.95
# Average profit per trade: $78.41
# Average loss per trade: $29.38
# Profit/loss ratio: 2.67
#
# 📋 FIRST 5 TRADES:
#   long: entry $87837.68, exit $89137.42, PnL: $72.98 (1.46%), reason: take_profit
#   long: entry $89586.26, exit $89120.50, PnL: $-32.63 (-0.54%), reason: stop_loss
#   short: entry $89133.69, exit $89597.27, PnL: $-27.11 (-0.54%), reason: stop_loss
#   long: entry $89390.14, exit $88925.40, PnL: $-27.03 (-0.54%), reason: stop_loss
#   short: entry $89049.29, exit $89512.44, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64211.52, exit $65161.66, PnL: $72.48 (1.46%), reason: take_profit
#   long: entry $64912.69, exit $64575.21, PnL: $-32.40 (-0.54%), reason: stop_loss
#   short: entry $63894.01, exit $62948.18, PnL: $72.80 (1.46%), reason: take_profit
#   short: entry $62672.23, exit $62998.19, PnL: $-32.55 (-0.54%), reason: stop_loss
#   long: entry $63036.00, exit $62851.51, PnL: $-15.65 (-0.31%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 386
# Win Rate: 26.17%
# Profit Factor: 0.95
# Sharpe Ratio: -0.36
# Calmar Ratio: -0.43
# Omega Ratio: 0.96
# 📈 Total long return: -408.59
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 392
# Win Rate: 28.32%
# Profit Factor: 1.05
# Sharpe Ratio: 0.57
# Calmar Ratio: 0.42
# Omega Ratio: 1.07
# 📈 Total short return: 403.65
#
#
# 📊 Total statistic:
# Total trades: 778 (386 longs + 392 shorts)
# Sharpe Ratio: 0.16
# Calmar Ratio: -0.00
# Omega Ratio: 1.01
# Max Drawdown: -1036.24 (-9.52%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,995.05
# Total return: -0.05%