import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class PPOStrategy:
    """PPO (Percentage Price Oscillator) strategy using TA-Lib

    PPO = 100 * (EMA(fast) - EMA(slow)) / EMA(slow) — normalized MACD.
    Signal: crossover with zero-line filter.

    - LONG: PPO crosses above Signal AND PPO > 0
    - SHORT: PPO crosses below Signal AND PPO < 0
    """

    def __init__(self,
                 fast_period: int = 12,
                 slow_period: int = 26,
                 signal_period: int = 9,
                 ma_type: int = 1,  # 1 = EMA (classic PPO)
                 use_zero_filter: bool = True,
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
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.signal_period = signal_period
        self.ma_type = ma_type
        self.use_zero_filter = use_zero_filter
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

        self.ppo_series = None
        self.signal_series = None
        self.hist_series = None
        self.trend_ema_series = None
        self.atr_series = None

        self.ppo_previous = None
        self.signal_previous = None
        self.has_open_position = False
        self.current_capital = None

        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute PPO + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        ppo_result = talib.PPO(
            close,
            fastperiod=self.fast_period,
            slowperiod=self.slow_period,
            matype=self.ma_type
        )

        if ppo_result is not None:
            self.ppo_series = ppo_result
            valid = int(np.sum(~np.isnan(self.ppo_series)))
            print(f"  ✅ PPO({self.fast_period}/{self.slow_period}, matype={self.ma_type}): {valid} valid values")

            valid_ppo = self.ppo_series[~np.isnan(self.ppo_series)]
            if len(valid_ppo) > 0:
                print(f"📊 PPO stats: min={valid_ppo.min():.4f}%, max={valid_ppo.max():.4f}%, "
                      f"mean={valid_ppo.mean():.4f}%")
        else:
            print("  ❌ PPO calculation failed")
            self.ppo_series = np.full(len(data), np.nan)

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
        """Generate signal — PPO zero-line crossover"""
        if self.ppo_series is None:
            return None
        if kline_index >= len(self.ppo_series):
            return None

        current_ppo = self.ppo_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_ppo):
            return None

        if self.has_open_position:
            self.ppo_previous = current_ppo
            return None

        if self.ppo_previous is None:
            self.ppo_previous = current_ppo
            return None

        signal = None

        # Zero-line crossover
        if self.ppo_previous <= 0 and current_ppo > 0:
            signal = 'long'
        elif self.ppo_previous >= 0 and current_ppo < 0:
            signal = 'short'

        self.ppo_previous = current_ppo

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
# All trades: 839
# Win: 227 (27.06%)
# Loss: 612 (72.94%)
# Total profit from win trades: $16969.54
# Total loss from loss trades: $16877.85
# Total PnL: $91.69
# Average profit per trade: $74.76
# Average loss per trade: $27.58
# Profit/loss ratio: 2.71
#
# 📋 FIRST 5 TRADES:
#   short: entry $87849.21, exit $88306.12, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88176.92, exit $89481.67, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89690.97, exit $89224.67, PnL: $-32.54 (-0.54%), reason: stop_loss
#   long: entry $89462.45, exit $90786.22, PnL: $73.08 (1.46%), reason: take_profit
#   long: entry $90400.24, exit $89930.25, PnL: $-32.67 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64077.11, exit $65025.26, PnL: $73.22 (1.46%), reason: take_profit
#   long: entry $64794.48, exit $64457.61, PnL: $-32.74 (-0.54%), reason: stop_loss
#   short: entry $64333.47, exit $63381.14, PnL: $73.55 (1.46%), reason: take_profit
#   short: entry $62577.14, exit $62902.61, PnL: $-32.88 (-0.54%), reason: stop_loss
#   long: entry $63115.11, exit $62851.51, PnL: $-22.13 (-0.44%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 412
# Win Rate: 25.24%
# Profit Factor: 0.92
# Sharpe Ratio: -0.81
# Calmar Ratio: -0.58
# Omega Ratio: 0.91
# 📈 Total long return: -711.90
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 427
# Win Rate: 28.81%
# Profit Factor: 1.10
# Sharpe Ratio: 0.82
# Calmar Ratio: 0.66
# Omega Ratio: 1.09
# 📈 Total short return: 803.59
#
#
# 📊 Total statistic:
# Total trades: 839 (412 longs + 427 shorts)
# Sharpe Ratio: 0.04
# Calmar Ratio: 0.04
# Omega Ratio: 1.00
# Max Drawdown: -1230.31 (-12.14%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,091.69
# Total return: 0.92%