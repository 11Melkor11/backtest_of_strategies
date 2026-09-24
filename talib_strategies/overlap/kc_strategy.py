import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class KeltnerChannelsStrategy:
    """Keltner Channels (KC) breakout strategy using TA-Lib

    Keltner Channels = volatility-based envelope around an EMA:
        middle = EMA(typical_price, period)
        upper  = middle + multiplier * ATR(atr_period)
        lower  = middle - multiplier * ATR(atr_period)

    TA-Lib KC uses typical price (H+L+C)/3 for the center line and
    independent EMA/ATR periods .

    Signal: breakout of the PREVIOUS bar's channel — strict precision mode.
    - LONG: prev close <= prev upper AND current close > prev upper
    - SHORT: prev close >= prev lower AND current close < prev lower

    Strict filters to maximize win rate on fewer, higher-quality signals:
    - momentum filter: current bar must close in signal direction
    - distance filter: breakout must not exceed max_break_atr * ATR beyond line
    - cooldown: pause N bars after a loss to avoid chop
    - R:R = 1:3 (SL=1.0 ATR, TP=3.0 ATR) → breakeven WR = 25%

    Crypto-specific note: Keltner breakouts work well in crypto because
    trends often sustain "overextended" moves beyond volatility bands [citation:7].

    Target: ~1000 trades per 7-month 1m backtest.
    """

    def __init__(self,
                 period: int = 20,
                 atr_period: int = 10,
                 multiplier: float = 1.5,
                 atr_risk_period: int = 14,
                 max_break_atr: float = 0.5,
                 require_momentum: bool = True,
                 cooldown_bars: int = 5,
                 sl_atr_mult: float = 1.0,
                 tp_atr_mult: float = 3.0,
                 min_sl_pct: float = 0.004,
                 min_tp_pct: float = 0.012,
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.60,
                 max_capital_multiple: float = 2.0,
                 pyramid_multiplier: float = 1.0,
                 reset_after_loss: bool = True,
                 initial_capital: float = 10000):
        """Strategy initialization"""
        self.period = period
        self.atr_period = atr_period
        self.multiplier = multiplier
        self.atr_risk_period = atr_risk_period
        self.max_break_atr = max_break_atr
        self.require_momentum = require_momentum
        self.cooldown_bars = cooldown_bars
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
        self.upper_series = None
        self.middle_series = None
        self.lower_series = None
        self.atr_risk_series = None
        self.open_series = None

        # State
        self.prev_close = None
        self.has_open_position = False
        self.current_capital = None
        self.cooldown_counter = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute Keltner Channels + risk ATR using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)
        close = data['close'].values.astype(np.float64)
        open_price = data['open'].values.astype(np.float64)

        # TA-Lib KC: typical price EMA + independent ATR period
        upper, middle, lower = talib.KC(
            high, low, close,
            timeperiod=self.period,
            atrperiod=self.atr_period,
            nbdev=self.multiplier
        )

        self.upper_series = upper
        self.middle_series = middle
        self.lower_series = lower
        self.open_series = open_price

        valid = int(np.sum(~np.isnan(upper)))
        print(f"  ✅ KC(period={self.period}, atr={self.atr_period}, mult={self.multiplier}): {valid} valid values")

        valid_width = (upper - lower)[~np.isnan(upper)]
        if len(valid_width) > 0:
            print(f"📊 Channel width: min={valid_width.min():.2f}, "
                  f"max={valid_width.max():.2f}, mean={valid_width.mean():.2f}")

        # Separate ATR for SL/TP sizing (wider period = smoother)
        atr_result = talib.ATR(high, low, close, timeperiod=self.atr_risk_period)
        self.atr_risk_series = atr_result if atr_result is not None else np.full(len(data), np.nan)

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
        return round(price * 1.012, 2) if signal == 'long' else round(price * 0.988, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        if atr is not None and atr > 0 and not np.isnan(atr):
            sl_distance = atr * self.sl_atr_mult
            sl_pct = sl_distance / price
            if sl_pct < self.min_sl_pct:
                sl_distance = price * self.min_sl_pct
            return round(price - sl_distance, 2) if signal == 'long' else round(price + sl_distance, 2)
        return round(price * 0.996, 2) if signal == 'long' else round(price * 1.004, 2)

    def on_position_closed(self, pnl: float = None):
        self.has_open_position = False
        if pnl is not None:
            self.last_trade_won = pnl > 0
            if pnl <= 0:
                self.cooldown_counter = self.cooldown_bars

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal — Keltner breakout vs PREVIOUS channel with strict filters"""
        if self.upper_series is None:
            return None
        if kline_index < 1 or kline_index >= len(self.upper_series):
            return None

        upper_prev = self.upper_series[kline_index - 1]
        lower_prev = self.lower_series[kline_index - 1]
        current_atr = self.atr_risk_series[kline_index] if kline_index < len(self.atr_risk_series) else None
        current_open = self.open_series[kline_index]

        if pd.isna(upper_prev) or pd.isna(lower_prev):
            self.prev_close = price
            return None

        # Cooldown
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.prev_close = price
            return None

        if self.has_open_position:
            self.prev_close = price
            return None

        if self.prev_close is None:
            self.prev_close = price
            return None

        signal = None

        # Breakout of PREVIOUS channel
        if self.prev_close <= upper_prev and price > upper_prev:
            signal = 'long'
        elif self.prev_close >= lower_prev and price < lower_prev:
            signal = 'short'

        # Distance filter — avoid chasing exhausted breakouts
        if signal is not None and current_atr is not None and current_atr > 0:
            if signal == 'long':
                break_dist = price - upper_prev
            else:
                break_dist = lower_prev - price
            if break_dist > self.max_break_atr * current_atr:
                signal = None

        # Momentum filter — bar must close in signal direction
        if signal is not None and self.require_momentum:
            if signal == 'long' and price <= current_open:
                signal = None
            if signal == 'short' and price >= current_open:
                signal = None

        self.prev_close = price

        if signal is None:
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
# All trades: 1599
# Win: 377 (23.58%)
# Loss: 1222 (76.42%)
# Total profit from win trades: $16516.09
# Total loss from loss trades: $20501.24
# Total PnL: $-3985.14
# Average profit per trade: $43.81
# Average loss per trade: $16.78
# Profit/loss ratio: 2.61
#
# 📋 FIRST 5 TRADES:
#   long: entry $87730.57, exit $88765.58, PnL: $57.99 (1.16%), reason: take_profit
#   long: entry $88785.38, exit $88412.55, PnL: $-22.12 (-0.44%), reason: stop_loss
#   long: entry $88488.05, exit $89532.00, PnL: $58.20 (1.16%), reason: take_profit
#   long: entry $89852.48, exit $89475.18, PnL: $-22.20 (-0.44%), reason: stop_loss
#   long: entry $89552.85, exit $89176.80, PnL: $-22.15 (-0.44%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $65171.32, exit $64897.65, PnL: $-13.14 (-0.44%), reason: stop_loss
#   short: entry $64193.68, exit $63436.04, PnL: $34.58 (1.16%), reason: take_profit
#   short: entry $63273.77, exit $62526.99, PnL: $34.78 (1.16%), reason: take_profit
#   short: entry $62506.75, exit $62769.33, PnL: $-13.27 (-0.44%), reason: stop_loss
#   long: entry $62864.49, exit $62851.51, PnL: $-1.22 (-0.04%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 829
# Win Rate: 22.07%
# Profit Factor: 0.74
# Sharpe Ratio: -3.74
# Calmar Ratio: -0.68
# Omega Ratio: 0.75
# 📈 Total long return: -2857.47
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 770
# Win Rate: 25.19%
# Profit Factor: 0.88
# Sharpe Ratio: -1.44
# Calmar Ratio: -0.27
# Omega Ratio: 0.89
# 📈 Total short return: -1127.67
#
#
# 📊 Total statistic:
# Total trades: 1599 (829 longs + 770 shorts)
# Sharpe Ratio: -3.66
# Calmar Ratio: -0.48
# Omega Ratio: 0.81
# Max Drawdown: -4205.29 (-41.60%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $6,014.86
# Total return: -39.85%