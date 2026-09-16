import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class ALMAStrategy:
    """ALMA strategy — price crossover with trend filter

    ALMA = Gaussian-weighted moving average.
    - Smoother than EMA, less lag than SMA
    - Signal: price crosses ALMA
    """

    def __init__(self,
                 length: int = 50,
                 sigma: float = 6.0,
                 distribution_offset: float = 0.85,
                 use_trend_filter: bool = True,  # EMA200
                 trend_ema_period: int = 200,
                 min_bars_between: int = 60,
                 cooldown_after_loss: int = 120,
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
        self.sigma = sigma
        self.distribution_offset = distribution_offset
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
        self.pyramid_multiplier = pyramid_multiplier
        self.reset_after_loss = reset_after_loss

        # Precomputed arrays
        self.alma_series = None
        self.ema_series = None
        self.atr_series = None

        # State
        self.price_previous = None
        self.alma_previous = None
        self.has_open_position = False
        self.current_capital = None
        self.trades_count = 0
        self.last_trade_bar = -999999
        self.last_close_bar = -999999
        self._current_bar = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute ALMA + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # ALMA via pandas_ta
        alma_result = ta.alma(
            close=data['close'],
            length=self.length,
            sigma=self.sigma,
            distribution_offset=self.distribution_offset
        )

        if alma_result is not None and len(alma_result) > 0:
            self.alma_series = alma_result.values
            valid = int(np.sum(~np.isnan(self.alma_series)))
            print(f"  ✅ ALMA: {valid} valid values")

            valid_alma = self.alma_series[~np.isnan(self.alma_series)]
            if len(valid_alma) > 0:
                print(f"📊 ALMA stats: min={valid_alma.min():.2f}, max={valid_alma.max():.2f}")
        else:
            print("  ❌ ALMA calculation failed")
            self.alma_series = np.full(len(data), np.nan)

        # ATR
        atr_result = ta.atr(
            high=data['high'], low=data['low'], close=data['close'],
            length=self.atr_period
        )
        self.atr_series = atr_result.values if atr_result is not None else np.full(len(data), np.nan)

        # EMA200
        if self.use_trend_filter:
            ema_result = ta.ema(close=data['close'], length=self.trend_ema_period)
            self.ema_series = ema_result.values if ema_result is not None else np.full(len(data), np.nan)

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
        """Generate signal — price crossover ALMA"""
        self._current_bar = kline_index

        if self.alma_series is None:
            return None
        if kline_index >= len(self.alma_series):
            return None

        current_alma = self.alma_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_alma):
            return None

        if self.has_open_position:
            self.price_previous = price
            self.alma_previous = current_alma
            return None

        # FILTER 1: Min bars between trades
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # FILTER 2: Cooldown after loss
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if self.price_previous is None or self.alma_previous is None:
            self.price_previous = price
            self.alma_previous = current_alma
            return None

        signal = None

        # Price crossover ALMA
        if self.price_previous <= self.alma_previous and price > current_alma:
            signal = 'long'
        elif self.price_previous >= self.alma_previous and price < current_alma:
            signal = 'short'

        self.price_previous = price
        self.alma_previous = current_alma

        if signal is None:
            return None

        # FILTER 3: Trend filter (EMA200)
        if self.use_trend_filter and self.ema_series is not None:
            current_ema = self.ema_series[kline_index]
            if not np.isnan(current_ema):
                if signal == 'long' and price < current_ema:
                    return None
                if signal == 'short' and price > current_ema:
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
# All trades: 769
# Win: 200 (26.01%)
# Loss: 569 (73.99%)
# Total profit from win trades: $15568.26
# Total loss from loss trades: $16715.47
# Total PnL: $-1147.21
# Average profit per trade: $77.84
# Average loss per trade: $29.38
# Profit/loss ratio: 2.65
#
# 📋 FIRST 5 TRADES:
#   short: entry $87882.11, exit $88339.18, PnL: $-27.00 (-0.54%), reason: stop_loss
#   long: entry $88324.03, exit $89630.97, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89778.18, exit $89311.42, PnL: $-40.68 (-0.54%), reason: stop_loss
#   long: entry $89439.04, exit $90762.47, PnL: $73.02 (1.46%), reason: take_profit
#   long: entry $90412.84, exit $89942.78, PnL: $-40.81 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64174.62, exit $65124.21, PnL: $64.14 (1.46%), reason: take_profit
#   long: entry $65139.21, exit $64800.56, PnL: $-35.84 (-0.54%), reason: stop_loss
#   short: entry $64316.57, exit $63364.50, PnL: $64.37 (1.46%), reason: take_profit
#   short: entry $62616.54, exit $62942.20, PnL: $-35.97 (-0.54%), reason: stop_loss
#   short: entry $62997.40, exit $62864.09, PnL: $8.47 (0.19%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 387
# Win Rate: 24.29%
# Profit Factor: 0.86
# Sharpe Ratio: -1.24
# Calmar Ratio: -0.87
# Omega Ratio: 0.87
# 📈 Total long return: -1160.99
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 382
# Win Rate: 27.75%
# Profit Factor: 1.00
# Sharpe Ratio: 0.25
# Calmar Ratio: 0.01
# Omega Ratio: 1.03
# 📈 Total short return: 13.78
#
#
# 📊 Total statistic:
# Total trades: 769 (387 longs + 382 shorts)
# Sharpe Ratio: -0.68
# Calmar Ratio: -0.43
# Omega Ratio: 0.95
# Max Drawdown: -1351.06 (-13.33%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,852.79
# Total return: -11.47%