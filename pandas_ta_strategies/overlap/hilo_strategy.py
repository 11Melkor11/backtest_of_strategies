import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class HILOStrategy:
    """Gann HiLo Activator strategy — flip signal with trend filter

    HILO = Gann HiLo Activator (Krausz, 1998).
    - Trend-following dynamic trailing stop
    - Flips state ONLY on close (not on wick)
    - Zero-line regime: never trade against HILO direction

    Signal logic:
    - LONG: HILO flips to bullish (close crosses above High MA)
    - SHORT: HILO flips to bearish (close crosses below Low MA)
    """

    def __init__(self,
                 high_length: int = 13,  # High MA period
                 low_length: int = 21,  # Low MA period
                 mamode: str = 'sma',  # MA type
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
        self.high_length = high_length
        self.low_length = low_length
        self.mamode = mamode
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
        self.hilo_series = None
        self.ema_series = None
        self.atr_series = None

        # State
        self.hilo_previous = None
        self.hilo_direction = None  # 'up' or 'down'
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
        """Precompute HILO + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # HILO via pandas_ta
        hilo_result = ta.hilo(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            high_length=self.high_length,
            low_length=self.low_length,
            mamode=self.mamode
        )

        if hilo_result is not None and len(hilo_result) > 0:
            cols = hilo_result.columns.tolist()
            print(f"  📋 HILO columns: {cols}")

            # Main line is first column
            self.hilo_series = hilo_result[cols[0]].values
            valid = int(np.sum(~np.isnan(self.hilo_series)))
            print(f"  ✅ HILO: {valid} valid values")
        else:
            print("  ❌ HILO calculation failed")
            self.hilo_series = np.full(len(data), np.nan)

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
        """Generate signal — HILO flip"""
        self._current_bar = kline_index

        if self.hilo_series is None:
            return None
        if kline_index >= len(self.hilo_series):
            return None

        current_hilo = self.hilo_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_hilo):
            return None

        # Determine current HILO direction
        # If price above HILO line → 'up', else 'down'
        current_direction = 'up' if price > current_hilo else 'down'

        if self.has_open_position:
            self.hilo_previous = current_hilo
            self.hilo_direction = current_direction
            return None

        # FILTER 1: Min bars between trades
        if kline_index - self.last_trade_bar < self.min_bars_between:
            self.hilo_previous = current_hilo
            self.hilo_direction = current_direction
            return None

        # FILTER 2: Cooldown after loss
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            self.hilo_previous = current_hilo
            self.hilo_direction = current_direction
            return None

        # Detect flip
        if self.hilo_direction is None:
            self.hilo_previous = current_hilo
            self.hilo_direction = current_direction
            return None

        signal = None

        # Flip from down to up → LONG
        if self.hilo_direction == 'down' and current_direction == 'up':
            signal = 'long'
        # Flip from up to down → SHORT
        elif self.hilo_direction == 'up' and current_direction == 'down':
            signal = 'short'

        self.hilo_previous = current_hilo
        self.hilo_direction = current_direction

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
# All trades: 739
# Win: 183 (24.76%)
# Loss: 556 (75.24%)
# Total profit from win trades: $14057.60
# Total loss from loss trades: $15930.97
# Total PnL: $-1873.37
# Average profit per trade: $76.82
# Average loss per trade: $28.65
# Profit/loss ratio: 2.68
#
# 📋 FIRST 5 TRADES:
#   short: entry $87691.53, exit $88147.61, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88115.51, exit $89419.36, PnL: $72.79 (1.46%), reason: take_profit
#   long: entry $89680.87, exit $89214.62, PnL: $-40.68 (-0.54%), reason: stop_loss
#   long: entry $90196.92, exit $89727.99, PnL: $-27.01 (-0.54%), reason: stop_loss
#   short: entry $89681.03, exit $90147.46, PnL: $-26.95 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $64019.20, exit $64352.16, PnL: $-21.98 (-0.54%), reason: stop_loss
#   long: entry $64614.06, exit $64278.13, PnL: $-21.92 (-0.54%), reason: stop_loss
#   short: entry $64249.17, exit $63298.10, PnL: $59.12 (1.46%), reason: take_profit
#   short: entry $62592.54, exit $62918.08, PnL: $-33.04 (-0.54%), reason: stop_loss
#   short: entry $62933.01, exit $62864.09, PnL: $3.64 (0.09%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 357
# Win Rate: 23.25%
# Profit Factor: 0.82
# Sharpe Ratio: -1.67
# Calmar Ratio: -0.69
# Omega Ratio: 0.82
# 📈 Total long return: -1383.34
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 382
# Win Rate: 26.18%
# Profit Factor: 0.94
# Sharpe Ratio: -0.45
# Calmar Ratio: -0.25
# Omega Ratio: 0.95
# 📈 Total short return: -490.04
#
#
# 📊 Total statistic:
# Total trades: 739 (357 longs + 382 shorts)
# Sharpe Ratio: -1.47
# Calmar Ratio: -0.47
# Omega Ratio: 0.89
# Max Drawdown: -2003.44 (-19.84%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,126.63
# Total return: -18.73%