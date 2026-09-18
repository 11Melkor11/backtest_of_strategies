import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict
from collections import deque


class EFIStrategy:
    """EFI strategy — percentile-based Elder's Force Index

    EFI = EMA((close - close[prev]) × volume, length).
    - EFI <= p5 → extreme negative force → LONG (mean reversion)
    - EFI >= p95 → extreme positive force → SHORT (mean reversion)

    Position cap: max 60% per trade, max 2× initial capital.
    """

    def __init__(self,
                 length: int = 13,
                 mamode: str = "ema",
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
        self.mamode = mamode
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
        self.efi_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # Rolling EFI history
        self.efi_history = deque(maxlen=lookback_bars)

        # State
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute EFI + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        efi_result = ta.efi(
            close=data['close'],
            volume=data['volume'],
            length=self.length
        )

        if efi_result is not None and len(efi_result) > 0:
            self.efi_series = efi_result.values
            valid = int(np.sum(~np.isnan(self.efi_series)))
            print(f"  ✅ EFI({self.length}): {valid} valid values")

            valid_efi = self.efi_series[~np.isnan(self.efi_series)]
            if len(valid_efi) > 0:
                print(f"📊 EFI stats: min={valid_efi.min():.2e}, max={valid_efi.max():.2e}, "
                      f"mean={valid_efi.mean():.2e}, std={valid_efi.std():.2e}")
        else:
            print("  ❌ EFI calculation failed")
            self.efi_series = np.full(len(data), np.nan)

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
        """Generate signal — percentile-based EFI"""
        if self.efi_series is None:
            return None
        if kline_index >= len(self.efi_series):
            return None

        current_efi = self.efi_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_efi):
            return None

        # Add to rolling history
        self.efi_history.append(current_efi)

        if self.has_open_position:
            return None

        if len(self.efi_history) < self.lookback_bars:
            return None

        # Rolling percentile thresholds
        efi_array = np.array(self.efi_history)
        buy_threshold = float(np.percentile(efi_array, self.buy_percentile))
        sell_threshold = float(np.percentile(efi_array, self.sell_percentile))

        signal = None

        # Mean-reversion:
        # EFI <= p5 → extreme negative force → LONG
        # EFI >= p95 → extreme positive force → SHORT
        if current_efi <= buy_threshold:
            signal = 'long'
        elif current_efi >= sell_threshold:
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
# All trades: 619
# Win: 177 (28.59%)
# Loss: 442 (71.41%)
# Total profit from win trades: $14356.40
# Total loss from loss trades: $13312.81
# Total PnL: $1043.58
# Average profit per trade: $81.11
# Average loss per trade: $30.12
# Profit/loss ratio: 2.69
#
# 📋 FIRST 5 TRADES:
#   long: entry $87885.09, exit $89185.52, PnL: $72.98 (1.46%), reason: take_profit
#   long: entry $89637.96, exit $89171.94, PnL: $-32.63 (-0.54%), reason: stop_loss
#   short: entry $89021.60, exit $89484.60, PnL: $-27.11 (-0.54%), reason: stop_loss
#   long: entry $90098.21, exit $89629.79, PnL: $-27.03 (-0.54%), reason: stop_loss
#   short: entry $89483.15, exit $89948.55, PnL: $-26.97 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $64423.84, exit $64088.90, PnL: $-29.93 (-0.54%), reason: stop_loss
#   long: entry $64109.71, exit $63776.40, PnL: $-29.85 (-0.54%), reason: stop_loss
#   long: entry $64553.85, exit $64218.24, PnL: $-29.77 (-0.54%), reason: stop_loss
#   short: entry $63697.83, exit $62754.91, PnL: $80.31 (1.46%), reason: take_profit
#   short: entry $62698.53, exit $63024.62, PnL: $-35.90 (-0.54%), reason: stop_loss
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 270
# Win Rate: 29.26%
# Profit Factor: 1.12
# Sharpe Ratio: 0.81
# Calmar Ratio: 1.08
# Omega Ratio: 1.12
# 📈 Total long return: 677.79
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 349
# Win Rate: 28.08%
# Profit Factor: 1.05
# Sharpe Ratio: 0.44
# Calmar Ratio: 0.59
# Omega Ratio: 1.05
# 📈 Total short return: 365.79
#
#
# 📊 Total statistic:
# Total trades: 619 (270 longs + 349 shorts)
# Sharpe Ratio: 0.87
# Calmar Ratio: 0.83
# Omega Ratio: 1.08
# Max Drawdown: -715.18 (-6.22%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $11,043.58
# Total return: 10.44%