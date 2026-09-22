import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict
from collections import deque


class COPPOCKStrategy:
    """COPPOCK (Coppock Curve) strategy using TA-Lib

    COPPOCK = WMA(ROC(11) + ROC(14), 10).
    - Buy: crosses above 0 (tuned: 4 bars below 0 first)
    - Sell: crosses below 0

    TA-Lib COPPOCK requires custom wrapper in some versions.
    If talib.COPPOCK unavailable, compute manually.
    """

    def __init__(self,
                 roc1_period: int = 11,
                 roc2_period: int = 14,
                 wma_period: int = 10,
                 tuned_bars: int = 4,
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
        self.roc1_period = roc1_period
        self.roc2_period = roc2_period
        self.wma_period = wma_period
        self.tuned_bars = tuned_bars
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
        self.coppock_series = None
        self.trend_ema_series = None
        self.atr_series = None

        # State
        self.coppock_history = deque(maxlen=tuned_bars + 2)
        self.has_open_position = False
        self.current_capital = None

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def _compute_coppock(self, close: np.ndarray) -> np.ndarray:
        """Manual COPPOCK = WMA(ROC(11) + ROC(14), 10)"""
        # ROC via TA-Lib
        roc1 = talib.ROC(close, timeperiod=self.roc1_period)
        roc2 = talib.ROC(close, timeperiod=self.roc2_period)

        roc_sum = roc1 + roc2

        # WMA via TA-Lib
        coppock = talib.WMA(roc_sum, timeperiod=self.wma_period)

        return coppock

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute COPPOCK + ATR + EMA using TA-Lib"""
        print("🔧 Precomputing indicators with TA-Lib...")

        close = data['close'].values.astype(np.float64)
        high = data['high'].values.astype(np.float64)
        low = data['low'].values.astype(np.float64)

        # COPPOCK — native TA-Lib function with correct parameter names
        coppock_result = talib.COPPOCK(
            close,
            wmaperiod=self.wma_period,
            roc1period=self.roc1_period,
            roc2period=self.roc2_period
        )

        if coppock_result is not None:
            self.coppock_series = coppock_result
            valid = int(np.sum(~np.isnan(self.coppock_series)))
            print(f"  ✅ COPPOCK({self.roc1_period}/{self.roc2_period}/{self.wma_period}): {valid} valid values")

            valid_cop = self.coppock_series[~np.isnan(self.coppock_series)]
            if len(valid_cop) > 0:
                print(f"📊 COPPOCK stats: min={valid_cop.min():.2f}, max={valid_cop.max():.2f}, "
                      f"mean={valid_cop.mean():.2f}")
        else:
            print("  ❌ COPPOCK calculation failed")
            self.coppock_series = np.full(len(data), np.nan)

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
        """Generate signal — COPPOCK tuned zero-line crossover"""
        if self.coppock_series is None:
            return None
        if kline_index >= len(self.coppock_series):
            return None

        current_cop = self.coppock_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_cop):
            return None

        # Add to rolling history
        self.coppock_history.append(current_cop)

        if self.has_open_position:
            return None

        if len(self.coppock_history) < self.tuned_bars + 1:
            return None

        signal = None
        recent = list(self.coppock_history)

        # Tuned: 4 bars below 0, current above 0 → BUY
        if recent[-1] > 0:
            if all(v < 0 for v in recent[-(self.tuned_bars + 1):-1]):
                signal = 'long'

        # Tuned: 4 bars above 0, current below 0 → SELL
        elif recent[-1] < 0:
            if all(v > 0 for v in recent[-(self.tuned_bars + 1):-1]):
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