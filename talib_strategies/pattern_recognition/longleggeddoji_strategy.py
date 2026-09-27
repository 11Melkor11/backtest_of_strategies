import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class LongLeggedDojiStrategy:
    """Long-Legged Doji (CDLLONGLEGGEDDOJI) reversal strategy using TA-Lib.

    Long-Legged Doji is a single-candle pattern with:
        - open ~= close (tiny body at the center)
        - long upper AND lower shadows
        - body tiny relative to total range

    It signals strong INDECISION and elevated volatility, not direction.
    TA-Lib returns +100 (a coding artifact — long-legged doji is
    directionally neutral by itself).

    This strategy treats long-legged doji as a TRIGGER and uses EMA + RSI
    to determine DIRECTION as a counter-trend reversal:
        - Doji BELOW EMA + RSI oversold   -> LONG  (reversal up)
        - Doji ABOVE EMA + RSI overbought -> SHORT (reversal down)

    Differences from related patterns:
        - CDLDOJI:              any shadows, body ~= 0
        - CDLLONGLEGGEDDOJI:    LONG shadows on both sides, body ~= 0
        - CDLHIGHWAVE:          long shadows, small (but non-zero) body

    Signal counting:
        Uses sign-based comparison (pattern_value != 0) — any build works
        (±80/±100/±200).

    Tuned for 15m crypto trading with 1:3 risk-reward ratio:
        SL = 1.0 x ATR
        TP = 3.0 x ATR
    """

    def __init__(self,
                 # --- counter-trend filter (long-legged doji = potential reversal) ---
                 use_ema_filter: bool = True,
                 ema_period: int = 50,
                 # --- momentum filter ---
                 use_rsi_filter: bool = True,
                 rsi_period: int = 14,
                 rsi_long_max: float = 45.0,
                 rsi_short_min: float = 55.0,
                 # --- risk management ---
                 atr_period: int = 14,
                 sl_atr_mult: float = 1.0,
                 tp_atr_mult: float = 3.0,
                 min_sl_pct: float = 0.003,
                 min_tp_pct: float = 0.009,
                 # --- money management ---
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.60,
                 max_capital_multiple: float = 2.0,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True,
                 cooldown_bars: int = 5,
                 initial_capital: float = 10000):
        """Strategy initialization.

        Args:
            use_ema_filter: require counter-trend context
            ema_period: trend EMA period
            use_rsi_filter: enable RSI confirmation
            rsi_period: RSI period
            rsi_long_max: max RSI for long entry (oversold zone)
            rsi_short_min: min RSI for short entry (overbought zone)
            atr_period: ATR period for SL/TP
            sl_atr_mult: stop-loss ATR multiplier (1.0 for RR 1:3)
            tp_atr_mult: take-profit ATR multiplier (3.0 for RR 1:3)
            min_sl_pct: minimum SL as fraction of price
            min_tp_pct: minimum TP as fraction of price
            base_position_size_pct: base position size fraction
            max_position_size_pct: max position size after pyramid
            max_capital_multiple: hard cap vs initial capital
            pyramid_multiplier: anti-martingale multiplier
            reset_after_loss: reset size after losing trade
            cooldown_bars: bars to wait after losing trade
            initial_capital: for position cap calculation
        """
        self.use_ema_filter = use_ema_filter
        self.ema_period = ema_period
        self.use_rsi_filter = use_rsi_filter
        self.rsi_period = rsi_period
        self.rsi_long_max = rsi_long_max
        self.rsi_short_min = rsi_short_min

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
        self.cooldown_bars = cooldown_bars
        self.initial_capital = initial_capital

        # Precomputed arrays
        self.pattern_series = None
        self.atr_series = None
        self.ema_series = None
        self.rsi_series = None

        # State
        self.has_open_position = False
        self.current_capital = None
        self.cooldown_counter = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    # ------------------------------------------------------------------
    # PRECOMPUTE
    # ------------------------------------------------------------------

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute CDLLONGLEGGEDDOJI + ATR + EMA + RSI using TA-Lib."""
        print("🔧 Precomputing Long-Legged Doji indicators with TA-Lib...")

        open_p = data['open'].values.astype(np.float64)
        high_p = data['high'].values.astype(np.float64)
        low_p = data['low'].values.astype(np.float64)
        close_p = data['close'].values.astype(np.float64)

        # CDLLONGLEGGEDDOJI — returns +100 (doji found) or 0.
        # Note: TA-Lib marks it as +100 (bullish) as a coding artifact,
        # but it is directionally neutral. We treat it as a trigger only.
        self.pattern_series = talib.CDLLONGLEGGEDDOJI(open_p, high_p, low_p, close_p)

        # Sign-based counting (long-legged doji only has positive values)
        doji_count = int(np.sum(self.pattern_series != 0))
        print(f"  ✅ CDLLONGLEGGEDDOJI: {doji_count} doji detected "
              f"out of {len(data)} bars")
        print(f"     (Long-legged doji is NEUTRAL — direction from EMA + RSI)")

        if doji_count == 0:
            print("  ⚠️  Zero patterns detected. Try a different timeframe.")

        # ATR for risk management
        atr_result = talib.ATR(high_p, low_p, close_p, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)
        valid_atr = int(np.sum(~np.isnan(self.atr_series)))
        print(f"  ✅ ATR({self.atr_period}): {valid_atr} valid values")

        # EMA trend filter (used for counter-trend context)
        if self.use_ema_filter:
            ema_result = talib.EMA(close_p, timeperiod=self.ema_period)
            self.ema_series = ema_result if ema_result is not None else np.full(len(data), np.nan)
            print(f"  ✅ EMA({self.ema_period}) computed")

        # RSI momentum filter
        if self.use_rsi_filter:
            rsi_result = talib.RSI(close_p, timeperiod=self.rsi_period)
            self.rsi_series = rsi_result if rsi_result is not None else np.full(len(data), np.nan)
            print(f"  ✅ RSI({self.rsi_period}) computed")

        print(f"✅ Precomputed {len(data)} bars")

    # ------------------------------------------------------------------
    # MONEY MANAGEMENT
    # ------------------------------------------------------------------

    def calculate_position_size(self, current_capital: float, price: float) -> float:
        """Anti-martingale sizing with hard cap."""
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
        """ATR-based take-profit (RR 1:3)."""
        if atr is not None and atr > 0 and not np.isnan(atr):
            tp_distance = atr * self.tp_atr_mult
            tp_pct = tp_distance / price
            if tp_pct < self.min_tp_pct:
                tp_distance = price * self.min_tp_pct
            return round(price + tp_distance, 2) if signal == 'long' else round(price - tp_distance, 2)
        return round(price * 1.009, 2) if signal == 'long' else round(price * 0.991, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        """ATR-based stop-loss (RR 1:3)."""
        if atr is not None and atr > 0 and not np.isnan(atr):
            sl_distance = atr * self.sl_atr_mult
            sl_pct = sl_distance / price
            if sl_pct < self.min_sl_pct:
                sl_distance = price * self.min_sl_pct
            return round(price - sl_distance, 2) if signal == 'long' else round(price + sl_distance, 2)
        return round(price * 0.997, 2) if signal == 'long' else round(price * 1.003, 2)

    def on_position_closed(self, pnl: float = None):
        """Called when position is closed."""
        self.has_open_position = False
        if pnl is not None:
            self.last_trade_won = pnl > 0
            if pnl <= 0:
                self.cooldown_counter = self.cooldown_bars

    # ------------------------------------------------------------------
    # SIGNAL GENERATION
    # ------------------------------------------------------------------

    def signal_generator(self, price: float, kline_index: int,
                         current_capital: float = None,
                         high: float = None, low: float = None) -> Optional[Dict]:
        """Generate signal on CDLLONGLEGGEDDOJI with context-based direction.

        Long-legged doji alone gives no direction. Direction is determined by:
            - EMA50: counter-trend (below -> long, above -> short)
            - RSI:   oversold/overbought confirmation
        """
        if self.pattern_series is None:
            return None
        if kline_index >= len(self.pattern_series):
            return None

        # Cooldown
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            return None

        if self.has_open_position:
            return None

        # Pattern detection — long-legged doji is directionally neutral,
        # so we only check that it exists (any non-zero value)
        pattern_value = self.pattern_series[kline_index]

        if pattern_value == 0:
            return None

        # Direction is determined by EMA + RSI context
        signal = None

        if self.use_ema_filter and self.ema_series is not None:
            current_ema = self.ema_series[kline_index]
            if np.isnan(current_ema):
                return None

            if price < current_ema:
                signal = 'long'
            elif price > current_ema:
                signal = 'short'
            else:
                return None

        # RSI confirmation
        if self.use_rsi_filter and self.rsi_series is not None:
            current_rsi = self.rsi_series[kline_index]
            if not np.isnan(current_rsi):
                if signal == 'long' and current_rsi > self.rsi_long_max:
                    return None
                if signal == 'short' and current_rsi < self.rsi_short_min:
                    return None

        # If no EMA filter, doji alone cannot decide direction
        if signal is None:
            return None

        # ATR-based risk levels
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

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
# All trades: 552
# Win: 145 (26.27%)
# Loss: 407 (73.73%)
# Total profit from win trades: $8484.22
# Total loss from loss trades: $9106.87
# Total PnL: $-622.64
# Average profit per trade: $58.51
# Average loss per trade: $22.38
# Profit/loss ratio: 2.61
#
# 📋 FIRST 5 TRADES:
#   short: entry $87948.20, exit $88229.69, PnL: $-17.00 (-0.34%), reason: stop_loss
#   short: entry $88157.18, exit $88439.34, PnL: $-16.97 (-0.34%), reason: stop_loss
#   short: entry $88663.03, exit $88946.81, PnL: $-16.95 (-0.34%), reason: stop_loss
#   short: entry $89418.16, exit $89704.35, PnL: $-16.92 (-0.34%), reason: stop_loss
#   short: entry $90548.74, exit $91034.24, PnL: $-27.62 (-0.56%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $64793.52, exit $65000.90, PnL: $-16.03 (-0.34%), reason: stop_loss
#   short: entry $64914.51, exit $65122.27, PnL: $-16.00 (-0.34%), reason: stop_loss
#   long: entry $64368.24, exit $64162.29, PnL: $-15.97 (-0.34%), reason: stop_loss
#   long: entry $63668.77, exit $63465.06, PnL: $-15.94 (-0.34%), reason: stop_loss
#   long: entry $62671.07, exit $62851.51, PnL: $12.55 (0.27%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 282
# Win Rate: 26.24%
# Profit Factor: 0.93
# Sharpe Ratio: -1.44
# Calmar Ratio: -6.85
# Omega Ratio: 0.95
# 📈 Total long return: -348.74
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 270
# Win Rate: 26.30%
# Profit Factor: 0.94
# Sharpe Ratio: -1.91
# Calmar Ratio: -5.38
# Omega Ratio: 0.93
# 📈 Total short return: -273.90
#
#
# 📊 Total statistic:
# Total trades: 552 (282 longs + 270 shorts)
# Sharpe Ratio: -2.37
# Calmar Ratio: -6.12
# Omega Ratio: 0.94
# Max Drawdown: -761.48 (-7.60%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,377.36
# Total return: -6.23%