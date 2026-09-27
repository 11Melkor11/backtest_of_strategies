import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class ShortLineStrategy:
    """Short Line Candle (CDLSHORTLINE) trend-continuation strategy
    using TA-Lib.

    Short Line Candle is a single-candle pattern: a candle with a small
    body (short in relation to its total range). It signals LOW
    VOLATILITY and hesitation, but has a COLOR (bullish or bearish).

    This strategy treats short line as a TREND-CONTINUATION signal:
        - Bullish short line ABOVE EMA + RSI not overbought -> LONG
        - Bearish short line BELOW EMA + RSI not oversold   -> SHORT

    Logic: a small pause candle in the direction of the existing trend
    often precedes continuation.

    Differences from related patterns:
        - CDLDOJI:         body ~= 0 (strict), directionless
        - CDLSPINNINGTOP:  short body + LONG shadows on both sides
        - CDLSHORTLINE:    short body + short shadows (just a small candle)

    TA-Lib output:
        +100 (or +80) = bullish short line
        -100 (or -80) = bearish short line
        0             = no pattern

    Signal counting:
        Uses sign-based comparison (pattern_value > 0 / < 0) instead of
        strict equality, so it works with any TA-Lib build (±80/±100/±200).

    Trend-following EMA filter:
        Short line is a pause/confirmation pattern, so we require:
            LONG  -> price ABOVE EMA
            SHORT -> price BELOW EMA

    Higher cooldown:
        Short line fires very often (~1 per 6 bars on 15m). We use a
        larger cooldown (10 bars) to reduce commission drag.

    Tuned for 15m crypto trading with 1:3 risk-reward ratio:
        SL = 1.0 x ATR
        TP = 3.0 x ATR
    """

    def __init__(self,
                 # --- trend filter (short line confirms the trend) ---
                 use_ema_filter: bool = True,
                 ema_period: int = 50,
                 # --- momentum filter ---
                 use_rsi_filter: bool = True,
                 rsi_period: int = 14,
                 rsi_long_max: float = 70.0,
                 rsi_short_min: float = 30.0,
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
                 cooldown_bars: int = 10,
                 initial_capital: float = 10000):
        """Strategy initialization.

        Args:
            use_ema_filter: require trend alignment
            ema_period: trend EMA period
            use_rsi_filter: enable RSI confirmation
            rsi_period: RSI period
            rsi_long_max: max RSI for long entry
            rsi_short_min: min RSI for short entry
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
                           (10 — higher because short line fires often)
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
        """Precompute CDLSHORTLINE + ATR + EMA + RSI using TA-Lib."""
        print("🔧 Precomputing Short Line indicators with TA-Lib...")

        open_p = data['open'].values.astype(np.float64)
        high_p = data['high'].values.astype(np.float64)
        low_p = data['low'].values.astype(np.float64)
        close_p = data['close'].values.astype(np.float64)

        # CDLSHORTLINE — returns +100 (bullish) or -100 (bearish) or 0
        self.pattern_series = talib.CDLSHORTLINE(open_p, high_p, low_p, close_p)

        # Universal sign-based counting
        bullish = int(np.sum(self.pattern_series > 0))
        bearish = int(np.sum(self.pattern_series < 0))
        print(f"  ✅ CDLSHORTLINE: {bullish} bullish, {bearish} bearish, "
              f"out of {len(data)} bars")

        if bullish + bearish == 0:
            print("  ⚠️  Zero patterns detected. Try a different timeframe.")

        # ATR for risk management
        atr_result = talib.ATR(high_p, low_p, close_p, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)
        valid_atr = int(np.sum(~np.isnan(self.atr_series)))
        print(f"  ✅ ATR({self.atr_period}): {valid_atr} valid values")

        # EMA trend filter (trend-following: short line confirms the trend)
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
        """Generate long/short signal on CDLSHORTLINE with filters."""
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

        # Pattern detection — sign-based, works with any TA-Lib build
        pattern_value = self.pattern_series[kline_index]

        if pattern_value > 0:
            signal = 'long'
        elif pattern_value < 0:
            signal = 'short'
        else:
            return None

        # EMA trend filter — short line is a pause in the trend:
        #   long  -> price ABOVE EMA
        #   short -> price BELOW EMA
        if self.use_ema_filter and self.ema_series is not None:
            current_ema = self.ema_series[kline_index]
            if not np.isnan(current_ema):
                if signal == 'long' and price <= current_ema:
                    return None
                if signal == 'short' and price >= current_ema:
                    return None

        # RSI filter — avoid extremes
        if self.use_rsi_filter and self.rsi_series is not None:
            current_rsi = self.rsi_series[kline_index]
            if not np.isnan(current_rsi):
                if signal == 'long' and current_rsi > self.rsi_long_max:
                    return None
                if signal == 'short' and current_rsi < self.rsi_short_min:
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
# All trades: 516
# Win: 133 (25.78%)
# Loss: 383 (74.22%)
# Total profit from win trades: $7482.55
# Total loss from loss trades: $8600.36
# Total PnL: $-1117.81
# Average profit per trade: $56.26
# Average loss per trade: $22.46
# Profit/loss ratio: 2.51
#
# 📋 FIRST 5 TRADES:
#   short: entry $87867.11, exit $88148.34, PnL: $-17.00 (-0.34%), reason: stop_loss
#   long: entry $88344.83, exit $89122.11, PnL: $42.92 (0.86%), reason: take_profit
#   long: entry $89153.01, exit $88867.78, PnL: $-20.45 (-0.34%), reason: stop_loss
#   long: entry $90587.16, exit $90103.78, PnL: $-27.70 (-0.55%), reason: stop_loss
#   long: entry $89763.18, exit $89402.87, PnL: $-21.02 (-0.42%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $63977.70, exit $64182.47, PnL: $-15.11 (-0.34%), reason: stop_loss
#   long: entry $64742.37, exit $64535.24, PnL: $-15.08 (-0.34%), reason: stop_loss
#   short: entry $64267.77, exit $63702.10, PnL: $38.10 (0.86%), reason: take_profit
#   short: entry $62817.52, exit $63019.14, PnL: $-18.20 (-0.34%), reason: stop_loss
#   short: entry $62923.51, exit $62864.09, PnL: $3.30 (0.07%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 241
# Win Rate: 24.48%
# Profit Factor: 0.77
# Sharpe Ratio: -6.35
# Calmar Ratio: -10.29
# Omega Ratio: 0.78
# 📈 Total long return: -934.26
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 275
# Win Rate: 26.91%
# Profit Factor: 0.96
# Sharpe Ratio: -1.23
# Calmar Ratio: -2.02
# Omega Ratio: 0.95
# 📈 Total short return: -183.55
#
#
# 📊 Total statistic:
# Total trades: 516 (241 longs + 275 shorts)
# Sharpe Ratio: -4.90
# Calmar Ratio: -6.16
# Omega Ratio: 0.87
# Max Drawdown: -1376.20 (-13.55%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $8,882.19
# Total return: -11.18%