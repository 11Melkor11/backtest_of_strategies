import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class GravestoneDojiStrategy:
    """Gravestone Doji (CDLGRAVESTONEDOJI) bearish reversal strategy
    using TA-Lib.

    Gravestone Doji is a single-candle pattern with:
        - open ≈ close ≈ low (tiny body at the bottom)
        - long upper shadow
        - almost no lower shadow

    It shows buyers pushed price up, but sellers fully recovered and
    closed near the low. Classic BEARISH reversal at the top of an
    uptrend.

    TA-Lib output QUIRK:
        CDLGRAVESTONEDOJI returns +100 (not -100), because TA-Lib codes
        it as a variant of Doji with a positive sign. Economically it is
        BEARISH. This strategy INVERTS the sign:
            pattern_value > 0 -> SHORT
        Strategy is SHORT-ONLY.

    Signal counting:
        Uses sign-based comparison (pattern_value > 0) instead of strict
        equality to +100, so it works with any TA-Lib build (±80/±100/±200).

    Counter-trend EMA filter:
        Gravestone doji is a reversal pattern, so we require:
            SHORT -> price ABOVE EMA (uptrend context)

    Tuned for 15m crypto trading with 1:3 risk-reward ratio:
        SL = 1.0 x ATR
        TP = 3.0 x ATR
    """

    def __init__(self,
                 # --- counter-trend filter (gravestone = reversal) ---
                 use_ema_filter: bool = True,
                 ema_period: int = 50,
                 # --- momentum filter ---
                 use_rsi_filter: bool = True,
                 rsi_period: int = 14,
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
            use_ema_filter: require price above EMA (counter-trend short)
            ema_period: trend EMA period
            use_rsi_filter: enable RSI confirmation
            rsi_period: RSI period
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
        """Precompute CDLGRAVESTONEDOJI + ATR + EMA + RSI using TA-Lib."""
        print("🔧 Precomputing Gravestone Doji indicators with TA-Lib...")

        open_p = data['open'].values.astype(np.float64)
        high_p = data['high'].values.astype(np.float64)
        low_p = data['low'].values.astype(np.float64)
        close_p = data['close'].values.astype(np.float64)

        # CDLGRAVESTONEDOJI — TA-Lib returns +100 (sign is inverted
        # relative to economic direction; gravestone is BEARISH)
        self.pattern_series = talib.CDLGRAVESTONEDOJI(open_p, high_p, low_p, close_p)

        # Sign-based counting
        positive = int(np.sum(self.pattern_series > 0))
        negative = int(np.sum(self.pattern_series < 0))
        print(f"  ✅ CDLGRAVESTONEDOJI: {positive} positive (bearish), "
              f"{negative} negative, out of {len(data)} bars")
        print(f"     ⚠️  TA-Lib sign is INVERTED for this pattern:")
        print(f"         positive value -> SHORT signal (bearish reversal)")

        if positive + negative == 0:
            print("  ⚠️  Zero patterns detected. Try a different timeframe.")

        # ATR for risk management
        atr_result = talib.ATR(high_p, low_p, close_p, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)
        valid_atr = int(np.sum(~np.isnan(self.atr_series)))
        print(f"  ✅ ATR({self.atr_period}): {valid_atr} valid values")

        # EMA trend filter (counter-trend: gravestone appears at tops)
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
        """ATR-based take-profit (RR 1:3). Short-only."""
        if atr is not None and atr > 0 and not np.isnan(atr):
            tp_distance = atr * self.tp_atr_mult
            tp_pct = tp_distance / price
            if tp_pct < self.min_tp_pct:
                tp_distance = price * self.min_tp_pct
            return round(price - tp_distance, 2)
        return round(price * 0.991, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        """ATR-based stop-loss (RR 1:3). Short-only."""
        if atr is not None and atr > 0 and not np.isnan(atr):
            sl_distance = atr * self.sl_atr_mult
            sl_pct = sl_distance / price
            if sl_pct < self.min_sl_pct:
                sl_distance = price * self.min_sl_pct
            return round(price + sl_distance, 2)
        return round(price * 1.003, 2)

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
        """Generate short signal on CDLGRAVESTONEDOJI with filters.

        IMPORTANT: TA-Lib returns +100 for gravestone doji (sign inverted
        relative to economic direction). Positive value -> SHORT signal.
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

        # Pattern detection — INVERTED sign, works with any TA-Lib build
        pattern_value = self.pattern_series[kline_index]

        if pattern_value <= 0:
            # Gravestone doji is short-only; ignore zero and negatives
            return None

        # Positive value means bearish gravestone -> SHORT
        signal = 'short'

        # EMA counter-trend filter — gravestone appears at tops,
        # so we require price ABOVE EMA (uptrend context)
        if self.use_ema_filter and self.ema_series is not None:
            current_ema = self.ema_series[kline_index]
            if not np.isnan(current_ema) and price <= current_ema:
                return None

        # RSI overbought filter — confirm we're near a top
        if self.use_rsi_filter and self.rsi_series is not None:
            current_rsi = self.rsi_series[kline_index]
            if not np.isnan(current_rsi) and current_rsi < self.rsi_short_min:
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
# All trades: 85
# Win: 21 (24.71%)
# Loss: 64 (75.29%)
# Total profit from win trades: $1154.00
# Total loss from loss trades: $1387.29
# Total PnL: $-233.29
# Average profit per trade: $54.95
# Average loss per trade: $21.68
# Profit/loss ratio: 2.54
#
# 📋 FIRST 5 TRADES:
#   short: entry $87867.91, exit $88149.14, PnL: $-17.00 (-0.34%), reason: stop_loss
#   short: entry $88216.68, exit $88499.03, PnL: $-16.97 (-0.34%), reason: stop_loss
#   short: entry $93499.25, exit $92507.44, PnL: $51.86 (1.04%), reason: take_profit
#   short: entry $90728.23, exit $91018.61, PnL: $-20.44 (-0.34%), reason: stop_loss
#   short: entry $91362.36, exit $91655.65, PnL: $-17.05 (-0.34%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $63989.70, exit $63190.84, PnL: $60.07 (1.23%), reason: take_profit
#   short: entry $64412.96, exit $64619.12, PnL: $-20.08 (-0.34%), reason: stop_loss
#   short: entry $65286.07, exit $65495.03, PnL: $-16.70 (-0.34%), reason: stop_loss
#   short: entry $63800.02, exit $64039.28, PnL: $-19.36 (-0.40%), reason: stop_loss
#   short: entry $64538.45, exit $64745.00, PnL: $-16.63 (-0.34%), reason: stop_loss
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# No Long trades
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 85
# Win Rate: 24.71%
# Profit Factor: 0.83
# Sharpe Ratio: -2.65
# Calmar Ratio: -7.75
# Omega Ratio: 0.84
# 📈 Total short return: -233.29
#
#
# 📊 Total statistic:
# Total trades: 85 (0 longs + 85 shorts)
# Sharpe Ratio: -2.65
# Calmar Ratio: -7.75
# Omega Ratio: 0.84
# Max Drawdown: -450.44 (-4.49%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,766.71
# Total return: -2.33%