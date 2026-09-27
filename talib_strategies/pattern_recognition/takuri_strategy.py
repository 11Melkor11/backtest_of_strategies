import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class TakuriStrategy:
    """Takuri (CDLTAKURI) bullish reversal strategy using TA-Lib.

    Takuri is a single-candle pattern — the STRONGEST bullish single-candle
    reversal in TA-Lib:
        - tiny body at the top (open ~= close, but body exists)
        - VERY long lower shadow
        - almost no upper shadow
        - lower shadow abnormally long relative to body

    It shows sellers pushed price deep down, but buyers fully recovered
    and closed near the high — classic BULLISH reversal at the bottom
    of a downtrend.

    Relationship to other patterns:
        - Hammer:              bigger body, no "abnormally long shadow" req
        - Dragonfly Doji:      body strictly ~= 0
        - Takuri:              tiny (but non-zero) body + very long shadow

    Bulkowski statistics (daily):
        - Takuri: ~62% success in downtrend context

    TA-Lib output:
        +100 (or +80) = takuri detected
        0             = no pattern
        Never returns a negative value -> strategy is LONG-ONLY.

    Signal counting:
        Uses sign-based comparison (pattern_value > 0) instead of strict
        equality to +100, so it works with any TA-Lib build (±80/±100/±200).

    Counter-trend EMA filter:
        Takuri is a reversal pattern, so we require:
            LONG -> price BELOW EMA (downtrend context)

    Tuned for 15m crypto trading with 1:3 risk-reward ratio:
        SL = 1.0 x ATR
        TP = 3.0 x ATR
    """

    def __init__(self,
                 # --- counter-trend filter (takuri = reversal) ---
                 use_ema_filter: bool = True,
                 ema_period: int = 50,
                 # --- momentum filter ---
                 use_rsi_filter: bool = True,
                 rsi_period: int = 14,
                 rsi_long_max: float = 45.0,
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
            use_ema_filter: require price below EMA (counter-trend long)
            ema_period: trend EMA period
            use_rsi_filter: enable RSI confirmation
            rsi_period: RSI period
            rsi_long_max: max RSI for long entry (oversold zone)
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
        """Precompute CDLTAKURI + ATR + EMA + RSI using TA-Lib."""
        print("🔧 Precomputing Takuri indicators with TA-Lib...")

        open_p = data['open'].values.astype(np.float64)
        high_p = data['high'].values.astype(np.float64)
        low_p = data['low'].values.astype(np.float64)
        close_p = data['close'].values.astype(np.float64)

        # CDLTAKURI — returns +100 (bullish) or 0
        self.pattern_series = talib.CDLTAKURI(open_p, high_p, low_p, close_p)

        # Universal sign-based counting (works for ±80/±100/±200)
        bullish = int(np.sum(self.pattern_series > 0))
        bearish = int(np.sum(self.pattern_series < 0))
        print(f"  ✅ CDLTAKURI: {bullish} bullish, {bearish} bearish, "
              f"out of {len(data)} bars")

        if bullish == 0:
            print("  ⚠️  Zero patterns detected. Try a different timeframe.")

        # ATR for risk management
        atr_result = talib.ATR(high_p, low_p, close_p, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)
        valid_atr = int(np.sum(~np.isnan(self.atr_series)))
        print(f"  ✅ ATR({self.atr_period}): {valid_atr} valid values")

        # EMA trend filter (counter-trend: takuri appears at bottoms)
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
        """ATR-based take-profit (RR 1:3). Long-only."""
        if atr is not None and atr > 0 and not np.isnan(atr):
            tp_distance = atr * self.tp_atr_mult
            tp_pct = tp_distance / price
            if tp_pct < self.min_tp_pct:
                tp_distance = price * self.min_tp_pct
            return round(price + tp_distance, 2)
        return round(price * 1.009, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        """ATR-based stop-loss (RR 1:3). Long-only."""
        if atr is not None and atr > 0 and not np.isnan(atr):
            sl_distance = atr * self.sl_atr_mult
            sl_pct = sl_distance / price
            if sl_pct < self.min_sl_pct:
                sl_distance = price * self.min_sl_pct
            return round(price - sl_distance, 2)
        return round(price * 0.997, 2)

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
        """Generate long signal on CDLTAKURI with filters."""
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

        if pattern_value <= 0:
            # Takuri is long-only; ignore zero and (impossible) negatives
            return None

        signal = 'long'

        # EMA counter-trend filter — takuri appears at bottoms,
        # so we require price BELOW EMA (downtrend context)
        if self.use_ema_filter and self.ema_series is not None:
            current_ema = self.ema_series[kline_index]
            if not np.isnan(current_ema) and price >= current_ema:
                return None

        # RSI oversold filter — confirm we're near a bottom
        if self.use_rsi_filter and self.rsi_series is not None:
            current_rsi = self.rsi_series[kline_index]
            if not np.isnan(current_rsi) and current_rsi > self.rsi_long_max:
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
# All trades: 70
# Win: 17 (24.29%)
# Loss: 53 (75.71%)
# Total profit from win trades: $1030.29
# Total loss from loss trades: $1105.21
# Total PnL: $-74.92
# Average profit per trade: $60.61
# Average loss per trade: $20.85
# Profit/loss ratio: 2.91
#
# 📋 FIRST 5 TRADES:
#   long: entry $96299.03, exit $95960.98, PnL: $-18.55 (-0.37%), reason: stop_loss
#   long: entry $92626.06, exit $92329.72, PnL: $-16.97 (-0.34%), reason: stop_loss
#   long: entry $91014.80, exit $90701.34, PnL: $-18.16 (-0.36%), reason: stop_loss
#   long: entry $89084.51, exit $88799.49, PnL: $-16.91 (-0.34%), reason: stop_loss
#   long: entry $89503.95, exit $89217.60, PnL: $-16.88 (-0.34%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $63765.38, exit $63561.36, PnL: $-16.74 (-0.34%), reason: stop_loss
#   long: entry $62761.88, exit $62561.07, PnL: $-16.71 (-0.34%), reason: stop_loss
#   long: entry $63259.23, exit $63056.83, PnL: $-16.68 (-0.34%), reason: stop_loss
#   long: entry $63717.67, exit $64278.27, PnL: $42.12 (0.86%), reason: take_profit
#   long: entry $63587.76, exit $64518.05, PnL: $85.19 (1.44%), reason: take_profit
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 70
# Win Rate: 24.29%
# Profit Factor: 0.93
# Sharpe Ratio: -1.07
# Calmar Ratio: -3.89
# Omega Ratio: 0.92
# 📈 Total long return: -74.92
#
#
# 📉 Short trades analyse:
#
# No short trades
#
#
# 📊 Total statistic:
# Total trades: 70 (70 longs + 0 shorts)
# Sharpe Ratio: -1.07
# Calmar Ratio: -3.89
# Omega Ratio: 0.92
# Max Drawdown: -288.01 (-2.87%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $9,925.08
# Total return: -0.75%