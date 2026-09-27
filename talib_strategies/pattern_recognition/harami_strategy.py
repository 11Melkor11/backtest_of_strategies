import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class HaramiStrategy:
    """Harami (CDLHARAMI) reversal strategy using TA-Lib.

    Harami is a two-candle reversal pattern:
        - Bullish harami (+100): long bearish candle followed by a small
          bullish candle fully contained within the previous body.
          Reversal up.
        - Bearish harami (-100): long bullish candle followed by a small
          bearish candle fully contained within the previous body.
          Reversal down.

    Difference from Engulfing: in Harami the SECOND candle is CONTAINED
    inside the FIRST. In Engulfing the second candle ENGULFS the first.

    Bulkowski statistics (daily):
        - Bullish Harami: ~53% success (rank 66/103)
        - Bearish Harami: ~53% success (rank 67/103)

    TA-Lib output:
        +100 (or +80) = bullish harami
        -100 (or -80) = bearish harami
        0             = no pattern

    Signal counting:
        Uses sign-based comparison (pattern_value > 0 / < 0) instead of
        strict equality, so it works with any TA-Lib build (±80/±100/±200).

    Counter-trend EMA filter:
        Harami is a reversal pattern, so we require:
            LONG  -> price BELOW EMA (downtrend context)
            SHORT -> price ABOVE EMA (uptrend context)

    Tuned for 15m crypto trading with 1:3 risk-reward ratio:
        SL = 1.0 x ATR
        TP = 3.0 x ATR
    """

    def __init__(self,
                 # --- counter-trend filter (harami = reversal) ---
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
        """Precompute CDLHARAMI + ATR + EMA + RSI using TA-Lib."""
        print("🔧 Precomputing Harami indicators with TA-Lib...")

        open_p = data['open'].values.astype(np.float64)
        high_p = data['high'].values.astype(np.float64)
        low_p = data['low'].values.astype(np.float64)
        close_p = data['close'].values.astype(np.float64)

        # CDLHARAMI — returns +100 (bullish) or -100 (bearish) or 0
        self.pattern_series = talib.CDLHARAMI(open_p, high_p, low_p, close_p)

        # Universal sign-based counting
        bullish = int(np.sum(self.pattern_series > 0))
        bearish = int(np.sum(self.pattern_series < 0))
        print(f"  ✅ CDLHARAMI: {bullish} bullish, {bearish} bearish, "
              f"out of {len(data)} bars")

        if bullish + bearish == 0:
            print("  ⚠️  Zero patterns detected. Try a different timeframe.")

        # ATR for risk management
        atr_result = talib.ATR(high_p, low_p, close_p, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)
        valid_atr = int(np.sum(~np.isnan(self.atr_series)))
        print(f"  ✅ ATR({self.atr_period}): {valid_atr} valid values")

        # EMA trend filter (counter-trend: harami is a reversal pattern)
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
        """Generate long/short signal on CDLHARAMI with filters."""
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

        # EMA counter-trend filter — harami is a reversal pattern:
        #   long  -> price BELOW EMA (buy the dip)
        #   short -> price ABOVE EMA (sell the top)
        if self.use_ema_filter and self.ema_series is not None:
            current_ema = self.ema_series[kline_index]
            if not np.isnan(current_ema):
                if signal == 'long' and price >= current_ema:
                    return None
                if signal == 'short' and price <= current_ema:
                    return None

        # RSI confirmation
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
# All trades: 492
# Win: 139 (28.25%)
# Loss: 353 (71.75%)
# Total profit from win trades: $8591.29
# Total loss from loss trades: $8522.59
# Total PnL: $68.70
# Average profit per trade: $61.81
# Average loss per trade: $24.14
# Profit/loss ratio: 2.56
#
# 📋 FIRST 5 TRADES:
#   long: entry $87564.56, exit $88334.97, PnL: $42.99 (0.86%), reason: take_profit
#   short: entry $88337.37, exit $88620.10, PnL: $-20.49 (-0.34%), reason: stop_loss
#   short: entry $88723.03, exit $89007.00, PnL: $-17.04 (-0.34%), reason: stop_loss
#   short: entry $89020.50, exit $89305.42, PnL: $-17.01 (-0.34%), reason: stop_loss
#   short: entry $89459.55, exit $89745.88, PnL: $-16.98 (-0.34%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $64391.16, exit $64597.25, PnL: $-20.55 (-0.34%), reason: stop_loss
#   long: entry $63587.76, exit $64518.05, PnL: $72.52 (1.44%), reason: take_profit
#   short: entry $64538.25, exit $64744.80, PnL: $-20.66 (-0.34%), reason: stop_loss
#   short: entry $64803.52, exit $65010.93, PnL: $-17.18 (-0.34%), reason: stop_loss
#   long: entry $63722.47, exit $63518.60, PnL: $-17.14 (-0.34%), reason: stop_loss
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 253
# Win Rate: 27.67%
# Profit Factor: 0.98
# Sharpe Ratio: 0.17
# Calmar Ratio: -1.47
# Omega Ratio: 1.01
# 📈 Total long return: -66.69
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 239
# Win Rate: 28.87%
# Profit Factor: 1.03
# Sharpe Ratio: 0.71
# Calmar Ratio: 2.99
# Omega Ratio: 1.03
# 📈 Total short return: 135.39
#
#
# 📊 Total statistic:
# Total trades: 492 (253 longs + 239 shorts)
# Sharpe Ratio: 0.62
# Calmar Ratio: 0.76
# Omega Ratio: 1.02
# Max Drawdown: -718.80 (-6.75%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,068.70
# Total return: 0.69%