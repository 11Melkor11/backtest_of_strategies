import pandas as pd
import numpy as np
import talib
from typing import Optional, Dict


class MarubozuStrategy:
    """Marubozu (CDLMARUBOZU) trend-continuation strategy using TA-Lib.

    Marubozu is a single-candle pattern: a long-bodied candle with NO
    shadows at all.
        - Bullish marubozu (+100): open == low, close == high.
        - Bearish marubozu (-100): open == high, close == low.

    It shows ABSOLUTE strength in one direction with no retracement.
    This strategy treats it as a TREND-CONTINUATION signal:
        - Bullish marubozu ABOVE EMA + RSI not overbought -> LONG
        - Bearish marubozu BELOW EMA + RSI not oversold   -> SHORT

    Differences from related patterns:
        - CDLLONGLINE:          short shadows allowed, body dominates
        - CDLCLOSINGMARUBOZU:   no shadow only on the close side
        - CDLMARUBOZU:          NO shadows on EITHER side

    TA-Lib output:
        +100 (or +80) = bullish marubozu
        -100 (or -80) = bearish marubozu
        0             = no pattern

    Signal counting:
        Uses sign-based comparison (pattern_value > 0 / < 0) instead of
        strict equality, so it works with any TA-Lib build (±80/±100/±200).

    Trend-following EMA filter:
        Marubozu is trend-confirming, so we require:
            LONG  -> price ABOVE EMA
            SHORT -> price BELOW EMA

    Tuned for 15m crypto trading with 1:3 risk-reward ratio:
        SL = 1.0 x ATR
        TP = 3.0 x ATR
    """

    def __init__(self,
                 # --- trend filter (marubozu is trend-confirming) ---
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
                 cooldown_bars: int = 5,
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
        """Precompute CDLMARUBOZU + ATR + EMA + RSI using TA-Lib."""
        print("🔧 Precomputing Marubozu indicators with TA-Lib...")

        open_p = data['open'].values.astype(np.float64)
        high_p = data['high'].values.astype(np.float64)
        low_p = data['low'].values.astype(np.float64)
        close_p = data['close'].values.astype(np.float64)

        # CDLMARUBOZU — returns +100 (bullish) or -100 (bearish) or 0
        self.pattern_series = talib.CDLMARUBOZU(open_p, high_p, low_p, close_p)

        # Universal sign-based counting
        bullish = int(np.sum(self.pattern_series > 0))
        bearish = int(np.sum(self.pattern_series < 0))
        print(f"  ✅ CDLMARUBOZU: {bullish} bullish, {bearish} bearish, "
              f"out of {len(data)} bars")

        if bullish + bearish == 0:
            print("  ⚠️  Zero patterns detected. Try a different timeframe.")

        # ATR for risk management
        atr_result = talib.ATR(high_p, low_p, close_p, timeperiod=self.atr_period)
        self.atr_series = atr_result if atr_result is not None else np.full(len(data), np.nan)
        valid_atr = int(np.sum(~np.isnan(self.atr_series)))
        print(f"  ✅ ATR({self.atr_period}): {valid_atr} valid values")

        # EMA trend filter (trend-following: marubozu confirms the trend)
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
        """Generate long/short signal on CDLMARUBOZU with filters."""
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

        # EMA trend filter — marubozu confirms the current trend:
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
# All trades: 311
# Win: 91 (29.26%)
# Loss: 220 (70.74%)
# Total profit from win trades: $5485.08
# Total loss from loss trades: $5178.93
# Total PnL: $306.16
# Average profit per trade: $60.28
# Average loss per trade: $23.54
# Profit/loss ratio: 2.56
#
# 📋 FIRST 5 TRADES:
#   long: entry $87735.97, exit $88507.89, PnL: $42.99 (0.86%), reason: take_profit
#   long: entry $89508.65, exit $89222.28, PnL: $-20.48 (-0.34%), reason: stop_loss
#   long: entry $90131.51, exit $89843.14, PnL: $-17.04 (-0.34%), reason: stop_loss
#   short: entry $89744.52, exit $90031.76, PnL: $-17.01 (-0.34%), reason: stop_loss
#   long: entry $90124.51, exit $90917.45, PnL: $42.94 (0.86%), reason: take_profit
#
# 📋 LAST 5 TRADES:
#   long: entry $64491.15, exit $64284.82, PnL: $-20.94 (-0.34%), reason: stop_loss
#   short: entry $63726.43, exit $63948.36, PnL: $-18.87 (-0.37%), reason: stop_loss
#   short: entry $63655.13, exit $63885.23, PnL: $-19.51 (-0.38%), reason: stop_loss
#   short: entry $64286.27, exit $63720.44, PnL: $43.91 (0.86%), reason: take_profit
#   short: entry $63808.62, exit $63246.98, PnL: $52.92 (0.86%), reason: take_profit
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 151
# Win Rate: 27.81%
# Profit Factor: 0.87
# Sharpe Ratio: -2.12
# Calmar Ratio: -8.90
# Omega Ratio: 0.90
# 📈 Total long return: -323.78
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 160
# Win Rate: 30.63%
# Profit Factor: 1.24
# Sharpe Ratio: 3.37
# Calmar Ratio: 17.31
# Omega Ratio: 1.20
# 📈 Total short return: 629.94
#
#
# 📊 Total statistic:
# Total trades: 311 (151 longs + 160 shorts)
# Sharpe Ratio: 1.46
# Calmar Ratio: 4.21
# Omega Ratio: 1.05
# Max Drawdown: -572.57 (-5.43%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $10,306.16
# Total return: 3.06%