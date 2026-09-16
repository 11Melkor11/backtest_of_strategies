import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class PPOStrategy:
    """PPO strategy — histogram reversal with zero-line filter

    PPO = 100 × (EMA(fast) - EMA(slow)) / EMA(slow)
    Signal = EMA(PPO, signal)

    Signal logic:
    - LONG: histogram turns positive AND PPO > 0 (trend confirmation)
    - SHORT: histogram turns negative AND PPO < 0

    New project rules:
    - RR = 1:3 (SL:TP)
    - max_trades = 1000
    """

    def __init__(self,
                 fast: int = 12,
                 slow: int = 26,
                 signal: int = 9,
                 use_zero_filter: bool = True,
                 atr_period: int = 14,
                 sl_atr_mult: float = 1.0,  # RR 1:3
                 tp_atr_mult: float = 3.0,  # RR 1:3
                 min_sl_pct: float = 0.005,  # 0.5% SL
                 min_tp_pct: float = 0.015,  # 1.5% TP
                 base_position_size_pct: float = 0.50,
                 max_position_size_pct: float = 0.95,
                 pyramid_multiplier: float = 1.5,
                 reset_after_loss: bool = True,
                 max_trades: int = 1000):
        """Strategy initialization"""
        self.fast = fast
        self.slow = slow
        self.signal = signal
        self.use_zero_filter = use_zero_filter
        self.atr_period = atr_period
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.min_sl_pct = min_sl_pct
        self.min_tp_pct = min_tp_pct
        self.base_position_size_pct = base_position_size_pct
        self.max_position_size_pct = max_position_size_pct
        self.pyramid_multiplier = pyramid_multiplier
        self.reset_after_loss = reset_after_loss
        self.max_trades = max_trades

        # Precomputed arrays
        self.ppo_series = None
        self.signal_series = None
        self.hist_series = None
        self.atr_series = None

        # State
        self.hist_previous = None
        self.has_open_position = False
        self.current_capital = None
        self.trades_count = 0

        # Money management
        self.current_position_pct = base_position_size_pct
        self.last_trade_won = False
        self.consecutive_wins = 0

    def precompute(self, data: pd.DataFrame) -> None:
        """Precompute PPO + ATR vectorized"""
        print("🔧 Precomputing indicators...")

        # PPO via pandas_ta
        ppo_result = ta.ppo(
            close=data['close'],
            fast=self.fast,
            slow=self.slow,
            signal=self.signal
        )

        if ppo_result is not None and len(ppo_result) > 0:
            cols = ppo_result.columns.tolist()
            ppo_col = [c for c in cols if c.startswith('PPO_')][0]
            hist_col = [c for c in cols if c.startswith('PPOh_')][0]
            sig_col = [c for c in cols if c.startswith('PPOs_')][0]

            self.ppo_series = ppo_result[ppo_col].values
            self.hist_series = ppo_result[hist_col].values
            self.signal_series = ppo_result[sig_col].values

            valid = int(np.sum(~np.isnan(self.hist_series)))
            print(f"  ✅ PPO computed: {valid} valid values")
        else:
            print("  ❌ PPO calculation failed")
            self.ppo_series = np.full(len(data), np.nan)
            self.hist_series = np.full(len(data), np.nan)
            self.signal_series = np.full(len(data), np.nan)

        # ATR
        atr_result = ta.atr(
            high=data['high'], low=data['low'], close=data['close'],
            length=self.atr_period
        )
        if atr_result is not None:
            self.atr_series = atr_result.values
        else:
            self.atr_series = np.full(len(data), np.nan)

        # Stats
        valid_ppo = self.ppo_series[~np.isnan(self.ppo_series)]
        if len(valid_ppo) > 0:
            print(f"📊 PPO stats: min={valid_ppo.min():.3f}, max={valid_ppo.max():.3f}, "
                  f"mean={valid_ppo.mean():.3f}, std={valid_ppo.std():.3f}")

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
        """ATR-based TP with floor (RR 1:3)"""
        if atr is not None and atr > 0 and not np.isnan(atr):
            tp_distance = atr * self.tp_atr_mult
            tp_pct = tp_distance / price
            if tp_pct < self.min_tp_pct:
                tp_distance = price * self.min_tp_pct
            return round(price + tp_distance, 2) if signal == 'long' else round(price - tp_distance, 2)
        return round(price * 1.015, 2) if signal == 'long' else round(price * 0.985, 2)

    def stop_loss(self, price: float, signal: str, atr: float = None) -> Optional[float]:
        """ATR-based SL with floor (RR 1:3)"""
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
        """Generate signal — PPO histogram reversal"""
        # Max trades filter
        if self.trades_count >= self.max_trades:
            return None

        if self.hist_series is None:
            return None
        if kline_index >= len(self.hist_series):
            return None

        current_hist = self.hist_series[kline_index]
        current_ppo = self.ppo_series[kline_index]
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_hist) or pd.isna(current_ppo):
            return None

        if self.has_open_position:
            self.hist_previous = current_hist
            return None

        if self.hist_previous is None:
            self.hist_previous = current_hist
            return None

        signal = None

        # Histogram reversal with zero-line filter
        if self.hist_previous <= 0 and current_hist > 0:
            if not self.use_zero_filter or current_ppo > 0:
                signal = 'long'
        elif self.hist_previous >= 0 and current_hist < 0:
            if not self.use_zero_filter or current_ppo < 0:
                signal = 'short'

        self.hist_previous = current_hist

        if signal is None:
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
        return position

# 🔍 TRADES DEBUG:
# All trades: 897
# Win: 216 (24.08%)
# Loss: 681 (75.92%)
# Total profit from win trades: $15661.12
# Total loss from loss trades: $18706.45
# Total PnL: $-3045.34
# Average profit per trade: $72.51
# Average loss per trade: $27.47
# Profit/loss ratio: 2.64
#
# 📋 FIRST 5 TRADES:
#   long: entry $87961.30, exit $89262.86, PnL: $72.99 (1.46%), reason: take_profit
#   long: entry $89231.02, exit $88767.11, PnL: $-40.79 (-0.54%), reason: stop_loss
#   long: entry $90689.47, exit $90217.98, PnL: $-27.08 (-0.54%), reason: stop_loss
#   short: entry $90290.97, exit $90760.58, PnL: $-27.02 (-0.54%), reason: stop_loss
#   long: entry $91447.84, exit $90972.41, PnL: $-26.94 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   short: entry $63988.50, exit $64321.30, PnL: $-18.64 (-0.54%), reason: stop_loss
#   long: entry $64305.93, exit $65257.46, PnL: $50.24 (1.46%), reason: take_profit
#   short: entry $64373.66, exit $63420.74, PnL: $75.94 (1.46%), reason: take_profit
#   short: entry $62616.04, exit $62941.70, PnL: $-35.97 (-0.54%), reason: stop_loss
#   long: entry $63200.02, exit $62871.44, PnL: $-18.82 (-0.54%), reason: stop_loss
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 442
# Win Rate: 22.85%
# Profit Factor: 0.78
# Sharpe Ratio: -2.06
# Calmar Ratio: -0.64
# Omega Ratio: 0.80
# 📈 Total long return: -2051.81
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 455
# Win Rate: 25.27%
# Profit Factor: 0.89
# Sharpe Ratio: -0.85
# Calmar Ratio: -0.31
# Omega Ratio: 0.91
# 📈 Total short return: -993.53
#
#
# 📊 Total statistic:
# Total trades: 897 (442 longs + 455 shorts)
# Sharpe Ratio: -2.04
# Calmar Ratio: -0.47
# Omega Ratio: 0.86
# Max Drawdown: -3239.22 (-32.00%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $6,954.66
# Total return: -30.45%