import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Optional, Dict


class IchimokuStrategy:
    """Ichimoku strategy — price vs Cloud + Tenkan/Kijun cross

    Signals:
    - LONG: price above Cloud AND Tenkan crosses above Kijun AND Chikou above price
    - SHORT: price below Cloud AND Tenkan crosses below Kijun AND Chikou below price

    For crypto 1m: use adjusted parameters (20/60/120) with proportion 1:3:3:6:3
    """

    def __init__(self,
                 tenkan: int = 20,  # For crypto (classic=9)
                 kijun: int = 60,  # For crypto (classic=26)
                 senkou: int = 120,  # For crypto (classic=52)
                 use_cloud_filter: bool = True,  # Price must be on correct side of cloud
                 use_chikou_filter: bool = True,  # Chikou must confirm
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
        self.tenkan = tenkan
        self.kijun = kijun
        self.senkou = senkou
        self.use_cloud_filter = use_cloud_filter
        self.use_chikou_filter = use_chikou_filter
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
        self.tenkan_series = None
        self.kijun_series = None
        self.spanA_series = None
        self.spanB_series = None
        self.chikou_series = None
        self.ema_series = None
        self.atr_series = None

        # State
        self.tenkan_previous = None
        self.kijun_previous = None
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
        """Precompute Ichimoku + ATR + EMA vectorized"""
        print("🔧 Precomputing indicators...")

        # Ichimoku via pandas_ta
        ichimoku_result = ta.ichimoku(
            high=data['high'],
            low=data['low'],
            close=data['close'],
            tenkan=self.tenkan,
            kijun=self.kijun,
            senkou=self.senkou,
            include_chikou=True
        )

        if ichimoku_result is not None and len(ichimoku_result) >= 1:
            # pandas_ta returns tuple: (visible_df, forward_df)
            visible = ichimoku_result[0]
            forward = ichimoku_result[1] if len(ichimoku_result) > 1 else None

            cols = visible.columns.tolist()
            print(f"  📋 Ichimoku columns: {cols}")

            # Extract columns by position
            if len(cols) >= 5:
                self.spanA_series = visible[cols[0]].values
                self.spanB_series = visible[cols[1]].values
                self.tenkan_series = visible[cols[2]].values
                self.kijun_series = visible[cols[3]].values
                self.chikou_series = visible[cols[4]].values
            else:
                print("  ❌ Unexpected column count")

            valid_tenkan = int(np.sum(~np.isnan(self.tenkan_series)))
            print(f"  ✅ Ichimoku: {valid_tenkan} valid Tenkan values")
        else:
            print("  ❌ Ichimoku calculation failed")
            n = len(data)
            self.spanA_series = np.full(n, np.nan)
            self.spanB_series = np.full(n, np.nan)
            self.tenkan_series = np.full(n, np.nan)
            self.kijun_series = np.full(n, np.nan)
            self.chikou_series = np.full(n, np.nan)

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
        """Generate signal — Ichimoku cloud + TK cross"""
        self._current_bar = kline_index

        if self.tenkan_series is None or self.kijun_series is None:
            return None
        if kline_index >= len(self.tenkan_series):
            return None

        current_tenkan = self.tenkan_series[kline_index]
        current_kijun = self.kijun_series[kline_index]
        current_spanA = self.spanA_series[kline_index] if self.spanA_series is not None else None
        current_spanB = self.spanB_series[kline_index] if self.spanB_series is not None else None
        current_chikou = self.chikou_series[kline_index] if self.chikou_series is not None else None
        current_atr = self.atr_series[kline_index] if kline_index < len(self.atr_series) else None

        if pd.isna(current_tenkan) or pd.isna(current_kijun):
            return None

        if self.has_open_position:
            self.tenkan_previous = current_tenkan
            self.kijun_previous = current_kijun
            return None

        # FILTER 1: Min bars between trades
        if kline_index - self.last_trade_bar < self.min_bars_between:
            return None

        # FILTER 2: Cooldown after loss
        if not self.last_trade_won and kline_index - self.last_close_bar < self.cooldown_after_loss:
            return None

        if self.tenkan_previous is None or self.kijun_previous is None:
            self.tenkan_previous = current_tenkan
            self.kijun_previous = current_kijun
            return None

        # TK Cross
        tk_cross_up = self.tenkan_previous <= self.kijun_previous and current_tenkan > current_kijun
        tk_cross_down = self.tenkan_previous >= self.kijun_previous and current_tenkan < current_kijun

        signal = None

        if tk_cross_up:
            signal = 'long'
        elif tk_cross_down:
            signal = 'short'

        self.tenkan_previous = current_tenkan
        self.kijun_previous = current_kijun

        if signal is None:
            return None

        # FILTER 3: Cloud filter — price on correct side
        if self.use_cloud_filter and current_spanA is not None and current_spanB is not None:
            if not np.isnan(current_spanA) and not np.isnan(current_spanB):
                cloud_top = max(current_spanA, current_spanB)
                cloud_bottom = min(current_spanA, current_spanB)

                if signal == 'long' and price < cloud_top:
                    return None
                if signal == 'short' and price > cloud_bottom:
                    return None

        # FILTER 4: Chikou filter — lagging span confirms
        if self.use_chikou_filter and current_chikou is not None:
            if not np.isnan(current_chikou):
                if signal == 'long' and current_chikou < price:
                    return None
                if signal == 'short' and current_chikou > price:
                    return None

        # FILTER 5: Trend filter (EMA200)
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
# All trades: 414
# Win: 182 (43.96%)
# Loss: 232 (56.04%)
# Total profit from win trades: $28580.65
# Total loss from loss trades: $14116.89
# Total PnL: $14463.77
# Average profit per trade: $157.04
# Average loss per trade: $60.85
# Profit/loss ratio: 2.58
#
# 📋 FIRST 5 TRADES:
#   short: entry $87880.71, exit $88337.78, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $88370.84, exit $89678.46, PnL: $72.79 (1.46%), reason: take_profit
#   short: entry $89364.56, exit $89829.35, PnL: $-40.69 (-0.54%), reason: stop_loss
#   long: entry $90219.02, exit $89749.97, PnL: $-27.01 (-0.54%), reason: stop_loss
#   long: entry $90151.41, exit $89682.72, PnL: $-26.94 (-0.54%), reason: stop_loss
#
# 📋 LAST 5 TRADES:
#   long: entry $63812.68, exit $63480.92, PnL: $-65.62 (-0.54%), reason: stop_loss
#   long: entry $64150.81, exit $65100.06, PnL: $176.93 (1.46%), reason: take_profit
#   long: entry $64881.39, exit $64544.07, PnL: $-98.88 (-0.54%), reason: stop_loss
#   short: entry $64208.08, exit $63257.61, PnL: $177.57 (1.46%), reason: take_profit
#   long: entry $62955.79, exit $62851.51, PnL: $-34.11 (-0.19%), reason: close_signal
#
# ============================================================
# 📊 Backtest result
# ============================================================
# 📈 Long trades analyse:
#
# 📊 Trade results:
# All trades: 205
# Win Rate: 39.02%
# Profit Factor: 1.80
# Sharpe Ratio: 3.54
# Calmar Ratio: 26.80
# Omega Ratio: 1.74
# 📈 Total long return: 5863.98
#
#
# 📉 Short trades analyse:
#
# 📊 Trade results:
# All trades: 209
# Win Rate: 48.80%
# Profit Factor: 2.26
# Sharpe Ratio: 6.28
# Calmar Ratio: 39.30
# Omega Ratio: 2.58
# 📈 Total short return: 8599.79
#
#
# 📊 Total statistic:
# Total trades: 414 (205 longs + 209 shorts)
# Sharpe Ratio: 6.95
# Calmar Ratio: 33.05
# Omega Ratio: 2.13
# Max Drawdown: -523.54 (-2.18%)
#
# 📈 Additional statistic:
# Start capital: $10,000.00
# End capital: $24,463.77
# Total return: 144.64%