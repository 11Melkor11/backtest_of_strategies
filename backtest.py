import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from tqdm import tqdm


@dataclass
class Trade:
    """Trade information"""
    signal: str  # 'long' or 'short'
    enter_price: float
    exit_price: float
    enter_time: str
    exit_time: str
    pnl: float
    pnl_pct: float
    bars_held: int
    exit_reason: str  # 'take_profit', 'stop_loss', 'close_signal'


class BacktestEngine:
    """Backtesting engine"""

    def __init__(self,
                 initial_capital: float = 10000,
                 commission_pct: float = 0.0002,  # 0.02% commission
                 slippage_pct: float = 0.0001):  # 0.01% slippage
        """
        Backtest initialization

        Args:
            initial_capital: start capital
            commission_pct: commission percentage
            slippage_pct: slippage percentage
        """
        self.initial_capital = initial_capital
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct
        self.current_capital = initial_capital
        self.trades: List[Trade] = []
        self.open_position = None
        self.equity_curve = [initial_capital]
        self.strategy = None
        self.data = None

    def set_strategy(self, strategy):
        """Strategy initialization"""
        self.strategy = strategy

    def open_trade(self, position: Dict, time: str, price: float) -> None:
        """
        Open position

        Args:
            position: position info
            time: entry_time
            price: entry_price
        """
        if self.open_position is not None:
            return

        # Applying slippage
        if position['signal'] == 'long':
            actual_price = price * (1 + self.slippage_pct / 100)
        else:  # short
            actual_price = price * (1 - self.slippage_pct / 100)

        if 'position_value' in position and position['position_value'] is not None:
            position_value = position['position_value']
        else:
            position_value = self.current_capital * 0.95

        position_size = position_value / actual_price

        self.open_position = {
            'signal': position['signal'],
            'enter_price': actual_price,
            'enter_time': time,
            'take_profit': position['take_profit'],
            'stop_loss': position['stop_loss'],
            'bars_held': 0,
            'kline_index': position.get('kline_index', 0),
            'position_size': position_size,
            'position_value': position_value
        }

    def close_trade(self, time: str, price: float, reason: str) -> Optional[Trade]:
        """
        Close position

        Args:
            time: position info
            price: entry_price
            reason: reason to close
        """
        if self.open_position is None:
            return None

        position = self.open_position
        enter_price = position['enter_price']
        signal = position['signal']
        position_size = position.get('position_size', 0)
        position_value = position.get('position_value', 0)

        # Applying slippage
        if signal == 'long':
            actual_exit_price = price * (1 - self.slippage_pct / 100)
        else:  # short
            actual_exit_price = price * (1 + self.slippage_pct / 100)

        # PnL calculating
        if signal == 'long':
            price_diff = actual_exit_price - enter_price
        else:  # short
            price_diff = enter_price - actual_exit_price

        # PnL
        gross_pnl = price_diff * position_size

        # Commission
        commission = position_value * (self.commission_pct / 100)
        net_pnl = gross_pnl - commission

        # Процент PnL относительно стоимости позиции
        if position_value > 0:
            pnl_pct = (net_pnl / position_value) * 100
        else:
            pnl_pct = 0

        trade = Trade(
            signal=signal,
            enter_price=enter_price,
            exit_price=actual_exit_price,
            enter_time=position['enter_time'],
            exit_time=time,
            pnl=net_pnl,
            pnl_pct=pnl_pct,
            bars_held=position['bars_held'],
            exit_reason=reason
        )

        self.trades.append(trade)
        self.current_capital += net_pnl
        self.equity_curve.append(self.current_capital)
        self.open_position = None

        # Position close notifying
        if self.strategy and hasattr(self.strategy, 'on_position_closed'):
            self.strategy.on_position_closed(pnl=net_pnl)

        return trade

    def check_exit_conditions(self, time: str, price: float) -> Optional[Trade]:
        """
        Checks position exit conditions

        Args:
            time: real_time
            price: real_price
        """
        if self.open_position is None:
            return None

        position = self.open_position
        self.open_position['bars_held'] += 1

        # Checking the take-profit
        if position['signal'] == 'long' and price >= position['take_profit']:
            return self.close_trade(time, position['take_profit'], 'take_profit')
        elif position['signal'] == 'short' and price <= position['take_profit']:
            return self.close_trade(time, position['take_profit'], 'take_profit')

        # Checking the stop-loss
        if position['signal'] == 'long' and price <= position['stop_loss']:
            return self.close_trade(time, position['stop_loss'], 'stop_loss')
        elif position['signal'] == 'short' and price >= position['stop_loss']:
            return self.close_trade(time, position['stop_loss'], 'stop_loss')

        return None

    def calculate_metrics(self, side: Optional[str] = None) -> Dict:
        """
        Calculate metrics

        Args:
            side: 'long', 'short' or None

        Returns:
            Metrics dict
        """
        if side:
            trades = [t for t in self.trades if t.signal == side]
            equity_curve = self.equity_curve
        else:
            trades = self.trades
            equity_curve = self.equity_curve

        if not trades:
            return {
                'total_trades': 0,
                'win_rate': 0,
                'profit_factor': 0,
                'sharpe_ratio': 0,
                'calmar_ratio': 0,
                'omega_ratio': 0,
                'max_drawdown': 0,
                'max_drawdown_pct': 0,
                'total_profit': 0
            }

        total_trades = len(trades)
        winning_trades = [t for t in trades if t.pnl > 0]
        losing_trades = [t for t in trades if t.pnl <= 0]

        win_rate = (len(winning_trades) / total_trades) * 100

        # Profit Factor
        gross_profit = sum(t.pnl for t in winning_trades) if winning_trades else 0
        gross_loss = abs(sum(t.pnl for t in losing_trades)) if losing_trades else 0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

        # Returns
        returns = [t.pnl_pct / 100 for t in trades]

        # Max Drawdown
        if equity_curve:
            peak = equity_curve[0]
            max_dd = 0
            max_dd_pct = 0
            for value in equity_curve:
                if value > peak:
                    peak = value
                dd = value - peak
                dd_pct = (dd / peak) * 100 if peak > 0 else 0
                if dd < max_dd:
                    max_dd = dd
                if dd_pct < max_dd_pct:
                    max_dd_pct = dd_pct
        else:
            max_dd = 0
            max_dd_pct = 0

        total_profit = sum(t.pnl for t in trades)

        # ============ SHARPE RATIO ============
        if len(returns) > 1:
            avg_return = np.mean(returns)
            std_return = np.std(returns, ddof=1)

            if std_return > 0:
                # Trading period in years
                if self.data is not None and len(self.data) > 0:
                    total_minutes = len(self.data)
                    total_days = total_minutes / (24 * 60)
                    total_years = total_days / 211 # total data days

                    # Number of transactions per year (for group)
                    trades_per_year = total_trades / total_years if total_years > 0 else total_trades

                    # Annual Sharpe Ratio
                    sharpe_ratio = (avg_return / std_return) * np.sqrt(trades_per_year)
                else:
                    sharpe_ratio = (avg_return / std_return) * np.sqrt(252)
            else:
                sharpe_ratio = 0
        else:
            sharpe_ratio = 0

        # ============ CALMAR RATIO ============
        if side is None:
            long_metrics = self.calculate_metrics('long')
            short_metrics = self.calculate_metrics('short')

            calmar_values = []
            if long_metrics['total_trades'] > 0:
                calmar_values.append(long_metrics['calmar_ratio'])
            if short_metrics['total_trades'] > 0:
                calmar_values.append(short_metrics['calmar_ratio'])

            calmar_ratio = np.mean(calmar_values) if calmar_values else 0
        else:
            if max_dd_pct < 0:
                # Return for this group of trades
                total_return_pct = (total_profit / self.initial_capital) * 100

                # Trade period
                if self.data is not None and len(self.data) > 0:
                    total_minutes = len(self.data)
                    total_days = total_minutes / (24 * 60)
                    total_years = total_days / 211 # total data days
                else:
                    total_years = 1 / 3

                if total_years > 0:
                    # Annual return
                    annual_return_pct = total_return_pct / total_years

                    # Calmar Ratio
                    calmar_ratio = annual_return_pct / abs(max_dd_pct) if max_dd_pct != 0 else 0
                else:
                    calmar_ratio = 0
            else:
                calmar_ratio = 0

        # ============ OMEGA RATIO ============
        threshold = 0

        gains = [r for r in returns if r > threshold]
        losses = [abs(r) for r in returns if r < threshold]

        sum_gains = sum(gains) if gains else 0
        sum_losses = sum(losses) if losses else 0

        omega_ratio = sum_gains / sum_losses if sum_losses > 0 else float('inf')

        return {
            'total_trades': total_trades,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'sharpe_ratio': sharpe_ratio,
            'calmar_ratio': calmar_ratio,
            'omega_ratio': omega_ratio,
            'max_drawdown': max_dd,
            'max_drawdown_pct': max_dd_pct,
            'total_profit': total_profit
        }

    def generate_report(self) -> str:
        """Full report"""
        report = []

        # Long
        report.append("📈 Long trades analyse:")
        report.append("")
        long_metrics = self.calculate_metrics('long')
        if long_metrics['total_trades'] > 0:
            report.append("📊 Trade results:")
            report.append(f"All trades: {long_metrics['total_trades']}")
            report.append(f"Win Rate: {long_metrics['win_rate']:.2f}%")
            report.append(f"Profit Factor: {long_metrics['profit_factor']:.2f}")
            report.append(f"Sharpe Ratio: {long_metrics['sharpe_ratio']:.2f}")
            report.append(f"Calmar Ratio: {long_metrics['calmar_ratio']:.2f}")
            report.append(f"Omega Ratio: {long_metrics['omega_ratio']:.2f}")
            report.append(f"📈 Total long return: {long_metrics['total_profit']:.2f}")
        else:
            report.append("No Long trades")

        report.append("")
        report.append("")

        # Short
        report.append("📉 Short trades analyse:")
        report.append("")
        short_metrics = self.calculate_metrics('short')
        if short_metrics['total_trades'] > 0:
            report.append("📊 Trade results:")
            report.append(f"All trades: {short_metrics['total_trades']}")
            report.append(f"Win Rate: {short_metrics['win_rate']:.2f}%")
            report.append(f"Profit Factor: {short_metrics['profit_factor']:.2f}")
            report.append(f"Sharpe Ratio: {short_metrics['sharpe_ratio']:.2f}")
            report.append(f"Calmar Ratio: {short_metrics['calmar_ratio']:.2f}")
            report.append(f"Omega Ratio: {short_metrics['omega_ratio']:.2f}")
            report.append(f"📈 Total short return: {short_metrics['total_profit']:.2f}")
        else:
            report.append("No short trades")

        # Total information
        total_trades = len(self.trades)
        if total_trades > 0:
            long_count = sum(1 for t in self.trades if t.signal == 'long')
            short_count = sum(1 for t in self.trades if t.signal == 'short')

            # Total metrics
            all_metrics = self.calculate_metrics()

            report.append("")
            report.append("")
            report.append("📊 Total statistic:")
            report.append(f"Total trades: {total_trades} ({long_count} longs + {short_count} shorts)")
            report.append(f"Sharpe Ratio: {all_metrics['sharpe_ratio']:.2f}")
            report.append(f"Calmar Ratio: {all_metrics['calmar_ratio']:.2f}")
            report.append(f"Omega Ratio: {all_metrics['omega_ratio']:.2f}")
            report.append(f"Max Drawdown: {all_metrics['max_drawdown']:.2f} ({all_metrics['max_drawdown_pct']:.2f}%)")

        return "\n".join(report)

    def visualize_trades(self, data: pd.DataFrame):
        """
        Trades visualization

        Args:
            data: DataFrame with data
        """
        if not self.trades:
            print("No deals")
            return

        # Create graphic with two subplots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 12), gridspec_kw={'height_ratios': [3, 1]})

        # Price visualization
        ax1.plot(data['timestamp'], data['close'], linewidth=1, color='black', alpha=0.7, label='Price')

        # All trades visualization
        for trade in self.trades:
            enter_time = pd.to_datetime(trade.enter_time)
            exit_time = pd.to_datetime(trade.exit_time)

            if trade.signal == 'long':
                # Long - green triangle above
                ax1.scatter(enter_time, trade.enter_price, marker='^', color='green', s=100, zorder=5, alpha=0.8)
                ax1.plot([enter_time, exit_time], [trade.enter_price, trade.exit_price],
                         linestyle='--', linewidth=1, color='green', alpha=0.5)
                # Exit point
                if trade.pnl > 0:
                    ax1.scatter(exit_time, trade.exit_price, marker='o', color='lime', s=80, zorder=5, alpha=0.8)
                else:
                    ax1.scatter(exit_time, trade.exit_price, marker='x', color='red', s=80, zorder=5, alpha=0.8)
            else:
                # Short - red triangle down
                ax1.scatter(enter_time, trade.enter_price, marker='v', color='red', s=100, zorder=5, alpha=0.8)
                ax1.plot([enter_time, exit_time], [trade.enter_price, trade.exit_price],
                         linestyle='--', linewidth=1, color='red', alpha=0.5)
                # Exit point
                if trade.pnl > 0:
                    ax1.scatter(exit_time, trade.exit_price, marker='o', color='lime', s=80, zorder=5, alpha=0.8)
                else:
                    ax1.scatter(exit_time, trade.exit_price, marker='x', color='darkred', s=80, zorder=5, alpha=0.8)

        ax1.set_title('Trading Visualization', fontsize=16, fontweight='bold')
        ax1.set_ylabel('Price', fontsize=12)
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='upper left')

        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax1.xaxis.set_major_locator(mdates.DayLocator(interval=7))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')

        # Graphic equity curve
        if len(self.equity_curve) > 1:
            ax2.plot(range(len(self.equity_curve)), self.equity_curve, linewidth=2, color='blue', label='Equity Curve')
            ax2.axhline(y=self.initial_capital, color='red', linestyle='--', linewidth=1,
                        label=f'Initial Capital: ${self.initial_capital}')
            ax2.set_title('Equity Curve', fontsize=14, fontweight='bold')
            ax2.set_xlabel('Trade Number', fontsize=12)
            ax2.set_ylabel('Capital ($)', fontsize=12)
            ax2.grid(True, alpha=0.3)
            ax2.legend(loc='upper left')

        plt.tight_layout()
        plt.show()

    def run_backtest(self, data: pd.DataFrame, strategy, show_progress: bool = True) -> None:
        """
        Run backtest

        Args:
            data: DataFrame with columns ['timestamp', 'open', 'high', 'low', 'close', 'volume']
            strategy: strategy object
            show_progress: show progress bar
        """
        self.data = data
        self.set_strategy(strategy)

        # ✅ Precompute indicators (vectorized) if strategy supports it
        if hasattr(strategy, 'precompute'):
            strategy.precompute(data)

        # Convert to numpy arrays for faster access
        timestamps = data['timestamp'].values
        opens = data['open'].values
        highs = data['high'].values
        lows = data['low'].values
        closes = data['close'].values
        volumes = data['volume'].values
        total_bars = len(data)

        # Detect strategy capabilities (which args signal_generator accepts)
        import inspect
        sig_params = inspect.signature(strategy.signal_generator).parameters
        supports_high_low = 'high' in sig_params and 'low' in sig_params
        supports_capital = 'current_capital' in sig_params
        supports_open = 'open_price' in sig_params
        supports_volume = 'volume' in sig_params

        # Initialize progress bar
        if show_progress:
            from tqdm import tqdm
            pbar = tqdm(total=total_bars,
                        desc="🔄 Backtest",
                        unit="klines",
                        bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]',
                        mininterval=0.1)

            trades_count = 0
            current_position = None

        # Iterate through all candles
        for i in range(total_bars):
            current_time = timestamps[i]
            current_price = closes[i]
            current_high = highs[i]
            current_low = lows[i]
            current_open = opens[i]
            current_volume = volumes[i]

            # Check exit conditions
            closed_trade = self.check_exit_conditions(current_time, current_price)
            if closed_trade and show_progress:
                trades_count += 1
                current_position = None

            # Build kwargs based on what strategy supports
            signal_kwargs = {
                'price': current_price,
                'kline_index': i
            }
            if supports_capital:
                signal_kwargs['current_capital'] = self.current_capital
            if supports_high_low:
                signal_kwargs['high'] = current_high
                signal_kwargs['low'] = current_low
            if supports_open:
                signal_kwargs['open_price'] = current_open
            if supports_volume:
                signal_kwargs['volume'] = current_volume

            # Generate signal from strategy
            position = strategy.signal_generator(**signal_kwargs)

            # If signal exists and no open position
            if position is not None and self.open_position is None:
                self.open_trade(position, current_time, current_price)
                if show_progress:
                    current_position = position['signal']

            # Update progress bar
            if show_progress and (i % 100 == 0 or i == total_bars - 1):
                pbar.set_postfix({
                    'Trades': trades_count,
                    'Position': current_position if current_position else 'None',
                    'Capital': f'${self.current_capital:,.0f}'
                })
                pbar.update(100 if i != total_bars - 1 else total_bars % 100 or 100)

        # Close progress bar
        if show_progress:
            pbar.close()

        # Close position at the end if still open
        if self.open_position is not None:
            last_time = timestamps[-1]
            last_price = closes[-1]
            self.close_trade(last_time, last_price, 'close_signal')

        # Debug information
        if self.trades:
            winning_trades = [t for t in self.trades if t.pnl > 0]
            losing_trades = [t for t in self.trades if t.pnl <= 0]

            total_pnl = sum(t.pnl for t in self.trades)
            winning_pnl = sum(t.pnl for t in winning_trades)
            losing_pnl = abs(sum(t.pnl for t in losing_trades))

            print(f"\n🔍 TRADES DEBUG:")
            print(f"All trades: {len(self.trades)}")
            print(f"Win: {len(winning_trades)} ({(len(winning_trades) / len(self.trades)) * 100:.2f}%)")
            print(f"Loss: {len(losing_trades)} ({(len(losing_trades) / len(self.trades)) * 100:.2f}%)")
            print(f"Total profit from win trades: ${winning_pnl:.2f}")
            print(f"Total loss from loss trades: ${losing_pnl:.2f}")
            print(f"Total PnL: ${total_pnl:.2f}")
            print(f"Average profit per trade: ${(winning_pnl / len(winning_trades)) if winning_trades else 0:.2f}")
            print(f"Average loss per trade: ${(losing_pnl / len(losing_trades)) if losing_trades else 0:.2f}")
            print(
                f"Profit/loss ratio: {(winning_pnl / len(winning_trades)) / (losing_pnl / len(losing_trades)) if winning_trades and losing_trades else 0:.2f}")

            print(f"\n📋 FIRST 5 TRADES:")
            for trade in self.trades[:5]:
                print(
                    f"  {trade.signal}: entry ${trade.enter_price:.2f}, exit ${trade.exit_price:.2f}, PnL: ${trade.pnl:.2f} ({trade.pnl_pct:.2f}%), reason: {trade.exit_reason}")

            print(f"\n📋 LAST 5 TRADES:")
            for trade in self.trades[-5:]:
                print(
                    f"  {trade.signal}: entry ${trade.enter_price:.2f}, exit ${trade.exit_price:.2f}, PnL: ${trade.pnl:.2f} ({trade.pnl_pct:.2f}%), reason: {trade.exit_reason}")