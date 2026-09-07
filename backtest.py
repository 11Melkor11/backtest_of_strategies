import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle


@dataclass
class Trade:
    """Класс для хранения информации о сделке"""
    signal: str  # 'long' или 'short'
    enter_price: float
    exit_price: float
    enter_time: str
    exit_time: str
    pnl: float
    pnl_pct: float
    bars_held: int
    exit_reason: str  # 'take_profit', 'stop_loss', 'close_signal'


class BacktestEngine:
    """Движок для бэктестинга торговых стратегий"""

    def __init__(self,
                 initial_capital: float = 10000,
                 commission_pct: float = 0.0002,  # 0.02% комиссия
                 slippage_pct: float = 0.0001):  # 0.01% проскальзывание
        """
        Инициализация бэктестера

        Args:
            initial_capital: Начальный капитал
            commission_pct: Комиссия в процентах
            slippage_pct: Проскальзывание в процентах
        """
        self.initial_capital = initial_capital
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct
        self.current_capital = initial_capital
        self.trades: List[Trade] = []
        self.open_position = None
        self.equity_curve = [initial_capital]
        self.strategy = None
        self.data = None  # Для визуализации

    def set_strategy(self, strategy):
        """Устанавливает стратегию"""
        self.strategy = strategy

    def open_trade(self, position: Dict, time: str, price: float) -> None:
        """
        Открывает позицию

        Args:
            position: Словарь с информацией о позиции
            time: Время открытия
            price: Цена открытия
        """
        if self.open_position is not None:
            return

        # Применяем проскальзывание
        if position['signal'] == 'long':
            actual_price = price * (1 + self.slippage_pct / 100)
        else:  # short
            actual_price = price * (1 - self.slippage_pct / 100)

        self.open_position = {
            'signal': position['signal'],
            'enter_price': actual_price,
            'enter_time': time,
            'take_profit': position['take_profit'],
            'stop_loss': position['stop_loss'],
            'bars_held': 0,
            'kline_index': position.get('kline_index', 0)
        }

    def close_trade(self, time: str, price: float, reason: str) -> Optional[Trade]:
        """
        Закрывает текущую позицию

        Args:
            time: Время закрытия
            price: Цена закрытия
            reason: Причина закрытия
        """
        if self.open_position is None:
            return None

        position = self.open_position
        enter_price = position['enter_price']
        signal = position['signal']

        # Применяем проскальзывание
        if signal == 'long':
            actual_exit_price = price * (1 - self.slippage_pct / 100)
        else:  # short
            actual_exit_price = price * (1 + self.slippage_pct / 100)

        # Рассчитываем PnL
        if signal == 'long':
            gross_pnl = actual_exit_price - enter_price
        else:  # short
            gross_pnl = enter_price - actual_exit_price

        # Вычитаем комиссию
        commission = enter_price * (self.commission_pct / 100)
        net_pnl = gross_pnl - commission

        # Рассчитываем процент PnL
        pnl_pct = (net_pnl / enter_price) * 100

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

        # Уведомляем стратегию о закрытии позиции
        if self.strategy and hasattr(self.strategy, 'on_position_closed'):
            self.strategy.on_position_closed()

        return trade

    def check_exit_conditions(self, time: str, price: float) -> Optional[Trade]:
        """
        Проверяет условия выхода из позиции

        Args:
            time: Текущее время
            price: Текущая цена
        """
        if self.open_position is None:
            return None

        position = self.open_position
        self.open_position['bars_held'] += 1

        # Проверяем тейк-профит
        if position['signal'] == 'long' and price >= position['take_profit']:
            return self.close_trade(time, position['take_profit'], 'take_profit')
        elif position['signal'] == 'short' and price <= position['take_profit']:
            return self.close_trade(time, position['take_profit'], 'take_profit')

        # Проверяем стоп-лосс
        if position['signal'] == 'long' and price <= position['stop_loss']:
            return self.close_trade(time, position['stop_loss'], 'stop_loss')
        elif position['signal'] == 'short' and price >= position['stop_loss']:
            return self.close_trade(time, position['stop_loss'], 'stop_loss')

        return None

    def calculate_metrics(self, side: Optional[str] = None) -> Dict:
        """
        Рассчитывает метрики торговли

        Args:
            side: 'long', 'short' или None для всех сделок
        """
        if side:
            trades = [t for t in self.trades if t.signal == side]
        else:
            trades = self.trades

        if not trades:
            return {
                'total_trades': 0,
                'win_rate': 0,
                'profit_factor': 0,
                'max_drawdown': 0,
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

        # Max Drawdown
        if self.equity_curve:
            peak = self.equity_curve[0]
            max_dd = 0
            for value in self.equity_curve:
                if value > peak:
                    peak = value
                dd = value - peak
                if dd < max_dd:
                    max_dd = dd
        else:
            max_dd = 0

        total_profit = sum(t.pnl for t in trades)

        return {
            'total_trades': total_trades,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'max_drawdown': max_dd,
            'total_profit': total_profit
        }

    def generate_report(self) -> str:
        """Генерирует отчет о торговле"""
        report = []

        # Лонги
        report.append("📈 Анализ лонг-сделок:")
        report.append("")
        long_metrics = self.calculate_metrics('long')
        if long_metrics['total_trades'] > 0:
            report.append("📊 Результаты анализа сделок:")
            report.append(f"Всего сделок: {long_metrics['total_trades']}")
            report.append(f"Win Rate: {long_metrics['win_rate']:.2f}%")
            report.append(f"Profit Factor: {long_metrics['profit_factor']:.2f}")
            report.append(f"Max Drawdown: {long_metrics['max_drawdown']:.2f}")
            report.append(f"📈 Общий профит: {long_metrics['total_profit']:.2f}")
        else:
            report.append("Нет лонг-сделок")

        report.append("")
        report.append("")

        # Шорты
        report.append("📉 Анализ шорт-сделок:")
        report.append("")
        short_metrics = self.calculate_metrics('short')
        if short_metrics['total_trades'] > 0:
            report.append("📊 Результаты анализа сделок:")
            report.append(f"Всего сделок: {short_metrics['total_trades']}")
            report.append(f"Win Rate: {short_metrics['win_rate']:.2f}%")
            report.append(f"Profit Factor: {short_metrics['profit_factor']:.2f}")
            report.append(f"Max Drawdown: {short_metrics['max_drawdown']:.2f}")
            report.append(f"📈 Общий профит: {short_metrics['total_profit']:.2f}")
        else:
            report.append("Нет шорт-сделок")

        # Общая информация
        total_trades = len(self.trades)
        if total_trades > 0:
            long_count = sum(1 for t in self.trades if t.signal == 'long')
            short_count = sum(1 for t in self.trades if t.signal == 'short')
            report.append("")
            report.append(f"Всего сделок: {total_trades} ({long_count} лонгов + {short_count} шортов)")

        return "\n".join(report)

    def visualize_trades(self, data: pd.DataFrame):
        """
        Визуализирует сделки на графике цены

        Args:
            data: DataFrame с данными
        """
        if not self.trades:
            print("Нет сделок для визуализации")
            return

        # Создаем фигуру с двумя подграфиками
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 12), gridspec_kw={'height_ratios': [3, 1]})

        # График цены
        ax1.plot(data['timestamp'], data['close'], linewidth=1, color='black', alpha=0.7, label='Price')

        # Отображаем все сделки
        for trade in self.trades:
            enter_time = pd.to_datetime(trade.enter_time)
            exit_time = pd.to_datetime(trade.exit_time)

            if trade.signal == 'long':
                # Лонг - зеленый треугольник вверх
                ax1.scatter(enter_time, trade.enter_price, marker='^', color='green', s=100, zorder=5, alpha=0.8)
                # Линия до выхода
                ax1.plot([enter_time, exit_time], [trade.enter_price, trade.exit_price],
                         linestyle='--', linewidth=1, color='green', alpha=0.5)
                # Точка выхода
                if trade.pnl > 0:
                    ax1.scatter(exit_time, trade.exit_price, marker='o', color='lime', s=80, zorder=5, alpha=0.8)
                else:
                    ax1.scatter(exit_time, trade.exit_price, marker='x', color='red', s=80, zorder=5, alpha=0.8)
            else:  # short
                # Шорт - красный треугольник вниз
                ax1.scatter(enter_time, trade.enter_price, marker='v', color='red', s=100, zorder=5, alpha=0.8)
                # Линия до выхода
                ax1.plot([enter_time, exit_time], [trade.enter_price, trade.exit_price],
                         linestyle='--', linewidth=1, color='red', alpha=0.5)
                # Точка выхода
                if trade.pnl > 0:
                    ax1.scatter(exit_time, trade.exit_price, marker='o', color='lime', s=80, zorder=5, alpha=0.8)
                else:
                    ax1.scatter(exit_time, trade.exit_price, marker='x', color='darkred', s=80, zorder=5, alpha=0.8)

        # Настройка графика цены
        ax1.set_title('Trading Visualization', fontsize=16, fontweight='bold')
        ax1.set_ylabel('Price', fontsize=12)
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='upper left')

        # Форматируем ось времени
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax1.xaxis.set_major_locator(mdates.DayLocator(interval=7))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')

        # График equity curve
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

        # Выводим статистику
        print(f"\n📊 Визуализация:")
        print(f"Показано сделок: {len(self.trades)}")
        print(f"Легенда:")
        print(f"  ▲ Зеленый - вход в лонг")
        print(f"  ▼ Красный - вход в шорт")
        print(f"  ● Зеленый - прибыльный выход")
        print(f"  ✗ Красный - убыточный выход")

    def run_backtest(self, data: pd.DataFrame, strategy) -> None:
        """
        Запускает бэктест

        Args:
            data: DataFrame с колонками ['timestamp', 'open', 'high', 'low', 'close', 'volume']
            strategy: Объект стратегии
        """
        self.data = data
        self.set_strategy(strategy)

        # Проходим по всем свечам
        for i in range(len(data)):
            current_time = data.iloc[i]['timestamp']
            current_price = data.iloc[i]['close']

            # Проверяем условия выхода
            self.check_exit_conditions(current_time, current_price)

            # Генерируем сигнал от стратегии
            position = strategy.signal_generator(current_price, i)

            # Если есть сигнал и нет открытой позиции
            if position is not None and self.open_position is None:
                self.open_trade(position, current_time, current_price)

        # Закрываем позицию в конце, если она осталась открытой
        if self.open_position is not None:
            last_time = data.iloc[-1]['timestamp']
            last_price = data.iloc[-1]['close']
            self.close_trade(last_time, last_price, 'close_signal')