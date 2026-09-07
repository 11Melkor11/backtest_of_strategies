import pandas as pd
import os
import sys

# Добавляем путь к проекту
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from backtest import BacktestEngine
from strategies.test_strategy import DoubleEMAStrategy


def load_data(file_path: str) -> pd.DataFrame:
    """Загружает данные из CSV файла"""
    df = pd.read_csv(file_path, header=None, names=['timestamp', 'open', 'high', 'low', 'close', 'volume'])

    df['timestamp'] = pd.to_datetime(df['timestamp'])

    numeric_columns = ['open', 'high', 'low', 'close', 'volume']
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna()
    df = df.sort_values('timestamp')
    df = df.reset_index(drop=True)

    return df


def main():
    """Главная функция"""

    # Путь к файлу с данными
    data_file = 'downloaded_data/BTCUSDT_1m_01-04_2026_ALL.csv'

    if not os.path.exists(data_file):
        print(f"❌ Файл {data_file} не найден!")
        return

    # Загружаем данные
    print("📊 Загрузка данных...")
    data = load_data(data_file)
    print(f"Загружено {len(data)} свечей")
    print(f"Период: {data['timestamp'].iloc[0]} - {data['timestamp'].iloc[-1]}")

    # Создаем стратегию
    strategy = DoubleEMAStrategy(
        fast_period=7,
        slow_period=21,
        take_profit_pct=0.025,  # 2.5%
        stop_loss_pct=0.005  # 0.5%
    )

    print(f"\n{'=' * 60}")
    print(f"Стратегия: Double EMA Strategy")
    print(f"Fast EMA: {strategy.fast_period}")
    print(f"Slow EMA: {strategy.slow_period}")
    print(f"Take Profit: {strategy.take_profit_pct * 100}%")
    print(f"Stop Loss: {strategy.stop_loss_pct * 100}%")
    print(f"{'=' * 60}\n")

    # Создаем бэктестер
    backtester = BacktestEngine(
        initial_capital=10000,
        commission_pct=0.0002,  # 0.02% комиссия
        slippage_pct=0.0001  # 0.01% проскальзывание
    )

    # Запускаем бэктест
    print("🔄 Запуск бэктеста...")
    backtester.run_backtest(data, strategy)

    # Выводим отчет
    print("\n" + "=" * 60)
    print("📊 РЕЗУЛЬТАТЫ БЭКТЕСТА")
    print("=" * 60)

    report = backtester.generate_report()
    print(report)

    # Дополнительная статистика
    print("\n📈 Дополнительная статистика:")
    print(f"Начальный капитал: ${backtester.initial_capital:,.2f}")
    print(f"Конечный капитал: ${backtester.current_capital:,.2f}")
    total_return = ((backtester.current_capital / backtester.initial_capital) - 1) * 100
    print(f"Общая доходность: {total_return:.2f}%")

    # Визуализируем сделки
    print("\n🎨 Создание визуализации...")
    backtester.visualize_trades(data)

if __name__ == "__main__":
    main()