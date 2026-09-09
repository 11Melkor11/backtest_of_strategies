import pandas as pd
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from backtest import BacktestEngine
from strategies.ebsw_strategy import EBSWStrategy

def load_data(file_path: str) -> pd.DataFrame:
    """Load data from csv file"""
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
    """Main function"""

    # Data path
    data_file = 'downloaded_data/BTCUSDT_1m_01-07_2026_ALL.csv'

    if not os.path.exists(data_file):
        print(f"❌ Файл {data_file} не найден!")
        return

    # Data loading
    print("Data is loading...")
    data = load_data(data_file)
    print(f"Klines loaded {len(data)} ")
    print(f"Period: {data['timestamp'].iloc[0]} - {data['timestamp'].iloc[-1]}")

    # Strategy creation
    strategy = EBSWStrategy()

    print(f"\n{'=' * 60}")
    print(f"Strategy: Even Better Sinewave (EBSW)")
    print(f"{'=' * 60}\n")

    # Backtest creation
    backtester = BacktestEngine(
        initial_capital=10000,
        commission_pct=0.0002,  # 0.02% commission
        slippage_pct=0.0001  # 0.01% slippage
    )

    # Run backtest
    print("🔄 Backtest run...")
    backtester.run_backtest(data, strategy)

    # Report
    print("\n" + "=" * 60)
    print("📊 Backtest result")
    print("=" * 60)

    report = backtester.generate_report()
    print(report)

    # Additional statistic
    print("\n📈 Additional statistic:")
    print(f"Start capital: ${backtester.initial_capital:,.2f}")
    print(f"End capital: ${backtester.current_capital:,.2f}")
    total_return = ((backtester.current_capital / backtester.initial_capital) - 1) * 100
    print(f"Total return: {total_return:.2f}%")

    # Visualization
    backtester.visualize_trades(data)

if __name__ == "__main__":
    main()