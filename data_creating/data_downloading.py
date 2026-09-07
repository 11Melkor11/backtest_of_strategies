import pandas as pd
import requests
import time
import datetime
import os
import calendar
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def create_session():
    """Создает сессию с повторными попытками"""
    session = requests.Session()
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504]
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount('https://', adapter)
    session.mount('http://', adapter)
    return session


def download_data_chunk(session, start_timestamp, end_timestamp):
    """Скачивает данные за указанный период времени"""
    params = {
        'category': 'linear',
        'symbol': 'BTCUSDT',
        'interval': '1',
        'start': start_timestamp,
        'end': end_timestamp,
        'limit': 1000
    }

    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = session.get('https://api.bybit.com/v5/market/kline', params=params, timeout=30)

            if response.status_code == 200:
                data = response.json()
                if data.get('retCode') == 0:
                    klines = data.get('result', {}).get('list', [])
                    return klines
                elif data.get('retCode') == 10006:  # Rate limit exceeded
                    print(f"  Rate limit, waiting 2 seconds...")
                    time.sleep(2)
                    continue
                else:
                    print(f"  API Error: {data.get('retMsg', 'Unknown error')}")
                    time.sleep(1)
            else:
                print(f"  HTTP Error {response.status_code}")
                time.sleep(1)

        except requests.exceptions.RequestException as e:
            print(f"  Request error: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 * (attempt + 1))
            else:
                return []
        except Exception as e:
            print(f"  Unexpected error: {e}")
            if attempt < max_retries - 1:
                time.sleep(2)
            else:
                return []

    return []


def download_data_for_day(session, year, month, day):
    """Скачивает все 1-минутные свечи за один день"""
    start_date = datetime.datetime(year, month, day, 0, 0, 0, tzinfo=datetime.timezone.utc)
    end_date = datetime.datetime(year, month, day, 23, 59, 0, tzinfo=datetime.timezone.utc)

    start_timestamp = int(start_date.timestamp() * 1000)
    end_timestamp = int(end_date.timestamp() * 1000)

    all_klines = []
    current_start = start_timestamp

    # 1000 минут = 16 часов 40 минут
    # Для 1-минутных свечей нужно 2 запроса: 1000 + 440 минут
    chunk_duration = 1000 * 60 * 1000  # 1000 минут в миллисекундах

    while current_start < end_timestamp:
        current_end = min(current_start + chunk_duration - 60 * 1000, end_timestamp)  # -1 минута для избежания дублей

        klines = download_data_chunk(session, current_start, current_end)

        if klines:
            all_klines.extend(klines)

        # Переходим к следующему chunk
        current_start = current_end + 60 * 1000  # +1 минута

        # Небольшая задержка между запросами
        time.sleep(0.5)  # Увеличил задержку

    if all_klines:
        # Убираем дубликаты
        seen_timestamps = set()
        unique_klines = []

        for kline in all_klines:
            if kline[0] not in seen_timestamps:
                seen_timestamps.add(kline[0])
                unique_klines.append(kline)

        # Сортируем по времени
        unique_klines.sort(key=lambda x: int(x[0]))

        # Конвертируем в DataFrame
        df = pd.DataFrame(unique_klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 'turnover'])

        # Конвертируем timestamp в datetime (UTC)
        df['timestamp'] = pd.to_datetime(df['timestamp'].astype(int), unit='ms', utc=True)
        df['timestamp'] = df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')

        # Конвертируем числовые колонки
        df['open'] = df['open'].astype(float).round(2)
        df['high'] = df['high'].astype(float).round(2)
        df['low'] = df['low'].astype(float).round(2)
        df['close'] = df['close'].astype(float).round(2)

        df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]

        return df

    return None


# ============ НАСТРОЙКИ ============
start_year, start_month = 2026, 1
end_year, end_month = 2026, 4

save_dir = '../downloaded_data/'
os.makedirs(save_dir, exist_ok=True)

print(f"📊 Downloading 1-minute candles {start_month:02d}.{start_year} - {end_month:02d}.{end_year} (UTC)")
print("=" * 60)

# Создаем сессию
session = create_session()

all_data = []
failed_days = []

for year in range(start_year, end_year + 1):
    month_start = start_month if year == start_year else 1
    month_end = end_month if year == end_year else 12

    for month in range(month_start, month_end + 1):
        days = calendar.monthrange(year, month)[1]
        print(f"\n{month:02d}.{year} ({days} days):")

        for day in range(1, days + 1):
            print(f"{day:02d}.{month:02d}.{year}:", end=' ')

            try:
                df = download_data_for_day(session, year, month, day)

                if df is not None and len(df) > 0:
                    all_data.append(df)
                    print(f"{len(df)} records downloaded")

                    # Сохраняем промежуточные данные каждые 5 дней
                    if len(all_data) % 5 == 0:
                        temp_df = pd.concat(all_data, ignore_index=True)
                        temp_file = os.path.join(save_dir, f'temp_backup_{year}_{month:02d}_{day:02d}.csv')
                        temp_df.to_csv(temp_file, index=False, header=False)
                        print(f"  💾 Backup saved: {temp_file}")
                else:
                    print("No data")
                    failed_days.append(f"{day:02d}.{month:02d}.{year}")

            except Exception as e:
                print(f"Error: {e}")
                failed_days.append(f"{day:02d}.{month:02d}.{year}")

            # Задержка между днями
            time.sleep(1)  # Увеличил задержку до 1 секунды

if all_data:
    combined_all = pd.concat(all_data, ignore_index=True)

    # Убираем возможные дубликаты
    combined_all = combined_all.drop_duplicates(subset=['timestamp'], keep='first')
    combined_all = combined_all.sort_values('timestamp')

    combined_file = os.path.join(save_dir, 'BTCUSDT_1m_01-04_2026_ALL.csv')
    combined_all.to_csv(combined_file, index=False, header=False)

    print("\n" + "=" * 60)
    print("✅ Download completed!")
    print(f"Period: {start_month:02d}.{start_year} - {end_month:02d}.{end_year}")
    print(f"Total records: {len(combined_all)}")
    print(f"Total days: {len(combined_all) // 1440}")
    print(f"File: {combined_file}")
    print(f"First line: {combined_all.iloc[0]['timestamp']}")
    print(f"Last line: {combined_all.iloc[-1]['timestamp']}")

    if failed_days:
        print(f"\n⚠️  Failed days: {', '.join(failed_days)}")

    print("=" * 60)
else:
    print("\n❌ No data downloaded!")