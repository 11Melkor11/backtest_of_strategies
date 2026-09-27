import pandas as pd
import requests
import time
import datetime
import os
import calendar
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ==============================
# CONFIG
# ==============================

SYMBOL = 'BTCUSDT'
INTERVAL = '60'
INTERVAL_MINUTES = 60

START_YEAR, START_MONTH = 2026, 1
END_YEAR,   END_MONTH   = 2026, 7

SAVE_DIR = '../downloaded_data/'
OUTPUT_FILE = os.path.join(SAVE_DIR, f'{SYMBOL}_{INTERVAL}m_{START_MONTH:02d}-{END_MONTH:02d}_{START_YEAR}_ALL.csv')

# Bybit v5 limit for kline endpoint
BYBIT_MAX_LIMIT = 1000

# Seconds to sleep between requests (avoid rate limit)
REQUEST_DELAY = 0.3


# ==============================
# SESSION
# ==============================

def create_session():
    """Create a requests session with retry policy."""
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


# ==============================
# DOWNLOAD
# ==============================

def download_klines(session, start_ts_ms, end_ts_ms):
    """Download a single chunk of klines from Bybit v5.

    Args:
        session: requests.Session
        start_ts_ms: start timestamp in milliseconds (UTC)
        end_ts_ms: end timestamp in milliseconds (UTC)

    Returns:
        list of klines (each kline is [start, open, high, low, close, volume, turnover])
    """
    params = {
        'category': 'linear',
        'symbol': SYMBOL,
        'interval': INTERVAL,
        'start': start_ts_ms,
        'end': end_ts_ms,
        'limit': BYBIT_MAX_LIMIT
    }

    for attempt in range(3):
        try:
            response = session.get(
                'https://api.bybit.com/v5/market/kline',
                params=params,
                timeout=30
            )

            if response.status_code == 200:
                data = response.json()
                if data.get('retCode') == 0:
                    return data.get('result', {}).get('list', [])
                elif data.get('retCode') == 10006:  # rate limit
                    print("  ⏳ Rate limit, waiting 2s...")
                    time.sleep(2)
                    continue
                else:
                    print(f"  ❌ API error: {data.get('retMsg', 'unknown')}")
                    time.sleep(1)
            else:
                print(f"  ❌ HTTP {response.status_code}")
                time.sleep(1)

        except requests.exceptions.RequestException as e:
            print(f"  ⚠️  Request error: {e}")
            time.sleep(2 * (attempt + 1))
        except Exception as e:
            print(f"  ⚠️  Unexpected error: {e}")
            time.sleep(2)

    return []


def download_range(session, start_dt, end_dt):
    """Download all klines in [start_dt, end_dt] using paginated chunks.

    Chunk size = BYBIT_MAX_LIMIT * INTERVAL_MINUTES minutes.

    Args:
        session: requests.Session
        start_dt: datetime (UTC, tz-aware)
        end_dt: datetime (UTC, tz-aware)

    Returns:
        DataFrame with columns [timestamp, open, high, low, close, volume]
        or None if nothing was downloaded.
    """
    chunk_ms = BYBIT_MAX_LIMIT * INTERVAL_MINUTES * 60 * 1000

    start_ts = int(start_dt.timestamp() * 1000)
    end_ts = int(end_dt.timestamp() * 1000)

    all_klines = []
    cursor = start_ts
    request_count = 0

    while cursor < end_ts:
        chunk_end = min(cursor + chunk_ms - 1, end_ts)

        klines = download_klines(session, cursor, chunk_end)
        request_count += 1

        if klines:
            all_klines.extend(klines)

        cursor = chunk_end + 1
        time.sleep(REQUEST_DELAY)

    if not all_klines:
        return None

    # Deduplicate by timestamp (kline[0])
    seen = set()
    unique = []
    for k in all_klines:
        ts = k[0]
        if ts not in seen:
            seen.add(ts)
            unique.append(k)

    # Sort ascending by timestamp
    unique.sort(key=lambda x: int(x[0]))

    df = pd.DataFrame(
        unique,
        columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 'turnover']
    )

    # Convert timestamp (ms) -> UTC datetime string
    df['timestamp'] = pd.to_datetime(
        df['timestamp'].astype(int), unit='ms', utc=True
    ).dt.strftime('%Y-%m-%d %H:%M:%S')

    for col in ['open', 'high', 'low', 'close', 'volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]

    return df


# ==============================
# MAIN
# ==============================

def main():
    os.makedirs(SAVE_DIR, exist_ok=True)

    print(f"📊 Downloading {SYMBOL} {INTERVAL}m candles "
          f"{START_MONTH:02d}.{START_YEAR} – {END_MONTH:02d}.{END_YEAR} (UTC)")
    print("=" * 60)

    session = create_session()

    all_data = []
    failed_months = []

    for year in range(START_YEAR, END_YEAR + 1):
        m_start = START_MONTH if year == START_YEAR else 1
        m_end = END_MONTH if year == END_YEAR else 12

        for month in range(m_start, m_end + 1):
            days_in_month = calendar.monthrange(year, month)[1]

            month_start_dt = datetime.datetime(
                year, month, 1, 0, 0, 0, tzinfo=datetime.timezone.utc
            )
            month_end_dt = datetime.datetime(
                year, month, days_in_month, 23, 59, 59, tzinfo=datetime.timezone.utc
            )

            print(f"\n{month:02d}.{year} ({days_in_month} days):", end=' ')

            try:
                df = download_range(session, month_start_dt, month_end_dt)

                if df is not None and len(df) > 0:
                    all_data.append(df)
                    print(f"✅ {len(df)} candles")
                else:
                    print("❌ no data")
                    failed_months.append(f"{month:02d}.{year}")

            except Exception as e:
                print(f"❌ error: {e}")
                failed_months.append(f"{month:02d}.{year}")

            time.sleep(REQUEST_DELAY)

    if not all_data:
        print("\n❌ Nothing downloaded.")
        return

    combined = pd.concat(all_data, ignore_index=True)
    combined = combined.drop_duplicates(subset=['timestamp'], keep='first')
    combined = combined.sort_values('timestamp').reset_index(drop=True)

    combined.to_csv(OUTPUT_FILE, index=False, header=False)

    print("\n" + "=" * 60)
    print("✅ Download completed!")
    print(f"Period:        {START_MONTH:02d}.{START_YEAR} – {END_MONTH:02d}.{END_YEAR}")
    print(f"Total candles: {len(combined)}")
    print(f"Expected ≈:    {len(combined)} (15m)")
    print(f"File:          {OUTPUT_FILE}")
    print(f"First:         {combined.iloc[0]['timestamp']}")
    print(f"Last:          {combined.iloc[-1]['timestamp']}")

    if failed_months:
        print(f"\n⚠️  Failed months: {', '.join(failed_months)}")

    print("=" * 60)


if __name__ == "__main__":
    main()