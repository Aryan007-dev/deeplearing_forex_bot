import pandas as pd
import numpy as np
import requests
import time
import talib
from sklearn.preprocessing import StandardScaler

API_KEY = ""

# =============================
# 🔌 Fetch Live Data with rate-limit handling
# =============================
def fetch_live_data(pair="EUR/USD", interval="1h", start_date=None, end_date=None, max_retries=5):
    base_url = f"https://api.twelvedata.com/time_series?symbol={pair}&interval={interval}&apikey={API_KEY}&format=JSON"

    if start_date is not None:
        base_url += f"&start_date={start_date}"
    if end_date is not None:
        base_url += f"&end_date={end_date}"

    for attempt in range(max_retries):
        try:
            response = requests.get(base_url)
            data = response.json()
            if 'values' in data:
                df = pd.DataFrame(data['values'])
                df['datetime'] = pd.to_datetime(df['datetime'])
                df.set_index('datetime', inplace=True)
                df = df.sort_index().astype(float)
                return df
            else:
                message = data.get('message', 'Unknown error')
                print(f"[{interval}] Error: {message}")
                if "run out of API credits" in message:
                    wait_time = 60  # wait a full minute if rate limited
                    print(f"Rate limit hit. Sleeping for {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    time.sleep(5)
        except Exception as e:
            print(f"[{interval}] Exception: {e}")
            time.sleep(5)
    return None

# =============================
# Pagination for large date ranges with delay to avoid burst rate limits
# =============================
def fetch_data_paginated(pair, interval, start_date, end_date, max_days_per_call=30):
    dfs = []
    current_start = pd.to_datetime(start_date)
    final_end = pd.to_datetime(end_date)

    while current_start <= final_end:
        current_end = min(current_start + pd.Timedelta(days=max_days_per_call), final_end)
        print(f"Fetching {interval} data from {current_start.date()} to {current_end.date()}...")
        df_chunk = fetch_live_data(
            pair,
            interval,
            start_date=current_start.strftime('%Y-%m-%d'),
            end_date=current_end.strftime('%Y-%m-%d'),
        )
        if df_chunk is None or df_chunk.empty:
            print(f"No data returned for {interval} between {current_start} and {current_end}")
            break
        dfs.append(df_chunk)
        current_start = current_end + pd.Timedelta(days=1)
        time.sleep(3)  # Delay between API calls to avoid rate limit

    if dfs:
        df_full = pd.concat(dfs).sort_index()
        df_full = df_full[~df_full.index.duplicated(keep='first')]
        return df_full
    else:
        return None

# =============================
# 📈 Add Technical Indicators
# =============================
def add_indicators(df):
    # Moving Averages
    df['MA_20'] = talib.MA(df['close'], timeperiod=20)
    df['EMA_20'] = talib.EMA(df['close'], timeperiod=20)

    # Momentum Indicators
    df['RSI'] = talib.RSI(df['close'], timeperiod=14)
    df['CCI'] = talib.CCI(df['high'], df['low'], df['close'], timeperiod=14)
    df['STOCH_K'], df['STOCH_D'] = talib.STOCH(df['high'], df['low'], df['close'])
    df['WILLR'] = talib.WILLR(df['high'], df['low'], df['close'], timeperiod=14)

    # MACD
    df['MACD'], df['MACD_signal'], _ = talib.MACD(df['close'])
    df['MACD_diff'] = df['MACD'] - df['MACD_signal']

    # Volatility
    df['ATR'] = talib.ATR(df['high'], df['low'], df['close'], timeperiod=14)
    df['TRANGE'] = talib.TRANGE(df['high'], df['low'], df['close'])
    df['BB_upper'], df['BB_middle'], df['BB_lower'] = talib.BBANDS(df['close'])

    # Trend Strength
    df['ADX'] = talib.ADX(df['high'], df['low'], df['close'], timeperiod=14)

    # Volume-based
    if 'volume' in df.columns:
        df['OBV'] = talib.OBV(df['close'], df['volume'])
        df['MFI'] = talib.MFI(df['high'], df['low'], df['close'], df['volume'], timeperiod=14)
    else:
        df['OBV'] = 0
        df['MFI'] = 0

    # Candlestick Patterns
    df['CDL_ENGULFING'] = talib.CDLENGULFING(df['open'], df['high'], df['low'], df['close'])
    df['CDL_DOJI'] = talib.CDLDOJI(df['open'], df['high'], df['low'], df['close'])
    df['CDL_HAMMER'] = talib.CDLHAMMER(df['open'], df['high'], df['low'], df['close'])
    df['CDL_SHOOTINGSTAR'] = talib.CDLSHOOTINGSTAR(df['open'], df['high'], df['low'], df['close'])

    # Engineered Features
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    df['roll_mean_10'] = df['close'].rolling(window=10).mean()
    df['roll_std_10'] = df['close'].rolling(window=10).std()
    df['roll_min_10'] = df['close'].rolling(window=10).min()
    df['roll_max_10'] = df['close'].rolling(window=10).max()

    return df.dropna()

# =============================
# 🧩 Merge Multi-Timeframe Data
# =============================
def get_multi_timeframe_data(pair="GBP/USD", start_date=None, end_date=None):
    timeframes = ["15min", "1h", "4h"]
    dfs = {}

    for tf in timeframes:
        df = fetch_data_paginated(pair, tf, start_date, end_date)
        if df is None:
            raise ValueError(f"Failed to fetch data for {tf}")
        print(f"{tf} data from {df.index.min()} to {df.index.max()}, shape: {df.shape}")
        df = add_indicators(df).add_suffix(f"_{tf}")
        dfs[tf] = df

    # Use 15min as the base DataFrame
    df_merged = dfs["15min"].copy()

    # Loop through the higher timeframes and merge them onto the base
    for tf in timeframes:
        if tf != "15min":
            # Resample the higher TF data to 15min frequency using forward fill
            resampled_df = dfs[tf].resample("15min").ffill()
            
            # *** FIX: Use a 'left' join to preserve all 15min data ***
            df_merged = df_merged.join(resampled_df, how="left")

    # Forward-fill any remaining NaNs after the join, then drop any at the very beginning
    df_merged.ffill(inplace=True)
    
    return df_merged.dropna()

# =============================
# 🔄 Normalize Features
# =============================
def normalize_dataframe(df):
    scaler = StandardScaler()
    # Create a copy to avoid SettingWithCopyWarning
    df_copy = df.copy()
    # Convert all columns to numeric, coercing errors
    for col in df_copy.columns:
        df_copy[col] = pd.to_numeric(df_copy[col], errors='coerce')
    # Drop columns that could not be converted
    df_copy.dropna(axis=1, how='all', inplace=True)
    
    scaled = scaler.fit_transform(df_copy)
    df_scaled = pd.DataFrame(scaled, index=df_copy.index, columns=df_copy.columns)
    return df_scaled

# =============================
# ✅ Example Usage
# =============================
if __name__ == "__main__":
    start = "2020-01-01"
    end = "2025-09-04"
    df_raw = get_multi_timeframe_data("EUR/USD", start_date=start, end_date=end)
    df_raw.to_csv("EUR_multi_tf_rawx.csv")

    df_normalized = normalize_dataframe(df_raw)
    df_normalized.to_csv("EUR_multi_tf_normalizedx.csv")
    print("✅ Successfully generated multi-timeframe data files.")
    print(df_normalized.tail())