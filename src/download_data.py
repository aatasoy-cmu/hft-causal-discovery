import io
import zipfile
from pathlib import Path
import pandas as pd
import requests

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]
DATES = ["2026-11-10", "2026-11-11", "2026-11-12"]
INTERVAL = "1s"
RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "num_trades",
    "taker_buy_base_vol", "taker_buy_quote_vol", "ignore"
]

def download_symbol(symbol: str, dates: list[str]) -> None:
    dfs = []
    for date_str in dates:
        url = (
            f"https://data.binance.vision/data/spot/daily/klines/"
            f"{symbol}/{INTERVAL}/{symbol}-{INTERVAL}-{date_str}.zip"
        )
        print(f"Downloading {symbol} {date_str}...")
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            csv_name = zf.namelist()[0]
            with zf.open(csv_name) as f:
                df = pd.read_csv(f, header=None, names=COLUMNS)
                dfs.append(df)

    full_df = pd.concat(dfs, ignore_index=True)

    unit = "us" if full_df["open_time"].iloc[0] > 1e14 else "ms"
    full_df["timestamp"] = pd.to_datetime(full_df["open_time"], unit=unit, utc=True)

    keep_cols = ["timestamp", "close", "volume", "quote_volume", "num_trades", "taker_buy_base_vol"]
    full_df = full_df[keep_cols].sort_values("timestamp").drop_duplicates("timestamp")

    out_path = RAW_DIR / f"{symbol}_{INTERVAL}.csv"
    full_df.to_csv(out_path, index=False)
    print(f"Saved {len(full_df):,} rows to {out_path}")

if __name__ == "__main__":
    for sym in SYMBOLS:
        download_symbol(sym, DATES)
    print("\nAll downloads complete.")