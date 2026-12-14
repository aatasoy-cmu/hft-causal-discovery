from pathlib import Path
import numpy as np
import pandas as pd

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]
SHORT_NAMES = {s: s.replace("USDT", "") for s in SYMBOLS}
TIMESCALES = ["1s", "10s", "1min", "5min"]

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_raw(symbol: str) -> pd.DataFrame:
    df = pd.read_csv(RAW_DIR / f"{symbol}_1s.csv", parse_dates=["timestamp"])
    return df.set_index("timestamp").sort_index()


def build_features_for_timescale(raw_data: dict[str, pd.DataFrame], freq: str) -> pd.DataFrame:
    feature_frames = []

    for sym, df in raw_data.items():
        name = SHORT_NAMES[sym]

        resampled = pd.DataFrame({
            "close": df["close"].resample(freq).last(),
            "volume": df["volume"].resample(freq).sum(),
            "taker_buy": df["taker_buy_base_vol"].resample(freq).sum(),
        })

        resampled["close"] = resampled["close"].ffill()

        ret = np.log(resampled["close"] / resampled["close"].shift(1))

        vol = resampled["volume"]
        ofi = np.where(vol > 0, (2.0 * resampled["taker_buy"] - vol) / vol, 0.0)

        feature_frames.append(pd.DataFrame({
            f"{name}_ret": ret,
            f"{name}_ofi": ofi,
        }, index=resampled.index))

    combined = pd.concat(feature_frames, axis=1)

    combined["BTC_ret_next"] = combined["BTC_ret"].shift(-1)

    combined = combined.dropna()
    return combined


def main() -> None:
    print("Loading raw 1s CSVs...")
    raw_data = {sym: load_raw(sym) for sym in SYMBOLS}

    for freq in TIMESCALES:
        print(f"\nProcessing timescale: {freq}")
        df = build_features_for_timescale(raw_data, freq)

        split_idx = len(df) // 2
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]

        train_path = OUT_DIR / f"train_{freq}.csv"
        test_path = OUT_DIR / f"test_{freq}.csv"
        train_df.to_csv(train_path)
        test_df.to_csv(test_path)

        print(f"  Total rows: {len(df):,} | Train: {len(train_df):,} | Test: {len(test_df):,}")
        print(f"  Saved to {train_path} and {test_path}")


if __name__ == "__main__":
    main()