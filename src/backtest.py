import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

TIMESCALES = ["1s", "10s", "1min", "5min"]
TARGET_COL = "BTC_ret_next"
FEE_RATE = 0.0001

BARS_PER_YEAR = {
    "1s": 365 * 24 * 3600,
    "10s": 365 * 24 * 360,
    "1min": 365 * 24 * 60,
    "5min": 365 * 24 * 12,
}

DATA_DIR = Path("data/processed")
RESULTS_DIR = Path("results")


def evaluate_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    freq: str,
) -> dict:
    y_train = train_df[TARGET_COL].to_numpy()
    y_test = test_df[TARGET_COL].to_numpy()

    if len(features) == 0:
        y_pred = np.zeros_like(y_test)
    else:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(train_df[features].to_numpy())
        X_test = scaler.transform(test_df[features].to_numpy())

        model = Ridge(alpha=1.0)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    active_mask = (y_pred != 0) & (y_test != 0)
    if active_mask.sum() > 0:
        dir_acc = float(np.mean(np.sign(y_pred[active_mask]) == np.sign(y_test[active_mask])))
    else:
        dir_acc = np.nan

    positions = np.sign(y_pred)
    gross_ret = positions * y_test

    turnover = np.abs(np.diff(positions, prepend=0.0))
    net_ret = gross_ret - FEE_RATE * turnover

    gross_cum_pct = float(np.sum(gross_ret) * 100.0)
    net_cum_pct = float(np.sum(net_ret) * 100.0)
    num_trades = int(np.sum(turnover > 0))

    std_gross = np.std(gross_ret)
    sharpe_gross = (
        float((np.mean(gross_ret) / std_gross) * np.sqrt(BARS_PER_YEAR[freq]))
        if std_gross > 0
        else 0.0
    )

    return {
        "num_features": len(features),
        "oos_mse": mse,
        "oos_r2": r2,
        "dir_acc": dir_acc,
        "num_trades": num_trades,
        "gross_pnl_pct": gross_cum_pct,
        "net_pnl_pct": net_cum_pct,
        "gross_sharpe": sharpe_gross,
    }


def main() -> None:
    with open(RESULTS_DIR / "discovered_parents.json", "r") as f:
        discovered = json.load(f)

    rows = []
    for freq in TIMESCALES:
        train_df = pd.read_csv(DATA_DIR / f"train_{freq}.csv", index_col=0)
        test_df = pd.read_csv(DATA_DIR / f"test_{freq}.csv", index_col=0)
        parents = discovered[freq]

        model_specs = {
            "Associative_All": parents["all_features"],
            "PC_Informed": parents["pc_parents"],
            "FCI_Strict": parents["fci_parents_strict"],
            "DirectLiNGAM": parents["directlingam_parents"],
            "VAR_LiNGAM": parents["varlingam_parents"],
        }

        for model_name, feat_list in model_specs.items():
            metrics = evaluate_model(train_df, test_df, feat_list, freq)
            rows.append({
                "timescale": freq,
                "model": model_name,
                **metrics,
            })

    res_df = pd.DataFrame(rows)
    out_path = RESULTS_DIR / "backtest_results.csv"
    res_df.to_csv(out_path, index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    for freq in TIMESCALES:
        print(f"\n{'='*90}\nOUT-OF-SAMPLE BACKTEST RESULTS: {freq}\n{'='*90}")
        sub = res_df[res_df["timescale"] == freq].drop(columns=["timescale"])
        print(sub.to_string(index=False))

    print(f"\nSaved full backtest results to: {out_path}")


if __name__ == "__main__":
    main()