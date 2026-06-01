from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "Data/PredictionsandAnalysis/Predictions/2026-01-01"
FORECAST = BASE / "forecast_12h_2026-01-01.csv"
ACTUALS = BASE / "202601_FinalEnergyPrices.csv"
ANALYSIS = BASE / "Analysis"
PLOTS = ANALYSIS / "Plots"
NODES = ["ISL0661", "PEN0331", "TWI2201"]


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required input missing: {path}")


def smape(actual: pd.Series, pred: pd.Series) -> float:
    denom = (actual.abs() + pred.abs()).replace(0, np.nan)
    return float((2 * (actual - pred).abs() / denom).mean())


def rmse(actual: pd.Series, pred: pd.Series) -> float:
    return float(np.sqrt(np.mean(np.square(actual - pred))))


def pinball(actual: pd.Series, pred: pd.Series, q: float) -> float:
    err = actual - pred
    return float(np.maximum(q * err, (q - 1.0) * err).mean())


def load_joined() -> pd.DataFrame:
    require(FORECAST)
    require(ACTUALS)
    fc = pd.read_csv(FORECAST, parse_dates=["forecast_origin", "target_timestamp"])
    actual = pd.read_csv(ACTUALS)
    actual = actual[actual["PointOfConnection"].isin(NODES)].copy()
    actual["TradingDate"] = pd.to_datetime(actual["TradingDate"])
    actual = actual[actual["TradingDate"].eq(pd.Timestamp("2026-01-01"))].copy()
    actual = actual[pd.to_numeric(actual["TradingPeriod"], errors="coerce").between(1, 24)].copy()
    actual["trading_period"] = pd.to_numeric(actual["TradingPeriod"], errors="coerce").astype(int)
    actual = actual.rename(columns={"PointOfConnection": "node", "DollarsPerMegawattHour": "actual_price"})
    actual["actual_price"] = pd.to_numeric(actual["actual_price"], errors="coerce")
    actual = actual[["node", "trading_period", "actual_price"]].drop_duplicates(["node", "trading_period"], keep="last")
    joined = fc.merge(actual, on=["node", "trading_period"], how="left", suffixes=("", "_actual"))
    if joined["actual_price_actual"].notna().any():
        joined["actual_price"] = joined["actual_price_actual"]
    joined = joined.drop(columns=[c for c in ["actual_price_actual"] if c in joined.columns])
    joined["actual_available"] = joined["actual_price"].notna()
    if joined["actual_available"].sum() != 72:
        raise RuntimeError(f"Expected 72 joined actual rows, got {int(joined['actual_available'].sum())}.")
    joined["prediction_error"] = joined["actual_price"] - joined["p50_tft17_prediction"]
    joined["abs_prediction_error"] = joined["prediction_error"].abs()
    joined["squared_error"] = np.square(joined["prediction_error"])
    joined["inside_calibrated_interval"] = (
        (joined["actual_price"] >= joined["p10_tft17_calibrated"])
        & (joined["actual_price"] <= joined["p90_tft17_calibrated"])
    ).astype(int)
    joined["actual_gt_300_flag"] = (joined["actual_price"] > 300).astype(int)
    joined["forecast_action_flag"] = (joined["p90_tft17_calibrated"] >= 300).astype(int)
    joined["missed_gt300_flag"] = ((joined["actual_gt_300_flag"] == 1) & (joined["forecast_action_flag"] == 0)).astype(int)
    joined["false_action_flag"] = ((joined["actual_gt_300_flag"] == 0) & (joined["forecast_action_flag"] == 1)).astype(int)
    return joined


def metrics_rows(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = [("overall", "ALL", df)]
    groups.extend(("node", node, part) for node, part in df.groupby("node"))
    for group_type, group_value, part in groups:
        actual = part["actual_price"]
        p50 = part["p50_tft17_prediction"]
        action = part["forecast_action_flag"]
        event = part["actual_gt_300_flag"]
        tp = int(((action == 1) & (event == 1)).sum())
        fp = int(((action == 1) & (event == 0)).sum())
        fn = int(((action == 0) & (event == 1)).sum())
        rows.append(
            {
                "group_type": group_type,
                "group_value": group_value,
                "rows": int(len(part)),
                "MAE": float((actual - p50).abs().mean()),
                "RMSE": rmse(actual, p50),
                "sMAPE": smape(actual, p50),
                "bias_actual_minus_p50": float((actual - p50).mean()),
                "coverage_calibrated_p10_p90": float(part["inside_calibrated_interval"].mean()),
                "pinball_p10": pinball(actual, part["p10_tft17_calibrated"], 0.10),
                "pinball_p90": pinball(actual, part["p90_tft17_calibrated"], 0.90),
                "actual_gt300_events": int(event.sum()),
                "action_flags": int(action.sum()),
                "correct_actions": tp,
                "false_actions": fp,
                "missed_gt300_events": fn,
                "recall_gt300": tp / (tp + fn) if (tp + fn) else np.nan,
                "precision_gt300": tp / (tp + fp) if (tp + fp) else np.nan,
                "avg_actual_price": float(actual.mean()),
                "max_actual_price": float(actual.max()),
                "avg_p50_prediction": float(p50.mean()),
                "max_p90_calibrated": float(part["p90_tft17_calibrated"].max()),
            }
        )
    return pd.DataFrame(rows)


def make_plots(joined: pd.DataFrame) -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    for node, part in joined.groupby("node"):
        fig, ax = plt.subplots(figsize=(12, 5), dpi=150)
        x = part["trading_period"]
        ax.plot(x, part["actual_price"], marker="o", linewidth=2.2, label="Actual", color="#111827")
        ax.plot(x, part["p50_tft17_prediction"], marker="o", linewidth=1.8, label="TFT17 P50", color="#2563eb")
        ax.plot(x, part["p90_tft17_calibrated"], marker="o", linewidth=1.5, label="Calibrated P90", color="#dc2626")
        ax.fill_between(x, part["p10_tft17_calibrated"], part["p90_tft17_calibrated"], alpha=0.18, label="P10-P90 calibrated")
        ax.axhline(300, color="#6b7280", linestyle="--", linewidth=1, label="$300 threshold")
        ax.set_title(f"{node}: 2026-01-01 TP1-TP24 Forecast vs Actual")
        ax.set_xlabel("Trading period")
        ax.set_ylabel("Price ($/MWh)")
        ax.grid(True, color="#e5e7eb")
        ax.legend()
        fig.tight_layout()
        fig.savefig(PLOTS / f"{node}_forecast_vs_actual_2026-01-01_TP1-24.png")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    joined.boxplot(column="abs_prediction_error", by="node", ax=ax, grid=False)
    ax.set_title("Absolute P50 Error by GXP")
    ax.figure.suptitle("")
    ax.set_ylabel("Absolute error ($/MWh)")
    fig.tight_layout()
    fig.savefig(PLOTS / "absolute_error_by_gxp.png")
    plt.close(fig)


def main() -> None:
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    joined = load_joined()
    metrics = metrics_rows(joined)
    joined.to_csv(ANALYSIS / "forecast_vs_actual_2026-01-01_TP1-24.csv", index=False)
    metrics.to_csv(ANALYSIS / "forecast_metrics_2026-01-01_TP1-24.csv", index=False)
    make_plots(joined)
    overall = metrics[metrics["group_type"].eq("overall")].iloc[0].to_dict()
    summary = {
        "analysis_date": "2026-01-01",
        "forecast_origin": str(joined["forecast_origin"].iloc[0]),
        "target_range": [str(joined["target_timestamp"].min()), str(joined["target_timestamp"].max())],
        "rows_joined": int(len(joined)),
        "actuals_file": str(ACTUALS),
        "forecast_file": str(FORECAST),
        "overall_metrics": overall,
        "interpretation": (
            "The forecast correctly identified no high-price risk if actual_gt300_events is 0 and action_flags is 0. "
            "For low-price days, MAE can look small in absolute dollars but sMAPE can be high because actual prices are near zero."
        ),
        "outputs": {
            "joined_forecast_actual": str(ANALYSIS / "forecast_vs_actual_2026-01-01_TP1-24.csv"),
            "metrics": str(ANALYSIS / "forecast_metrics_2026-01-01_TP1-24.csv"),
            "plots": str(PLOTS),
        },
    }
    (ANALYSIS / "analysis_summary_2026-01-01_TP1-24.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str)[:5000])


if __name__ == "__main__":
    main()
