from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "Data/PredictionsandAnalysis/Predictions/February_2026/Analysis"
INPUT = ANALYSIS / "week_forecast_vs_actual.csv"
DEEP = ANALYSIS / "DeepDive"
PLOTS = DEEP / "Plots"


def metrics(part: pd.DataFrame) -> dict:
    err = part["actual_price"] - part["p50_tft17_prediction"]
    action = part["action_flag_p90_ge_300"].astype(int)
    event = (part["actual_price"] > 300).astype(int)
    tp = int(((action == 1) & (event == 1)).sum())
    fp = int(((action == 1) & (event == 0)).sum())
    fn = int(((action == 0) & (event == 1)).sum())
    return {
        "rows": int(len(part)),
        "MAE": float(err.abs().mean()),
        "RMSE": float(np.sqrt(np.square(err).mean())),
        "bias_actual_minus_p50": float(err.mean()),
        "coverage_p10_p90": float(part["inside_calibrated_interval"].mean()),
        "avg_actual_price": float(part["actual_price"].mean()),
        "median_actual_price": float(part["actual_price"].median()),
        "max_actual_price": float(part["actual_price"].max()),
        "avg_p50_prediction": float(part["p50_tft17_prediction"].mean()),
        "avg_p90_calibrated": float(part["p90_tft17_calibrated"].mean()),
        "max_p90_calibrated": float(part["p90_tft17_calibrated"].max()),
        "actual_gt300_events": int(event.sum()),
        "action_flags": int(action.sum()),
        "correct_actions": tp,
        "false_actions": fp,
        "missed_gt300_events": fn,
        "recall_gt300": tp / (tp + fn) if (tp + fn) else np.nan,
        "precision_gt300": tp / (tp + fp) if (tp + fp) else np.nan,
    }


def grouped_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = [{"grouping": "overall", "group": "ALL", **metrics(df)}]
    for col in ["price_band", "node", "interval", "target_date", "trading_period", "weekday"]:
        for key, part in df.groupby(col, dropna=False):
            rows.append({"grouping": col, "group": key, **metrics(part)})
    for cols, name in [(["node", "price_band"], "node_x_price_band"), (["interval", "price_band"], "interval_x_price_band")]:
        for key, part in df.groupby(cols, dropna=False):
            rows.append({"grouping": name, "group": "|".join(map(str, key)), **metrics(part)})
    return pd.DataFrame(rows)


def make_plots(df: pd.DataFrame, band_metrics: pd.DataFrame) -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    for node, part in df.groupby("node"):
        fig, ax = plt.subplots(figsize=(16, 6), dpi=150)
        part = part.sort_values("target_timestamp")
        ax.plot(part["target_timestamp"], part["actual_price"], label="Actual", color="#111827", linewidth=1.7)
        ax.plot(part["target_timestamp"], part["p50_tft17_prediction"], label="P50", color="#2563eb", linewidth=1.2)
        ax.plot(part["target_timestamp"], part["p90_tft17_calibrated"], label="Calibrated P90", color="#dc2626", linewidth=1)
        ax.axhline(300, color="#6b7280", linestyle="--", linewidth=1)
        ax.set_title(f"{node}: February 2026 actual vs forecast")
        ax.set_ylabel("$/MWh")
        ax.grid(True, color="#e5e7eb")
        ax.legend()
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(PLOTS / f"{node}_feb_actual_vs_forecast.png")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    bm = band_metrics[band_metrics["grouping"].eq("price_band")].copy()
    order = ["0-10", "10-50", "50-100", "100-200", "200-300", ">300"]
    bm["group"] = pd.Categorical(bm["group"], order, ordered=True)
    bm = bm.sort_values("group")
    ax.bar(bm["group"].astype(str), bm["MAE"])
    ax.set_title("MAE by actual price band")
    ax.set_xlabel("Actual price band")
    ax.set_ylabel("MAE ($/MWh)")
    fig.tight_layout()
    fig.savefig(PLOTS / "mae_by_price_band.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    ax.bar(bm["group"].astype(str), bm["coverage_p10_p90"])
    ax.axhline(0.8, color="#dc2626", linestyle="--", linewidth=1)
    ax.set_title("P10/P90 coverage by actual price band")
    ax.set_xlabel("Actual price band")
    ax.set_ylabel("Coverage")
    fig.tight_layout()
    fig.savefig(PLOTS / "coverage_by_price_band.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.scatter(df["actual_price"], df["p50_tft17_prediction"], s=8, alpha=0.35)
    lim = max(float(df["actual_price"].max()), float(df["p50_tft17_prediction"].max()), 50)
    ax.plot([0, lim], [0, lim], color="#111827", linewidth=1)
    ax.set_title("Actual vs P50")
    ax.set_xlabel("Actual price")
    ax.set_ylabel("P50 prediction")
    ax.grid(True, color="#e5e7eb")
    fig.tight_layout()
    fig.savefig(PLOTS / "actual_vs_p50_scatter.png")
    plt.close(fig)

    daily = df.groupby("target_date").agg(actual=("actual_price", "mean"), p50=("p50_tft17_prediction", "mean"), p90=("p90_tft17_calibrated", "mean"))
    fig, ax = plt.subplots(figsize=(13, 5), dpi=150)
    daily.plot(ax=ax)
    ax.set_title("Daily average actual vs forecast")
    ax.set_ylabel("$/MWh")
    ax.grid(True, color="#e5e7eb")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(PLOTS / "daily_average_actual_vs_forecast.png")
    plt.close(fig)


def main() -> None:
    if not INPUT.exists():
        raise FileNotFoundError(INPUT)
    DEEP.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT, parse_dates=["target_timestamp", "forecast_origin"])
    df["price_band"] = pd.cut(
        df["actual_price"],
        [-np.inf, 10, 50, 100, 200, 300, np.inf],
        labels=["0-10", "10-50", "50-100", "100-200", "200-300", ">300"],
        right=False,
    ).astype(str)
    df["weekday"] = df["target_timestamp"].dt.day_name()
    df["p50_floor0"] = df["p50_tft17_prediction"].clip(lower=0)
    df["p90_floor0"] = df["p90_tft17_calibrated"].clip(lower=0)
    df["error_floor0"] = df["actual_price"] - df["p50_floor0"]
    df["abs_error_floor0"] = df["error_floor0"].abs()

    grouped = grouped_metrics(df)
    grouped.to_csv(DEEP / "february_deep_metrics_by_group.csv", index=False)

    floor_rows = []
    for label, part in [("overall", df)] + [(f"price_band={k}", v) for k, v in df.groupby("price_band")]:
        floor_rows.append(
            {
                "group": label,
                "rows": int(len(part)),
                "mae_original_p50": float((part["actual_price"] - part["p50_tft17_prediction"]).abs().mean()),
                "mae_p50_floored_at_zero": float(part["abs_error_floor0"].mean()),
                "rmse_original_p50": float(np.sqrt(np.square(part["actual_price"] - part["p50_tft17_prediction"]).mean())),
                "rmse_p50_floored_at_zero": float(np.sqrt(np.square(part["error_floor0"]).mean())),
                "coverage_original": float(part["inside_calibrated_interval"].mean()),
                "coverage_p90_floor0_only": float(((part["actual_price"] >= part["p10_tft17_calibrated"].clip(lower=0)) & (part["actual_price"] <= part["p90_floor0"])).mean()),
            }
        )
    pd.DataFrame(floor_rows).to_csv(DEEP / "postprocessing_floor0_comparison.csv", index=False)

    severe_under = df.sort_values("abs_prediction_error", ascending=False).head(50)
    high_actual = df[df["actual_price"] >= 50].sort_values("actual_price", ascending=False)
    near_zero = df[df["actual_price"] < 1].sort_values("abs_prediction_error")
    action_cases = df[(df["action_flag_p90_ge_300"] == 1) | (df["actual_price"] > 300)].sort_values("actual_price", ascending=False)
    severe_under.to_csv(DEEP / "top_50_misalignments.csv", index=False)
    high_actual.to_csv(DEEP / "all_actual_price_ge_50_cases.csv", index=False)
    near_zero.head(100).to_csv(DEEP / "best_near_zero_alignments.csv", index=False)
    action_cases.to_csv(DEEP / "peak_identification_cases.csv", index=False)

    make_plots(df, grouped)

    summary = {
        "month": "February 2026",
        "rows": int(len(df)),
        "overall": grouped[grouped["grouping"].eq("overall")].iloc[0].to_dict(),
        "price_band_metrics": grouped[grouped["grouping"].eq("price_band")].to_dict(orient="records"),
        "peak_identification": {
            "actual_gt300_events": int((df["actual_price"] > 300).sum()),
            "action_flags_p90_ge300": int((df["action_flag_p90_ge_300"] == 1).sum()),
            "peak_cases_file": str(DEEP / "peak_identification_cases.csv"),
            "note": "Do not judge moderate-price improvements by changing the P90>=300 action rule unless recall on >300 is protected.",
        },
        "main_failure_modes": [
            "Systematic underprediction in moderate and high-but-sub-300 price bands.",
            "Negative P50 forecasts on some days; a zero floor improves presentation and low-price MAE without changing peak action flags.",
            "PEN0331 has much larger errors than ISL0661/TWI2201, suggesting local/node-specific basis behaviour is not captured.",
            "Coverage collapses in higher price bands; calibrated intervals are adequate for near-zero periods but not for moderate scarcity lifts.",
        ],
        "model_improvement_strategies": [
            "Keep the current P90>=300 peak action rule as a protected baseline and evaluate all changes with a no-regression gate on >300 recall.",
            "Add a post-processing floor at zero for P50/P10 for operational display; this should not affect high-price action flags.",
            "Train a separate moderate-price lift classifier for actual price >=50 or >=100, used only for WATCH/monitoring, not load-shift action.",
            "Consider node-specific calibration or a PEN0331 basis adjustment model because PEN0331 drives many large misses.",
            "Add recent market-regime features for non-spike lifts: recent sustained price level, ramp in P50/P90, and previous 24h max/mean from live January/February data.",
            "If retraining, include 2026 data only as a future validation/backtest after locking the design; do not tune on February and then report February as unbiased.",
        ],
        "outputs": {
            "deep_metrics": str(DEEP / "february_deep_metrics_by_group.csv"),
            "floor_comparison": str(DEEP / "postprocessing_floor0_comparison.csv"),
            "top_misalignments": str(DEEP / "top_50_misalignments.csv"),
            "high_actual_cases": str(DEEP / "all_actual_price_ge_50_cases.csv"),
            "plots": str(PLOTS),
        },
    }
    (DEEP / "february_deep_analysis_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str)[:6000])


if __name__ == "__main__":
    main()
