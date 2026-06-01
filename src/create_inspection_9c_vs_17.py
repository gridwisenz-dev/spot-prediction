from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EXP9C = ROOT / "Experiments/Experiment 9C/outputs_exp9c_autumn_calibration/calibrated_predictions_exp9c.csv"
EXP17 = ROOT / "Experiments/Experiment17_TFTObservedHistoryLeakageSafe/experiment17_tft_predictions_2025_h24.csv"
PREVIOUS = ROOT / "Experiments/Inspection/monthly_day_inspection_2025.csv"
OUT_DIR = ROOT / "Experiments/Inspection/9C_vs_17_monthly_day_comparison_2025"
PLOT_DIR = OUT_DIR / "price_plots_by_node"


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file missing: {path}")


def trading_period(ts: pd.Series) -> pd.Series:
    dt = pd.to_datetime(ts)
    return (dt.dt.hour * 2 + (dt.dt.minute // 30) + 1).astype(int)


def rmse(values: pd.Series) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def load_sources() -> pd.DataFrame:
    for path in (EXP9C, EXP17, PREVIOUS):
        require_file(path)

    cols_9c = [
        "node",
        "forecast_origin",
        "target_timestamp",
        "horizon",
        "split",
        "target_price",
        "p10_prediction",
        "p50_prediction",
        "p90_prediction",
        "p10_calibrated",
        "p90_calibrated",
        "season",
    ]
    nine = pd.read_csv(EXP9C, usecols=lambda c: c in cols_9c)
    nine["target_timestamp"] = pd.to_datetime(nine["target_timestamp"])
    nine = nine[(nine["horizon"] == 24) & (nine["split"] == "test")].copy()
    nine = nine.rename(
        columns={
            "target_price": "actual_price",
            "p10_prediction": "p10_9c_prediction",
            "p50_prediction": "p50_9c_prediction",
            "p90_prediction": "p90_9c_prediction",
            "p10_calibrated": "p10_9c_calibrated",
            "p90_calibrated": "p90_9c_calibrated",
            "forecast_origin": "forecast_origin_9c",
        }
    )

    cols_17 = [
        "node",
        "forecast_origin",
        "target_timestamp",
        "horizon",
        "actual_price",
        "p10_tft17_prediction",
        "p50_tft17_prediction",
        "p90_tft17_prediction",
        "p10_tft17_calibrated",
        "p90_tft17_calibrated",
        "season",
        "is_autumn",
    ]
    tft = pd.read_csv(EXP17, usecols=lambda c: c in cols_17)
    tft["target_timestamp"] = pd.to_datetime(tft["target_timestamp"])
    tft = tft[tft["horizon"] == 24].copy()
    tft = tft.rename(columns={"forecast_origin": "forecast_origin_17", "season": "season_17"})

    merged = nine.merge(
        tft,
        on=["node", "target_timestamp", "horizon", "actual_price"],
        how="inner",
        validate="one_to_one",
    )
    if merged.empty:
        raise RuntimeError("No overlapping horizon-24 rows between Experiment 9C and Experiment 17.")

    merged["date"] = merged["target_timestamp"].dt.date.astype(str)
    merged["month"] = merged["target_timestamp"].dt.month.astype(int)
    merged["trading_period"] = trading_period(merged["target_timestamp"])
    return merged


def select_days(merged: pd.DataFrame) -> list[str]:
    prev = pd.read_csv(PREVIOUS, usecols=["selected_date"])
    previous_dates = set(prev["selected_date"].astype(str).unique())

    complete = (
        merged.groupby(["month", "date", "node"])["trading_period"]
        .nunique()
        .reset_index(name="tp_count")
    )
    full_node_days = complete[complete["tp_count"] == 48]
    full_days = (
        full_node_days.groupby(["month", "date"])["node"]
        .nunique()
        .reset_index(name="node_count")
    )
    full_days = full_days[(full_days["node_count"] == 3) & (~full_days["date"].isin(previous_dates))]

    daily = (
        merged.merge(full_days[["month", "date"]], on=["month", "date"], how="inner")
        .groupby(["month", "date"], as_index=False)["actual_price"]
        .mean()
        .rename(columns={"actual_price": "daily_avg_actual_price"})
    )

    selected: list[str] = []
    for month, grp in daily.groupby("month"):
        monthly_median = grp["daily_avg_actual_price"].median()
        choice = grp.assign(distance=(grp["daily_avg_actual_price"] - monthly_median).abs()).sort_values(
            ["distance", "date"]
        )
        if choice.empty:
            raise RuntimeError(f"No complete alternative day available for month {month}.")
        selected.append(str(choice.iloc[0]["date"]))

    if len(selected) != 12:
        raise RuntimeError(f"Expected 12 selected dates, got {len(selected)}: {selected}")
    return selected


def build_view(merged: pd.DataFrame, selected_dates: list[str]) -> pd.DataFrame:
    out = merged[merged["date"].isin(selected_dates)].copy()
    out["selected_date"] = out["date"]
    out["prediction_error_9c"] = out["actual_price"] - out["p50_9c_prediction"]
    out["abs_prediction_error_9c"] = out["prediction_error_9c"].abs()
    out["prediction_error_17"] = out["actual_price"] - out["p50_tft17_prediction"]
    out["abs_prediction_error_17"] = out["prediction_error_17"].abs()
    out["absolute_error_improvement_17_vs_9c"] = out["abs_prediction_error_9c"] - out["abs_prediction_error_17"]
    out["actual_inside_9c_calibrated_interval"] = (
        (out["actual_price"] >= out["p10_9c_calibrated"]) & (out["actual_price"] <= out["p90_9c_calibrated"])
    ).astype(int)
    out["actual_inside_17_calibrated_interval"] = (
        (out["actual_price"] >= out["p10_tft17_calibrated"])
        & (out["actual_price"] <= out["p90_tft17_calibrated"])
    ).astype(int)
    columns = [
        "month",
        "selected_date",
        "node",
        "trading_period",
        "target_timestamp",
        "actual_price",
        "p10_9c_prediction",
        "p50_9c_prediction",
        "p90_9c_prediction",
        "p10_9c_calibrated",
        "p90_9c_calibrated",
        "p10_tft17_prediction",
        "p50_tft17_prediction",
        "p90_tft17_prediction",
        "p10_tft17_calibrated",
        "p90_tft17_calibrated",
        "prediction_error_9c",
        "abs_prediction_error_9c",
        "prediction_error_17",
        "abs_prediction_error_17",
        "absolute_error_improvement_17_vs_9c",
        "actual_inside_9c_calibrated_interval",
        "actual_inside_17_calibrated_interval",
        "forecast_origin_9c",
        "forecast_origin_17",
        "horizon",
        "season",
        "is_autumn",
    ]
    return out[columns].sort_values(["month", "selected_date", "node", "trading_period"]).reset_index(drop=True)


def build_summary(view: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (month, date, node), grp in view.groupby(["month", "selected_date", "node"]):
        rows.append(
            {
                "month": int(month),
                "selected_date": date,
                "node": node,
                "rows": int(len(grp)),
                "avg_actual_price": float(grp["actual_price"].mean()),
                "max_actual_price": float(grp["actual_price"].max()),
                "avg_p50_9c": float(grp["p50_9c_prediction"].mean()),
                "avg_p50_17": float(grp["p50_tft17_prediction"].mean()),
                "MAE_9C": float(grp["abs_prediction_error_9c"].mean()),
                "MAE_17": float(grp["abs_prediction_error_17"].mean()),
                "RMSE_9C": rmse(grp["prediction_error_9c"]),
                "RMSE_17": rmse(grp["prediction_error_17"]),
                "MAE_improvement_17_vs_9c": float(
                    grp["abs_prediction_error_9c"].mean() - grp["abs_prediction_error_17"].mean()
                ),
                "coverage_9c_calibrated": float(grp["actual_inside_9c_calibrated_interval"].mean()),
                "coverage_17_calibrated": float(grp["actual_inside_17_calibrated_interval"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(["month", "node"]).reset_index(drop=True)


def plot_days(view: pd.DataFrame) -> list[str]:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    for (date, node), grp in view.groupby(["selected_date", "node"]):
        grp = grp.sort_values("trading_period")
        fig, ax = plt.subplots(figsize=(11, 5.5), dpi=150)
        ax.plot(grp["trading_period"], grp["actual_price"], label="Actual", color="#111827", linewidth=2.0)
        ax.plot(grp["trading_period"], grp["p50_9c_prediction"], label="9C P50", color="#2563eb", linewidth=1.8)
        ax.plot(
            grp["trading_period"],
            grp["p50_tft17_prediction"],
            label="Experiment 17 P50",
            color="#dc2626",
            linewidth=1.8,
        )
        ax.set_title(f"9C vs Experiment 17 P50 - {node} - {date}")
        ax.set_xlabel("Trading period")
        ax.set_ylabel("Price ($/MWh)")
        ax.set_xlim(1, 48)
        ax.grid(True, color="#e5e7eb", linewidth=0.8)
        ax.legend(loc="best")
        fig.tight_layout()
        path = PLOT_DIR / f"price_plot_9c_vs_17_{date}_{node}.png"
        fig.savefig(path)
        plt.close(fig)
        files.append(str(path))
    return files


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    merged = load_sources()
    selected_dates = select_days(merged)
    view = build_view(merged, selected_dates)
    summary = build_summary(view)
    plot_files = plot_days(view)

    view_path = OUT_DIR / "monthly_day_inspection_2025_9c_vs_17.csv"
    summary_path = OUT_DIR / "monthly_day_inspection_2025_9c_vs_17_summary.csv"
    validation_path = OUT_DIR / "monthly_day_inspection_2025_9c_vs_17_validation.json"

    view.to_csv(view_path, index=False)
    summary.to_csv(summary_path, index=False)

    completeness = (
        view.groupby(["month", "selected_date", "node"])["trading_period"]
        .nunique()
        .reset_index(name="trading_period_count")
    )
    validation = {
        "source_files": {
            "experiment_9c": str(EXP9C),
            "experiment_17": str(EXP17),
            "previous_inspection_excluded_dates": str(PREVIOUS),
        },
        "output_files": {
            "view": str(view_path),
            "summary": str(summary_path),
            "plots_dir": str(PLOT_DIR),
        },
        "selected_dates": selected_dates,
        "previous_dates_excluded": sorted(pd.read_csv(PREVIOUS, usecols=["selected_date"])["selected_date"].astype(str).unique()),
        "rows": int(len(view)),
        "months_represented": sorted(int(x) for x in view["month"].unique()),
        "nodes_represented": sorted(view["node"].unique()),
        "plot_count": len(plot_files),
        "expected_plot_count": 36,
        "all_groups_have_48_trading_periods": bool((completeness["trading_period_count"] == 48).all()),
        "incomplete_groups": completeness[completeness["trading_period_count"] != 48].to_dict(orient="records"),
        "overall": {
            "MAE_9C": float(view["abs_prediction_error_9c"].mean()),
            "MAE_17": float(view["abs_prediction_error_17"].mean()),
            "RMSE_9C": rmse(view["prediction_error_9c"]),
            "RMSE_17": rmse(view["prediction_error_17"]),
            "coverage_9c_calibrated": float(view["actual_inside_9c_calibrated_interval"].mean()),
            "coverage_17_calibrated": float(view["actual_inside_17_calibrated_interval"].mean()),
        },
    }
    validation_path.write_text(json.dumps(validation, indent=2))

    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
