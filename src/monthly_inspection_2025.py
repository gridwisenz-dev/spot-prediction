from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


RISK_ORDER = {"Low": 0, "Medium": 1, "High": 2, "Extreme": 3}


def trading_period(ts: pd.Series) -> pd.Series:
    return ((ts.dt.hour * 60 + ts.dt.minute) // 30 + 1).astype(int)


def load_selected_threshold(path: Path) -> float:
    if not path.exists():
        return 0.35
    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        return float(data["p95"]["threshold"])
    except Exception:
        return 0.35


def choose_day(month_df: pd.DataFrame) -> pd.Timestamp:
    daily = (
        month_df.groupby("selected_date")
        .agg(
            avg_actual_price=("actual_price", "mean"),
            p95_spikes=("actual_extreme_p95_flag", "sum"),
            gt300_spikes=("actual_extreme_300_flag", "sum"),
        )
        .reset_index()
    )
    high_event_days = daily[(daily["p95_spikes"] > 0) | (daily["gt300_spikes"] > 0)]
    if not high_event_days.empty:
        return pd.Timestamp(high_event_days.sort_values(["p95_spikes", "gt300_spikes", "avg_actual_price"], ascending=False).iloc[0]["selected_date"])
    monthly_median = float(daily["avg_actual_price"].median())
    daily["distance_to_monthly_median"] = (daily["avg_actual_price"] - monthly_median).abs()
    return pd.Timestamp(daily.sort_values(["distance_to_monthly_median", "selected_date"]).iloc[0]["selected_date"])


def highest_risk_label(labels: pd.Series) -> str:
    clean = labels.dropna().astype(str)
    if clean.empty:
        return ""
    return max(clean, key=lambda label: RISK_ORDER.get(label, -1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Create monthly representative-day inspection CSVs for 2025.")
    parser.add_argument("--base-predictions", default="Experiments/Experiment 9C/outputs_exp9c_autumn_calibration/calibrated_predictions_exp9c.csv")
    parser.add_argument("--risk-predictions", default="Experiments/Experiment 9A/outputs_exp9a_risk_model/risk_predictions.csv")
    parser.add_argument("--selected-thresholds", default="Experiments/Experiment 9A/outputs_exp9a_risk_model/selected_thresholds.json")
    parser.add_argument("--output-dir", default="Experiments/Inspection")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_threshold = load_selected_threshold(Path(args.selected_thresholds))

    base = pd.read_csv(args.base_predictions, parse_dates=["forecast_origin", "target_timestamp"])
    risk = pd.read_csv(args.risk_predictions, parse_dates=["forecast_origin", "target_timestamp"])
    base = base[base["split"].eq("test") & base["target_timestamp"].dt.year.eq(2025)].copy()
    risk = risk[risk["split"].eq("test") & risk["target_timestamp"].dt.year.eq(2025)].copy()

    base_h24 = base[base["horizon"].eq(24)].copy()
    risk_h24 = risk[risk["horizon"].eq(24)].copy()
    if base_h24.empty:
        base = base.sort_values(["node", "target_timestamp", "horizon", "forecast_origin"])
        base = base.groupby(["node", "target_timestamp"], as_index=False).head(1)
        horizon_selection = "shortest_available_horizon_fallback"
    else:
        base = base_h24
        horizon_selection = "horizon_24"
    if risk_h24.empty:
        risk = risk.sort_values(["node", "target_timestamp", "horizon", "forecast_origin"])
        risk = risk.groupby(["node", "target_timestamp"], as_index=False).head(1)
    else:
        risk = risk_h24

    join_cols = ["node", "forecast_origin", "target_timestamp", "horizon"]
    merged = base.merge(
        risk[
            join_cols
            + [
                "probability_price_gt_p95",
                "probability_price_gt_300",
                "risk_label",
                "actual_extreme_p95_flag",
                "actual_extreme_300_flag",
            ]
        ],
        on=join_cols,
        how="left",
    )
    merged["month"] = merged["target_timestamp"].dt.month
    merged["selected_date"] = merged["target_timestamp"].dt.normalize()
    merged["trading_period"] = trading_period(merged["target_timestamp"])
    merged = merged.rename(columns={"target_price": "actual_price"})

    selected_dates = {}
    for month, group in merged.groupby("month", sort=True):
        selected_dates[int(month)] = choose_day(group)

    inspection = pd.concat(
        [merged[(merged["month"].eq(month)) & (merged["selected_date"].eq(date))] for month, date in selected_dates.items()],
        ignore_index=True,
    )
    inspection["prediction_error"] = inspection["actual_price"] - inspection["p50_prediction"]
    inspection["abs_prediction_error"] = inspection["prediction_error"].abs()
    inspection["actual_inside_original_interval"] = (
        (inspection["actual_price"] >= inspection["p10_prediction"]) & (inspection["actual_price"] <= inspection["p90_prediction"])
    ).astype(int)
    inspection["actual_inside_calibrated_interval"] = (
        (inspection["actual_price"] >= inspection["p10_calibrated"]) & (inspection["actual_price"] <= inspection["p90_calibrated"])
    ).astype(int)
    risk_flag = inspection["probability_price_gt_p95"] >= selected_threshold
    actual_spike = inspection["actual_extreme_p95_flag"].eq(1)
    inspection["spike_detected_flag"] = (actual_spike & risk_flag).astype(int)
    inspection["missed_spike_flag"] = (actual_spike & ~risk_flag).astype(int)
    inspection["false_alarm_flag"] = (~actual_spike & risk_flag).astype(int)

    inspection_out = inspection[
        [
            "month",
            "selected_date",
            "node",
            "trading_period",
            "target_timestamp",
            "actual_price",
            "p10_prediction",
            "p50_prediction",
            "p90_prediction",
            "p10_calibrated",
            "p90_calibrated",
            "probability_price_gt_p95",
            "probability_price_gt_300",
            "risk_label",
            "actual_extreme_p95_flag",
            "actual_extreme_300_flag",
            "prediction_error",
            "abs_prediction_error",
            "actual_inside_original_interval",
            "actual_inside_calibrated_interval",
            "spike_detected_flag",
            "missed_spike_flag",
            "false_alarm_flag",
        ]
    ].sort_values(["month", "node", "trading_period"])
    inspection_out.to_csv(output_dir / "monthly_day_inspection_2025.csv", index=False)

    summary_rows = []
    for (month, selected_date, node), group in inspection_out.groupby(["month", "selected_date", "node"], sort=True):
        summary_rows.append(
            {
                "month": int(month),
                "selected_date": selected_date,
                "node": node,
                "avg_actual_price": float(group["actual_price"].mean()),
                "max_actual_price": float(group["actual_price"].max()),
                "avg_p50_prediction": float(group["p50_prediction"].mean()),
                "MAE": float(group["abs_prediction_error"].mean()),
                "RMSE": float(np.sqrt((group["prediction_error"] ** 2).mean())),
                "calibrated_coverage": float(group["actual_inside_calibrated_interval"].mean()),
                "number_actual_p95_spikes": int(group["actual_extreme_p95_flag"].sum()),
                "number_detected_p95_spikes": int(group["spike_detected_flag"].sum()),
                "number_missed_p95_spikes": int(group["missed_spike_flag"].sum()),
                "number_false_alarms": int(group["false_alarm_flag"].sum()),
                "max_probability_price_gt_p95": float(group["probability_price_gt_p95"].max()),
                "highest_risk_label_seen": highest_risk_label(group["risk_label"]),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "monthly_day_inspection_2025_summary.csv", index=False)

    counts = inspection_out.groupby(["month", "selected_date", "node"]).agg(trading_periods=("trading_period", "nunique")).reset_index()
    missing_months = sorted(set(range(1, 13)) - set(inspection_out["month"].unique()))
    incomplete = counts[counts["trading_periods"] != 48]
    validation = {
        "selected_threshold": selected_threshold,
        "horizon_selection": horizon_selection,
        "months_represented": sorted(inspection_out["month"].unique().tolist()),
        "month_count": int(inspection_out["month"].nunique()),
        "missing_months": missing_months,
        "rows": int(len(inspection_out)),
        "expected_rows_if_complete": 12 * inspection_out["node"].nunique() * 48,
        "incomplete_days": incomplete.to_dict(orient="records"),
        "selected_dates": {str(k): str(v.date()) for k, v in selected_dates.items()},
    }
    (output_dir / "monthly_day_inspection_2025_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")

    print(json.dumps(validation, indent=2))
    print("\nSummary")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
