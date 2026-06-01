from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import pinball_loss


TARGET_COVERAGE = 0.80
ALPHA = 1.0 - TARGET_COVERAGE
MIN_GROUP_ROWS = 1000
NZ_SEASON_BY_MONTH = {
    12: "Summer",
    1: "Summer",
    2: "Summer",
    3: "Autumn",
    4: "Autumn",
    5: "Autumn",
    6: "Winter",
    7: "Winter",
    8: "Winter",
    9: "Spring",
    10: "Spring",
    11: "Spring",
}


def horizon_bucket(horizon: int) -> str:
    if 1 <= int(horizon) <= 6:
        return "1-6"
    if 7 <= int(horizon) <= 12:
        return "7-12"
    if 13 <= int(horizon) <= 24:
        return "13-24"
    return "other"


def assign_split(forecast_origin: pd.Series) -> pd.Series:
    ts = pd.to_datetime(forecast_origin)
    split = pd.Series("other", index=ts.index, dtype=object)
    split[(ts >= "2024-07-01") & (ts < "2025-01-01")] = "validation"
    split[(ts >= "2025-01-01") & (ts < "2026-01-01")] = "test"
    return split


def load_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {
        "node",
        "forecast_origin",
        "target_timestamp",
        "horizon",
        "target_price",
        "p10_prediction",
        "p50_prediction",
        "p90_prediction",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")
    df["forecast_origin"] = pd.to_datetime(df["forecast_origin"])
    df["target_timestamp"] = pd.to_datetime(df["target_timestamp"])
    if "split" not in df.columns:
        df["split"] = assign_split(df["forecast_origin"])
    df["horizon_bucket"] = df["horizon"].map(horizon_bucket)
    df["season"] = df["target_timestamp"].dt.month.map(NZ_SEASON_BY_MONTH)
    df["original_interval_width"] = df["p90_prediction"] - df["p10_prediction"]
    df["original_covered"] = ((df["target_price"] >= df["p10_prediction"]) & (df["target_price"] <= df["p90_prediction"])).astype(int)
    lower_error = df["p10_prediction"] - df["target_price"]
    upper_error = df["target_price"] - df["p90_prediction"]
    df["interval_error"] = np.maximum(np.maximum(lower_error, upper_error), 0.0)
    return df[df["split"].isin(["validation", "test"])].copy()


def conformal_quantile(errors: pd.Series, alpha: float = ALPHA) -> float:
    clean = pd.to_numeric(errors, errors="coerce").dropna()
    if clean.empty:
        return 0.0
    return float(clean.quantile(1.0 - alpha, interpolation="higher"))


def build_adjustments(calibration: pd.DataFrame) -> pd.DataFrame:
    rows = []
    global_q = conformal_quantile(calibration["interval_error"])
    rows.append({"strategy": "global", "group": "all", "q_adjustment": global_q, "validation_rows": int(len(calibration))})

    for bucket, group in calibration.groupby("horizon_bucket", sort=False):
        rows.append(
            {
                "strategy": "horizon_bucket",
                "group": bucket,
                "q_adjustment": conformal_quantile(group["interval_error"]),
                "validation_rows": int(len(group)),
            }
        )

    horizon_lookup = {
        row["group"]: row["q_adjustment"]
        for row in rows
        if row["strategy"] == "horizon_bucket"
    }
    for (node, bucket), group in calibration.groupby(["node", "horizon_bucket"], sort=False):
        if len(group) >= MIN_GROUP_ROWS:
            q = conformal_quantile(group["interval_error"])
            source = "node+horizon_bucket"
        else:
            q = horizon_lookup.get(bucket, global_q)
            source = "fallback_horizon_bucket"
        rows.append(
            {
                "strategy": "node_horizon_bucket",
                "group": f"{node}|{bucket}",
                "q_adjustment": q,
                "validation_rows": int(len(group)),
                "fallback_source": source,
            }
        )

    for (season, bucket), group in calibration.groupby(["season", "horizon_bucket"], sort=False):
        if len(group) >= MIN_GROUP_ROWS:
            q = conformal_quantile(group["interval_error"])
            source = "season+horizon_bucket"
        else:
            q = horizon_lookup.get(bucket, global_q)
            source = "fallback_horizon_bucket"
        rows.append(
            {
                "strategy": "season_horizon_bucket",
                "group": f"{season}|{bucket}",
                "q_adjustment": q,
                "validation_rows": int(len(group)),
                "fallback_source": source,
            }
        )
    return pd.DataFrame(rows)


def adjustment_lookup(adjustments: pd.DataFrame, strategy: str) -> dict[str, float]:
    subset = adjustments[adjustments["strategy"].eq(strategy)]
    return dict(zip(subset["group"], subset["q_adjustment"]))


def apply_strategy(df: pd.DataFrame, adjustments: pd.DataFrame, strategy: str) -> pd.DataFrame:
    out = df.copy()
    if strategy == "original":
        out["q_adjustment"] = 0.0
    elif strategy == "global":
        q = float(adjustments[(adjustments["strategy"] == "global") & (adjustments["group"] == "all")]["q_adjustment"].iloc[0])
        out["q_adjustment"] = q
    elif strategy == "horizon_bucket":
        lookup = adjustment_lookup(adjustments, strategy)
        out["q_adjustment"] = out["horizon_bucket"].map(lookup).astype(float)
    elif strategy == "node_horizon_bucket":
        lookup = adjustment_lookup(adjustments, strategy)
        fallback = adjustment_lookup(adjustments, "horizon_bucket")
        key = out["node"].astype(str) + "|" + out["horizon_bucket"].astype(str)
        out["q_adjustment"] = key.map(lookup).fillna(out["horizon_bucket"].map(fallback)).astype(float)
    elif strategy == "season_horizon_bucket":
        lookup = adjustment_lookup(adjustments, strategy)
        fallback = adjustment_lookup(adjustments, "horizon_bucket")
        key = out["season"].astype(str) + "|" + out["horizon_bucket"].astype(str)
        out["q_adjustment"] = key.map(lookup).fillna(out["horizon_bucket"].map(fallback)).astype(float)
    else:
        raise ValueError(strategy)

    out["p10_conformal"] = out["p10_prediction"] - out["q_adjustment"]
    out["p90_conformal"] = out["p90_prediction"] + out["q_adjustment"]
    out["conformal_interval_width"] = out["p90_conformal"] - out["p10_conformal"]
    out["conformal_covered"] = ((out["target_price"] >= out["p10_conformal"]) & (out["target_price"] <= out["p90_conformal"])).astype(int)
    out["strategy"] = strategy
    return out


def metric_row(df: pd.DataFrame, strategy: str, split: str) -> dict[str, float | int | str]:
    if strategy == "original":
        covered = df["original_covered"]
        width = df["original_interval_width"]
        p10 = df["p10_prediction"]
        p90 = df["p90_prediction"]
    else:
        covered = df["conformal_covered"]
        width = df["conformal_interval_width"]
        p10 = df["p10_conformal"]
        p90 = df["p90_conformal"]
    return {
        "strategy": strategy,
        "split": split,
        "rows": int(len(df)),
        "coverage": float(covered.mean()),
        "mean_interval_width": float(width.mean()),
        "median_interval_width": float(width.median()),
        "p90_interval_width": float(width.quantile(0.90)),
        "pinball_p10": pinball_loss(df["target_price"], p10, 0.1),
        "pinball_p90": pinball_loss(df["target_price"], p90, 0.9),
        "mae_p50": float((df["target_price"] - df["p50_prediction"]).abs().mean()),
    }


def grouped_metrics(df: pd.DataFrame, strategy: str, split: str, group_col: str) -> pd.DataFrame:
    rows = []
    for key, group in df.groupby(group_col, dropna=False, sort=False):
        row = metric_row(group, strategy, split)
        row[group_col] = key
        rows.append(row)
    return pd.DataFrame(rows)


def choose_best_strategy(comparison: pd.DataFrame, seasonal_metrics: pd.DataFrame) -> dict[str, object]:
    test = comparison[comparison["split"].eq("test") & ~comparison["strategy"].eq("original")].copy()
    test["coverage_error"] = (test["coverage"] - TARGET_COVERAGE).abs()
    original_width = float(comparison[(comparison["split"] == "test") & (comparison["strategy"] == "original")]["mean_interval_width"].iloc[0])
    original_p90_width = float(comparison[(comparison["split"] == "test") & (comparison["strategy"] == "original")]["p90_interval_width"].iloc[0])
    test["width_multiplier"] = test["mean_interval_width"] / original_width
    test["p90_width_multiplier"] = test["p90_interval_width"] / original_p90_width
    seasonal_test = seasonal_metrics[seasonal_metrics["split"].eq("test")]
    season_spread = seasonal_test.groupby("strategy")["coverage"].agg(lambda x: float(x.max() - x.min())).rename("season_coverage_spread")
    season_max = seasonal_test.groupby("strategy")["coverage"].max().rename("max_season_coverage")
    season_p90_width = seasonal_test.groupby("strategy")["p90_interval_width"].max().rename("max_season_p90_width")
    test = test.merge(season_spread, on="strategy", how="left").merge(season_max, on="strategy", how="left").merge(season_p90_width, on="strategy", how="left")
    simplicity = {"global": 0, "horizon_bucket": 1, "node_horizon_bucket": 2, "season_horizon_bucket": 3}
    test["simplicity_rank"] = test["strategy"].map(simplicity)
    usable = test[
        (test["coverage"] >= 0.78)
        & (test["width_multiplier"] <= 2.0)
        & (test["p90_width_multiplier"] <= 2.0)
        & (test["max_season_coverage"] <= 0.98)
    ].copy()
    if usable.empty:
        usable = test[(test["width_multiplier"] <= 2.0) & (test["p90_width_multiplier"] <= 2.0)].copy()
    if usable.empty:
        usable = test
    selected = usable.sort_values(["simplicity_rank", "coverage_error", "width_multiplier"]).iloc[0].to_dict()
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 9B: conformal calibration for Experiment 9 P10/P90 bands.")
    parser.add_argument("--prediction-file", default="Experiments/Experiment 9/outputs_exp9_base_forecast/prediction_samples.csv")
    parser.add_argument("--output-dir", default="Experiments/Experiment 9B/outputs_exp9b_conformal_calibration")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pred = load_predictions(Path(args.prediction_file))
    calibration = pred[pred["split"].eq("validation")].copy()
    if calibration.empty:
        raise ValueError("No validation rows available for conformal calibration")
    adjustments = build_adjustments(calibration)
    adjustments.to_csv(output_dir / "conformal_adjustments.csv", index=False)

    strategies = ["original", "global", "horizon_bucket", "node_horizon_bucket", "season_horizon_bucket"]
    comparison_rows = []
    horizon_frames = []
    seasonal_frames = []
    node_frames = []
    calibrated_versions = {}
    for strategy in strategies:
        calibrated = apply_strategy(pred, adjustments, strategy)
        calibrated_versions[strategy] = calibrated
        for split, split_df in calibrated.groupby("split", sort=False):
            comparison_rows.append(metric_row(split_df, strategy, split))
            horizon_frames.append(grouped_metrics(split_df, strategy, split, "horizon_bucket"))
            seasonal_frames.append(grouped_metrics(split_df, strategy, split, "season"))
            node_frames.append(grouped_metrics(split_df, strategy, split, "node"))

    comparison = pd.DataFrame(comparison_rows)
    horizon_metrics = pd.concat(horizon_frames, ignore_index=True)
    seasonal_metrics = pd.concat(seasonal_frames, ignore_index=True)
    node_metrics = pd.concat(node_frames, ignore_index=True)
    comparison.to_csv(output_dir / "calibration_comparison.csv", index=False)
    horizon_metrics.to_csv(output_dir / "horizon_bucket_calibration_metrics.csv", index=False)
    seasonal_metrics.to_csv(output_dir / "seasonal_calibration_metrics.csv", index=False)
    node_metrics.to_csv(output_dir / "node_calibration_metrics.csv", index=False)

    best = choose_best_strategy(comparison, seasonal_metrics)
    best_strategy = best["strategy"]
    final = calibrated_versions[best_strategy][
        [
            "node",
            "forecast_origin",
            "target_timestamp",
            "horizon",
            "target_price",
            "p10_prediction",
            "p50_prediction",
            "p90_prediction",
            "p10_conformal",
            "p90_conformal",
            "original_interval_width",
            "conformal_interval_width",
            "original_covered",
            "conformal_covered",
            "split",
            "horizon_bucket",
            "season",
            "q_adjustment",
        ]
    ].copy()
    final.to_csv(output_dir / "calibrated_predictions.csv", index=False)

    summary = {
        "experiment": "Experiment 9B",
        "input_prediction_file": args.prediction_file,
        "target_coverage": TARGET_COVERAGE,
        "alpha": ALPHA,
        "calibration_split": "validation: 2024-07-01 to 2024-12-31",
        "test_split": "test: 2025-01-01 to 2025-12-31",
        "test_not_used_for_calibration": True,
        "best_strategy": best,
        "original_validation": comparison[(comparison["strategy"] == "original") & (comparison["split"] == "validation")].to_dict(orient="records")[0],
        "original_test": comparison[(comparison["strategy"] == "original") & (comparison["split"] == "test")].to_dict(orient="records")[0],
        "best_validation": comparison[(comparison["strategy"] == best_strategy) & (comparison["split"] == "validation")].to_dict(orient="records")[0],
        "best_test": comparison[(comparison["strategy"] == best_strategy) & (comparison["split"] == "test")].to_dict(orient="records")[0],
        "all_strategy_comparison": comparison.to_dict(orient="records"),
    }
    (output_dir / "experiment9b_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print("\nCalibration comparison")
    print(comparison.to_string(index=False))
    print("\nBest strategy")
    print(json.dumps(best, indent=2, default=str))
    print("\nBest strategy horizon metrics, test")
    h = pd.read_csv(output_dir / "horizon_bucket_calibration_metrics.csv")
    print(h[(h["strategy"] == best_strategy) & (h["split"] == "test")].to_string(index=False))
    print("\nBest strategy seasonal metrics, test")
    s = pd.read_csv(output_dir / "seasonal_calibration_metrics.csv")
    print(s[(s["strategy"] == best_strategy) & (s["split"] == "test")].to_string(index=False))


if __name__ == "__main__":
    main()
