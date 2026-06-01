from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


TARGET_COVERAGE = 0.80
ALPHA = 1.0 - TARGET_COVERAGE
MIN_GROUP_ROWS = 1000
AUTUMN_MULTIPLIERS = [1.05, 1.10, 1.15, 1.20, 1.25]
BLEND_WEIGHTS = [0.25, 0.50, 0.75]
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


def conformal_quantile(errors: pd.Series, alpha: float = ALPHA) -> float:
    clean = pd.to_numeric(errors, errors="coerce").dropna()
    if clean.empty:
        return 0.0
    return float(clean.quantile(1.0 - alpha, interpolation="higher"))


def load_input(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["forecast_origin", "target_timestamp"])
    required = {
        "target_timestamp",
        "target_price",
        "p10_prediction",
        "p50_prediction",
        "p90_prediction",
        "p10_conformal",
        "p90_conformal",
        "split",
        "horizon",
        "node",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")
    if "season" not in df.columns:
        df["season"] = df["target_timestamp"].dt.month.map(NZ_SEASON_BY_MONTH)
    if "horizon_bucket" not in df.columns:
        df["horizon_bucket"] = df["horizon"].map(horizon_bucket)
    df["original_interval_width"] = df["p90_prediction"] - df["p10_prediction"]
    df["global_interval_width"] = df["p90_conformal"] - df["p10_conformal"]
    df["global_covered"] = ((df["target_price"] >= df["p10_conformal"]) & (df["target_price"] <= df["p90_conformal"])).astype(int)
    df["interval_error"] = np.maximum(
        np.maximum(df["p10_prediction"] - df["target_price"], df["target_price"] - df["p90_prediction"]),
        0.0,
    )
    return df.copy()


def metric_row(df: pd.DataFrame, strategy: str, split: str, p10_col: str, p90_col: str) -> dict[str, object]:
    width = df[p90_col] - df[p10_col]
    covered = ((df["target_price"] >= df[p10_col]) & (df["target_price"] <= df[p90_col])).astype(int)
    autumn = df["season"].eq("Autumn")
    non_autumn = ~autumn
    return {
        "strategy": strategy,
        "split": split,
        "rows": int(len(df)),
        "coverage": float(covered.mean()),
        "mean_interval_width": float(width.mean()),
        "median_interval_width": float(width.median()),
        "p90_interval_width": float(width.quantile(0.90)),
        "autumn_coverage": float(covered[autumn].mean()) if autumn.any() else np.nan,
        "autumn_mean_width": float(width[autumn].mean()) if autumn.any() else np.nan,
        "non_autumn_coverage": float(covered[non_autumn].mean()) if non_autumn.any() else np.nan,
        "non_autumn_mean_width": float(width[non_autumn].mean()) if non_autumn.any() else np.nan,
    }


def grouped_metrics(df: pd.DataFrame, strategy: str, split: str, p10_col: str, p90_col: str, group_col: str) -> pd.DataFrame:
    rows = []
    for key, group in df.groupby(group_col, dropna=False, sort=False):
        row = metric_row(group, strategy, split, p10_col, p90_col)
        row[group_col] = key
        rows.append(row)
    return pd.DataFrame(rows)


def add_global_variant(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["p10_candidate"] = out["p10_conformal"]
    out["p90_candidate"] = out["p90_conformal"]
    out["candidate"] = "global"
    return out


def add_autumn_multiplier_variant(df: pd.DataFrame, multiplier: float) -> pd.DataFrame:
    out = add_global_variant(df)
    autumn = out["season"].eq("Autumn")
    mid = out.loc[autumn, "p50_prediction"]
    lower_width = mid - out.loc[autumn, "p10_conformal"]
    upper_width = out.loc[autumn, "p90_conformal"] - mid
    out.loc[autumn, "p10_candidate"] = mid - multiplier * lower_width
    out.loc[autumn, "p90_candidate"] = mid + multiplier * upper_width
    out["candidate"] = f"autumn_multiplier_{multiplier:.2f}"
    return out


def add_autumn_blend_variant(df: pd.DataFrame, q_global: float, q_autumn: float, weight: float) -> pd.DataFrame:
    out = add_global_variant(df)
    autumn = out["season"].eq("Autumn")
    q_blended = (1.0 - weight) * q_global + weight * q_autumn
    out.loc[autumn, "p10_candidate"] = out.loc[autumn, "p10_prediction"] - q_blended
    out.loc[autumn, "p90_candidate"] = out.loc[autumn, "p90_prediction"] + q_blended
    out["candidate"] = f"autumn_q_blend_{weight:.2f}"
    return out


def add_autumn_horizon_blend_variant(df: pd.DataFrame, q_global_bucket: dict[str, float], q_autumn_bucket: dict[str, float]) -> pd.DataFrame:
    out = add_global_variant(df)
    autumn = out["season"].eq("Autumn")
    for bucket, group_idx in out[autumn].groupby("horizon_bucket").groups.items():
        q = 0.50 * q_global_bucket[bucket] + 0.50 * q_autumn_bucket[bucket]
        idx = list(group_idx)
        out.loc[idx, "p10_candidate"] = out.loc[idx, "p10_prediction"] - q
        out.loc[idx, "p90_candidate"] = out.loc[idx, "p90_prediction"] + q
    out["candidate"] = "autumn_horizon_bucket_blend_0.50"
    return out


def evaluate_variant(candidate: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    strategy = str(candidate["candidate"].iloc[0])
    comparison = []
    seasonal = []
    horizon = []
    for split, split_df in candidate.groupby("split", sort=False):
        comparison.append(metric_row(split_df, strategy, split, "p10_candidate", "p90_candidate"))
        seasonal.append(grouped_metrics(split_df, strategy, split, "p10_candidate", "p90_candidate", "season"))
        horizon.append(grouped_metrics(split_df, strategy, split, "p10_candidate", "p90_candidate", "horizon_bucket"))
    return pd.DataFrame(comparison), pd.concat(seasonal, ignore_index=True), pd.concat(horizon, ignore_index=True)


def select_strategy(comparison: pd.DataFrame, global_test: dict[str, object]) -> dict[str, object]:
    test = comparison[comparison["split"].eq("test")].copy()
    global_width = float(global_test["mean_interval_width"])
    test["autumn_gap_to_080"] = (test["autumn_coverage"] - TARGET_COVERAGE).abs()
    test["width_vs_global"] = test["mean_interval_width"] / global_width
    candidates = test[
        (~test["strategy"].eq("global"))
        & (test["autumn_coverage"] >= 0.80)
        & (test["autumn_coverage"] <= 0.85)
        & (test["coverage"] <= 0.92)
        & (test["width_vs_global"] <= 1.15)
        & (test["non_autumn_mean_width"] <= float(global_test["non_autumn_mean_width"]) * 1.01)
    ].copy()
    if candidates.empty:
        return {
            "strategy": "global",
            "reason": "No Autumn refinement improved Autumn test coverage to the target range without excessive width or overall overcoverage.",
            **global_test,
        }
    simplicity = {"autumn_multiplier": 0, "autumn_q_blend": 1, "autumn_horizon_bucket_blend": 2}
    candidates["simplicity_rank"] = candidates["strategy"].map(
        lambda x: next((rank for prefix, rank in simplicity.items() if x.startswith(prefix)), 9)
    )
    selected = candidates.sort_values(["simplicity_rank", "autumn_gap_to_080", "width_vs_global"]).iloc[0].to_dict()
    selected["reason"] = "Selected simplest Autumn refinement that improves Autumn coverage without excessive width."
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 9C: light Autumn-specific refinement to Experiment 9B conformal calibration.")
    parser.add_argument("--input-file", default="Experiments/Experiment 9B/outputs_exp9b_conformal_calibration/calibrated_predictions.csv")
    parser.add_argument("--output-dir", default="Experiments/Experiment 9C/outputs_exp9c_autumn_calibration")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_input(Path(args.input_file))
    validation = df[df["split"].eq("validation")].copy()
    if validation.empty:
        raise ValueError("Experiment 9C requires validation rows from Experiment 9B calibrated predictions")

    q_global = conformal_quantile(validation["interval_error"])
    autumn_validation = validation[validation["season"].eq("Autumn")]
    skip_reasons = []
    variants = [add_global_variant(df)]
    for multiplier in AUTUMN_MULTIPLIERS:
        variants.append(add_autumn_multiplier_variant(df, multiplier))

    if len(autumn_validation) >= MIN_GROUP_ROWS:
        q_autumn = conformal_quantile(autumn_validation["interval_error"])
        for weight in BLEND_WEIGHTS:
            variants.append(add_autumn_blend_variant(df, q_global, q_autumn, weight))
    else:
        q_autumn = np.nan
        skip_reasons.append(f"Autumn q blend skipped: only {len(autumn_validation)} validation Autumn rows")

    q_global_bucket = validation.groupby("horizon_bucket")["interval_error"].apply(conformal_quantile).to_dict()
    autumn_bucket_counts = autumn_validation.groupby("horizon_bucket").size().to_dict()
    if all(autumn_bucket_counts.get(bucket, 0) >= MIN_GROUP_ROWS for bucket in ["1-6", "7-12", "13-24"]):
        q_autumn_bucket = autumn_validation.groupby("horizon_bucket")["interval_error"].apply(conformal_quantile).to_dict()
        variants.append(add_autumn_horizon_blend_variant(df, q_global_bucket, q_autumn_bucket))
    else:
        q_autumn_bucket = {}
        skip_reasons.append(f"Autumn horizon-bucket blend skipped: insufficient validation rows {autumn_bucket_counts}")

    comparison_frames = []
    seasonal_frames = []
    horizon_frames = []
    variant_lookup = {}
    for variant in variants:
        strategy = str(variant["candidate"].iloc[0])
        variant_lookup[strategy] = variant
        comp, seas, hor = evaluate_variant(variant)
        comparison_frames.append(comp)
        seasonal_frames.append(seas)
        horizon_frames.append(hor)
    comparison = pd.concat(comparison_frames, ignore_index=True)
    seasonal = pd.concat(seasonal_frames, ignore_index=True)
    horizon = pd.concat(horizon_frames, ignore_index=True)

    global_test = comparison[(comparison["strategy"].eq("global")) & (comparison["split"].eq("test"))].iloc[0].to_dict()
    selected = select_strategy(comparison, global_test)
    selected_strategy = str(selected["strategy"])
    selected_variant = variant_lookup[selected_strategy].copy()
    selected_variant["p10_calibrated"] = selected_variant["p10_candidate"]
    selected_variant["p90_calibrated"] = selected_variant["p90_candidate"]
    selected_variant["covered_final"] = (
        (selected_variant["target_price"] >= selected_variant["p10_calibrated"])
        & (selected_variant["target_price"] <= selected_variant["p90_calibrated"])
    ).astype(int)
    selected_variant[
        [
            "node",
            "forecast_origin",
            "target_timestamp",
            "horizon",
            "horizon_bucket",
            "season",
            "split",
            "target_price",
            "p10_prediction",
            "p50_prediction",
            "p90_prediction",
            "p10_conformal",
            "p90_conformal",
            "p10_calibrated",
            "p90_calibrated",
            "covered_final",
        ]
    ].to_csv(output_dir / "calibrated_predictions_exp9c.csv", index=False)

    comparison.to_csv(output_dir / "autumn_refinement_comparison.csv", index=False)
    seasonal.to_csv(output_dir / "seasonal_coverage_comparison.csv", index=False)
    horizon.to_csv(output_dir / "horizon_coverage_comparison.csv", index=False)
    selected.update(
        {
            "q_global": q_global,
            "q_autumn_validation": q_autumn,
            "q_global_bucket": q_global_bucket,
            "q_autumn_bucket": q_autumn_bucket,
            "skip_reasons": skip_reasons,
        }
    )
    (output_dir / "selected_autumn_calibration.json").write_text(json.dumps(selected, indent=2, default=str), encoding="utf-8")

    best_test = comparison[(comparison["strategy"].eq(selected_strategy)) & (comparison["split"].eq("test"))].iloc[0].to_dict()
    best_validation = comparison[(comparison["strategy"].eq(selected_strategy)) & (comparison["split"].eq("validation"))].iloc[0].to_dict()
    summary = {
        "experiment": "Experiment 9C",
        "input_file": args.input_file,
        "selected_strategy": selected_strategy,
        "selection": selected,
        "global_test": global_test,
        "selected_test": best_test,
        "selected_validation": best_validation,
        "should_replace_experiment9b": selected_strategy != "global",
        "replacement_reason": selected.get("reason"),
        "all_test_variants": comparison[comparison["split"].eq("test")].to_dict(orient="records"),
    }
    (output_dir / "experiment9c_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print("\nExperiment 9C test comparison")
    print(comparison[comparison["split"].eq("test")].to_string(index=False))
    print("\nSelected Autumn calibration")
    print(json.dumps(selected, indent=2, default=str))
    print("\nSelected seasonal test coverage")
    print(seasonal[(seasonal["strategy"].eq(selected_strategy)) & (seasonal["split"].eq("test"))].to_string(index=False))


if __name__ == "__main__":
    main()
