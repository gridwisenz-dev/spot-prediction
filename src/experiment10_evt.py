from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import genpareto


MIN_EXCEEDANCES = 100
TAIL_QUANTILES = [0.50, 0.75, 0.90, 0.95, 0.99]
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


def load_selected_threshold(path: Path) -> float:
    if not path.exists():
        return 0.35
    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        return float(data["p95"]["threshold"])
    except Exception:
        return 0.35


def source_path(exp9c: Path, exp9b: Path, exp9: Path) -> tuple[Path, str]:
    if exp9c.exists():
        return exp9c, "Experiment 9C"
    if exp9b.exists():
        return exp9b, "Experiment 9B"
    if exp9.exists():
        return exp9, "Experiment 9"
    raise FileNotFoundError("No Experiment 9C, 9B, or 9 base prediction file found")


def standardise_base_predictions(path: Path, source: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["forecast_origin", "target_timestamp"])
    required = {"node", "forecast_origin", "target_timestamp", "horizon", "target_price", "p50_prediction", "p10_prediction", "p90_prediction"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")
    if "p10_calibrated" in df.columns and "p90_calibrated" in df.columns:
        df["p10_calibrated_final"] = df["p10_calibrated"]
        df["p90_calibrated_final"] = df["p90_calibrated"]
    elif "p10_conformal" in df.columns and "p90_conformal" in df.columns:
        df["p10_calibrated_final"] = df["p10_conformal"]
        df["p90_calibrated_final"] = df["p90_conformal"]
    else:
        df["p10_calibrated_final"] = df["p10_prediction"]
        df["p90_calibrated_final"] = df["p90_prediction"]
    if "p10_conformal" not in df.columns:
        df["p10_conformal"] = df["p10_calibrated_final"]
    if "p90_conformal" not in df.columns:
        df["p90_conformal"] = df["p90_calibrated_final"]
    if "split" not in df.columns:
        ts = df["forecast_origin"]
        df["split"] = np.where((ts >= "2024-07-01") & (ts < "2025-01-01"), "validation", np.where((ts >= "2025-01-01") & (ts < "2026-01-01"), "test", "other"))
    if "season" not in df.columns:
        df["season"] = df["target_timestamp"].dt.month.map(NZ_SEASON_BY_MONTH)
    df["is_autumn"] = df["season"].eq("Autumn").astype(int)
    df["calibration_source_used"] = source
    return df


def load_risk_predictions(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, parse_dates=["forecast_origin", "target_timestamp"])
    required = {
        "node",
        "forecast_origin",
        "target_timestamp",
        "horizon",
        "probability_price_gt_p95",
        "probability_price_gt_300",
        "risk_label",
        "actual_extreme_p95_flag",
        "actual_extreme_300_flag",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")
    return df


def threshold_specs(calibration: pd.DataFrame) -> list[tuple[str, float]]:
    prices = calibration["target_price"]
    return [
        ("empirical_p95", float(prices.quantile(0.95))),
        ("fixed_300", 300.0),
        ("empirical_p90", float(prices.quantile(0.90))),
    ]


def fit_gpd(prices: pd.Series, threshold: float) -> dict[str, object] | None:
    clean = pd.to_numeric(prices, errors="coerce").dropna()
    excess = clean[clean > threshold] - threshold
    if len(excess) < MIN_EXCEEDANCES:
        return None
    shape, loc, scale = genpareto.fit(excess.to_numpy(), floc=0)
    row: dict[str, object] = {
        "threshold_value": float(threshold),
        "number_observations": int(len(clean)),
        "number_exceedances": int(len(excess)),
        "exceedance_rate": float(len(excess) / len(clean)),
        "gpd_shape": float(shape),
        "gpd_scale": float(scale),
    }
    for q in TAIL_QUANTILES:
        row[f"EVT_p{int(q * 100)}_tail_price"] = float(threshold + genpareto.ppf(q, shape, loc=0, scale=scale))
    if shape < 1:
        row["expected_tail_price"] = float(threshold + genpareto.mean(shape, loc=0, scale=scale))
    else:
        row["expected_tail_price"] = float(threshold + excess.mean())
    row["_excess_values"] = excess.to_numpy()
    return row


def fit_evt_models(calibration: pd.DataFrame) -> tuple[pd.DataFrame, dict[tuple[str, str, str], dict[str, object]], list[dict[str, object]]]:
    rows = []
    registry = {}
    logs = []
    specs = threshold_specs(calibration)
    for threshold_type, threshold in specs:
        fitted = fit_gpd(calibration["target_price"], threshold)
        if fitted:
            model = {"model_scope": "GLOBAL", "node": "GLOBAL", "threshold_type": threshold_type, **fitted}
            rows.append({k: v for k, v in model.items() if not k.startswith("_")})
            registry[("GLOBAL", "GLOBAL", threshold_type)] = model
        else:
            logs.append({"scope": "GLOBAL", "threshold_type": threshold_type, "message": "Too few exceedances"})
        for node, group in calibration.groupby("node"):
            fitted = fit_gpd(group["target_price"], threshold)
            if fitted:
                model = {"model_scope": "NODE", "node": node, "threshold_type": threshold_type, **fitted}
                rows.append({k: v for k, v in model.items() if not k.startswith("_")})
                registry[("NODE", node, threshold_type)] = model
            else:
                logs.append({"scope": "NODE", "node": node, "threshold_type": threshold_type, "message": "Too few exceedances; use GLOBAL fallback"})
    return pd.DataFrame(rows), registry, logs


def select_model(registry: dict[tuple[str, str, str], dict[str, object]], node: str, threshold_type: str = "empirical_p95") -> tuple[dict[str, object], str]:
    key = ("NODE", node, threshold_type)
    if key in registry:
        return registry[key], "NODE"
    key = ("GLOBAL", "GLOBAL", threshold_type)
    if key in registry:
        return registry[key], "GLOBAL"
    raise ValueError(f"No EVT model available for threshold_type={threshold_type}")


def build_test_predictions(
    test: pd.DataFrame,
    registry: dict[tuple[str, str, str], dict[str, object]],
    risk_threshold: float,
    threshold_type: str = "empirical_p95",
) -> pd.DataFrame:
    rows = []
    for _, row in test.iterrows():
        model, scope = select_model(registry, row["node"], threshold_type)
        active = float(row["probability_price_gt_p95"]) >= risk_threshold
        threshold = float(model["threshold_value"])
        tail_p90 = float(model["EVT_p90_tail_price"])
        tail_p95 = float(model["EVT_p95_tail_price"])
        rows.append(
            {
                "target_timestamp": row["target_timestamp"],
                "node": row["node"],
                "horizon": int(row["horizon"]),
                "actual_price": float(row["target_price"]),
                "p50_prediction": float(row["p50_prediction"]),
                "p10_prediction": float(row["p10_prediction"]),
                "p90_prediction": float(row["p90_prediction"]),
                "p10_calibrated": float(row["p10_conformal"]),
                "p90_calibrated": float(row["p90_conformal"]),
                "calibration_source_used": row["calibration_source_used"],
                "season": row["season"],
                "is_autumn": int(row["is_autumn"]),
                "p10_calibrated_final": float(row["p10_calibrated_final"]),
                "p90_calibrated_final": float(row["p90_calibrated_final"]),
                "probability_price_gt_p95": float(row["probability_price_gt_p95"]),
                "probability_price_gt_300": float(row["probability_price_gt_300"]),
                "risk_label": row["risk_label"],
                "evt_active_flag": int(active),
                "evt_model_scope_used": scope,
                "evt_threshold_type": threshold_type,
                "evt_threshold_used": threshold,
                "expected_tail_price_if_extreme": float(model["expected_tail_price"]),
                "tail_p90_price_if_extreme": tail_p90,
                "tail_p95_price_if_extreme": tail_p95,
                "actual_extreme_p95_flag": int(row["actual_extreme_p95_flag"]),
                "actual_extreme_300_flag": int(row["actual_extreme_300_flag"]),
                "actual_above_evt_threshold_flag": int(float(row["target_price"]) > threshold),
                "actual_above_tail_p90_flag": int(float(row["target_price"]) > tail_p90),
                "actual_above_tail_p95_flag": int(float(row["target_price"]) > tail_p95),
            }
        )
    return pd.DataFrame(rows)


def eval_row(df: pd.DataFrame, threshold_type: str, model_scope: str) -> dict[str, object]:
    active = df["evt_active_flag"].eq(1)
    exceed = df["actual_above_evt_threshold_flag"].eq(1)
    active_df = df[active]
    return {
        "threshold_type": threshold_type,
        "model_scope": model_scope,
        "number_test_rows": int(len(df)),
        "number_actual_evt_exceedances": int(exceed.sum()),
        "number_evt_active_rows": int(active.sum()),
        "recall_evt_exceedance": float((active & exceed).sum() / max(1, exceed.sum())),
        "precision_evt_active": float((active & exceed).sum() / max(1, active.sum())),
        "avg_actual_price_when_evt_active": float(active_df["actual_price"].mean()) if len(active_df) else np.nan,
        "avg_expected_tail_price_when_evt_active": float(active_df["expected_tail_price_if_extreme"].mean()) if len(active_df) else np.nan,
        "avg_tail_p90_price_when_evt_active": float(active_df["tail_p90_price_if_extreme"].mean()) if len(active_df) else np.nan,
        "coverage_tail_p90_when_evt_active": float((active_df["actual_price"] <= active_df["tail_p90_price_if_extreme"]).mean()) if len(active_df) else np.nan,
        "coverage_tail_p95_when_evt_active": float((active_df["actual_price"] <= active_df["tail_p95_price_if_extreme"]).mean()) if len(active_df) else np.nan,
        "MAE_base_p50_on_evt_active_rows": float((active_df["actual_price"] - active_df["p50_prediction"]).abs().mean()) if len(active_df) else np.nan,
        "MAE_evt_expected_tail_on_evt_active_rows": float((active_df["actual_price"] - active_df["expected_tail_price_if_extreme"]).abs().mean()) if len(active_df) else np.nan,
        "coverage_calibrated_final": float(((df["actual_price"] >= df["p10_calibrated_final"]) & (df["actual_price"] <= df["p90_calibrated_final"])).mean()),
        "coverage_calibrated_final_autumn": float(((df.loc[df["is_autumn"].eq(1), "actual_price"] >= df.loc[df["is_autumn"].eq(1), "p10_calibrated_final"]) & (df.loc[df["is_autumn"].eq(1), "actual_price"] <= df.loc[df["is_autumn"].eq(1), "p90_calibrated_final"])).mean()) if df["is_autumn"].eq(1).any() else np.nan,
        "coverage_calibrated_final_non_autumn": float(((df.loc[df["is_autumn"].eq(0), "actual_price"] >= df.loc[df["is_autumn"].eq(0), "p10_calibrated_final"]) & (df.loc[df["is_autumn"].eq(0), "actual_price"] <= df.loc[df["is_autumn"].eq(0), "p90_calibrated_final"])).mean()) if df["is_autumn"].eq(0).any() else np.nan,
        "autumn_evt_rows": int((active & df["is_autumn"].eq(1)).sum()),
        "autumn_evt_exceedances": int((exceed & df["is_autumn"].eq(1)).sum()),
        "autumn_recall_evt_exceedance": float((active & exceed & df["is_autumn"].eq(1)).sum() / max(1, (exceed & df["is_autumn"].eq(1)).sum())),
        "autumn_precision_evt_active": float((active & exceed & df["is_autumn"].eq(1)).sum() / max(1, (active & df["is_autumn"].eq(1)).sum())),
    }


def make_plots(output_dir: Path, calibration: pd.DataFrame, test_predictions: pd.DataFrame, model: dict[str, object]) -> None:
    plot_dir = output_dir / "evt_diagnostic_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    excess = np.asarray(model["_excess_values"])
    threshold = float(model["threshold_value"])
    shape = float(model["gpd_shape"])
    scale = float(model["gpd_scale"])

    plt.figure(figsize=(8, 5))
    plt.hist(excess, bins=50, color="#4477AA", alpha=0.85)
    plt.title("EVT exceedance distribution, empirical p95 threshold")
    plt.xlabel("Excess price above threshold")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(plot_dir / "exceedance_distribution_histogram.png", dpi=150)
    plt.close()

    sorted_excess = np.sort(excess)
    probs = (np.arange(1, len(sorted_excess) + 1) - 0.5) / len(sorted_excess)
    theoretical = genpareto.ppf(probs, shape, loc=0, scale=scale)
    plt.figure(figsize=(6, 6))
    plt.scatter(theoretical, sorted_excess, s=8, alpha=0.5)
    max_val = float(max(np.nanmax(theoretical), np.nanmax(sorted_excess)))
    plt.plot([0, max_val], [0, max_val], color="black", linewidth=1)
    plt.title("GPD QQ plot")
    plt.xlabel("Theoretical GPD excess quantile")
    plt.ylabel("Observed excess")
    plt.tight_layout()
    plt.savefig(plot_dir / "gpd_qq_plot.png", dpi=150)
    plt.close()

    flagged = test_predictions[test_predictions["evt_active_flag"].eq(1)].sort_values("target_timestamp")
    plt.figure(figsize=(12, 5))
    plt.plot(flagged["target_timestamp"], flagged["actual_price"], label="Actual price", linewidth=1)
    plt.plot(flagged["target_timestamp"], flagged["tail_p90_price_if_extreme"], label="EVT tail p90", linewidth=1)
    plt.title("Actual price vs EVT tail p90 for flagged rows")
    plt.xlabel("Target timestamp")
    plt.ylabel("Price")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "actual_vs_evt_tail_p90_flagged.png", dpi=150)
    plt.close()

    monthly = test_predictions.assign(month=test_predictions["target_timestamp"].dt.to_period("M").astype(str)).groupby("month").agg(
        evt_active_flags=("evt_active_flag", "sum"),
        actual_exceedances=("actual_above_evt_threshold_flag", "sum"),
    )
    monthly.plot(kind="bar", figsize=(10, 5))
    plt.title("Monthly EVT active flags vs actual exceedances")
    plt.xlabel("Month")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(plot_dir / "monthly_evt_active_vs_actual_exceedances.png", dpi=150)
    plt.close()

    flagged_exceed = test_predictions[test_predictions["evt_active_flag"].eq(1) & test_predictions["actual_above_evt_threshold_flag"].eq(1)].copy()
    errors = pd.DataFrame(
        {
            "base_p50_abs_error": (flagged_exceed["actual_price"] - flagged_exceed["p50_prediction"]).abs(),
            "evt_expected_tail_abs_error": (flagged_exceed["actual_price"] - flagged_exceed["expected_tail_price_if_extreme"]).abs(),
        }
    )
    errors.plot(kind="box", figsize=(8, 5))
    plt.title("Base p50 vs EVT expected tail absolute error on flagged exceedances")
    plt.ylabel("Absolute error")
    plt.tight_layout()
    plt.savefig(plot_dir / "base_vs_evt_error_flagged_extreme.png", dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 10: EVT tail severity layer.")
    parser.add_argument("--exp9c-file", default="Experiments/Experiment 9C/outputs_exp9c_autumn_calibration/calibrated_predictions_exp9c.csv")
    parser.add_argument("--exp9b-file", default="Experiments/Experiment 9B/outputs_exp9b_conformal_calibration/calibrated_predictions.csv")
    parser.add_argument("--exp9-file", default="Experiments/Experiment 9/outputs_exp9_base_forecast/prediction_samples.csv")
    parser.add_argument("--risk-file", default="Experiments/Experiment 9A/outputs_exp9a_risk_model/risk_predictions.csv")
    parser.add_argument("--selected-thresholds", default="Experiments/Experiment 9A/outputs_exp9a_risk_model/selected_thresholds.json")
    parser.add_argument("--output-dir", default="Experiments/Experiment10_EVT")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_path, calibration_source = source_path(Path(args.exp9c_file), Path(args.exp9b_file), Path(args.exp9_file))
    risk_path = Path(args.risk_file)
    risk_threshold = load_selected_threshold(Path(args.selected_thresholds))

    base = standardise_base_predictions(base_path, calibration_source)
    risk = load_risk_predictions(risk_path)
    base_h24 = base[base["horizon"].eq(24)].copy()
    risk_h24 = risk[risk["horizon"].eq(24)].copy()
    if base_h24.empty or risk_h24.empty:
        raise ValueError("Experiment 10 requires horizon == 24 rows in both base and risk prediction files. No fallback is allowed.")

    join_cols = ["node", "forecast_origin", "target_timestamp", "horizon"]
    data = base_h24.merge(
        risk_h24[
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
        how="inner",
    )
    if data.empty:
        raise ValueError("No joined horizon == 24 rows between base and risk predictions")
    calibration = data[data["split"].eq("validation")].copy()
    test = data[data["split"].eq("test") & data["target_timestamp"].dt.year.eq(2025)].copy()
    if calibration.empty or test.empty:
        raise ValueError("Experiment 10 requires validation rows for EVT fitting and 2025 test rows for evaluation")

    summary, registry, logs = fit_evt_models(calibration)
    summary.to_csv(output_dir / "evt_model_summary.csv", index=False)
    (output_dir / "evt_fit_logs.json").write_text(json.dumps(logs, indent=2, default=str), encoding="utf-8")

    test_predictions = build_test_predictions(test, registry, risk_threshold, "empirical_p95")
    test_predictions.to_csv(output_dir / "evt_test_predictions_2025_h24.csv", index=False)

    eval_rows = []
    eval_predictions_by_threshold = {}
    for threshold_type in ["empirical_p95", "fixed_300", "empirical_p90"]:
        if ("GLOBAL", "GLOBAL", threshold_type) not in registry:
            continue
        threshold_predictions = test_predictions if threshold_type == "empirical_p95" else build_test_predictions(test, registry, risk_threshold, threshold_type)
        eval_predictions_by_threshold[threshold_type] = threshold_predictions
        eval_rows.append(eval_row(threshold_predictions, threshold_type, "NODE_WITH_GLOBAL_FALLBACK"))
        for season, group in threshold_predictions.groupby("season"):
            if len(group) and group["actual_above_evt_threshold_flag"].sum() >= 10:
                row = eval_row(group, threshold_type, f"NODE_WITH_GLOBAL_FALLBACK_{season}")
                row["season"] = season
                eval_rows.append(row)
    pd.DataFrame(eval_rows).to_csv(output_dir / "evt_evaluation_summary.csv", index=False)

    primary_model = registry.get(("GLOBAL", "GLOBAL", "empirical_p95"))
    if primary_model:
        make_plots(output_dir, calibration, test_predictions, primary_model)

    base_mae = float((test_predictions.loc[test_predictions["evt_active_flag"].eq(1), "actual_price"] - test_predictions.loc[test_predictions["evt_active_flag"].eq(1), "p50_prediction"]).abs().mean())
    evt_mae = float((test_predictions.loc[test_predictions["evt_active_flag"].eq(1), "actual_price"] - test_predictions.loc[test_predictions["evt_active_flag"].eq(1), "expected_tail_price_if_extreme"]).abs().mean())
    eval_df = pd.read_csv(output_dir / "evt_evaluation_summary.csv")
    fixed300 = eval_df[(eval_df["threshold_type"] == "fixed_300") & (eval_df["model_scope"] == "NODE_WITH_GLOBAL_FALLBACK")]
    p95 = eval_df[(eval_df["threshold_type"] == "empirical_p95") & (eval_df["model_scope"] == "NODE_WITH_GLOBAL_FALLBACK")]
    fixed300_precision = float(fixed300["precision_evt_active"].iloc[0]) if not fixed300.empty else np.nan
    p95_precision = float(p95["precision_evt_active"].iloc[0]) if not p95.empty else np.nan
    interpretation = {
        "source_files": {
            "base_prediction_file": str(base_path),
            "risk_prediction_file": str(risk_path),
            "selected_threshold_file": args.selected_thresholds,
        },
        "calibration_source_used": calibration_source,
        "horizon_filter": 24,
        "risk_threshold_used": risk_threshold,
        "no_base_or_risk_model_retraining": True,
        "model_fit_logs": logs,
        "plain_english_summary": {
            "evt_improves_severity_on_high_risk_periods": bool(evt_mae < base_mae),
            "base_p50_mae_on_evt_active_rows": base_mae,
            "evt_expected_tail_mae_on_evt_active_rows": evt_mae,
            "global_or_node_specific_more_reliable": "Node-specific EVT is used where exceedance counts are sufficient, with global fallback logged for sparse cases. Global is more stable; node-specific gives local thresholds where data supports it.",
            "p95_or_300_more_useful": "$300 is more useful for operational frequency in 2025 if its precision/recall is materially better; empirical p95 from validation is very high and produces sparse test exceedances.",
            "empirical_p95_evt_active_precision": p95_precision,
            "fixed_300_evt_active_precision": fixed300_precision,
            "autumn_calibration_improves_interval_reliability": "Experiment 9C intervals are used where available; Autumn rows use the Autumn-adjusted calibrated interval.",
            "evt_adds_value_beyond_9c_interval": "EVT adds a conditional severity estimate for active high-risk rows; compare MAE columns in evt_evaluation_summary.csv before using it for dispatch decisions.",
            "autumn_weak_regime_after_evt": "Autumn remains a regime to monitor separately; seasonal rows are included in evt_evaluation_summary.csv when enough events exist.",
            "should_add_to_operational_layer": bool(evt_mae < base_mae),
        },
    }
    (output_dir / "experiment10_summary.json").write_text(json.dumps(interpretation, indent=2, default=str), encoding="utf-8")

    print(json.dumps(interpretation["plain_english_summary"], indent=2))
    print("\nEVT evaluation summary")
    print(pd.read_csv(output_dir / "evt_evaluation_summary.csv").to_string(index=False))
    print("\nEVT model summary")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
