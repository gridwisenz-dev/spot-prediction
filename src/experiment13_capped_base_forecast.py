from __future__ import annotations

import argparse
import json
import logging
import pickle
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.config import ForecastConfig
from src.experiment4 import build_smoke_estimator, read_top_gxps
from src.experiment9 import (
    CANDIDATE_FEATURES,
    NZ_SEASON_BY_MONTH,
    build_histories,
    fixed_time_split,
    horizon_bucket,
    read_validated_system_signals,
)
from src.features import WEATHER_PLACEHOLDERS, leakage_checks, make_supervised_frame


LOGGER = logging.getLogger(__name__)
QUANTILES = (0.1, 0.5, 0.9)
CAP = 300.0
OUTPUT_DIR = Path("Experiments/Experiment13_CappedBaseForecast")
MODEL_DIR = OUTPUT_DIR / "models"


def season_from_ts(ts: pd.Series) -> pd.Series:
    return ts.dt.month.map(NZ_SEASON_BY_MONTH)


def rmse(actual: pd.Series, pred: pd.Series) -> float:
    return float(np.sqrt(mean_squared_error(actual, pred)))


def safe_rate(num: int, den: int) -> float:
    return float(num / den) if den else np.nan


def load_required_csv(path: Path, label: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required {label} file not found: {path}")
    return pd.read_csv(path)


def available_features(df: pd.DataFrame, feature_list_path: Path) -> list[str]:
    if feature_list_path.exists():
        wanted = pd.read_csv(feature_list_path)["feature"].dropna().astype(str).tolist()
    else:
        wanted = CANDIDATE_FEATURES
    features = [
        c
        for c in wanted
        if c in df.columns
        and pd.api.types.is_numeric_dtype(df[c])
        and df[c].notna().any()
        and not c.startswith("system_load_mw")
        and c != "sum_LoadMegawatts"
    ]
    if not features:
        raise ValueError("No Experiment 9-compatible numeric features available for Experiment 13")
    return features


def train_capped_registry(train: pd.DataFrame, features: list[str], n_estimators: int, random_state: int) -> dict:
    registry = {"feature_columns": features, "models": {}, "quantiles": QUANTILES, "target": "target_price_capped_300"}
    h_train = train[train["horizon"].eq(24)].copy()
    if h_train.empty:
        raise ValueError("No horizon == 24 training rows available")
    for q in QUANTILES:
        model = build_smoke_estimator(q, random_state, n_estimators, "lightgbm")
        model.fit(h_train[features], h_train["target_price_capped_300"])
        registry["models"][q] = model
    return registry


def predict_capped(df: pd.DataFrame, registry: dict, node: str, split: str) -> pd.DataFrame:
    h = df[df["horizon"].eq(24)].copy()
    if h.empty:
        return pd.DataFrame()
    out = h[["forecast_origin", "target_timestamp", "horizon", "target_price", "target_price_capped_300"]].copy()
    for q, model in registry["models"].items():
        out[f"p{int(q * 100)}_capped_prediction"] = model.predict(h[registry["feature_columns"]])
    out["p10_capped_prediction"] = np.minimum(out["p10_capped_prediction"], out["p50_capped_prediction"])
    out["p90_capped_prediction"] = np.maximum(out["p90_capped_prediction"], out["p50_capped_prediction"])
    for col in ["p10_capped_prediction", "p50_capped_prediction", "p90_capped_prediction"]:
        out[col] = out[col].clip(upper=CAP)
    out.insert(0, "node", node)
    out.insert(1, "split", split)
    out["actual_price"] = out["target_price"]
    out["actual_price_capped_300"] = out["target_price_capped_300"]
    out["actual_above_300_flag"] = (out["actual_price"] > CAP).astype(int)
    out["season"] = season_from_ts(pd.to_datetime(out["target_timestamp"]))
    out["is_autumn"] = out["season"].eq("Autumn").astype(int)
    return out


def conformal_calibrate(pred: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    val = pred[pred["split"].eq("validation")].copy()
    if val.empty:
        raise ValueError("No validation rows available for capped conformal calibration")
    lower_error = val["p10_capped_prediction"] - val["actual_price_capped_300"]
    upper_error = val["actual_price_capped_300"] - val["p90_capped_prediction"]
    interval_error = pd.concat([lower_error, upper_error, pd.Series(0.0, index=val.index)], axis=1).max(axis=1)
    q = float(np.quantile(interval_error, 0.80))
    out = pred.copy()
    out["p10_capped_calibrated"] = out["p10_capped_prediction"] - q
    out["p90_capped_calibrated"] = (out["p90_capped_prediction"] + q).clip(upper=CAP)
    out["capped_interval_width"] = out["p90_capped_calibrated"] - out["p10_capped_calibrated"]
    out["actual_capped_inside_capped_interval_flag"] = (
        (out["actual_price_capped_300"] >= out["p10_capped_calibrated"])
        & (out["actual_price_capped_300"] <= out["p90_capped_calibrated"])
    ).astype(int)
    return out, {"strategy": "global_conformal_on_capped_target", "target_coverage": 0.80, "q_adjustment": q, "validation_rows": int(len(val))}


def build_supervised(args: argparse.Namespace, output_dir: Path) -> tuple[dict[str, pd.DataFrame], list[str], dict]:
    config = ForecastConfig(
        final_prices_dir=Path(args.final_prices_dir),
        dispatch_dir=Path(args.dispatch_dir),
        cleared_offers_dir=Path(args.cleared_offers_dir),
        output_dir=output_dir,
        model_dir=MODEL_DIR,
        start_date=args.start_date,
        end_date=args.end_date,
        max_horizon=24,
    )
    object.__setattr__(config, "offers_dir", Path(args.offers_dir))
    validated_path = Path(args.validated_signals_file)
    validated_signals = read_validated_system_signals(validated_path, config)
    nodes = read_top_gxps(Path(args.gxp_ranking_file), args.top_n)
    histories = build_histories(config, nodes, validated_signals)
    supervised_by_node = {}
    train_frames = []
    for node in nodes:
        supervised = make_supervised_frame(histories[node], ForecastConfig(node=node, max_horizon=24)).drop(
            columns=WEATHER_PLACEHOLDERS, errors="ignore"
        )
        leakage_checks(supervised)
        supervised["target_price_capped_300"] = supervised["target_price"].clip(upper=CAP)
        train, val, test = fixed_time_split(supervised)
        h_counts = {s: int(d[d["horizon"].eq(24)].shape[0]) for s, d in {"train": train, "validation": val, "test": test}.items()}
        if min(h_counts.values()) <= 0:
            raise ValueError(f"Missing horizon 24 split rows for {node}: {h_counts}")
        supervised_by_node[node] = supervised
        train_frames.append(train[train["horizon"].eq(24)])
    combined_train = pd.concat(train_frames, ignore_index=True)
    features = available_features(combined_train, Path(args.feature_list_file))
    return supervised_by_node, features, {"nodes": nodes, "feature_count": len(features), "features": features}


def merge_original_and_capped(capped_test: pd.DataFrame, source_paths: dict[str, str]) -> pd.DataFrame:
    original = load_required_csv(Path(source_paths["experiment9c"]), "Experiment 9C calibrated predictions")
    capped_test = capped_test.copy()
    capped_test["forecast_origin"] = pd.to_datetime(capped_test["forecast_origin"])
    capped_test["target_timestamp"] = pd.to_datetime(capped_test["target_timestamp"])
    capped_test["horizon"] = pd.to_numeric(capped_test["horizon"], errors="raise").astype(int)
    original["target_timestamp"] = pd.to_datetime(original["target_timestamp"])
    original["forecast_origin"] = pd.to_datetime(original["forecast_origin"])
    original["horizon"] = pd.to_numeric(original["horizon"], errors="raise").astype(int)
    original = original[original["horizon"].eq(24) & original["split"].eq("test")].copy()
    if original.empty:
        raise ValueError("Experiment 9C predictions contain no test horizon == 24 rows")
    original = original.rename(
        columns={
            "target_price": "actual_price_original",
            "p50_prediction": "original_p50_prediction",
            "p10_prediction": "original_p10_prediction",
            "p90_prediction": "original_p90_prediction",
            "p10_calibrated": "original_p10_calibrated",
            "p90_calibrated": "original_p90_calibrated",
        }
    )
    keep = [
        "node",
        "forecast_origin",
        "target_timestamp",
        "horizon",
        "season",
        "actual_price_original",
        "original_p10_prediction",
        "original_p50_prediction",
        "original_p90_prediction",
        "original_p10_calibrated",
        "original_p90_calibrated",
    ]
    merged = capped_test.merge(original[keep], on=["node", "forecast_origin", "target_timestamp", "horizon"], how="inner")
    if merged.empty:
        raise ValueError("Could not join capped predictions to Experiment 9C predictions")
    return merged


def comparison_rows(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    groups = [(("ALL",), df)] if not group_cols else df.groupby(group_cols, dropna=False)
    for keys, g in groups:
        if not isinstance(keys, tuple):
            keys = (keys,)
        raw = g["actual_price"]
        capped = g["actual_price_capped_300"]
        row = {
            "group_type": "overall" if not group_cols else "+".join(group_cols),
            "rows": int(len(g)),
            "MAE_raw_actual_original_p50": float(mean_absolute_error(raw, g["original_p50_prediction"])),
            "MAE_capped_actual_original_p50": float(mean_absolute_error(capped, g["original_p50_prediction"])),
            "MAE_capped_actual_capped_p50": float(mean_absolute_error(capped, g["p50_capped_prediction"])),
            "RMSE_capped_actual_original_p50": rmse(capped, g["original_p50_prediction"]),
            "RMSE_capped_actual_capped_p50": rmse(capped, g["p50_capped_prediction"]),
            "bias_capped_actual_original_p50": float((capped - g["original_p50_prediction"]).mean()),
            "bias_capped_actual_capped_p50": float((capped - g["p50_capped_prediction"]).mean()),
            "coverage_original_calibrated_interval_against_raw_actual": float(((raw >= g["original_p10_calibrated"]) & (raw <= g["original_p90_calibrated"])).mean()),
            "coverage_capped_calibrated_interval_against_capped_actual": float(g["actual_capped_inside_capped_interval_flag"].mean()),
            "avg_interval_width_original": float((g["original_p90_calibrated"] - g["original_p10_calibrated"]).mean()),
            "avg_interval_width_capped": float(g["capped_interval_width"].mean()),
            "std_p50_original": float(g["original_p50_prediction"].std()),
            "std_p50_capped": float(g["p50_capped_prediction"].std()),
            "MAE_near_boundary_250_350_original": np.nan,
            "MAE_near_boundary_250_350_capped": np.nan,
            "pct_capped_p90_ge_300_when_actual_gt_300": np.nan,
            "pct_capped_p50_ge_280": float((g["p50_capped_prediction"] >= 280).mean()),
        }
        near = g[raw.between(250, 350)]
        if len(near):
            row["MAE_near_boundary_250_350_original"] = float(mean_absolute_error(near["actual_price_capped_300"], near["original_p50_prediction"]))
            row["MAE_near_boundary_250_350_capped"] = float(mean_absolute_error(near["actual_price_capped_300"], near["p50_capped_prediction"]))
        spike = g[raw > 300]
        if len(spike):
            row["pct_capped_p90_ge_300_when_actual_gt_300"] = float((spike["p90_capped_calibrated"] >= 300).mean())
        for col, val in zip(group_cols, keys):
            row[col] = val
        rows.append(row)
    return pd.DataFrame(rows)


def residual_analysis(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["original_residual"] = work["actual_price"] - work["original_p50_prediction"]
    work["capped_residual"] = work["actual_price_capped_300"] - work["p50_capped_prediction"]
    work["spike_residual_above_cap"] = (work["actual_price"] - CAP).clip(lower=0)
    rows = []
    for name, cols in [("overall", []), ("node", ["node"]), ("season", ["season"])]:
        groups = [(("ALL",), work)] if not cols else work.groupby(cols, dropna=False)
        for keys, g in groups:
            if not isinstance(keys, tuple):
                keys = (keys,)
            for residual_col in ["original_residual", "capped_residual", "spike_residual_above_cap"]:
                s = g[residual_col].dropna()
                row = {
                    "group_type": name,
                    "residual_type": residual_col,
                    "rows": int(len(s)),
                    "mean_residual": float(s.mean()),
                    "std_residual": float(s.std()),
                    "p90_residual": float(s.quantile(0.90)),
                    "p95_residual": float(s.quantile(0.95)),
                    "residual_skew": float(skew(s)) if len(s) > 2 else np.nan,
                    "residual_kurtosis": float(kurtosis(s)) if len(s) > 3 else np.nan,
                    "actual_gt_300_rows": int((g["actual_price"] > CAP).sum()),
                }
                for col, val in zip(cols, keys):
                    row[col] = val
                rows.append(row)
    return pd.DataFrame(rows)


def decision_metrics(df: pd.DataFrame, action_col: str, target_col: str, stack: str) -> dict:
    action = df[action_col].astype(bool)
    event = df[target_col].astype(bool)
    false_actions = int((action & ~event).sum())
    missed = int((~action & event).sum())
    correct = int((action & event).sum())
    shifted = np.where(action, np.where(df.get("evt_severity_band", "HIGH").astype(str).eq("EXTREME"), 0.10, np.where(df.get("evt_severity_band", "HIGH").astype(str).eq("SEVERE"), 0.075, 0.05)), 0.0)
    baseline_cost = df["actual_price"] * 0.5
    avoided_gross = df["actual_price"] * shifted * 0.5
    penalty = np.where(action & df["actual_extreme_300_flag"].eq(0), 25 * shifted * 0.5, 0.0)
    net = avoided_gross - penalty
    return {
        "stack": stack,
        "target": target_col,
        "rows": int(len(df)),
        "actions": int(action.sum()),
        "false_actions": false_actions,
        "missed_events": missed,
        "correct_actions": correct,
        "recall": safe_rate(correct, int(event.sum())),
        "precision": safe_rate(correct, int(action.sum())),
        "false_action_reduction_vs_s0": np.nan,
        "average_actual_price_when_action": float(df.loc[action, "actual_price"].mean()) if action.any() else np.nan,
        "average_actual_price_when_downgraded": np.nan,
        "total_baseline_cost": float(baseline_cost.sum()),
        "total_avoided_cost_net": float(net.sum()),
    }


def full_stack_comparison(merged: pd.DataFrame, source_paths: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    d11 = load_required_csv(Path(source_paths["experiment11c"]), "Experiment 11C dataset")
    d11["target_timestamp"] = pd.to_datetime(d11["target_timestamp"])
    d11 = d11[d11["horizon"].eq(24)].copy()
    risk_cols = [
        "node",
        "target_timestamp",
        "horizon",
        "probability_price_gt_p95",
        "probability_price_gt_300",
        "decision_label_11b",
        "actual_extreme_p95_flag",
        "actual_extreme_300_flag",
        "evt_severity_band",
        "action_flag_11b",
    ]
    work = merged.merge(d11[risk_cols], on=["node", "target_timestamp", "horizon"], how="inner")
    if work.empty:
        raise ValueError("Could not join capped/base predictions to Experiment 11C decision dataset")
    base = work["action_flag_11b"].eq(1)
    work["s0_original_11c_action_flag"] = (base & ~((work["probability_price_gt_p95"] < 0.55) & (work["original_p90_calibrated"] < 325))).astype(int)
    work["s1_capped_base_no_decision_change_action_flag"] = work["s0_original_11c_action_flag"]
    work["s2_capped_p90_300_action_flag"] = (base & ~((work["probability_price_gt_p95"] < 0.55) & (work["p90_capped_calibrated"] < 300))).astype(int)
    work["s2_capped_p90_325_action_flag"] = (base & ~((work["probability_price_gt_p95"] < 0.55) & (work["p90_capped_calibrated"] < 325))).astype(int)
    rows = []
    stacks = {
        "S0_original_9C_9A_11C_12": "s0_original_11c_action_flag",
        "S1_capped_base_no_decision_change": "s1_capped_base_no_decision_change_action_flag",
        "S2_capped_base_adapted_11C_p90_300": "s2_capped_p90_300_action_flag",
        "S2_capped_base_adapted_11C_p90_325": "s2_capped_p90_325_action_flag",
    }
    for target in ["actual_extreme_300_flag", "actual_extreme_p95_flag"]:
        base_row = None
        for stack, col in stacks.items():
            row = decision_metrics(work, col, target, stack)
            if base_row is None:
                base_row = row
            row["false_action_reduction_vs_s0"] = base_row["false_actions"] - row["false_actions"]
            action = work[col].astype(bool)
            s0_action = work["s0_original_11c_action_flag"].astype(bool)
            downgraded = s0_action & ~action
            row["average_actual_price_when_downgraded"] = float(work.loc[downgraded, "actual_price"].mean()) if downgraded.any() else np.nan
            rows.append(row)
    return work, pd.DataFrame(rows)


def monthly_inspection(stack: pd.DataFrame) -> pd.DataFrame:
    out = []
    work = stack.copy()
    work["date"] = pd.to_datetime(work["target_timestamp"]).dt.date
    work["month"] = pd.to_datetime(work["target_timestamp"]).dt.month
    for month, g in work.groupby("month"):
        daily = g.groupby("date").agg(has_event=("actual_extreme_300_flag", "max"), avg_price=("actual_price", "mean"), rows=("actual_price", "size"))
        daily = daily[daily["rows"] >= 48 * g["node"].nunique()]
        if daily.empty:
            daily = g.groupby("date").agg(has_event=("actual_extreme_300_flag", "max"), avg_price=("actual_price", "mean"))
        if daily["has_event"].max() > 0:
            chosen = daily[daily["has_event"].gt(0)]["avg_price"].idxmax()
        else:
            med = daily["avg_price"].median()
            chosen = (daily["avg_price"] - med).abs().idxmin()
        d = g[g["date"].eq(chosen)].copy()
        out.append(
            d[
                [
                    "target_timestamp",
                    "node",
                    "actual_price",
                    "actual_price_capped_300",
                    "original_p50_prediction",
                    "original_p90_calibrated",
                    "p50_capped_prediction",
                    "p90_capped_calibrated",
                    "probability_price_gt_p95",
                    "s0_original_11c_action_flag",
                    "s2_capped_p90_325_action_flag",
                    "actual_extreme_300_flag",
                ]
            ].assign(month=month, selected_date=str(chosen))
        )
    return pd.concat(out, ignore_index=True)


def make_plots(outdir: Path, merged: pd.DataFrame, stack: pd.DataFrame, decision: pd.DataFrame) -> None:
    p = outdir / "diagnostic_plots"
    p.mkdir(parents=True, exist_ok=True)
    sample = monthly_inspection(stack)
    one = sample[sample["month"].isin([1, 5, 8])].copy()
    plt.figure(figsize=(12, 5))
    plt.plot(pd.to_datetime(one["target_timestamp"]), one["original_p50_prediction"], ".", label="Original P50")
    plt.plot(pd.to_datetime(one["target_timestamp"]), one["p50_capped_prediction"], ".", label="Capped P50")
    plt.legend(); plt.tight_layout(); plt.savefig(p / "original_vs_capped_p50_selected_days.png", dpi=150); plt.close()
    plt.figure(figsize=(7, 4))
    plt.scatter(merged["actual_price_capped_300"], merged["p50_capped_prediction"], s=2)
    plt.xlabel("Actual capped target"); plt.ylabel("Capped P50"); plt.tight_layout(); plt.savefig(p / "actual_capped_vs_capped_p50.png", dpi=150); plt.close()
    plt.figure(figsize=(7, 4))
    plt.hist(merged["actual_price"] - merged["original_p50_prediction"], bins=80, alpha=0.6, label="Original residual")
    plt.hist(merged["actual_price_capped_300"] - merged["p50_capped_prediction"], bins=80, alpha=0.6, label="Capped residual")
    plt.legend(); plt.tight_layout(); plt.savefig(p / "residual_distributions_original_vs_capped.png", dpi=150); plt.close()
    season_cov = merged.groupby("season").agg(original_cov=("actual_price", lambda s: np.nan), capped_cov=("actual_capped_inside_capped_interval_flag", "mean")).reset_index()
    season_cov["original_cov"] = merged.groupby("season").apply(lambda g: ((g["actual_price"] >= g["original_p10_calibrated"]) & (g["actual_price"] <= g["original_p90_calibrated"])).mean()).values
    season_cov.plot(x="season", y=["original_cov", "capped_cov"], kind="bar", figsize=(7, 4)); plt.tight_layout(); plt.savefig(p / "calibration_coverage_by_season.png", dpi=150); plt.close()
    widths = pd.DataFrame({"original": merged["original_p90_calibrated"] - merged["original_p10_calibrated"], "capped": merged["capped_interval_width"]})
    widths.plot(kind="box", figsize=(6, 4)); plt.tight_layout(); plt.savefig(p / "interval_width_comparison.png", dpi=150); plt.close()
    near = merged[merged["actual_price"].between(250, 350)]
    plt.figure(figsize=(7, 4)); plt.scatter(near["actual_price"], near["p50_capped_prediction"], s=4, label="capped"); plt.scatter(near["actual_price"], near["original_p50_prediction"], s=4, label="original"); plt.legend(); plt.tight_layout(); plt.savefig(p / "near_boundary_250_350_performance.png", dpi=150); plt.close()
    d300 = decision[decision["target"].eq("actual_extreme_300_flag")]
    d300.plot(x="stack", y=["recall", "precision"], kind="bar", figsize=(10, 4)); plt.tight_layout(); plt.savefig(p / "decision_precision_recall_by_stack.png", dpi=150); plt.close()
    stack["month"] = pd.to_datetime(stack["target_timestamp"]).dt.to_period("M").astype(str)
    stack.assign(false_s0=((stack["s0_original_11c_action_flag"] == 1) & (stack["actual_extreme_300_flag"] == 0)).astype(int), false_s2=((stack["s2_capped_p90_325_action_flag"] == 1) & (stack["actual_extreme_300_flag"] == 0)).astype(int)).groupby("month")[["false_s0", "false_s2"]].sum().plot(kind="bar", figsize=(10, 4)); plt.tight_layout(); plt.savefig(p / "monthly_false_actions_original_vs_capped_stack.png", dpi=150); plt.close()
    stack.assign(missed_s0=((stack["s0_original_11c_action_flag"] == 0) & (stack["actual_extreme_300_flag"] == 1)).astype(int), missed_s2=((stack["s2_capped_p90_325_action_flag"] == 0) & (stack["actual_extreme_300_flag"] == 1)).astype(int)).groupby("month")[["missed_s0", "missed_s2"]].sum().plot(kind="bar", figsize=(10, 4)); plt.tight_layout(); plt.savefig(p / "monthly_missed_events_original_vs_capped_stack.png", dpi=150); plt.close()
    aut = []
    for flag, g in stack.groupby("is_autumn"):
        for col in ["s0_original_11c_action_flag", "s2_capped_p90_325_action_flag"]:
            row = decision_metrics(g, col, "actual_extreme_300_flag", col)
            row["is_autumn"] = flag
            aut.append(row)
    pd.DataFrame(aut).plot(x="stack", y=["recall", "precision"], kind="bar", figsize=(10, 4)); plt.tight_layout(); plt.savefig(p / "autumn_performance_comparison.png", dpi=150); plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 13 capped base forecast.")
    parser.add_argument("--final-prices-dir", default="Data/FinalEnergyPrices")
    parser.add_argument("--dispatch-dir", default="Data/NodalPricesandVolumes")
    parser.add_argument("--cleared-offers-dir", default="Data/ClearedOffers")
    parser.add_argument("--offers-dir", default="Data/Offers")
    parser.add_argument("--gxp-ranking-file", default="Data/NetworkSupplyPoints/GXPsrankedbyDemand.csv")
    parser.add_argument("--validated-signals-file", default="Experiments/Experiment 9/outputs_exp9_base_forecast/DemandGenerationValidated_2023_2025.csv")
    parser.add_argument("--feature-list-file", default="Experiments/Experiment 9/outputs_exp9_base_forecast/feature_list.csv")
    parser.add_argument("--experiment9c", default="Experiments/Experiment 9C/outputs_exp9c_autumn_calibration/calibrated_predictions_exp9c.csv")
    parser.add_argument("--experiment9a", default="Experiments/Experiment 9A/outputs_exp9a_risk_model/risk_predictions.csv")
    parser.add_argument("--experiment11c", default="Experiments/Experiment11C_FalseActionReduction/decision_layer_11c_dataset_2025_h24.csv")
    parser.add_argument("--experiment12", default="Experiments/Experiment12_EVT/evt12_predictions_2025_h24.csv")
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--n-estimators", type=int, default=80)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    start = time.perf_counter()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    source_paths = {
        "validated_signals": args.validated_signals_file,
        "feature_list": args.feature_list_file,
        "experiment9c": args.experiment9c,
        "experiment9a": args.experiment9a,
        "experiment11c": args.experiment11c,
        "experiment12": args.experiment12,
    }
    for label, path in source_paths.items():
        if not Path(path).exists():
            raise FileNotFoundError(f"Required source missing for {label}: {path}")

    capped_path = outdir / "experiment13_capped_predictions_2025_h24.csv"
    if capped_path.exists():
        capped_test = pd.read_csv(capped_path)
        if "horizon" not in capped_test.columns or not pd.to_numeric(capped_test["horizon"], errors="raise").eq(24).all():
            raise ValueError(f"Existing capped prediction file is not strictly horizon 24: {capped_path}")
        build_summary = {"source": "reused_existing_capped_predictions_after_successful_training", "prediction_file": str(capped_path)}
        calibration = {"strategy": "loaded_from_existing_capped_predictions", "q_adjustment": None}
        features = pd.read_csv(args.feature_list_file)["feature"].dropna().astype(str).tolist()
    else:
        supervised_by_node, features, build_summary = build_supervised(args, outdir)
        pred_frames = []
        for node, supervised in supervised_by_node.items():
            train, val, test = fixed_time_split(supervised)
            registry = train_capped_registry(train, features, args.n_estimators, args.random_state)
            node_model_dir = MODEL_DIR / node
            node_model_dir.mkdir(parents=True, exist_ok=True)
            with (node_model_dir / "capped_h24_model_registry.pkl").open("wb") as f:
                pickle.dump(registry, f)
            pred_frames.extend([predict_capped(val, registry, node, "validation"), predict_capped(test, registry, node, "test")])
            LOGGER.info("Finished Experiment 13 capped model for %s", node)
        capped_all = pd.concat(pred_frames, ignore_index=True)
        capped_all, calibration = conformal_calibrate(capped_all)
        capped_test = capped_all[capped_all["split"].eq("test")].copy()
        if not capped_test["horizon"].eq(24).all():
            raise ValueError("Experiment 13 output contains non-horizon-24 rows")
        capped_test.to_csv(capped_path, index=False)

    merged = merge_original_and_capped(capped_test, source_paths)
    merged["month"] = pd.to_datetime(merged["target_timestamp"]).dt.month
    merged["is_autumn"] = merged["season_x"].fillna(merged.get("season_y")).eq("Autumn").astype(int)
    merged["season"] = merged["season_x"].fillna(merged.get("season_y"))
    comparison = pd.concat(
        [
            comparison_rows(merged, []),
            comparison_rows(merged, ["node"]),
            comparison_rows(merged, ["month"]),
            comparison_rows(merged, ["season"]),
            comparison_rows(merged, ["is_autumn"]),
        ],
        ignore_index=True,
    )
    comparison.to_csv(outdir / "experiment13_base_model_comparison.csv", index=False)

    residuals = residual_analysis(merged)
    residuals.to_csv(outdir / "experiment13_residual_analysis.csv", index=False)

    stack, decision = full_stack_comparison(merged, source_paths)
    decision.to_csv(outdir / "experiment13_full_stack_decision_comparison.csv", index=False)
    inspection = monthly_inspection(stack)
    inspection.to_csv(outdir / "experiment13_monthly_inspection_2025.csv", index=False)
    make_plots(outdir, merged, stack, decision)

    overall = comparison[comparison["group_type"].eq("overall")].iloc[0].to_dict()
    d300 = decision[decision["target"].eq("actual_extreme_300_flag")].copy()
    s0 = d300[d300["stack"].eq("S0_original_9C_9A_11C_12")].iloc[0].to_dict()
    s2 = d300[d300["stack"].eq("S2_capped_base_adapted_11C_p90_325")].iloc[0].to_dict()
    autumn_cmp = comparison[(comparison["group_type"].eq("is_autumn")) & (comparison["is_autumn"].eq(1))]
    summary = {
        "experiment": "Experiment 13",
        "objective": "Train horizon-24 capped-target base forecast with target_price_capped_300 = min(actual_price, 300)",
        "source_files": source_paths,
        "strict_horizon": 24,
        "cap": CAP,
        "splits": {"train": "2023-01-01 to 2024-06-30", "validation": "2024-07-01 to 2024-12-31", "test": "2025-01-01 to 2025-12-31"},
        "build_summary": build_summary,
        "calibration": calibration,
        "overall_base_comparison": overall,
        "whether_capped_base_improves_normal_regime_accuracy": bool(overall["MAE_capped_actual_capped_p50"] < overall["MAE_capped_actual_original_p50"]),
        "whether_capped_base_improves_calibration": bool(overall["coverage_capped_calibrated_interval_against_capped_actual"] >= overall["coverage_original_calibrated_interval_against_raw_actual"]),
        "whether_capped_base_reduces_interval_width": bool(overall["avg_interval_width_capped"] < overall["avg_interval_width_original"]),
        "full_stack_s0": s0,
        "full_stack_s2_capped_p90_325": s2,
        "whether_capped_base_improves_decision_precision": bool(s2["precision"] > s0["precision"]),
        "whether_recall_remains_ge_0.96": bool(s2["recall"] >= 0.96),
        "whether_capped_base_improves_net_avoided_cost": bool(s2["total_avoided_cost_net"] > s0["total_avoided_cost_net"]),
        "autumn_specific_impact": autumn_cmp.to_dict(orient="records"),
        "should_replace_experiment9c": bool(overall["MAE_capped_actual_capped_p50"] < overall["MAE_capped_actual_original_p50"] and s2["recall"] >= 0.96 and s2["precision"] >= s0["precision"]),
        "recommended_next_experiment": "If adopted, recalibrate the 9A risk model and residual EVT on capped-base residuals so all layers are trained against the two-regime architecture.",
        "runtime_seconds": time.perf_counter() - start,
    }
    (outdir / "experiment13_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print("\nDid capping improve the base model?", summary["whether_capped_base_improves_normal_regime_accuracy"])
    print("Original MAE vs capped target:", f"{overall['MAE_capped_actual_original_p50']:.3f}")
    print("Capped MAE vs capped target:", f"{overall['MAE_capped_actual_capped_p50']:.3f}")
    print("Original raw interval coverage:", f"{overall['coverage_original_calibrated_interval_against_raw_actual']:.3f}")
    print("Capped target interval coverage:", f"{overall['coverage_capped_calibrated_interval_against_capped_actual']:.3f}")
    print("Did capping improve the full decision stack?", summary["whether_capped_base_improves_decision_precision"])
    print("S0 recall/precision:", f"{s0['recall']:.3f}/{s0['precision']:.3f}")
    print("S2 capped recall/precision:", f"{s2['recall']:.3f}/{s2['precision']:.3f}")
    print("Should Experiment 13 replace Experiment 9C?", summary["should_replace_experiment9c"])
    print("What remains unresolved? Risk and EVT layers were not retrained on capped-base residuals, so this tests base capping and decision substitution only.")


if __name__ == "__main__":
    main()
