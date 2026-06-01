from __future__ import annotations

import argparse
import json
import logging
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ForecastConfig
from src.experiment4 import (
    aggregate_offer_supply_curve,
    baseline_horizon_metrics,
    baseline_predictions,
    build_smoke_estimator,
    horizon_metrics,
    metric_row,
    predict_quantiles,
    read_cleared_offers,
    read_dispatch,
    read_final_prices,
    read_offers,
    read_top_gxps,
)
from src.features import WEATHER_PLACEHOLDERS, feature_columns, leakage_checks, make_supervised_frame
from src.load_data import discover_csv_files, parse_trading_datetime, standardize_column_name
from src.train import time_split


LOGGER = logging.getLogger(__name__)
warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

EPSILON = 1e-6
RATIO_CLIP_MAX = 25.0
DISTANCE_BASE_COLS = [
    "demand_to_supply_below_100",
    "demand_to_supply_below_200",
    "demand_to_supply_below_300",
    "demand_to_supply_below_500",
    "demand_to_total_offered_supply",
    "headroom_below_100",
    "headroom_below_200",
    "headroom_below_300",
    "headroom_below_500",
    "total_supply_headroom",
    "scarcity_gap_100",
    "scarcity_gap_200",
    "scarcity_gap_300",
    "scarcity_gap_500",
    "scarcity_index_200",
    "scarcity_index_300",
    "scarcity_index_500",
    "expensive_supply_dependence",
]


def safe_divide(numerator: pd.Series, denominator: pd.Series, clip_max: float = RATIO_CLIP_MAX) -> pd.Series:
    ratio = numerator / (denominator + EPSILON)
    ratio = ratio.replace([np.inf, -np.inf], np.nan)
    return ratio.clip(lower=-clip_max, upper=clip_max)


def add_distance_features(
    df: pd.DataFrame,
    demand_col: str,
    supply_prefix: str = "",
    output_prefix: str = "",
) -> pd.DataFrame:
    out = df.copy()
    demand = pd.to_numeric(out[demand_col], errors="coerce")
    supply_total = pd.to_numeric(out[f"{supply_prefix}total_offered_mw"], errors="coerce")
    for band in [100, 200, 300, 500]:
        supply = pd.to_numeric(out[f"{supply_prefix}offered_mw_below_{band}"], errors="coerce")
        out[f"{output_prefix}demand_to_supply_below_{band}"] = safe_divide(demand, supply)
        out[f"{output_prefix}headroom_below_{band}"] = supply - demand
        out[f"{output_prefix}scarcity_gap_{band}"] = np.maximum(0, demand - supply)
    out[f"{output_prefix}demand_to_total_offered_supply"] = safe_divide(demand, supply_total)
    out[f"{output_prefix}total_supply_headroom"] = supply_total - demand
    out[f"{output_prefix}scarcity_index_200"] = safe_divide(demand, pd.to_numeric(out[f"{supply_prefix}offered_mw_below_200"], errors="coerce"))
    out[f"{output_prefix}scarcity_index_300"] = safe_divide(demand, pd.to_numeric(out[f"{supply_prefix}offered_mw_below_300"], errors="coerce"))
    out[f"{output_prefix}scarcity_index_500"] = safe_divide(demand, pd.to_numeric(out[f"{supply_prefix}offered_mw_below_500"], errors="coerce"))
    out[f"{output_prefix}expensive_supply_dependence"] = safe_divide(out[f"{output_prefix}scarcity_gap_300"], demand)
    for col in [
        f"{output_prefix}headroom_below_200",
        f"{output_prefix}headroom_below_300",
        f"{output_prefix}headroom_below_500",
        f"{output_prefix}demand_to_supply_below_300",
        f"{output_prefix}scarcity_index_300",
    ]:
        out[f"{col}_change"] = out[col] - out[col].shift(1)
    return out


def read_system_offers(config: ForecastConfig) -> pd.DataFrame:
    frames = []
    schema = None
    for file in discover_csv_files(config.offers_dir, start_date=config.start_date, end_date=config.end_date):
        df = pd.read_csv(file, low_memory=False).rename(columns=standardize_column_name)
        schema = schema or {"file": str(file), "columns": df.columns.tolist()}
        df = parse_trading_datetime(df)
        rename = {
            "pointofconnection": "node",
            "megawatts": "mw",
            "dollarspermegawatthour": "offer_price",
            "islatestyesno": "is_latest",
            "submissionorder": "submission_order",
            "utcsubmissiondate": "submission_date",
            "utcsubmissiontime": "submission_time",
            "producttype": "product_type",
            "productclass": "product_class",
        }
        df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
        if not {"mw", "offer_price"}.issubset(df.columns):
            continue
        if "product_type" in df.columns:
            df = df[df["product_type"].astype(str).str.lower().eq("energy")]
        if "product_class" in df.columns:
            df = df[df["product_class"].astype(str).str.lower().eq("injection")]
        if "submission_date" in df.columns and "submission_time" in df.columns:
            df["submission_ts"] = pd.to_datetime(df["submission_date"].astype(str) + " " + df["submission_time"].astype(str), errors="coerce")
            df = df[df["submission_ts"].isna() | (df["submission_ts"] <= df["timestamp"])]
        if "is_latest" in df.columns and df["is_latest"].astype(str).str.upper().eq("Y").any():
            df = df[df["is_latest"].astype(str).str.upper().eq("Y")]
        df["mw"] = pd.to_numeric(df["mw"], errors="coerce")
        df["offer_price"] = pd.to_numeric(df["offer_price"], errors="coerce")
        df["node"] = "__SYSTEM__"
        frames.append(aggregate_offer_supply_curve(df))
    if schema:
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        (Path(config.output_dir) / "offers_schema_assumptions.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    if not frames:
        return pd.DataFrame(columns=["timestamp"])
    system = pd.concat(frames, ignore_index=True).groupby("timestamp", as_index=False).sum(numeric_only=True)
    return system.rename(columns={c: f"system_{c}" for c in system.columns if c != "timestamp"})


def build_histories(config: ForecastConfig, nodes: list[str]) -> dict[str, pd.DataFrame]:
    final = read_final_prices(config, nodes)
    dispatch = read_dispatch(config, nodes)
    cleared = read_cleared_offers(config)
    node_offers = read_offers(config, nodes)
    system_offers = read_system_offers(config)
    frame = final.merge(dispatch, on=["timestamp", "node"], how="left")
    frame = frame.merge(cleared, on="timestamp", how="left")
    frame = frame.merge(node_offers, on=["timestamp", "node"], how="left")
    frame = frame.merge(system_offers, on="timestamp", how="left")
    histories = {}
    for node, group in frame.sort_values(["node", "timestamp"]).groupby("node"):
        hist = group.drop(columns=["node"]).reset_index(drop=True)
        if {"load_mw", "total_offered_mw", "offered_mw_below_100", "offered_mw_below_200", "offered_mw_below_300", "offered_mw_below_500"}.issubset(hist.columns):
            hist = add_distance_features(hist, "load_mw")
        if {"system_load_mw", "system_total_offered_mw", "system_offered_mw_below_100", "system_offered_mw_below_200", "system_offered_mw_below_300", "system_offered_mw_below_500"}.issubset(hist.columns):
            hist = add_distance_features(hist, "system_load_mw", supply_prefix="system_", output_prefix="system_")
        histories[node] = hist
    return histories


def validation_report(df: pd.DataFrame) -> dict[str, object]:
    report: dict[str, object] = {
        "ratio_clip_max": RATIO_CLIP_MAX,
        "epsilon": EPSILON,
        "warnings": [],
    }
    ratio_cols = [c for c in df.columns if "demand_to_" in c or "scarcity_index" in c or c.endswith("supply_dependence")]
    inf_counts = {c: int(np.isinf(pd.to_numeric(df[c], errors="coerce")).sum()) for c in ratio_cols}
    report["infinite_ratio_counts"] = inf_counts
    for col in ratio_cols:
        max_abs = pd.to_numeric(df[col], errors="coerce").abs().max()
        if pd.notna(max_abs) and max_abs >= RATIO_CLIP_MAX:
            report["warnings"].append(f"{col} reached clipping bound {RATIO_CLIP_MAX}")
    monotonic_checks = {}
    for prefix in ["", "system_"]:
        cols = [f"{prefix}offered_mw_below_200", f"{prefix}offered_mw_below_300", f"{prefix}offered_mw_below_500"]
        if set(cols).issubset(df.columns):
            check = (df[cols[2]] >= df[cols[1]]) & (df[cols[1]] >= df[cols[0]])
            monotonic_checks[prefix or "node"] = float(check.fillna(True).mean())
            if monotonic_checks[prefix or "node"] < 0.999:
                report["warnings"].append(f"{prefix or 'node'} price-band MW monotonicity check failed for some rows")
    report["price_band_monotonicity_pass_rate"] = monotonic_checks
    critical = [c for c in df.columns if c.startswith(("system_demand_to_", "system_headroom_", "system_scarcity_", "demand_to_", "headroom_", "scarcity_"))]
    report["missing_pct"] = {c: float(df[c].isna().mean() * 100) for c in critical}
    mostly_null = [c for c, pct in report["missing_pct"].items() if pct > 80]
    if mostly_null:
        report["warnings"].append(f"Mostly-null critical features: {mostly_null[:20]}")
    return report


def feature_importance(registry: dict[str, object], node: str) -> pd.DataFrame:
    rows = []
    cols = registry["feature_columns"]
    for horizon, models in registry["models"].items():
        model = models.get(0.5)
        if model is None:
            continue
        raw = model.named_steps["model"]
        if hasattr(raw, "feature_importances_"):
            for feature, importance in zip(cols, raw.feature_importances_):
                rows.append({"node": node, "horizon": horizon, "feature": feature, "importance": importance})
    return pd.DataFrame(rows)


def train_node(node: str, history: pd.DataFrame, args: argparse.Namespace, base_config: ForecastConfig) -> dict[str, object]:
    start = time.perf_counter()
    output_dir = Path(args.output_dir)
    node_dir = output_dir / node
    model_dir = Path(args.model_dir) / node
    node_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    if (args.skip_existing or args.resume) and (node_dir / "evaluation_metrics.json").exists():
        metrics = json.loads((node_dir / "evaluation_metrics.json").read_text(encoding="utf-8"))
        buckets = pd.read_csv(node_dir / "horizon_bucket_metrics.csv")
        importance = pd.read_csv(node_dir / "feature_importance.csv") if (node_dir / "feature_importance.csv").exists() else pd.DataFrame()
        return {"metrics": metrics, "buckets": buckets, "importance": importance, "runtime_seconds": 0.0, "skipped_existing": True}
    config = ForecastConfig(
        node=node,
        start_date=base_config.start_date,
        end_date=base_config.end_date,
        max_horizon=args.max_horizon,
        output_dir=node_dir,
        model_dir=model_dir,
    )
    supervised = make_supervised_frame(history, config).drop(columns=WEATHER_PLACEHOLDERS, errors="ignore")
    leakage_checks(supervised)
    sample = supervised.head(5)
    sample.to_csv(output_dir / f"{node}_feature_sample.csv", index=False)
    print(f"\nFEATURE SAMPLE {node}")
    print(sample.to_string(index=False))
    key_cols = [c for c in supervised.columns if any(token in c for token in ["load_mw", "offered_mw", "headroom", "scarcity", "demand_to_supply", "target_price"])]
    summary = supervised[key_cols].agg(["min", "max", "mean"]).T
    summary["null_pct"] = supervised[key_cols].isna().mean() * 100
    summary.to_csv(node_dir / "feature_validation_summary.csv")
    print(f"\nFEATURE SUMMARY {node}")
    print(summary.head(40).to_string())
    report = validation_report(supervised)
    if len(supervised):
        debug_row = supervised.iloc[min(10, len(supervised) - 1)]
        debug = {
            "timestamp": str(debug_row["forecast_origin"]),
            "system_demand": float(debug_row.get("system_load_mw", np.nan)),
            "system_mw_below_200": float(debug_row.get("system_offered_mw_below_200", np.nan)),
            "system_headroom_below_200": float(debug_row.get("system_headroom_below_200", np.nan)),
            "system_scarcity_gap_200": float(debug_row.get("system_scarcity_gap_200", np.nan)),
        }
        report["debug_line"] = debug
        print(f"DEBUG {node}: {debug}")
    (node_dir / "validation_checks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    train, val, test = time_split(supervised, config)
    cols = feature_columns(train)
    registry = {"feature_columns": cols, "models": {}, "quantiles": (0.1, 0.5, 0.9), "max_horizon": args.max_horizon}
    for horizon in range(1, args.max_horizon + 1):
        h_train = train[train["horizon"] == horizon]
        if len(h_train) < args.min_train_rows:
            continue
        registry["models"][horizon] = {}
        for q in registry["quantiles"]:
            model = build_smoke_estimator(q, args.random_state, args.n_estimators, args.model_type)
            model.fit(h_train[cols], h_train["target_price"])
            registry["models"][horizon][q] = model
    with (model_dir / "model_registry.pkl").open("wb") as f:
        pickle.dump(registry, f)
    pred = predict_quantiles(test, registry)
    spike_threshold = float(train["target_price"].quantile(0.95))
    metrics = metric_row(pred, spike_threshold)
    runtime = time.perf_counter() - start
    metrics.update({"node": node, "model_type": args.model_type, "trained_horizons": len(registry["models"]), "runtime_seconds": runtime, "spike_threshold_train_p95": spike_threshold})
    (node_dir / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    buckets = horizon_metrics(pred, spike_threshold)
    buckets.insert(0, "node", node)
    buckets.to_csv(node_dir / "horizon_bucket_metrics.csv", index=False)
    base = baseline_predictions(test, supervised)
    baseline_horizon_metrics(base, spike_threshold).to_csv(node_dir / "baseline_horizon_bucket_metrics.csv", index=False)
    coverage_cols = [c for c in supervised.columns if c.startswith(("system_demand_to_", "system_headroom_", "system_scarcity_", "system_expensive", "demand_to_", "headroom_", "scarcity_", "expensive"))]
    coverage = pd.DataFrame({"feature": coverage_cols, "coverage_pct": [float(supervised[c].notna().mean() * 100) for c in coverage_cols]})
    coverage.to_csv(node_dir / "supply_demand_distance_feature_coverage.csv", index=False)
    importance = feature_importance(registry, node)
    importance.to_csv(node_dir / "feature_importance.csv", index=False)
    return {"metrics": metrics, "buckets": buckets, "importance": importance, "runtime_seconds": runtime, "skipped_existing": False}


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 5: supply-demand distance features.")
    parser.add_argument("--final-prices-dir", default="Data/FinalEnergyPrices")
    parser.add_argument("--dispatch-dir", default="Data/NodalPricesandVolumes")
    parser.add_argument("--cleared-offers-dir", default="Data/ClearedOffers")
    parser.add_argument("--offers-dir", default="Data/Offers")
    parser.add_argument("--gxp-ranking-file", default="Data/NetworkSupplyPoints/GXPsrankedbyDemand.csv")
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--max-horizon", type=int, default=24)
    parser.add_argument("--model-type", choices=["lightgbm", "sklearn"], default="lightgbm")
    parser.add_argument("--n-estimators", type=int, default=35)
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default="2023-12-31")
    parser.add_argument("--output-dir", default="outputs_exp5_24h_lightgbm")
    parser.add_argument("--model-dir", default="models_exp5_24h_lightgbm")
    parser.add_argument("--min-train-rows", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_start = time.perf_counter()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_config = ForecastConfig(
        final_prices_dir=Path(args.final_prices_dir),
        dispatch_dir=Path(args.dispatch_dir),
        cleared_offers_dir=Path(args.cleared_offers_dir),
        output_dir=output_dir,
        model_dir=Path(args.model_dir),
        start_date=args.start_date,
        end_date=args.end_date,
        max_horizon=args.max_horizon,
    )
    object.__setattr__(base_config, "offers_dir", Path(args.offers_dir))
    nodes = read_top_gxps(Path(args.gxp_ranking_file), args.top_n)
    assumptions = {
        "experiment": "Experiment 5",
        "nodes": nodes,
        "start_date": args.start_date,
        "end_date": args.end_date,
        "max_horizon": args.max_horizon,
        "model_type": args.model_type,
        "weather_features_used": False,
        "ratio_clip_rule": f"safe division with epsilon={EPSILON}; ratios clipped to +/-{RATIO_CLIP_MAX}",
        "offers_submission_filter": "UTCSubmissionDate/UTCSubmissionTime <= trading timestamp when available; IsLatestYesNo=Y also applied.",
        "offers_submission_filter_leakage_risk": "medium: UTC submission timestamps and trading timestamps are parsed naive; IsLatestYesNo may encode later revisions if submission timestamps are incomplete.",
    }
    (output_dir / "data_assumptions.json").write_text(json.dumps(assumptions, indent=2), encoding="utf-8")
    histories = build_histories(base_config, nodes)
    metric_rows = []
    bucket_frames = []
    importance_frames = []
    runtime_rows = []
    failures = []
    skipped = []
    for node in nodes:
        try:
            history = histories.get(node)
            if history is None or history["price"].notna().sum() < args.min_train_rows:
                raise ValueError("insufficient target price history")
            result = train_node(node, history, args, base_config)
            metric_rows.append(result["metrics"])
            bucket_frames.append(result["buckets"])
            if not result["importance"].empty:
                importance_frames.append(result["importance"])
            runtime_rows.append({"node": node, "runtime_seconds": result["runtime_seconds"], "skipped_existing": result["skipped_existing"]})
            if result["skipped_existing"]:
                skipped.append({"node": node, "reason": "existing outputs"})
            pd.DataFrame(metric_rows).to_csv(output_dir / "node_level_metrics.csv", index=False)
            pd.DataFrame(runtime_rows).to_csv(output_dir / "runtime_log.csv", index=False)
            LOGGER.info("Finished %s", node)
        except Exception as exc:
            LOGGER.exception("Failed %s", node)
            failures.append({"node": node, "error": str(exc)})
            pd.DataFrame(failures).to_csv(output_dir / "failed_nodes.csv", index=False)
    aggregate = pd.DataFrame(metric_rows)
    aggregate.to_csv(output_dir / "node_level_metrics.csv", index=False)
    if not aggregate.empty:
        aggregate.mean(numeric_only=True).to_frame("value").to_csv(output_dir / "aggregate_metrics.csv")
        (output_dir / "evaluation_metrics.json").write_text(json.dumps(aggregate.mean(numeric_only=True).to_dict(), indent=2), encoding="utf-8")
    else:
        pd.DataFrame().to_csv(output_dir / "aggregate_metrics.csv")
        (output_dir / "evaluation_metrics.json").write_text("{}", encoding="utf-8")
    if bucket_frames:
        pd.concat(bucket_frames, ignore_index=True).to_csv(output_dir / "horizon_bucket_metrics.csv", index=False)
    if importance_frames:
        importance = pd.concat(importance_frames, ignore_index=True)
        importance.groupby("feature", as_index=False)["importance"].mean().sort_values("importance", ascending=False).to_csv(output_dir / "feature_importance.csv", index=False)
    coverage_rows = []
    for node in nodes:
        path = output_dir / node / "supply_demand_distance_feature_coverage.csv"
        if path.exists():
            cov = pd.read_csv(path)
            coverage_rows.append({"node": node, "distance_feature_coverage_pct": float(cov["coverage_pct"].mean()) if not cov.empty else 0.0})
    pd.DataFrame(coverage_rows).to_csv(output_dir / "supply_demand_distance_feature_coverage.csv", index=False)
    exp4_path = Path("Experiments/Experiment 4/outputs_exp4_24h_lightgbm/node_level_metrics.csv")
    if not exp4_path.exists():
        exp4_path = Path("outputs_exp4_24h_lightgbm/node_level_metrics.csv")
    if exp4_path.exists() and not aggregate.empty:
        exp4 = pd.read_csv(exp4_path)
        comp = exp4.merge(aggregate, on="node", suffixes=("_exp4", "_exp5"))
        for metric in ["mae", "rmse", "p10_p90_coverage", "spike_recall_p95", "spike_recall_300", "spike_recall_500"]:
            comp[f"delta_{metric}"] = comp[f"{metric}_exp5"] - comp[f"{metric}_exp4"]
        comp.to_csv(output_dir / "exp4_vs_exp5_comparison.csv", index=False)
        comp.to_csv(output_dir / "before_after_comparison.csv", index=False)
    else:
        pd.DataFrame().to_csv(output_dir / "exp4_vs_exp5_comparison.csv", index=False)
        pd.DataFrame().to_csv(output_dir / "before_after_comparison.csv", index=False)
    pd.DataFrame(failures, columns=["node", "error"]).to_csv(output_dir / "failed_nodes.csv", index=False)
    pd.DataFrame(skipped, columns=["node", "reason"]).to_csv(output_dir / "skipped_nodes.csv", index=False)
    runtime_rows.append({"node": "__TOTAL__", "runtime_seconds": time.perf_counter() - run_start, "skipped_existing": False})
    pd.DataFrame(runtime_rows).to_csv(output_dir / "runtime_log.csv", index=False)
    print(json.dumps({"nodes_attempted": len(nodes), "nodes_completed": len(metric_rows), "nodes_failed": len(failures)}, indent=2))
    if not aggregate.empty:
        print(aggregate[["node", "mae", "rmse", "p10_p90_coverage", "spike_recall_p95", "spike_recall_300", "spike_recall_500"]].to_string(index=False))


if __name__ == "__main__":
    main()
