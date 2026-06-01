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
    baseline_horizon_metrics,
    baseline_predictions,
    build_smoke_estimator,
    horizon_metrics,
    metric_row,
    predict_quantiles,
    read_cleared_offers,
    read_final_prices,
    read_offers,
    read_top_gxps,
)
from src.experiment5 import feature_importance
from src.features import WEATHER_PLACEHOLDERS, leakage_checks, make_supervised_frame
from src.load_data import discover_csv_files, parse_trading_datetime, standardize_column_name
from src.train import time_split


LOGGER = logging.getLogger(__name__)
warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

EPSILON = 1e-6
TIGHTNESS_THRESHOLDS = [75, 100, 150]
VALIDATION_COLUMNS = [
    "forecast_origin",
    "validated_system_demand_mw",
    "validated_system_generation_mw",
    "system_offered_mw_below_75",
    "system_offered_mw_below_100",
    "system_offered_mw_below_150",
    "headroom_75",
    "headroom_100",
    "headroom_150",
    "ratio_75",
    "ratio_100",
    "ratio_150",
]
INVALID_FEATURE_PREFIXES = (
    "system_load_mw",
    "system_demand_to_supply_below_",
    "system_headroom_below_",
    "system_scarcity_gap_",
    "system_scarcity_index_",
    "system_demand_to_total_offered_supply",
    "system_total_supply_headroom",
    "system_expensive_supply_dependence",
)
PRICE_FEATURES = [
    "price_lag_1",
    "price_lag_2",
    "price_lag_3",
    "price_lag_6",
    "price_lag_12",
    "price_lag_24",
    "price_lag_48",
    "price_lag_96",
    "price_delta",
    "price_acceleration",
    "price_roll_mean_6",
    "price_roll_mean_12",
    "price_roll_mean_24",
    "price_roll_mean_48",
    "price_roll_std_6",
    "price_roll_std_12",
    "price_roll_std_24",
    "price_roll_std_48",
    "price_roll_max_6",
    "price_roll_max_12",
    "price_roll_max_24",
    "price_roll_max_48",
    "price_roll_max_96",
    "recent_spike_flag",
]
CALENDAR_FEATURES = [
    "horizon_trading_period",
    "horizon_hour",
    "horizon_day_of_week",
    "horizon_weekend",
    "horizon_month",
    "horizon_season",
    "tp_sin",
    "tp_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
]
OFFER_FEATURES = [
    "system_total_offered_mw",
    "system_offered_mw_below_75",
    "system_offered_mw_below_100",
    "system_offered_mw_below_150",
    "system_weighted_avg_offer_price",
    "system_median_offer_price",
    "system_p90_offer_price",
    "system_max_offer_price",
    "system_price_spread",
]
VALIDATED_DEMAND_FEATURES = [
    "validated_system_demand_mw",
    "validated_system_demand_lag_1",
    "validated_system_demand_lag_2",
    "validated_system_demand_lag_6",
    "validated_system_demand_lag_12",
    "validated_system_demand_delta_1",
    "validated_system_demand_roll_mean_6",
    "validated_system_demand_roll_mean_12",
    "validated_system_demand_roll_std_12",
]
INTERACTION_FEATURES = [
    "headroom_75",
    "headroom_100",
    "headroom_150",
    "ratio_75",
    "ratio_100",
    "ratio_150",
]
EXP6_FEATURES = PRICE_FEATURES + CALENDAR_FEATURES + OFFER_FEATURES + VALIDATED_DEMAND_FEATURES + INTERACTION_FEATURES


def read_dispatch_without_system_load(config: ForecastConfig, nodes: list[str]) -> pd.DataFrame:
    node_set = set(nodes)
    frames = []
    for file in discover_csv_files(config.dispatch_dir, start_date=config.start_date, end_date=config.end_date):
        df = pd.read_csv(file, low_memory=False).rename(columns=standardize_column_name)
        df = parse_trading_datetime(df)
        rename = {
            "pointofconnectioncode": "node",
            "loadmegawatts": "load_mw",
            "initialmegawatts": "initial_mw",
            "generationmegawatts": "generation_mw",
            "dollarspermegawatthour": "dispatch_price",
        }
        df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
        if "node" not in df.columns:
            continue
        df["node"] = df["node"].astype(str).str.upper()
        df = df[df["node"].isin(node_set)]
        if df.empty:
            continue
        for col in ["load_mw", "initial_mw", "generation_mw", "dispatch_price"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        keep = [c for c in ["timestamp", "node", "load_mw", "initial_mw", "generation_mw", "dispatch_price"] if c in df.columns]
        frames.append(df[keep])
    if not frames:
        return pd.DataFrame(columns=["timestamp", "node"])
    return pd.concat(frames, ignore_index=True).drop_duplicates(["timestamp", "node"], keep="last")


def read_locked_validated_system_signals(path: Path, config: ForecastConfig) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns=standardize_column_name)
    required = {"tradingdate", "tradingperiodnumber", "validated_system_demand_mw", "validated_system_generation_mw"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path} is missing required columns: {sorted(required - set(df.columns))}")
    df = parse_trading_datetime(df)
    df["validated_system_demand_mw"] = pd.to_numeric(df["validated_system_demand_mw"], errors="coerce")
    df["validated_system_generation_mw"] = pd.to_numeric(df["validated_system_generation_mw"], errors="coerce")
    if config.start_date:
        df = df[df["timestamp"] >= pd.Timestamp(config.start_date)]
    if config.end_date:
        df = df[df["timestamp"] < pd.Timestamp(config.end_date) + pd.Timedelta(days=1)]
    return df[["timestamp", "validated_system_demand_mw", "validated_system_generation_mw"]].drop_duplicates("timestamp", keep="last")


def read_system_offers_exp6(config: ForecastConfig) -> pd.DataFrame:
    frames = []
    schema = None
    for file in discover_csv_files(config.offers_dir, start_date=config.start_date, end_date=config.end_date):
        df = pd.read_csv(file, low_memory=False).rename(columns=standardize_column_name)
        schema = schema or {"file": str(file), "columns": df.columns.tolist()}
        df = parse_trading_datetime(df)
        rename = {
            "megawatts": "mw",
            "dollarspermegawatthour": "offer_price",
            "islatestyesno": "is_latest",
            "submissionorder": "submission_order",
            "utcsubmissiondate": "submission_date",
            "utcsubmissiontime": "submission_time",
            "producttype": "product_type",
            "productclass": "product_class",
            "pointofconnection": "node",
            "unit": "unit",
            "tranche": "tranche",
        }
        df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
        if not {"timestamp", "mw", "offer_price"}.issubset(df.columns):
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
        if df.empty:
            continue
        df["mw"] = pd.to_numeric(df["mw"], errors="coerce")
        df["offer_price"] = pd.to_numeric(df["offer_price"], errors="coerce")
        dedupe_cols = [c for c in ["timestamp", "node", "unit", "tranche"] if c in df.columns]
        if "submission_order" in df.columns and dedupe_cols:
            df["submission_order"] = pd.to_numeric(df["submission_order"], errors="coerce")
            df = df.sort_values(["timestamp", "submission_order"]).drop_duplicates(dedupe_cols, keep="last")
        rows = []
        for timestamp, group in df.dropna(subset=["mw", "offer_price"]).groupby("timestamp"):
            total_mw = float(group["mw"].sum())
            row = {
                "timestamp": timestamp,
                "system_total_offered_mw": total_mw,
                "system_weighted_avg_offer_price": float((group["mw"] * group["offer_price"]).sum() / total_mw) if total_mw else np.nan,
                "system_median_offer_price": float(group["offer_price"].median()),
                "system_p90_offer_price": float(group["offer_price"].quantile(0.90)),
                "system_max_offer_price": float(group["offer_price"].max()),
            }
            row["system_price_spread"] = row["system_p90_offer_price"] - row["system_median_offer_price"]
            for threshold in TIGHTNESS_THRESHOLDS:
                row[f"system_offered_mw_below_{threshold}"] = float(group.loc[group["offer_price"] <= threshold, "mw"].sum())
            rows.append(row)
        if rows:
            frames.append(pd.DataFrame(rows))
    if schema:
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        (Path(config.output_dir) / "offers_schema_assumptions.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    if not frames:
        return pd.DataFrame(columns=["timestamp"])
    return pd.concat(frames, ignore_index=True).groupby("timestamp", as_index=False).sum(numeric_only=True)


def add_validated_demand_features(history: pd.DataFrame) -> pd.DataFrame:
    out = history.sort_values("timestamp").drop_duplicates("timestamp", keep="last").copy()
    out = out.set_index("timestamp").asfreq("30min")
    out["validated_system_demand_mw"] = out["validated_system_demand_mw"].ffill()
    out["validated_system_generation_mw"] = out["validated_system_generation_mw"].ffill()
    out["validated_system_demand_lag_1"] = out["validated_system_demand_mw"].shift(1)
    out["validated_system_demand_lag_2"] = out["validated_system_demand_mw"].shift(2)
    out["validated_system_demand_lag_6"] = out["validated_system_demand_mw"].shift(6)
    out["validated_system_demand_lag_12"] = out["validated_system_demand_mw"].shift(12)
    out["validated_system_demand_delta_1"] = out["validated_system_demand_mw"].shift(1) - out["validated_system_demand_mw"].shift(2)
    out["validated_system_demand_roll_mean_6"] = out["validated_system_demand_mw"].shift(1).rolling(6, min_periods=3).mean()
    out["validated_system_demand_roll_mean_12"] = out["validated_system_demand_mw"].shift(1).rolling(12, min_periods=6).mean()
    out["validated_system_demand_roll_std_12"] = out["validated_system_demand_mw"].shift(1).rolling(12, min_periods=6).std()
    for threshold in TIGHTNESS_THRESHOLDS:
        offered = out[f"system_offered_mw_below_{threshold}"]
        out[f"headroom_{threshold}"] = offered - out["validated_system_demand_mw"]
        out[f"ratio_{threshold}"] = out["validated_system_demand_mw"] / (offered + EPSILON)
    return out.reset_index()


def build_histories(config: ForecastConfig, nodes: list[str]) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    final = read_final_prices(config, nodes)
    dispatch = read_dispatch_without_system_load(config, nodes)
    cleared = read_cleared_offers(config)
    node_offers = read_offers(config, nodes)
    system_offers = read_system_offers_exp6(config)
    validated_signals_path = Path(getattr(config, "validated_signals_file"))
    validated_signals = read_locked_validated_system_signals(validated_signals_path, config)
    assumptions = {
        "validated_signals_file": str(validated_signals_path),
        "validated_demand_definition": "locked external signal: deduplicated LoadMegawatts per timestamp + PointOfConnectionCode, summed across GXPs",
        "validated_generation_definition": "locked external signal: deduplicated ClearedGenerationMegawatts per timestamp + PointOfConnectionCode, summed across GXPs",
        "removed_invalid_features": list(INVALID_FEATURE_PREFIXES) + ["sum_LoadMegawatts"],
        "weather_features_used": False,
    }
    frame = final.merge(dispatch, on=["timestamp", "node"], how="left")
    frame = frame.merge(cleared, on="timestamp", how="left")
    frame = frame.merge(node_offers, on=["timestamp", "node"], how="left")
    frame = frame.merge(system_offers, on="timestamp", how="left")
    frame = frame.merge(validated_signals, on="timestamp", how="left")
    histories = {}
    for node, group in frame.sort_values(["node", "timestamp"]).groupby("node"):
        hist = group.drop(columns=["node"]).reset_index(drop=True)
        histories[node] = add_validated_demand_features(hist)
    return histories, assumptions


def validation_report(supervised: pd.DataFrame) -> dict[str, object]:
    sample = supervised[VALIDATION_COLUMNS].head(10).copy()
    report: dict[str, object] = {
        "validation_rows": sample.to_dict(orient="records"),
        "checks": {},
        "errors": [],
    }
    demand = pd.to_numeric(supervised["validated_system_demand_mw"], errors="coerce")
    generation = pd.to_numeric(supervised["validated_system_generation_mw"], errors="coerce")
    price = pd.to_numeric(supervised["target_price"], errors="coerce")
    report["checks"]["validated_system_demand_summary"] = demand.describe().to_dict()
    report["checks"]["validated_system_generation_summary"] = generation.describe().to_dict()
    report["checks"]["demand_generation_correlation"] = float(demand.corr(generation))
    plausible_share = float(demand.between(3000, 7000).mean())
    report["checks"]["validated_demand_3000_7000_share"] = plausible_share
    if plausible_share < 0.95:
        report["errors"].append("validated_system_demand_mw is not generally between 3000 and 7000 MW")
    generation_gap = (generation - demand).abs()
    report["checks"]["demand_generation_abs_gap_summary"] = generation_gap.describe().to_dict()
    if report["checks"]["demand_generation_correlation"] < 0.9:
        report["errors"].append("validated_system_generation_mw does not closely track demand; correlation < 0.9")
    threshold_checks = {}
    for threshold in TIGHTNESS_THRESHOLDS:
        headroom = pd.to_numeric(supervised[f"headroom_{threshold}"], errors="coerce")
        ratio = pd.to_numeric(supervised[f"ratio_{threshold}"], errors="coerce")
        threshold_checks[str(threshold)] = {
            "headroom_summary": headroom.describe().to_dict(),
            "ratio_summary": ratio.describe().to_dict(),
            "headroom_positive_share": float((headroom > 0).mean()),
            "headroom_std": float(headroom.std()),
            "ratio_065_085_share": float(ratio.between(0.65, 0.85).mean()),
            "ratio_mean_in_065_085": bool(0.65 <= float(ratio.mean()) <= 0.85),
            "headroom_price_corr": float(headroom.corr(price)),
            "ratio_price_corr": float(ratio.corr(price)),
        }
        if threshold_checks[str(threshold)]["headroom_positive_share"] < 0.95:
            report["errors"].append(f"headroom_{threshold} is not consistently positive")
        if threshold_checks[str(threshold)]["headroom_std"] <= 0:
            report["errors"].append(f"headroom_{threshold} does not vary")
        if not threshold_checks[str(threshold)]["ratio_mean_in_065_085"]:
            report["errors"].append(f"ratio_{threshold} mean is outside 0.65-0.85")
        if threshold_checks[str(threshold)]["headroom_price_corr"] >= 0:
            report["errors"].append(f"headroom_{threshold} correlation with price is not directionally negative")
        if threshold_checks[str(threshold)]["ratio_price_corr"] <= 0:
            report["errors"].append(f"ratio_{threshold} correlation with price is not directionally positive")
    report["checks"]["threshold_checks"] = threshold_checks
    invalid_cols = [
        c
        for c in supervised.columns
        if c == "sum_LoadMegawatts" or any(c.startswith(prefix) for prefix in INVALID_FEATURE_PREFIXES)
    ]
    report["checks"]["invalid_feature_columns_present"] = invalid_cols
    if invalid_cols:
        report["errors"].append(f"invalid system_load_mw-dependent columns present: {invalid_cols[:20]}")
    return report


def experiment6_feature_columns(df: pd.DataFrame) -> list[str]:
    available = [c for c in EXP6_FEATURES if c in df.columns and pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().any()]
    invalid = [c for c in available if c == "sum_LoadMegawatts" or any(c.startswith(prefix) for prefix in INVALID_FEATURE_PREFIXES)]
    if invalid:
        raise ValueError(f"Invalid Experiment 6 features selected: {invalid}")
    return available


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
    validation_sample = supervised[VALIDATION_COLUMNS].head(10)
    validation_sample.to_csv(output_dir / f"{node}_validated_demand_sample.csv", index=False)
    sample_with_node = validation_sample.copy()
    sample_with_node.insert(0, "node", node)
    sample_path = output_dir / "feature_sample.csv"
    sample_with_node.to_csv(sample_path, mode="a", header=not sample_path.exists(), index=False)
    print(f"\nVALIDATED DEMAND SAMPLE {node}")
    print(validation_sample.to_string(index=False))
    report = validation_report(supervised)
    (node_dir / "validated_demand_checks.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    if report["errors"]:
        raise ValueError(f"Experiment 6 validation failed before training: {report['errors']}")
    leakage_checks(supervised)
    train, val, test = time_split(supervised, config)
    cols = experiment6_feature_columns(train)
    if len(cols) > 60:
        raise ValueError(f"Experiment 6 feature count exceeds limit: {len(cols)}")
    pd.DataFrame({"feature": cols}).to_csv(node_dir / "selected_features.csv", index=False)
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
    importance = feature_importance(registry, node)
    importance.to_csv(node_dir / "feature_importance.csv", index=False)
    return {"metrics": metrics, "buckets": buckets, "importance": importance, "runtime_seconds": runtime, "skipped_existing": False}


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 6: validated demand aggregation only.")
    parser.add_argument("--final-prices-dir", default="Data/FinalEnergyPrices")
    parser.add_argument("--dispatch-dir", default="Data/NodalPricesandVolumes")
    parser.add_argument("--cleared-offers-dir", default="Data/ClearedOffers")
    parser.add_argument("--offers-dir", default="Data/Offers")
    parser.add_argument("--gxp-ranking-file", default="Data/NetworkSupplyPoints/GXPsrankedbyDemand.csv")
    parser.add_argument("--validated-signals-file", default="Data/NetworkSupplyPoints/DemandGenerationValidated_2023.csv")
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--max-horizon", type=int, default=24)
    parser.add_argument("--model-type", choices=["lightgbm", "sklearn"], default="lightgbm")
    parser.add_argument("--n-estimators", type=int, default=35)
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default="2023-12-31")
    parser.add_argument("--output-dir", default="Experiments/Experiment 6/outputs_exp6_24h_lightgbm")
    parser.add_argument("--model-dir", default="Experiments/Experiment 6/models_exp6_24h_lightgbm")
    parser.add_argument("--min-train-rows", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_start = time.perf_counter()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not (args.skip_existing or args.resume):
        for stale in ["feature_sample.csv", "failed_nodes.csv", "skipped_nodes.csv", "before_after_comparison.csv"]:
            path = output_dir / stale
            if path.exists():
                path.unlink()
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
    object.__setattr__(base_config, "validated_signals_file", Path(args.validated_signals_file))
    nodes = read_top_gxps(Path(args.gxp_ranking_file), args.top_n)
    histories, demand_assumptions = build_histories(base_config, nodes)
    assumptions = {
        "experiment": "Experiment 6",
        "objective": "Resolve invalid demand aggregation only",
        "nodes": nodes,
        "start_date": args.start_date,
        "end_date": args.end_date,
        "max_horizon": args.max_horizon,
        "model_type": args.model_type,
        "weather_features_used": False,
        **demand_assumptions,
    }
    (output_dir / "data_assumptions.json").write_text(json.dumps(assumptions, indent=2), encoding="utf-8")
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
            pd.DataFrame(failures, columns=["node", "error"]).to_csv(output_dir / "failed_nodes.csv", index=False)
            if "validation failed before training" in str(exc):
                break
    aggregate = pd.DataFrame(metric_rows)
    aggregate.to_csv(output_dir / "node_level_metrics.csv", index=False)
    if not aggregate.empty:
        aggregate.mean(numeric_only=True).to_frame("value").to_csv(output_dir / "aggregate_metrics.csv")
        (output_dir / "evaluation_metrics.json").write_text(json.dumps(aggregate.mean(numeric_only=True).to_dict(), indent=2), encoding="utf-8")
    else:
        pd.DataFrame(columns=["metric", "value"]).to_csv(output_dir / "aggregate_metrics.csv", index=False)
        (output_dir / "evaluation_metrics.json").write_text("{}", encoding="utf-8")
    if bucket_frames:
        pd.concat(bucket_frames, ignore_index=True).to_csv(output_dir / "horizon_bucket_metrics.csv", index=False)
    else:
        pd.DataFrame().to_csv(output_dir / "horizon_bucket_metrics.csv", index=False)
    if importance_frames:
        importance = pd.concat(importance_frames, ignore_index=True)
        importance.groupby("feature", as_index=False)["importance"].mean().sort_values("importance", ascending=False).to_csv(output_dir / "feature_importance.csv", index=False)
    else:
        pd.DataFrame(columns=["feature", "importance"]).to_csv(output_dir / "feature_importance.csv", index=False)
    comparison_frames = []
    for label, path in [
        ("exp4_24h_lightgbm", Path("Experiments/Experiment 4/outputs_exp4_24h_lightgbm/node_level_metrics.csv")),
        ("exp5_24h_lightgbm", Path("Experiments/Experiment 5/outputs_exp5_24h_lightgbm/node_level_metrics.csv")),
    ]:
        if path.exists() and not aggregate.empty:
            previous = pd.read_csv(path)
            comp = previous.merge(aggregate, on="node", suffixes=("_previous", "_exp6"))
            comp.insert(0, "previous_experiment", label)
            for metric in ["mae", "rmse", "p10_p90_coverage", "spike_recall_p95", "spike_recall_300", "spike_recall_500"]:
                comp[f"delta_{metric}"] = comp[f"{metric}_exp6"] - comp[f"{metric}_previous"]
            comparison_frames.append(comp)
    if comparison_frames:
        pd.concat(comparison_frames, ignore_index=True).to_csv(output_dir / "before_after_comparison.csv", index=False)
    else:
        pd.DataFrame(columns=["previous_experiment", "node"]).to_csv(output_dir / "before_after_comparison.csv", index=False)
    pd.DataFrame(failures, columns=["node", "error"]).to_csv(output_dir / "failed_nodes.csv", index=False)
    pd.DataFrame(skipped, columns=["node", "reason"]).to_csv(output_dir / "skipped_nodes.csv", index=False)
    runtime_rows.append({"node": "__TOTAL__", "runtime_seconds": time.perf_counter() - run_start, "skipped_existing": False})
    pd.DataFrame(runtime_rows).to_csv(output_dir / "runtime_log.csv", index=False)
    print(json.dumps({"nodes_attempted": len(nodes), "nodes_completed": len(metric_rows), "nodes_failed": len(failures)}, indent=2))
    if failures:
        print(pd.DataFrame(failures).to_string(index=False))
    if not aggregate.empty:
        print(aggregate[["node", "mae", "rmse", "p10_p90_coverage", "spike_recall_p95", "spike_recall_300", "spike_recall_500"]].to_string(index=False))


if __name__ == "__main__":
    main()
