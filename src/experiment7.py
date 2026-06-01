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
from src.experiment6 import (
    EPSILON,
    INVALID_FEATURE_PREFIXES,
    TIGHTNESS_THRESHOLDS,
    read_dispatch_without_system_load,
    read_locked_validated_system_signals,
    validation_report,
)
from src.features import WEATHER_PLACEHOLDERS, leakage_checks, make_supervised_frame
from src.load_data import discover_csv_files, parse_trading_datetime, standardize_column_name
from src.train import time_split


LOGGER = logging.getLogger(__name__)
warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

PRICE_FEATURES = [
    "price_lag_1",
    "price_lag_2",
    "price_lag_6",
    "price_roll_mean_12",
    "price_roll_std_24",
    "recent_max_price_24",
    "price_count_gt_200_last_12",
    "price_count_gt_300_last_12",
]
DEMAND_FEATURES = [
    "validated_system_demand_mw",
    "validated_system_demand_delta_1",
    "validated_system_demand_lag_1",
    "validated_system_demand_roll_mean_12",
]
TIGHTNESS_FEATURES = [
    "headroom_100",
    "ratio_100",
    "headroom_75",
    "ratio_75",
    "headroom_150",
    "ratio_150",
]
OFFER_FEATURES = [
    "system_total_offered_mw",
    "system_offered_mw_below_100",
    "system_offered_mw_below_150",
    "system_offered_mw_below_200",
    "system_weighted_avg_offer_price",
    "system_p90_offer_price",
]
CALENDAR_FEATURES = [
    "horizon_trading_period",
    "tp_sin",
    "tp_cos",
    "doy_sin",
    "doy_cos",
    "dow_sin",
    "dow_cos",
]
CANDIDATE_FEATURES = PRICE_FEATURES + DEMAND_FEATURES + TIGHTNESS_FEATURES + OFFER_FEATURES + CALENDAR_FEATURES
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
THRESHOLDS_WITH_200 = [75, 100, 150, 200]


def read_system_offers_exp7(config: ForecastConfig) -> pd.DataFrame:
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
                "system_p90_offer_price": float(group["offer_price"].quantile(0.90)),
            }
            for threshold in THRESHOLDS_WITH_200:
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


def add_exp7_demand_tightness(history: pd.DataFrame) -> pd.DataFrame:
    out = history.sort_values("timestamp").drop_duplicates("timestamp", keep="last").copy()
    out = out.set_index("timestamp").asfreq("30min")
    out["validated_system_demand_mw"] = out["validated_system_demand_mw"].ffill()
    out["validated_system_generation_mw"] = out["validated_system_generation_mw"].ffill()
    out["validated_system_demand_lag_1"] = out["validated_system_demand_mw"].shift(1)
    out["validated_system_demand_delta_1"] = out["validated_system_demand_mw"].shift(1) - out["validated_system_demand_mw"].shift(2)
    out["validated_system_demand_roll_mean_12"] = out["validated_system_demand_mw"].shift(1).rolling(12, min_periods=6).mean()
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
    system_offers = read_system_offers_exp7(config)
    validated_signals_path = Path(getattr(config, "validated_signals_file"))
    validated_signals = read_locked_validated_system_signals(validated_signals_path, config)
    frame = final.merge(dispatch, on=["timestamp", "node"], how="left")
    frame = frame.merge(cleared, on="timestamp", how="left")
    frame = frame.merge(node_offers, on=["timestamp", "node"], how="left")
    frame = frame.merge(system_offers, on="timestamp", how="left")
    frame = frame.merge(validated_signals, on="timestamp", how="left")
    histories = {}
    for node, group in frame.sort_values(["node", "timestamp"]).groupby("node"):
        histories[node] = add_exp7_demand_tightness(group.drop(columns=["node"]).reset_index(drop=True))
    assumptions = {
        "validated_signals_file": str(validated_signals_path),
        "validated_demand_definition": "locked external signal from Experiment 6 analytics",
        "validated_generation_definition": "locked external signal from Experiment 6 analytics",
        "candidate_feature_count": len(CANDIDATE_FEATURES),
        "weather_features_used": False,
        "removed_invalid_features": list(INVALID_FEATURE_PREFIXES) + ["sum_LoadMegawatts"],
    }
    return histories, assumptions


def available_candidate_features(df: pd.DataFrame) -> list[str]:
    cols = [c for c in CANDIDATE_FEATURES if c in df.columns and pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().any()]
    invalid = [c for c in cols if c == "sum_LoadMegawatts" or any(c.startswith(prefix) for prefix in INVALID_FEATURE_PREFIXES)]
    if invalid:
        raise ValueError(f"Invalid Experiment 7 features selected: {invalid}")
    return cols


def feature_priority(feature: str) -> tuple[int, str]:
    preferred = {
        "headroom_100": 0,
        "ratio_100": 1,
        "validated_system_demand_mw": 2,
        "validated_system_demand_delta_1": 3,
        "price_lag_1": 4,
        "price_lag_2": 5,
        "price_lag_6": 6,
        "price_roll_mean_12": 7,
        "price_roll_std_24": 8,
        "recent_max_price_24": 9,
        "price_count_gt_200_last_12": 10,
        "price_count_gt_300_last_12": 11,
        "system_offered_mw_below_100": 12,
        "system_offered_mw_below_150": 13,
    }
    if feature in preferred:
        return preferred[feature], feature
    if feature.startswith("ratio_") or feature.startswith("headroom_"):
        return 20, feature
    if "roll" in feature:
        return 40, feature
    if feature.startswith("horizon_"):
        return 50, feature
    return 30, feature


def prune_correlations(train_df: pd.DataFrame, features: list[str], threshold: float) -> tuple[list[str], pd.DataFrame]:
    corr = train_df[features].corr(numeric_only=True).abs()
    keep = set(features)
    rows = []
    for i, feature_a in enumerate(features):
        if feature_a not in keep:
            continue
        for feature_b in features[i + 1 :]:
            if feature_b not in keep:
                continue
            value = corr.loc[feature_a, feature_b]
            if pd.isna(value) or value <= threshold:
                continue
            drop, retain = sorted([feature_a, feature_b], key=feature_priority, reverse=True)
            keep.discard(drop)
            rows.append(
                {
                    "feature_a": feature_a,
                    "feature_b": feature_b,
                    "correlation": float(value),
                    "feature_dropped": drop,
                    "reason": f"abs correlation > {threshold}; kept {retain} by interpretability priority",
                }
            )
    pruned = [f for f in features if f in keep]
    return pruned, pd.DataFrame(rows)


def train_registry(train: pd.DataFrame, cols: list[str], args: argparse.Namespace) -> dict[str, object]:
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
    return registry


def train_node(
    node: str,
    supervised: pd.DataFrame,
    cols: list[str],
    args: argparse.Namespace,
    model_dir: Path,
    stage: str,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame, dict[str, object]]:
    start = time.perf_counter()
    train, val, test = time_split(supervised, ForecastConfig(node=node, max_horizon=args.max_horizon))
    registry = train_registry(train, cols, args)
    model_dir.mkdir(parents=True, exist_ok=True)
    with (model_dir / f"{stage}_model_registry.pkl").open("wb") as f:
        pickle.dump(registry, f)
    pred = predict_quantiles(test, registry)
    spike_threshold = float(train["target_price"].quantile(0.95))
    metrics = metric_row(pred, spike_threshold)
    metrics.update(
        {
            "node": node,
            "model_type": args.model_type,
            "trained_horizons": len(registry["models"]),
            "runtime_seconds": time.perf_counter() - start,
            "spike_threshold_train_p95": spike_threshold,
            "feature_count": len(cols),
            "stage": stage,
        }
    )
    buckets = horizon_metrics(pred, spike_threshold)
    buckets.insert(0, "node", node)
    base = baseline_predictions(test, supervised)
    baseline_buckets = baseline_horizon_metrics(base, spike_threshold)
    importance = feature_importance(registry, node)
    return metrics, buckets, importance, {"baseline_buckets": baseline_buckets}


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 7: subtractive feature hygiene.")
    parser.add_argument("--final-prices-dir", default="Data/FinalEnergyPrices")
    parser.add_argument("--dispatch-dir", default="Data/NodalPricesandVolumes")
    parser.add_argument("--cleared-offers-dir", default="Data/ClearedOffers")
    parser.add_argument("--offers-dir", default="Data/Offers")
    parser.add_argument("--gxp-ranking-file", default="Data/NetworkSupplyPoints/GXPsrankedbyDemand.csv")
    parser.add_argument("--validated-signals-file", default="Data/NetworkSupplyPoints/DemandGenerationValidated_2023.csv")
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--max-horizon", type=int, default=24)
    parser.add_argument("--model-type", choices=["lightgbm"], default="lightgbm")
    parser.add_argument("--n-estimators", type=int, default=35)
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default="2023-12-31")
    parser.add_argument("--output-dir", default="outputs_exp7_feature_hygiene")
    parser.add_argument("--model-dir", default="models_exp7_feature_hygiene")
    parser.add_argument("--min-train-rows", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--corr-threshold", type=float, default=0.90)
    parser.add_argument("--importance-prune-frac", type=float, default=0.30)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_start = time.perf_counter()
    output_dir = Path(args.output_dir)
    model_dir = Path(args.model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    for stale in output_dir.glob("*.csv"):
        stale.unlink()
    for stale in output_dir.glob("*.json"):
        stale.unlink()

    config = ForecastConfig(
        final_prices_dir=Path(args.final_prices_dir),
        dispatch_dir=Path(args.dispatch_dir),
        cleared_offers_dir=Path(args.cleared_offers_dir),
        output_dir=output_dir,
        model_dir=model_dir,
        start_date=args.start_date,
        end_date=args.end_date,
        max_horizon=args.max_horizon,
    )
    object.__setattr__(config, "offers_dir", Path(args.offers_dir))
    object.__setattr__(config, "validated_signals_file", Path(args.validated_signals_file))
    nodes = read_top_gxps(Path(args.gxp_ranking_file), args.top_n)
    histories, assumptions = build_histories(config, nodes)

    supervised_by_node = {}
    train_frames = []
    sample_frames = []
    for node in nodes:
        supervised = make_supervised_frame(histories[node], ForecastConfig(node=node, max_horizon=args.max_horizon)).drop(columns=WEATHER_PLACEHOLDERS, errors="ignore")
        leakage_checks(supervised)
        report = validation_report(supervised)
        if report["errors"]:
            raise ValueError(f"Experiment 7 validation failed for {node}: {report['errors']}")
        supervised_by_node[node] = supervised
        train, _, _ = time_split(supervised, ForecastConfig(node=node, max_horizon=args.max_horizon))
        train_frames.append(train)
        sample = supervised[["forecast_origin", "target_price"] + [c for c in VALIDATION_COLUMNS if c in supervised.columns]].head(10)
        sample.insert(0, "node", node)
        sample_frames.append(sample)
    pd.concat(sample_frames, ignore_index=True).to_csv(output_dir / "feature_sample.csv", index=False)

    combined_train = pd.concat(train_frames, ignore_index=True)
    initial_features = available_candidate_features(combined_train)
    corr_features, corr_report = prune_correlations(combined_train, initial_features, args.corr_threshold)
    corr_report.to_csv(output_dir / "correlation_pruning_report.csv", index=False)

    before_metrics = []
    before_importance_frames = []
    for node, supervised in supervised_by_node.items():
        metrics, buckets, importance, extras = train_node(node, supervised, corr_features, args, model_dir / node, "before_importance_pruning")
        before_metrics.append(metrics)
        before_importance_frames.append(importance)
        LOGGER.info("Initial training finished %s", node)
    importance_before = pd.concat(before_importance_frames, ignore_index=True)
    importance_before_agg = importance_before.groupby("feature", as_index=False)["importance"].mean().sort_values("importance", ascending=False)
    importance_before_agg.to_csv(output_dir / "feature_importance_before.csv", index=False)

    n_drop = max(1, int(round(len(corr_features) * args.importance_prune_frac)))
    protected = {"headroom_100", "ratio_100", "validated_system_demand_mw", "price_lag_1", "horizon_trading_period"}
    drop_candidates = importance_before_agg.sort_values("importance", ascending=True)
    pruned = []
    for feature in drop_candidates["feature"]:
        if feature in protected:
            continue
        if feature in corr_features:
            pruned.append(feature)
        if len(pruned) >= n_drop:
            break
    final_features = [f for f in corr_features if f not in set(pruned)]
    pd.DataFrame({"feature": pruned, "reason": "bottom importance after initial training"}).to_csv(output_dir / "pruned_features.csv", index=False)
    pd.DataFrame({"feature": final_features}).to_csv(output_dir / "final_feature_list.csv", index=False)

    final_metrics = []
    bucket_frames = []
    final_importance_frames = []
    runtime_rows = []
    for node, supervised in supervised_by_node.items():
        start = time.perf_counter()
        metrics, buckets, importance, extras = train_node(node, supervised, final_features, args, model_dir / node, "final")
        final_metrics.append(metrics)
        bucket_frames.append(buckets)
        final_importance_frames.append(importance)
        runtime_rows.append({"node": node, "runtime_seconds": time.perf_counter() - start})
        LOGGER.info("Final training finished %s", node)
    final = pd.DataFrame(final_metrics)
    final.to_csv(output_dir / "node_level_metrics.csv", index=False)
    final.mean(numeric_only=True).to_frame("value").to_csv(output_dir / "aggregate_metrics.csv")
    (output_dir / "evaluation_metrics.json").write_text(json.dumps(final.mean(numeric_only=True).to_dict(), indent=2), encoding="utf-8")
    pd.concat(bucket_frames, ignore_index=True).to_csv(output_dir / "horizon_bucket_metrics.csv", index=False)
    importance_after = pd.concat(final_importance_frames, ignore_index=True)
    importance_after_agg = importance_after.groupby("feature", as_index=False)["importance"].mean().sort_values("importance", ascending=False)
    importance_after_agg.to_csv(output_dir / "feature_importance_after.csv", index=False)

    exp6_path = Path("Experiments/Experiment 6/outputs_exp6_24h_lightgbm/node_level_metrics.csv")
    if exp6_path.exists():
        exp6 = pd.read_csv(exp6_path)
        comp = exp6.merge(final, on="node", suffixes=("_exp6", "_exp7"))
        for metric in ["mae", "rmse", "p10_p90_coverage", "spike_recall_p95", "spike_recall_300", "spike_recall_500"]:
            comp[f"delta_{metric}"] = comp[f"{metric}_exp7"] - comp[f"{metric}_exp6"]
        comp.to_csv(output_dir / "before_after_comparison.csv", index=False)
    else:
        pd.DataFrame(columns=["node"]).to_csv(output_dir / "before_after_comparison.csv", index=False)

    runtime_rows.append({"node": "__TOTAL__", "runtime_seconds": time.perf_counter() - run_start})
    pd.DataFrame(runtime_rows).to_csv(output_dir / "runtime_log.csv", index=False)
    summary = {
        "experiment": "Experiment 7",
        "nodes": nodes,
        **assumptions,
        "feature_count_before_pruning": len(initial_features),
        "feature_count_after_correlation_pruning": len(corr_features),
        "feature_count_after_importance_pruning": len(final_features),
        "correlation_features_dropped": int(len(initial_features) - len(corr_features)),
        "importance_features_dropped": int(len(pruned)),
        "top20_final_features": importance_after_agg.head(20).to_dict(orient="records"),
        "tightness_final_importance": importance_after_agg[importance_after_agg["feature"].str.contains("headroom_|ratio_", regex=True)].to_dict(orient="records"),
    }
    (output_dir / "feature_hygiene_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "data_assumptions.json").write_text(json.dumps(assumptions, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["feature_count_before_pruning", "feature_count_after_correlation_pruning", "feature_count_after_importance_pruning"]}, indent=2))
    print(final[["node", "mae", "rmse", "p10_p90_coverage", "spike_recall_p95", "spike_recall_300", "spike_recall_500"]].to_string(index=False))
    print("\nTop 20 final features")
    print(importance_after_agg.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
