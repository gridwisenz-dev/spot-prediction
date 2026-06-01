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
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor

from src.config import ForecastConfig
from src.evaluate import HORIZON_BUCKETS, horizon_bucket, pinball_loss, smape
from src.features import WEATHER_PLACEHOLDERS, feature_columns, leakage_checks, make_supervised_frame
from src.load_data import discover_csv_files, parse_trading_datetime, standardize_column_name
from src.train import time_split


LOGGER = logging.getLogger(__name__)
warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
PRICE_BANDS = [100, 200, 300, 500, 1000]
HIGH_BANDS = [300, 500, 1000]


def read_top_gxps(path: Path, n: int) -> list[str]:
    df = pd.read_csv(path)
    cols = {standardize_column_name(c): c for c in df.columns}
    poc_col = cols.get("poc_code") or cols.get("poccode")
    demand_col = cols.get("averagedemandlast10days_mw")
    if poc_col is None:
        raise ValueError(f"Could not find POC code column in {path}")
    if demand_col:
        df[demand_col] = pd.to_numeric(df[demand_col], errors="coerce")
        df = df.sort_values(demand_col, ascending=False)
    return df[poc_col].astype(str).str.upper().head(n).tolist()


def read_final_prices(config: ForecastConfig, nodes: list[str]) -> pd.DataFrame:
    frames = []
    node_set = set(nodes)
    for file in discover_csv_files(config.final_prices_dir, start_date=config.start_date, end_date=config.end_date):
        df = pd.read_csv(file, low_memory=False).rename(columns=standardize_column_name)
        df = parse_trading_datetime(df)
        df = df.rename(columns={"pointofconnection": "node", "dollarspermegawatthour": "price"})
        df["node"] = df["node"].astype(str).str.upper()
        df = df[df["node"].isin(node_set)]
        if not df.empty:
            df["price"] = pd.to_numeric(df["price"], errors="coerce")
            frames.append(df[["timestamp", "trading_period", "node", "price"]])
    return pd.concat(frames, ignore_index=True).drop_duplicates(["timestamp", "node"], keep="last")


def read_dispatch(config: ForecastConfig, nodes: list[str]) -> pd.DataFrame:
    node_frames = []
    system_frames = []
    node_set = set(nodes)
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
        for col in ["load_mw", "initial_mw", "generation_mw", "dispatch_price"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        system_frames.append(
            df.groupby("timestamp", as_index=False).agg(
                system_load_mw=("load_mw", "sum"),
                system_generation_mw=("generation_mw", "sum"),
            )
        )
        df["node"] = df["node"].astype(str).str.upper()
        selected = df[df["node"].isin(node_set)]
        if not selected.empty:
            node_frames.append(selected[["timestamp", "node", "load_mw", "initial_mw", "generation_mw", "dispatch_price"]])
    node_df = pd.concat(node_frames, ignore_index=True).drop_duplicates(["timestamp", "node"], keep="last")
    system_df = pd.concat(system_frames, ignore_index=True).groupby("timestamp", as_index=False).sum()
    return node_df.merge(system_df, on="timestamp", how="left")


def read_cleared_offers(config: ForecastConfig) -> pd.DataFrame:
    frames = []
    for file in discover_csv_files(config.cleared_offers_dir, start_date=config.start_date, end_date=config.end_date):
        df = pd.read_csv(file, low_memory=False).rename(columns=standardize_column_name)
        df = parse_trading_datetime(df)
        if "clearedgenerationmegawatts" not in df.columns:
            continue
        df["cleared_generation_mw"] = pd.to_numeric(df["clearedgenerationmegawatts"], errors="coerce")
        frames.append(df.groupby("timestamp", as_index=False).agg(total_cleared_mw=("cleared_generation_mw", "sum")))
    return pd.concat(frames, ignore_index=True).groupby("timestamp", as_index=False).sum()


def read_offers(config: ForecastConfig, nodes: list[str]) -> pd.DataFrame:
    node_set = set(nodes)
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
            "unit": "unit",
            "tranche": "tranche",
        }
        df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
        required = {"node", "mw", "offer_price"}
        if not required.issubset(df.columns):
            continue
        df["node"] = df["node"].astype(str).str.upper()
        df = df[df["node"].isin(node_set)]
        if "product_type" in df.columns:
            df = df[df["product_type"].astype(str).str.lower().eq("energy")]
        if "product_class" in df.columns:
            df = df[df["product_class"].astype(str).str.lower().eq("injection")]
        if df.empty:
            continue
        df["mw"] = pd.to_numeric(df["mw"], errors="coerce")
        df["offer_price"] = pd.to_numeric(df["offer_price"], errors="coerce")
        if "submission_date" in df.columns and "submission_time" in df.columns:
            df["submission_ts"] = pd.to_datetime(df["submission_date"].astype(str) + " " + df["submission_time"].astype(str), errors="coerce")
            df = df[df["submission_ts"].isna() | (df["submission_ts"] <= df["timestamp"])]
        if "is_latest" in df.columns and df["is_latest"].astype(str).str.upper().eq("Y").any():
            df = df[df["is_latest"].astype(str).str.upper().eq("Y")]
        dedupe_cols = [c for c in ["timestamp", "node", "unit", "tranche"] if c in df.columns]
        if "submission_order" in df.columns and dedupe_cols:
            df["submission_order"] = pd.to_numeric(df["submission_order"], errors="coerce")
            df = df.sort_values(["timestamp", "node", "submission_order"]).drop_duplicates(dedupe_cols, keep="last")
        frames.append(aggregate_offer_supply_curve(df))
    if schema:
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        (Path(config.output_dir) / "offers_schema_assumptions.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    if not frames:
        return pd.DataFrame(columns=["timestamp", "node"])
    return pd.concat(frames, ignore_index=True).groupby(["timestamp", "node"], as_index=False).sum()


def aggregate_offer_supply_curve(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (timestamp, node), group in df.dropna(subset=["mw", "offer_price"]).groupby(["timestamp", "node"]):
        total_mw = float(group["mw"].sum())
        row = {
            "timestamp": timestamp,
            "node": node,
            "total_offered_mw": total_mw,
            "offer_count": len(group),
            "unique_participant_count": group["participantcode"].nunique() if "participantcode" in group.columns else np.nan,
            "unique_unit_count": group["unit"].nunique() if "unit" in group.columns else np.nan,
            "weighted_avg_offer_price": float((group["mw"] * group["offer_price"]).sum() / total_mw) if total_mw else np.nan,
            "min_offer_price": float(group["offer_price"].min()),
            "median_offer_price": float(group["offer_price"].median()),
            "p75_offer_price": float(group["offer_price"].quantile(0.75)),
            "p90_offer_price": float(group["offer_price"].quantile(0.90)),
            "max_offer_price": float(group["offer_price"].max()),
        }
        for band in PRICE_BANDS:
            row[f"offered_mw_below_{band}"] = float(group.loc[group["offer_price"] <= band, "mw"].sum())
        for band in HIGH_BANDS:
            row[f"offered_mw_above_{band}"] = float(group.loc[group["offer_price"] > band, "mw"].sum())
        denom = total_mw if total_mw else np.nan
        row["share_mw_below_200"] = row["offered_mw_below_200"] / denom
        row["share_mw_below_500"] = row["offered_mw_below_500"] / denom
        row["share_mw_above_300"] = row["offered_mw_above_300"] / denom
        row["share_mw_above_500"] = row["offered_mw_above_500"] / denom
        row["share_mw_above_1000"] = row["offered_mw_above_1000"] / denom
        row["price_spread"] = row["p90_offer_price"] - row["median_offer_price"]
        row["high_price_tail_spread"] = row["max_offer_price"] - row["p90_offer_price"]
        row["low_cost_supply_ratio"] = row["offered_mw_below_200"] / denom
        row["high_cost_supply_ratio"] = row["offered_mw_above_500"] / denom
        row["scarcity_offer_ratio"] = row["offered_mw_above_300"] / denom
        row["extreme_offer_ratio"] = row["offered_mw_above_1000"] / denom
        row["offer_slope_200_500"] = (500 - 200) / max(1e-6, row["offered_mw_below_500"] - row["offered_mw_below_200"])
        rows.append(row)
    return pd.DataFrame(rows)


def build_all_node_history(config: ForecastConfig, nodes: list[str]) -> dict[str, pd.DataFrame]:
    final = read_final_prices(config, nodes)
    dispatch = read_dispatch(config, nodes)
    cleared = read_cleared_offers(config)
    offers = read_offers(config, nodes)
    frame = final.merge(dispatch, on=["timestamp", "node"], how="left")
    frame = frame.merge(cleared, on="timestamp", how="left")
    frame = frame.merge(offers, on=["timestamp", "node"], how="left")
    frame = frame.sort_values(["node", "timestamp"])
    return {node: group.drop(columns=["node"]).reset_index(drop=True) for node, group in frame.groupby("node")}


def build_smoke_estimator(quantile: float, random_state: int, n_estimators: int, model_type: str):
    if model_type == "sklearn":
        model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=quantile,
            max_iter=n_estimators,
            learning_rate=0.06,
            max_leaf_nodes=15,
            random_state=random_state,
        )
        return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", model)])
    try:
        from lightgbm import LGBMRegressor

        model = LGBMRegressor(
            objective="quantile",
            alpha=quantile,
            n_estimators=n_estimators,
            learning_rate=0.06,
            num_leaves=15,
            min_child_samples=30,
            random_state=random_state,
            verbosity=-1,
            n_jobs=1,
        )
    except Exception as exc:
        if model_type == "lightgbm":
            raise RuntimeError(
                "LightGBM failed to load. On macOS install OpenMP with: brew install libomp. "
                f"Original error: {exc}"
            ) from exc
        LOGGER.warning("Using sklearn fallback for schema/feature smoke only: %s", exc)
        model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=quantile,
            max_iter=n_estimators,
            learning_rate=0.06,
            max_leaf_nodes=15,
            random_state=random_state,
        )
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", model)])


def predict_quantiles(test: pd.DataFrame, registry: dict[str, object]) -> pd.DataFrame:
    rows = []
    cols = registry["feature_columns"]
    for horizon, group in test.groupby("horizon"):
        models = registry["models"].get(int(horizon))
        if not models:
            continue
        out = group[["forecast_origin", "target_timestamp", "horizon", "target_price"]].copy()
        for q, model in models.items():
            out[f"p{int(q * 100)}"] = model.predict(group[cols])
        rows.append(out)
    pred = pd.concat(rows, ignore_index=True)
    pred["p10"] = np.minimum(pred["p10"], pred["p50"])
    pred["p90"] = np.maximum(pred["p90"], pred["p50"])
    return pred


def metric_row(pred: pd.DataFrame, spike_threshold: float, name: str = "gridwise_model") -> dict[str, float | str | int]:
    actual = pred["target_price"]
    return {
        "model": name,
        "rows_evaluated": len(pred),
        "mae": mean_absolute_error(actual, pred["p50"]),
        "rmse": float(np.sqrt(mean_squared_error(actual, pred["p50"]))),
        "smape": smape(actual, pred["p50"]),
        "pinball_p10": pinball_loss(actual, pred["p10"], 0.1),
        "pinball_p50": pinball_loss(actual, pred["p50"], 0.5),
        "pinball_p90": pinball_loss(actual, pred["p90"], 0.9),
        "p10_p90_coverage": float(((actual >= pred["p10"]) & (actual <= pred["p90"])).mean()),
        "spike_recall_p95": float(((actual >= spike_threshold) & (pred["p90"] >= spike_threshold)).sum() / max(1, (actual >= spike_threshold).sum())),
        "spike_recall_300": float(((actual > 300) & (pred["p90"] > 300)).sum() / max(1, (actual > 300).sum())),
        "spike_recall_500": float(((actual > 500) & (pred["p90"] > 500)).sum() / max(1, (actual > 500).sum())),
    }


def horizon_metrics(pred: pd.DataFrame, spike_threshold: float) -> pd.DataFrame:
    pred = pred.assign(horizon_bucket=pred["horizon"].map(horizon_bucket))
    rows = []
    for bucket, group in pred.groupby("horizon_bucket", sort=False):
        row = metric_row(group, spike_threshold)
        row["horizon_bucket"] = bucket
        rows.append(row)
    return pd.DataFrame(rows)


def baseline_predictions(test: pd.DataFrame, supervised: pd.DataFrame) -> pd.DataFrame:
    history = supervised[["forecast_origin", "price"]].dropna().drop_duplicates("forecast_origin").set_index("forecast_origin")["price"]
    out = test[["forecast_origin", "target_timestamp", "horizon", "target_price"]].copy()
    out["same_trading_period_yesterday"] = out["target_timestamp"].sub(pd.Timedelta(days=1)).map(history)
    out["same_trading_period_last_week"] = out["target_timestamp"].sub(pd.Timedelta(days=7)).map(history)
    return out


def baseline_horizon_metrics(base: pd.DataFrame, spike_threshold: float) -> pd.DataFrame:
    rows = []
    for col in ["same_trading_period_yesterday", "same_trading_period_last_week"]:
        tmp = base.dropna(subset=[col]).copy()
        tmp["p10"] = tmp[col]
        tmp["p50"] = tmp[col]
        tmp["p90"] = tmp[col]
        tmp["horizon_bucket"] = tmp["horizon"].map(horizon_bucket)
        for bucket, group in tmp.groupby("horizon_bucket", sort=False):
            row = metric_row(group, spike_threshold, col)
            row["horizon_bucket"] = bucket
            rows.append(row)
    return pd.DataFrame(rows)


def train_node(node: str, history: pd.DataFrame, args: argparse.Namespace, base_config: ForecastConfig) -> dict[str, object]:
    start_time = time.perf_counter()
    node_dir = Path(args.output_dir) / node
    model_dir = Path(args.model_dir) / node
    if (args.skip_existing or args.resume) and (node_dir / "evaluation_metrics.json").exists():
        metrics = json.loads((node_dir / "evaluation_metrics.json").read_text(encoding="utf-8"))
        buckets = pd.read_csv(node_dir / "horizon_bucket_metrics.csv")
        base_buckets = pd.read_csv(node_dir / "baseline_horizon_bucket_metrics.csv")
        return {"metrics": metrics, "buckets": buckets, "baseline_buckets": base_buckets, "runtime_seconds": 0.0, "skipped_existing": True}
    node_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    config = ForecastConfig(
        node=node,
        start_date=base_config.start_date,
        end_date=base_config.end_date,
        max_horizon=args.max_horizon,
        output_dir=node_dir,
        model_dir=model_dir,
    )
    supervised = make_supervised_frame(history, config).drop(columns=WEATHER_PLACEHOLDERS, errors="ignore")
    node_dir.mkdir(parents=True, exist_ok=True)
    supervised.head(50).to_csv(node_dir / "sample_feature_rows.csv", index=False)
    offer_cols = [c for c in supervised.columns if c.startswith(("total_offered", "offered_mw_", "share_mw_", "weighted_avg_offer", "min_offer", "median_offer", "p75_offer", "p90_offer", "max_offer", "price_spread", "high_price_tail", "low_cost", "high_cost", "scarcity_offer", "extreme_offer", "offer_slope", "unique_", "offer_count"))]
    coverage = pd.DataFrame({"feature": offer_cols, "coverage_pct": [float(supervised[c].notna().mean() * 100) for c in offer_cols]})
    coverage.to_csv(node_dir / "offers_feature_coverage.csv", index=False)
    leakage_checks(supervised)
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
    runtime_seconds = time.perf_counter() - start_time
    metrics.update({"node": node, "spike_threshold_train_p95": spike_threshold, "trained_horizons": len(registry["models"]), "model_type": args.model_type, "runtime_seconds": runtime_seconds})
    (node_dir / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    buckets = horizon_metrics(pred, spike_threshold)
    buckets.insert(0, "node", node)
    base = baseline_predictions(test, supervised)
    base_buckets = baseline_horizon_metrics(base, spike_threshold)
    base_buckets.insert(0, "node", node)
    buckets.to_csv(node_dir / "horizon_bucket_metrics.csv", index=False)
    base_buckets.to_csv(node_dir / "baseline_horizon_bucket_metrics.csv", index=False)
    return {"metrics": metrics, "buckets": buckets, "baseline_buckets": base_buckets, "runtime_seconds": runtime_seconds, "skipped_existing": False}


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 4: top-GXP Offers supply curve smoke test.")
    parser.add_argument("--final-prices-dir", default="Data/FinalEnergyPrices")
    parser.add_argument("--dispatch-dir", default="Data/NodalPricesandVolumes")
    parser.add_argument("--cleared-offers-dir", default="Data/ClearedOffers")
    parser.add_argument("--offers-dir", default="Data/Offers")
    parser.add_argument("--gxp-ranking-file", default="Data/NetworkSupplyPoints/GXPsrankedbyDemand.csv")
    parser.add_argument("--output-dir", default="outputs_exp4")
    parser.add_argument("--model-dir", default="models_exp4")
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default="2023-12-31")
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--max-horizon", type=int, default=48)
    parser.add_argument("--model-type", choices=["lightgbm", "sklearn"], default="lightgbm")
    parser.add_argument("--n-estimators", type=int, default=35)
    parser.add_argument("--min-train-rows", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_start = time.perf_counter()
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
    (output_dir / "selected_top_gxps.json").write_text(json.dumps(nodes, indent=2), encoding="utf-8")
    histories = build_all_node_history(base_config, nodes)
    failures = []
    metric_rows = []
    bucket_frames = []
    baseline_bucket_frames = []
    runtime_rows = []
    assumptions = {
        "start_date": args.start_date,
        "end_date": args.end_date,
        "top_n": args.top_n,
        "max_horizon": args.max_horizon,
        "model_type": args.model_type,
        "n_estimators": args.n_estimators,
        "weather_features_used": False,
        "offers_submission_filter": "UTCSubmissionDate/UTCSubmissionTime <= trading timestamp when columns exist; IsLatestYesNo=Y also applied when present.",
        "offers_submission_filter_leakage_risk": "medium: UTC submission timestamps are parsed naive while trading timestamps are local-naive; IsLatestYesNo may encode later revisions if submission timestamps are incomplete.",
        "selected_nodes": nodes,
    }
    (output_dir / "data_assumptions.json").write_text(json.dumps(assumptions, indent=2), encoding="utf-8")
    for node in nodes:
        try:
            history = histories.get(node)
            if history is None or history["price"].notna().sum() < args.min_train_rows:
                raise ValueError("insufficient target price history")
            result = train_node(node, history, args, base_config)
            metric_rows.append(result["metrics"])
            bucket_frames.append(result["buckets"])
            baseline_bucket_frames.append(result["baseline_buckets"])
            runtime_rows.append({"node": node, "runtime_seconds": result["runtime_seconds"], "skipped_existing": result["skipped_existing"]})
            pd.DataFrame(metric_rows).to_csv(output_dir / "node_level_metrics.csv", index=False)
            pd.DataFrame(runtime_rows).to_csv(output_dir / "runtime_log.csv", index=False)
            LOGGER.info("Finished %s", node)
        except Exception as exc:
            LOGGER.exception("Skipping %s", node)
            failures.append({"node": node, "error": str(exc)})
            pd.DataFrame(failures).to_csv(output_dir / "failed_nodes.csv", index=False)
    aggregate = pd.DataFrame(metric_rows)
    aggregate.to_csv(output_dir / "node_level_metrics.csv", index=False)
    aggregate.mean(numeric_only=True).to_frame("value").to_csv(output_dir / "aggregate_metrics.csv")
    if not aggregate.empty:
        (output_dir / "evaluation_metrics.json").write_text(json.dumps(aggregate.mean(numeric_only=True).to_dict(), indent=2), encoding="utf-8")
    else:
        (output_dir / "evaluation_metrics.json").write_text("{}", encoding="utf-8")
    if bucket_frames:
        all_buckets = pd.concat(bucket_frames, ignore_index=True)
        all_buckets.to_csv(output_dir / "horizon_bucket_metrics.csv", index=False)
    if baseline_bucket_frames:
        pd.concat(baseline_bucket_frames, ignore_index=True).to_csv(output_dir / "all_node_baseline_horizon_bucket_metrics.csv", index=False)
    metric_cols = ["mae", "rmse", "p10_p90_coverage", "spike_recall_p95", "spike_recall_300", "spike_recall_500"]
    if not aggregate.empty:
        summary = aggregate[metric_cols].agg(["mean", "median", "min"])
        summary.to_csv(output_dir / "performance_summary.csv")
        aggregate[["node", "spike_recall_p95", "spike_recall_300", "spike_recall_500"]].to_csv(output_dir / "spike_recall_distribution.csv", index=False)
    else:
        summary = pd.DataFrame()
        pd.DataFrame(columns=metric_cols).to_csv(output_dir / "performance_summary.csv", index=False)
        pd.DataFrame(columns=["node", "spike_recall_p95", "spike_recall_300", "spike_recall_500"]).to_csv(output_dir / "spike_recall_distribution.csv", index=False)
    if bucket_frames:
        offers_coverage = []
        for node in nodes:
            path = output_dir / node / "offers_feature_coverage.csv"
            if path.exists():
                cov = pd.read_csv(path)
                offers_coverage.append({"node": node, "offers_feature_coverage_pct": float(cov["coverage_pct"].mean()) if not cov.empty else 0.0})
        pd.DataFrame(offers_coverage).to_csv(output_dir / "offers_feature_coverage.csv", index=False)
    before = pd.read_csv("outputs_2023_risk/model_baseline_comparison.csv") if Path("outputs_2023_risk/model_baseline_comparison.csv").exists() else pd.DataFrame()
    comparison = {
        "experiment3_single_node": before[before["model"].eq("gridwise_model")].to_dict("records")[:1] if not before.empty else [],
        "experiment4_top40_mean": aggregate.mean(numeric_only=True).to_dict() if not aggregate.empty else {},
    }
    (output_dir / "before_after_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    pd.DataFrame(comparison.get("experiment3_single_node", [])).to_csv(output_dir / "before_after_comparison.csv", index=False)
    pd.DataFrame(failures).to_csv(output_dir / "skipped_nodes.csv", index=False)
    runtime_rows.append({"node": "__TOTAL__", "runtime_seconds": time.perf_counter() - run_start, "skipped_existing": False})
    pd.DataFrame(runtime_rows).to_csv(output_dir / "runtime_log.csv", index=False)
    print(json.dumps({"nodes_attempted": len(nodes), "nodes_completed": len(metric_rows), "nodes_failed": len(failures)}, indent=2))
    if not aggregate.empty:
        print(aggregate[["node", "mae", "rmse", "p10_p90_coverage", "spike_recall_p95", "spike_recall_300", "spike_recall_500"]].to_string(index=False))
        print(summary.to_string())


if __name__ == "__main__":
    main()
