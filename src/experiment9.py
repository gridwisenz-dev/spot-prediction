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
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.config import ForecastConfig
from src.evaluate import pinball_loss, smape
from src.experiment4 import build_smoke_estimator, read_final_prices, read_top_gxps
from src.experiment6 import EPSILON, INVALID_FEATURE_PREFIXES, read_dispatch_without_system_load
from src.features import WEATHER_PLACEHOLDERS, leakage_checks, make_supervised_frame
from src.load_data import discover_csv_files, parse_trading_datetime, standardize_column_name


LOGGER = logging.getLogger(__name__)
warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

TIGHTNESS_THRESHOLDS = [75, 100, 150]
OFFER_THRESHOLDS = [75, 100, 150, 200]
QUANTILES = (0.1, 0.5, 0.9)
HORIZON_BUCKETS = [(1, 6), (7, 12), (13, 24)]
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

PRICE_FEATURES = [
    "price_lag_1",
    "price_lag_2",
    "price_lag_6",
    "price_roll_mean_12",
    "price_roll_mean_24",
    "price_roll_std_24",
    "price_roll_std_48",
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
OFFER_FEATURES = [
    "system_total_offered_mw",
    "system_offered_mw_below_75",
    "system_offered_mw_below_100",
    "system_offered_mw_below_150",
    "system_offered_mw_below_200",
    "system_weighted_avg_offer_price",
    "system_p90_offer_price",
]
TIGHTNESS_FEATURES = [
    "headroom_75",
    "headroom_100",
    "headroom_150",
    "ratio_75",
    "ratio_100",
    "ratio_150",
]
CALENDAR_FEATURES = [
    "horizon_trading_period",
    "tp_sin",
    "tp_cos",
    "doy_sin",
    "doy_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
]
CANDIDATE_FEATURES = PRICE_FEATURES + DEMAND_FEATURES + OFFER_FEATURES + TIGHTNESS_FEATURES + CALENDAR_FEATURES
FEATURE_SAMPLE_COLUMNS = [
    "forecast_origin",
    "target_timestamp",
    "target_price",
    "validated_system_demand_mw",
    "validated_system_generation_mw",
    "system_offered_mw_below_100",
    "system_offered_mw_below_150",
    "headroom_100",
    "ratio_100",
    "price_lag_1",
    "price_roll_mean_12",
]


def trading_period_from_timestamp(ts: pd.Series) -> pd.Series:
    return ((ts.dt.hour * 60 + ts.dt.minute) // 30 + 1).astype(int)


def horizon_bucket(horizon: int) -> str:
    for lo, hi in HORIZON_BUCKETS:
        if lo <= int(horizon) <= hi:
            return f"{lo}-{hi}"
    return "other"


def season_from_timestamp(ts: pd.Series) -> pd.Series:
    return ts.dt.month.map(NZ_SEASON_BY_MONTH)


def read_validated_system_signals(path: Path, config: ForecastConfig) -> pd.DataFrame:
    df = pd.read_csv(path).rename(columns=standardize_column_name)
    required = {"tradingdate", "tradingperiodnumber", "validated_system_demand_mw", "validated_system_generation_mw"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path} is missing required columns: {sorted(required - set(df.columns))}")
    df = parse_trading_datetime(df)
    df["validated_system_demand_mw"] = pd.to_numeric(df["validated_system_demand_mw"], errors="coerce")
    df["validated_system_generation_mw"] = pd.to_numeric(df["validated_system_generation_mw"], errors="coerce")
    df = df[["timestamp", "validated_system_demand_mw", "validated_system_generation_mw"]].drop_duplicates("timestamp", keep="last")
    if config.start_date:
        df = df[df["timestamp"] >= pd.Timestamp(config.start_date)]
    if config.end_date:
        df = df[df["timestamp"] < pd.Timestamp(config.end_date) + pd.Timedelta(days=1)]
    return df.sort_values("timestamp")


def aggregate_dispatch_demand(config: ForecastConfig) -> pd.DataFrame:
    frames = []
    schema = None
    for file in discover_csv_files(config.dispatch_dir, start_date=config.start_date, end_date=config.end_date):
        df = pd.read_csv(file, low_memory=False).rename(columns=standardize_column_name)
        schema = schema or {"file": str(file), "columns": df.columns.tolist()}
        df = parse_trading_datetime(df)
        rename = {"pointofconnectioncode": "node", "loadmegawatts": "load_mw"}
        df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
        if not {"timestamp", "node", "load_mw"}.issubset(df.columns):
            continue
        df["node"] = df["node"].astype(str).str.upper()
        df["load_mw"] = pd.to_numeric(df["load_mw"], errors="coerce")
        frames.append(df.groupby(["timestamp", "node"], as_index=False)["load_mw"].mean())
    if schema:
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        (Path(config.output_dir) / "dispatch_schema_assumptions.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    if not frames:
        return pd.DataFrame(columns=["timestamp", "validated_system_demand_mw"])
    deduped = pd.concat(frames, ignore_index=True).groupby(["timestamp", "node"], as_index=False)["load_mw"].mean()
    return deduped.groupby("timestamp", as_index=False).agg(validated_system_demand_mw=("load_mw", "sum"))


def aggregate_cleared_generation(config: ForecastConfig) -> pd.DataFrame:
    frames = []
    schema = None
    for file in discover_csv_files(config.cleared_offers_dir, start_date=config.start_date, end_date=config.end_date):
        df = pd.read_csv(file, low_memory=False).rename(columns=standardize_column_name)
        schema = schema or {"file": str(file), "columns": df.columns.tolist()}
        df = parse_trading_datetime(df)
        rename = {
            "pointofconnectioncode": "node",
            "pointofconnection": "node",
            "clearedgenerationmegawatts": "generation_mw",
            "generationmegawatts": "generation_mw",
        }
        df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
        if not {"timestamp", "node", "generation_mw"}.issubset(df.columns):
            continue
        if "productclass" in df.columns:
            df = df[df["productclass"].astype(str).str.lower().eq("injection")]
        df["node"] = df["node"].astype(str).str.upper()
        df["generation_mw"] = pd.to_numeric(df["generation_mw"], errors="coerce")
        frames.append(df.groupby(["timestamp", "node"], as_index=False)["generation_mw"].mean())
    if schema:
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        (Path(config.output_dir) / "cleared_offers_schema_assumptions.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    if not frames:
        return pd.DataFrame(columns=["timestamp", "validated_system_generation_mw"])
    deduped = pd.concat(frames, ignore_index=True).groupby(["timestamp", "node"], as_index=False)["generation_mw"].mean()
    return deduped.groupby("timestamp", as_index=False).agg(validated_system_generation_mw=("generation_mw", "sum"))


def read_system_offers_exp9(config: ForecastConfig) -> pd.DataFrame:
    try:
        import pyarrow.csv as pacsv
    except Exception:  # pragma: no cover - pandas fallback remains available.
        pacsv = None
    frames = []
    schema = None
    for file in discover_csv_files(config.offers_dir, start_date=config.start_date, end_date=config.end_date):
        wanted = [
            "TradingDate",
            "TradingPeriod",
            "Megawatts",
            "DollarsPerMegawattHour",
            "IsLatestYesNo",
            "UTCSubmissionDate",
            "UTCSubmissionTime",
            "SubmissionOrder",
            "ProductType",
            "ProductClass",
            "PointOfConnection",
            "Unit",
            "Tranche",
        ]
        if pacsv is not None:
            try:
                table = pacsv.read_csv(file, convert_options=pacsv.ConvertOptions(include_columns=wanted, include_missing_columns=True))
                df = table.to_pandas().rename(columns=standardize_column_name)
            except Exception as exc:
                LOGGER.warning("PyArrow Offers read failed for %s; falling back to pandas usecols. Error: %s", file, exc)
                df = pd.read_csv(file, low_memory=False, usecols=lambda c: c in wanted).rename(columns=standardize_column_name)
        else:
            df = pd.read_csv(file, low_memory=False, usecols=lambda c: c in wanted).rename(columns=standardize_column_name)
        schema = schema or {"file": str(file), "columns": df.columns.tolist(), "reader": "pyarrow_selected_columns" if pacsv is not None else "pandas"}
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
        df = df.dropna(subset=["timestamp", "mw", "offer_price"])
        dedupe_cols = [c for c in ["timestamp", "node", "unit", "tranche"] if c in df.columns]
        if "submission_order" in df.columns and dedupe_cols:
            df["submission_order"] = pd.to_numeric(df["submission_order"], errors="coerce")
            df = df.sort_values(["timestamp", "submission_order"]).drop_duplicates(dedupe_cols, keep="last")
        if df.empty:
            continue
        df["weighted_offer_value"] = df["mw"] * df["offer_price"]
        for threshold in OFFER_THRESHOLDS:
            df[f"mw_below_{threshold}"] = np.where(df["offer_price"] <= threshold, df["mw"], 0.0)
        grouped = df.groupby("timestamp", as_index=False).agg(
            system_total_offered_mw=("mw", "sum"),
            system_weighted_offer_value=("weighted_offer_value", "sum"),
            system_p90_offer_price=("offer_price", lambda x: float(x.quantile(0.90))),
            **{f"system_offered_mw_below_{threshold}": (f"mw_below_{threshold}", "sum") for threshold in OFFER_THRESHOLDS},
        )
        grouped["system_weighted_avg_offer_price"] = grouped["system_weighted_offer_value"] / grouped["system_total_offered_mw"].replace(0, np.nan)
        frames.append(grouped.drop(columns=["system_weighted_offer_value"]))
    if schema:
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        (Path(config.output_dir) / "offers_schema_assumptions.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    if not frames:
        return pd.DataFrame(columns=["timestamp"])
    combined = pd.concat(frames, ignore_index=True)
    numeric_cols = [c for c in combined.columns if c != "timestamp"]
    return combined.groupby("timestamp", as_index=False)[numeric_cols].mean()


def create_validated_system_signals(config: ForecastConfig, output_path: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    demand = aggregate_dispatch_demand(config)
    generation = aggregate_cleared_generation(config)
    signals = demand.merge(generation, on="timestamp", how="inner").sort_values("timestamp")
    if signals.empty:
        raise ValueError("Could not create validated 2023-2025 demand/generation signals")
    signals["TradingDate"] = signals["timestamp"].dt.date.astype(str)
    signals["TradingPeriodNumber"] = trading_period_from_timestamp(signals["timestamp"])
    out = signals[["TradingDate", "TradingPeriodNumber", "validated_system_demand_mw", "validated_system_generation_mw"]]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    summary = {
        "validated_signals_file": str(output_path),
        "definition": "Demand: mean LoadMegawatts per timestamp + PointOfConnectionCode, summed across GXPs. Generation: mean ClearedGenerationMegawatts per timestamp + PointOfConnectionCode, summed across GXPs.",
        "rows": int(len(signals)),
        "min_timestamp": str(signals["timestamp"].min()),
        "max_timestamp": str(signals["timestamp"].max()),
        "demand_min": float(signals["validated_system_demand_mw"].min()),
        "demand_mean": float(signals["validated_system_demand_mw"].mean()),
        "demand_max": float(signals["validated_system_demand_mw"].max()),
        "generation_min": float(signals["validated_system_generation_mw"].min()),
        "generation_mean": float(signals["validated_system_generation_mw"].mean()),
        "generation_max": float(signals["validated_system_generation_mw"].max()),
        "demand_generation_correlation": float(signals["validated_system_demand_mw"].corr(signals["validated_system_generation_mw"])),
    }
    return signals[["timestamp", "validated_system_demand_mw", "validated_system_generation_mw"]], summary


def add_validated_demand_and_tightness(history: pd.DataFrame) -> pd.DataFrame:
    out = history.sort_values("timestamp").drop_duplicates("timestamp", keep="last").copy()
    out = out.set_index("timestamp").asfreq("30min")
    ffill_cols = [
        "price",
        "validated_system_demand_mw",
        "validated_system_generation_mw",
        "system_total_offered_mw",
        "system_weighted_avg_offer_price",
        "system_p90_offer_price",
    ] + [f"system_offered_mw_below_{threshold}" for threshold in OFFER_THRESHOLDS]
    for col in ffill_cols:
        if col in out.columns:
            out[col] = out[col].ffill()
    out["validated_system_demand_lag_1"] = out["validated_system_demand_mw"].shift(1)
    out["validated_system_demand_delta_1"] = out["validated_system_demand_mw"].shift(1) - out["validated_system_demand_mw"].shift(2)
    out["validated_system_demand_roll_mean_12"] = out["validated_system_demand_mw"].shift(1).rolling(12, min_periods=6).mean()
    for threshold in TIGHTNESS_THRESHOLDS:
        offered = out[f"system_offered_mw_below_{threshold}"]
        out[f"headroom_{threshold}"] = offered - out["validated_system_demand_mw"]
        out[f"ratio_{threshold}"] = (out["validated_system_demand_mw"] / (offered + EPSILON)).replace([np.inf, -np.inf], np.nan).clip(0, 5)
    return out.reset_index()


def build_histories(config: ForecastConfig, nodes: list[str], validated_signals: pd.DataFrame) -> dict[str, pd.DataFrame]:
    final = read_final_prices(config, nodes)
    dispatch = read_dispatch_without_system_load(config, nodes)
    system_offers = read_system_offers_exp9(config)
    frame = final.merge(dispatch, on=["timestamp", "node"], how="left")
    frame = frame.merge(system_offers, on="timestamp", how="left")
    frame = frame.merge(validated_signals, on="timestamp", how="left")
    histories = {}
    for node, group in frame.sort_values(["node", "timestamp"]).groupby("node"):
        histories[node] = add_validated_demand_and_tightness(group.drop(columns=["node"]).reset_index(drop=True))
    return histories


def fixed_time_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    origin = pd.to_datetime(df["forecast_origin"])
    train = df[(origin >= "2023-01-01") & (origin < "2024-07-01")].copy()
    val = df[(origin >= "2024-07-01") & (origin < "2025-01-01")].copy()
    test = df[(origin >= "2025-01-01") & (origin < "2026-01-01")].copy()
    return train, val, test


def available_features(df: pd.DataFrame) -> list[str]:
    cols = [c for c in CANDIDATE_FEATURES if c in df.columns and pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().any()]
    invalid = [c for c in cols if c == "sum_LoadMegawatts" or any(c.startswith(prefix) for prefix in INVALID_FEATURE_PREFIXES)]
    if invalid:
        raise ValueError(f"Invalid Experiment 9 features selected: {invalid}")
    return cols


def feature_priority(feature: str) -> tuple[int, str]:
    preferred = {
        "headroom_100": 0,
        "ratio_100": 1,
        "validated_system_demand_mw": 2,
        "validated_system_demand_delta_1": 3,
        "validated_system_demand_lag_1": 4,
        "price_lag_1": 5,
        "price_lag_2": 6,
        "price_lag_6": 7,
        "price_roll_mean_12": 8,
        "price_roll_mean_24": 9,
        "price_roll_std_24": 10,
        "price_roll_std_48": 11,
        "recent_max_price_24": 12,
        "price_count_gt_200_last_12": 13,
        "price_count_gt_300_last_12": 14,
        "system_offered_mw_below_100": 15,
        "system_offered_mw_below_150": 16,
        "system_offered_mw_below_200": 17,
        "system_total_offered_mw": 18,
        "system_weighted_avg_offer_price": 19,
        "system_p90_offer_price": 20,
    }
    if feature in preferred:
        return preferred[feature], feature
    if feature in {"month_cos", "month_sin"}:
        return 60, feature
    if feature.startswith("horizon_"):
        return 55, feature
    if feature.startswith("ratio_") or feature.startswith("headroom_"):
        return 35, feature
    return 40, feature


def prune_correlations(train_df: pd.DataFrame, features: list[str], threshold: float, max_features: int) -> tuple[list[str], pd.DataFrame]:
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
                    "reason": f"abs correlation > {threshold}; kept {retain} by Experiment 9 interpretability priority",
                }
            )
    pruned = [f for f in features if f in keep]
    while len(pruned) > max_features:
        drop = sorted(pruned, key=feature_priority, reverse=True)[0]
        pruned.remove(drop)
        rows.append(
            {
                "feature_a": drop,
                "feature_b": "",
                "correlation": np.nan,
                "feature_dropped": drop,
                "reason": f"light feature-count hygiene to stay near {max_features} features",
            }
        )
    return pruned, pd.DataFrame(rows)


def validate_feature_table(supervised: pd.DataFrame) -> dict[str, object]:
    sample = supervised[FEATURE_SAMPLE_COLUMNS].head(10).copy()
    demand = pd.to_numeric(supervised["validated_system_demand_mw"], errors="coerce")
    generation = pd.to_numeric(supervised["validated_system_generation_mw"], errors="coerce")
    headroom = pd.to_numeric(supervised["headroom_100"], errors="coerce")
    ratio = pd.to_numeric(supervised["ratio_100"], errors="coerce")
    invalid_cols = [
        c
        for c in supervised.columns
        if c == "sum_LoadMegawatts" or any(c.startswith(prefix) for prefix in INVALID_FEATURE_PREFIXES)
    ]
    report = {
        "sample": sample.to_dict(orient="records"),
        "checks": {
            "demand_summary": demand.describe().to_dict(),
            "generation_summary": generation.describe().to_dict(),
            "demand_3000_7000_share": float(demand.between(3000, 7000).mean()),
            "demand_generation_correlation": float(demand.corr(generation)),
            "headroom_100_summary": headroom.describe().to_dict(),
            "headroom_100_positive_share": float((headroom > 0).mean()),
            "ratio_100_summary": ratio.describe().to_dict(),
            "ratio_100_finite_share": float(np.isfinite(ratio).mean()),
            "system_load_columns_present": invalid_cols,
        },
        "errors": [],
    }
    if report["checks"]["demand_3000_7000_share"] < 0.95:
        report["errors"].append("validated_system_demand_mw is not generally between 3000 and 7000 MW")
    if report["checks"]["demand_generation_correlation"] < 0.9:
        report["errors"].append("validated_system_generation_mw does not closely track demand; correlation < 0.9")
    if report["checks"]["headroom_100_positive_share"] < 0.90 or float(headroom.std()) <= 0:
        report["errors"].append("headroom_100 is not positive and variable enough for Experiment 9")
    ratio_median = float(ratio.median())
    if not (0.4 <= ratio_median <= 1.5):
        report["errors"].append(f"ratio_100 median is outside a realistic operating range: {ratio_median:.3f}")
    if invalid_cols:
        report["errors"].append(f"invalid system_load_mw-dependent columns present: {invalid_cols[:20]}")
    return report


def train_registry(train: pd.DataFrame, cols: list[str], args: argparse.Namespace) -> dict[str, object]:
    registry = {"feature_columns": cols, "models": {}, "quantiles": QUANTILES, "max_horizon": args.max_horizon}
    for horizon in range(1, args.max_horizon + 1):
        h_train = train[train["horizon"] == horizon]
        if len(h_train) < args.min_train_rows:
            continue
        registry["models"][horizon] = {}
        for q in QUANTILES:
            model = build_smoke_estimator(q, args.random_state, args.n_estimators, "lightgbm")
            model.fit(h_train[cols], h_train["target_price"])
            registry["models"][horizon][q] = model
    return registry


def predict_quantiles(df: pd.DataFrame, registry: dict[str, object], node: str, split: str) -> pd.DataFrame:
    rows = []
    cols = registry["feature_columns"]
    for horizon, group in df.groupby("horizon"):
        models = registry["models"].get(int(horizon))
        if not models:
            continue
        out = group[["forecast_origin", "target_timestamp", "horizon", "target_price"]].copy()
        for q, model in models.items():
            out[f"p{int(q * 100)}_prediction"] = model.predict(group[cols])
        rows.append(out)
    if not rows:
        return pd.DataFrame()
    pred = pd.concat(rows, ignore_index=True)
    pred["p10_prediction"] = np.minimum(pred["p10_prediction"], pred["p50_prediction"])
    pred["p90_prediction"] = np.maximum(pred["p90_prediction"], pred["p50_prediction"])
    pred.insert(0, "node", node)
    pred.insert(1, "split", split)
    pred["season"] = season_from_timestamp(pd.to_datetime(pred["target_timestamp"]))
    pred["horizon_bucket"] = pred["horizon"].map(horizon_bucket)
    return pred


def metric_row(pred: pd.DataFrame, spike_threshold: float) -> dict[str, float | int]:
    actual = pred["target_price"]
    p10 = pred["p10_prediction"]
    p50 = pred["p50_prediction"]
    p90 = pred["p90_prediction"]
    return {
        "rows_evaluated": int(len(pred)),
        "mae": float(mean_absolute_error(actual, p50)),
        "rmse": float(np.sqrt(mean_squared_error(actual, p50))),
        "smape": smape(actual, p50),
        "pinball_p10": pinball_loss(actual, p10, 0.1),
        "pinball_p50": pinball_loss(actual, p50, 0.5),
        "pinball_p90": pinball_loss(actual, p90, 0.9),
        "p10_p90_coverage": float(((actual >= p10) & (actual <= p90)).mean()),
        "spike_recall_p95": float(((actual >= spike_threshold) & (p90 >= spike_threshold)).sum() / max(1, (actual >= spike_threshold).sum())),
        "spike_recall_300": float(((actual > 300) & (p90 > 300)).sum() / max(1, (actual > 300).sum())),
        "spike_recall_500": float(((actual > 500) & (p90 > 500)).sum() / max(1, (actual > 500).sum())),
    }


def evaluate_predictions(pred: pd.DataFrame, spike_threshold: float, split: str) -> dict[str, float | int | str]:
    row = metric_row(pred, spike_threshold)
    row["split"] = split
    return row


def grouped_metrics(pred: pd.DataFrame, spike_threshold: float, group_cols: list[str], split: str) -> pd.DataFrame:
    rows = []
    for keys, group in pred.groupby(group_cols, dropna=False, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = metric_row(group, spike_threshold)
        row.update(dict(zip(group_cols, keys)))
        row["split"] = split
        rows.append(row)
    return pd.DataFrame(rows)


def feature_importance(registry_by_node: dict[str, dict[str, object]]) -> pd.DataFrame:
    rows = []
    for node, registry in registry_by_node.items():
        for horizon, models in registry["models"].items():
            model = models.get(0.5)
            if model is None:
                continue
            lgbm = model.named_steps["model"]
            for feature, importance in zip(registry["feature_columns"], lgbm.feature_importances_):
                rows.append({"node": node, "horizon": horizon, "feature": feature, "importance": float(importance)})
    if not rows:
        return pd.DataFrame(columns=["feature", "importance"])
    return (
        pd.DataFrame(rows)
        .groupby("feature", as_index=False)["importance"]
        .mean()
        .sort_values("importance", ascending=False)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 9: 2023-2025 stable base price forecasting model.")
    parser.add_argument("--final-prices-dir", default="Data/FinalEnergyPrices")
    parser.add_argument("--dispatch-dir", default="Data/NodalPricesandVolumes")
    parser.add_argument("--cleared-offers-dir", default="Data/ClearedOffers")
    parser.add_argument("--offers-dir", default="Data/Offers")
    parser.add_argument("--gxp-ranking-file", default="Data/NetworkSupplyPoints/GXPsrankedbyDemand.csv")
    parser.add_argument("--validated-signals-file", default=None)
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--max-horizon", type=int, default=24)
    parser.add_argument("--model-type", choices=["lightgbm"], default="lightgbm")
    parser.add_argument("--n-estimators", type=int, default=80)
    parser.add_argument("--min-train-rows", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--corr-threshold", type=float, default=0.98)
    parser.add_argument("--max-features", type=int, default=35)
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--output-dir", default="Experiments/Experiment 9/outputs_exp9_base_forecast")
    parser.add_argument("--model-dir", default="Experiments/Experiment 9/models_exp9_base_forecast")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_start = time.perf_counter()
    output_dir = Path(args.output_dir)
    model_dir = Path(args.model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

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

    if args.validated_signals_file and Path(args.validated_signals_file).exists():
        validated_path = Path(args.validated_signals_file)
        validated_signals = read_validated_system_signals(validated_path, config)
        validated_summary = {"validated_signals_file": str(validated_path), "source": "provided"}
    else:
        validated_path = output_dir / "DemandGenerationValidated_2023_2025.csv"
        validated_signals, validated_summary = create_validated_system_signals(config, validated_path)

    nodes = read_top_gxps(Path(args.gxp_ranking_file), args.top_n)
    histories = build_histories(config, nodes, validated_signals)

    supervised_by_node = {}
    train_frames = []
    feature_samples = []
    validation_reports = {}
    for node in nodes:
        supervised = make_supervised_frame(histories[node], ForecastConfig(node=node, max_horizon=args.max_horizon)).drop(
            columns=WEATHER_PLACEHOLDERS, errors="ignore"
        )
        leakage_checks(supervised)
        train, val, test = fixed_time_split(supervised)
        if min(len(train), len(val), len(test)) == 0:
            raise ValueError(f"Missing split rows for {node}: train={len(train)} val={len(val)} test={len(test)}")
        report = validate_feature_table(supervised)
        validation_reports[node] = report
        sample = supervised[FEATURE_SAMPLE_COLUMNS].head(10).copy()
        sample.insert(0, "node", node)
        feature_samples.append(sample)
        if report["errors"]:
            (output_dir / "pretrain_validation_errors.json").write_text(json.dumps(validation_reports, indent=2, default=str), encoding="utf-8")
            raise ValueError(f"Experiment 9 pre-train validation failed for {node}: {report['errors']}")
        supervised_by_node[node] = supervised
        train_frames.append(train)

    feature_sample = pd.concat(feature_samples, ignore_index=True)
    feature_sample.to_csv(output_dir / "feature_sample.csv", index=False)
    print("\nExperiment 9 feature sample")
    print(feature_sample.to_string(index=False))

    combined_train = pd.concat(train_frames, ignore_index=True)
    initial_features = available_features(combined_train)
    final_features, corr_report = prune_correlations(combined_train, initial_features, args.corr_threshold, args.max_features)
    corr_report.to_csv(output_dir / "correlation_pruning_report.csv", index=False)
    pd.DataFrame({"feature": final_features}).to_csv(output_dir / "feature_list.csv", index=False)

    registry_by_node = {}
    validation_predictions = []
    test_predictions = []
    node_rows = []
    runtime_rows = []
    for node, supervised in supervised_by_node.items():
        start = time.perf_counter()
        train, val, test = fixed_time_split(supervised)
        registry = train_registry(train, final_features, args)
        registry_by_node[node] = registry
        node_model_dir = model_dir / node
        node_model_dir.mkdir(parents=True, exist_ok=True)
        with (node_model_dir / "model_registry.pkl").open("wb") as f:
            pickle.dump(registry, f)
        val_pred = predict_quantiles(val, registry, node, "validation")
        test_pred = predict_quantiles(test, registry, node, "test")
        spike_threshold = float(train["target_price"].quantile(0.95))
        for split_name, pred in [("validation", val_pred), ("test", test_pred)]:
            row = evaluate_predictions(pred, spike_threshold, split_name)
            row.update(
                {
                    "node": node,
                    "model_type": args.model_type,
                    "trained_horizons": len(registry["models"]),
                    "feature_count": len(final_features),
                    "spike_threshold_train_p95": spike_threshold,
                }
            )
            node_rows.append(row)
        validation_predictions.append(val_pred)
        test_predictions.append(test_pred)
        runtime_rows.append({"node": node, "runtime_seconds": time.perf_counter() - start, "trained_horizons": len(registry["models"])})
        LOGGER.info("Finished Experiment 9 node %s", node)

    val_pred_all = pd.concat(validation_predictions, ignore_index=True)
    test_pred_all = pd.concat(test_predictions, ignore_index=True)
    node_metrics = pd.DataFrame(node_rows)
    node_metrics.to_csv(output_dir / "node_level_metrics.csv", index=False)

    validation_metrics = evaluate_predictions(val_pred_all, float(combined_train["target_price"].quantile(0.95)), "validation")
    test_metrics = evaluate_predictions(test_pred_all, float(combined_train["target_price"].quantile(0.95)), "test")
    pd.DataFrame([validation_metrics]).to_csv(output_dir / "validation_metrics.csv", index=False)
    pd.DataFrame([test_metrics]).to_csv(output_dir / "test_metrics.csv", index=False)

    horizon_frames = [
        grouped_metrics(val_pred_all, float(combined_train["target_price"].quantile(0.95)), ["horizon_bucket"], "validation"),
        grouped_metrics(test_pred_all, float(combined_train["target_price"].quantile(0.95)), ["horizon_bucket"], "test"),
    ]
    pd.concat(horizon_frames, ignore_index=True).to_csv(output_dir / "horizon_bucket_metrics.csv", index=False)

    seasonal_frames = [
        grouped_metrics(val_pred_all, float(combined_train["target_price"].quantile(0.95)), ["season"], "validation"),
        grouped_metrics(test_pred_all, float(combined_train["target_price"].quantile(0.95)), ["season"], "test"),
    ]
    seasonal_metrics = pd.concat(seasonal_frames, ignore_index=True)
    seasonal_metrics.to_csv(output_dir / "seasonal_metrics.csv", index=False)

    importance = feature_importance(registry_by_node)
    importance.to_csv(output_dir / "feature_importance.csv", index=False)

    prediction_samples = pd.concat([val_pred_all, test_pred_all], ignore_index=True)[
        ["node", "forecast_origin", "target_timestamp", "horizon", "target_price", "p10_prediction", "p50_prediction", "p90_prediction"]
    ]
    prediction_samples.to_csv(output_dir / "prediction_samples.csv", index=False)

    runtime_rows.append({"node": "__TOTAL__", "runtime_seconds": time.perf_counter() - run_start, "trained_horizons": args.max_horizon})
    pd.DataFrame(runtime_rows).to_csv(output_dir / "runtime_log.csv", index=False)

    test_by_season = set(seasonal_metrics.loc[seasonal_metrics["split"].eq("test"), "season"].dropna())
    degradation = {metric: test_metrics[metric] - validation_metrics[metric] for metric in ["mae", "rmse", "p10_p90_coverage", "spike_recall_p95", "spike_recall_300", "spike_recall_500"]}
    hygiene_summary = {
        "candidate_feature_count": len(initial_features),
        "final_feature_count": len(final_features),
        "correlation_threshold": args.corr_threshold,
        "features_dropped": corr_report["feature_dropped"].dropna().tolist() if not corr_report.empty else [],
        "final_features": final_features,
    }
    (output_dir / "feature_hygiene_summary.json").write_text(json.dumps(hygiene_summary, indent=2), encoding="utf-8")
    summary = {
        "experiment": "Experiment 9",
        "objective": "Stable 2023-2025 base P10/P50/P90 price forecast",
        "nodes": nodes,
        "data_range": {"start": args.start_date, "end": args.end_date},
        "splits": {
            "train": "2023-01-01 to 2024-06-30",
            "validation": "2024-07-01 to 2024-12-31",
            "test": "2025-01-01 to 2025-12-31",
        },
        "validated_signal_summary": validated_summary,
        "weather_features_used": False,
        "model_type": args.model_type,
        "max_horizon": args.max_horizon,
        "feature_count": len(final_features),
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "test_minus_validation": degradation,
        "test_seasons_present": sorted(test_by_season),
        "all_test_seasons_present": test_by_season == {"Summer", "Autumn", "Winter", "Spring"},
        "top20_features": importance.head(20).to_dict(orient="records"),
        "tightness_features_in_importance": importance[importance["feature"].str.contains("headroom_|ratio_", regex=True)].to_dict(orient="records"),
        "pretrain_validation": validation_reports,
    }
    (output_dir / "experiment9_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print("\nExperiment 9 validation metrics")
    print(pd.DataFrame([validation_metrics]).to_string(index=False))
    print("\nExperiment 9 test metrics")
    print(pd.DataFrame([test_metrics]).to_string(index=False))
    print("\nExperiment 9 horizon metrics")
    print(pd.concat(horizon_frames, ignore_index=True).to_string(index=False))
    print("\nExperiment 9 seasonal metrics")
    print(seasonal_metrics.to_string(index=False))
    print("\nExperiment 9 top 20 features")
    print(importance.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
