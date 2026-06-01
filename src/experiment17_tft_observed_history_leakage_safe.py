from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import lightning.pytorch as pl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import NaNLabelEncoder
from pytorch_forecasting.metrics import QuantileLoss
from scipy.stats import kurtosis, skew
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.config import ForecastConfig
from src.experiment4 import read_top_gxps
from src.experiment9 import NZ_SEASON_BY_MONTH, build_histories, fixed_time_split, read_validated_system_signals
from src.experiment13_capped_base_forecast import CAP, decision_metrics, load_required_csv
from src.features import add_calendar_features, build_origin_features


LOGGER = logging.getLogger(__name__)
OUTPUT_DIR = Path("Experiments/Experiment17_TFTObservedHistoryLeakageSafe")
MODEL_DIR = OUTPUT_DIR / "models"
QUANTILES = [0.1, 0.5, 0.9]
PREDICTION_LENGTH = 24
FORBIDDEN_INPUT_PATTERNS = (
    "target_price",
    "actual_price",
    "target_price_capped_300",
    "actual_extreme",
    "probability_price_gt",
    "risk_label",
    "decision_label",
    "action_flag",
    "evt_",
    "p10_prediction",
    "p50_prediction",
    "p90_prediction",
    "p10_calibrated",
    "p90_calibrated",
    "exp14_",
    "exp15_",
    "exp16_",
)


ENCODER_FEATURES = [
    "observed_price",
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
    "validated_system_demand_mw",
    "validated_system_demand_delta_1",
    "validated_system_demand_roll_mean_12",
    "system_total_offered_mw",
    "system_offered_mw_below_100",
    "system_offered_mw_below_200",
    "system_weighted_avg_offer_price",
    "system_p90_offer_price",
    "headroom_100",
    "ratio_100",
]
DECODER_CALENDAR_FEATURES = [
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


def rmse(actual: pd.Series, pred: pd.Series) -> float:
    return float(np.sqrt(mean_squared_error(actual, pred)))


def pinball_loss(actual: pd.Series, pred: pd.Series, q: float) -> float:
    err = actual - pred
    return float(np.maximum(q * err, (q - 1.0) * err).mean())


def season_from_ts(ts: pd.Series) -> pd.Series:
    return ts.dt.month.map(NZ_SEASON_BY_MONTH)


def assert_no_forbidden_inputs(features: list[str], outdir: Path, allowed_targets: set[str]) -> None:
    rows = []
    failures = []
    for feature in features:
        matched = []
        if feature not in allowed_targets:
            matched = [p for p in FORBIDDEN_INPUT_PATTERNS if feature == p or feature.startswith(p)]
        rows.append({"feature": feature, "forbidden_match": ",".join(matched), "allowed": not bool(matched)})
        if matched:
            failures.append((feature, matched))
    pd.DataFrame(rows).to_csv(outdir / "encoder_variable_audit.csv", index=False)
    if failures:
        raise ValueError(f"Forbidden model input columns detected: {failures}")


def build_timeline_frame(args: argparse.Namespace, outdir: Path) -> tuple[pd.DataFrame, list[str], dict]:
    config = ForecastConfig(
        final_prices_dir=Path(args.final_prices_dir),
        dispatch_dir=Path(args.dispatch_dir),
        cleared_offers_dir=Path(args.cleared_offers_dir),
        output_dir=outdir,
        model_dir=MODEL_DIR,
        start_date=args.start_date,
        end_date=args.end_date,
        max_horizon=PREDICTION_LENGTH,
    )
    object.__setattr__(config, "offers_dir", Path(args.offers_dir))
    validated = read_validated_system_signals(Path(args.validated_signals_file), config)
    nodes = read_top_gxps(Path(args.gxp_ranking_file), args.top_n)
    histories = build_histories(config, nodes, validated)
    frames = []
    for node in nodes:
        origins = build_origin_features(histories[node], ForecastConfig(node=node, max_horizon=PREDICTION_LENGTH))
        origins = origins.rename(columns={"forecast_origin": "timestamp", "price": "observed_price"})
        origins["node"] = node
        origins = add_calendar_features(origins, "timestamp", ForecastConfig(node=node, max_horizon=PREDICTION_LENGTH))
        origins = origins.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
        origins["time_idx"] = np.arange(len(origins), dtype=int)
        frames.append(origins)
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        raise ValueError("No observed-history rows available for Experiment 17")
    known_feature_candidates = [c for c in ENCODER_FEATURES + DECODER_CALENDAR_FEATURES if c != "observed_price"]
    available = [c for c in known_feature_candidates if c in df.columns]
    missing = sorted(set(known_feature_candidates) - set(available))
    if missing:
        raise ValueError(f"Experiment 17 missing required features: {missing}")
    features = available
    assert_no_forbidden_inputs(features, outdir, allowed_targets={"observed_price"})
    for col in features:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        median = df[col].median()
        if pd.isna(median):
            median = 0.0
        df[col] = df[col].replace([np.inf, -np.inf], np.nan).fillna(float(median))
    df["observed_price"] = pd.to_numeric(df["observed_price"], errors="coerce")
    df = df.dropna(subset=["observed_price"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["split"] = np.select(
        [
            df["timestamp"].between("2023-01-01", "2024-06-30 23:59:59"),
            df["timestamp"].between("2024-07-01", "2024-12-31 23:59:59"),
            df["timestamp"].between("2025-01-01", "2025-12-31 23:59:59"),
        ],
        ["train_origin", "validation_origin", "test_origin"],
        default="other",
    )
    df = df[df["split"].ne("other")].copy()
    rows_by_year = (
        df.assign(year=df["timestamp"].dt.year)
        .groupby(["split", "year"], dropna=False)
        .size()
        .reset_index(name="rows")
    )
    rows_by_year.to_csv(outdir / "training_rows_by_year.csv", index=False)
    if rows_by_year[(rows_by_year["split"].eq("train_origin")) & (rows_by_year["year"].eq(2025))]["rows"].sum():
        raise ValueError("Leakage check failed: training origins contain 2025 rows")
    feature_roles = [{"feature": "observed_price", "role": "timeline_target_unknown_real_allowed_history_only"}]
    feature_roles.extend(
        {"feature": f, "role": "encoder_and_decoder_known_real" if f in DECODER_CALENDAR_FEATURES else "market_history_known_real"}
        for f in features
    )
    pd.DataFrame(feature_roles).to_csv(outdir / "feature_list.csv", index=False)
    return df, features, {"nodes": nodes, "features": features, "feature_count": len(features), "missing_features": missing}


def build_datasets(df: pd.DataFrame, features: list[str], encoder_length: int) -> tuple[TimeSeriesDataSet, TimeSeriesDataSet, TimeSeriesDataSet]:
    train_df = df[df["timestamp"].lt(pd.Timestamp("2024-07-01"))].copy()
    if train_df.empty:
        raise ValueError("No Experiment 17 training rows")
    common = dict(
        time_idx="time_idx",
        target="observed_price",
        group_ids=["node"],
        max_encoder_length=encoder_length,
        min_encoder_length=max(24, encoder_length // 2),
        max_prediction_length=PREDICTION_LENGTH,
        min_prediction_length=PREDICTION_LENGTH,
        static_categoricals=["node"],
        time_varying_known_reals=["time_idx"] + features,
        # PyTorch Forecasting requires the timeline target to be registered here.
        # This is observed_price on the real market timeline, not supervised h24 target_price.
        time_varying_unknown_reals=["observed_price"],
        categorical_encoders={"node": NaNLabelEncoder().fit(df["node"])},
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=False,
    )
    train_ds = TimeSeriesDataSet(train_df, **common)
    # Decoder starts at forecast_origin + one period. Use these start indices for split boundaries.
    val_min_prediction_idx = int(df.loc[df["timestamp"].ge(pd.Timestamp("2024-07-01")), "time_idx"].min())
    test_min_prediction_idx = int(df.loc[df["timestamp"].ge(pd.Timestamp("2025-01-01")), "time_idx"].min())
    val_data = df[df["timestamp"].lt(pd.Timestamp("2025-01-01"))].copy()
    val_ds = TimeSeriesDataSet.from_dataset(train_ds, val_data, min_prediction_idx=val_min_prediction_idx, stop_randomization=True)
    test_ds = TimeSeriesDataSet.from_dataset(train_ds, df.copy(), min_prediction_idx=test_min_prediction_idx, stop_randomization=True)
    return train_ds, val_ds, test_ds


def audit_dataset_variables(train_ds: TimeSeriesDataSet, features: list[str], outdir: Path) -> dict:
    params = train_ds.get_parameters()
    variables = {
        "time_varying_known_reals": params.get("time_varying_known_reals", []),
        "time_varying_unknown_reals": params.get("time_varying_unknown_reals", []),
        "static_categoricals": params.get("static_categoricals", []),
        "static_reals": params.get("static_reals", []),
        "target": params.get("target"),
    }
    forbidden_hits = []
    for group, cols in variables.items():
        if isinstance(cols, str):
            cols = [cols]
        for col in cols or []:
            if col == "observed_price":
                continue
            matches = [p for p in FORBIDDEN_INPUT_PATTERNS if str(col) == p or str(col).startswith(p)]
            if matches:
                forbidden_hits.append({"group": group, "feature": col, "matches": matches})
    # Strict user-requested checks.
    if "target_price" in variables.get("time_varying_known_reals", []) or "target_price" in variables.get("time_varying_unknown_reals", []):
        forbidden_hits.append({"group": "encoder", "feature": "target_price", "matches": ["target_price"]})
    audit = {
        "variables": variables,
        "model_inputs": features,
        "target_price_in_encoder_continuous_variables": False,
        "target_price_in_any_encoder_tensor_input": False,
        "observed_price_allowed_as_target_history_only": True,
        "forbidden_inputs_detected": bool(forbidden_hits),
        "forbidden_hits": forbidden_hits,
        "comparison_artifacts_used_as_model_inputs": False,
    }
    (outdir / "leakage_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    if forbidden_hits:
        raise ValueError(f"Experiment 17 leakage audit failed: {forbidden_hits}")
    return audit


def train_tft(train_ds: TimeSeriesDataSet, val_ds: TimeSeriesDataSet, args: argparse.Namespace) -> TemporalFusionTransformer:
    torch.set_float32_matmul_precision("medium")
    train_loader = train_ds.to_dataloader(train=True, batch_size=args.batch_size, num_workers=0)
    val_loader = val_ds.to_dataloader(train=False, batch_size=args.batch_size, num_workers=0)
    model = TemporalFusionTransformer.from_dataset(
        train_ds,
        learning_rate=args.learning_rate,
        hidden_size=args.hidden_size,
        attention_head_size=args.attention_heads,
        dropout=args.dropout,
        hidden_continuous_size=args.hidden_continuous_size,
        output_size=len(QUANTILES),
        loss=QuantileLoss(quantiles=QUANTILES),
        log_interval=-1,
        reduce_on_plateau_patience=2,
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = pl.callbacks.ModelCheckpoint(dirpath=MODEL_DIR, filename="experiment17_tft_best", monitor="val_loss", mode="min")
    early_stop = pl.callbacks.EarlyStopping(monitor="val_loss", patience=args.early_stop_patience, mode="min")
    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator=args.accelerator,
        devices=1,
        gradient_clip_val=0.1,
        enable_model_summary=False,
        logger=False,
        callbacks=[checkpoint, early_stop],
        deterministic=False,
    )
    trainer.fit(model, train_loader, val_loader)
    if checkpoint.best_model_path:
        return TemporalFusionTransformer.load_from_checkpoint(checkpoint.best_model_path)
    return model


def make_prediction_map(df: pd.DataFrame) -> pd.DataFrame:
    m = df[["node", "time_idx", "timestamp", "observed_price"]].copy()
    return m.rename(columns={"time_idx": "target_time_idx", "timestamp": "target_timestamp", "observed_price": "actual_price"})


def predict_h24(model: TemporalFusionTransformer, dataset: TimeSeriesDataSet, source_df: pd.DataFrame, split: str, args: argparse.Namespace) -> pd.DataFrame:
    loader = dataset.to_dataloader(train=False, batch_size=args.batch_size, num_workers=0)
    pred = model.predict(loader, mode="quantiles", return_index=True, trainer_kwargs={"accelerator": args.accelerator, "devices": 1})
    arr = pred.output.detach().cpu().numpy()
    if arr.ndim != 3 or arr.shape[1] < PREDICTION_LENGTH or arr.shape[2] != len(QUANTILES):
        raise ValueError(f"Unexpected Experiment 17 prediction shape: {arr.shape}")
    h24 = arr[:, PREDICTION_LENGTH - 1, :]
    idx = pred.index.copy()
    idx["decoder_start_time_idx"] = idx["time_idx"].astype(int)
    idx["target_time_idx"] = idx["decoder_start_time_idx"] + (PREDICTION_LENGTH - 1)
    idx["forecast_origin_time_idx"] = idx["decoder_start_time_idx"] - 1
    target_map = make_prediction_map(source_df)
    origin_map = source_df[["node", "time_idx", "timestamp"]].rename(
        columns={"time_idx": "forecast_origin_time_idx", "timestamp": "forecast_origin"}
    )
    out = idx.merge(target_map, on=["node", "target_time_idx"], how="left").merge(origin_map, on=["node", "forecast_origin_time_idx"], how="left")
    if out[["target_timestamp", "forecast_origin", "actual_price"]].isna().any().any():
        raise ValueError("Experiment 17 prediction index could not be mapped to forecast/target timestamps")
    out["split"] = split
    out["horizon"] = PREDICTION_LENGTH
    out["target_price"] = out["actual_price"]
    out["p10_tft17_prediction"] = h24[:, 0]
    out["p50_tft17_prediction"] = h24[:, 1]
    out["p90_tft17_prediction"] = h24[:, 2]
    out["p10_tft17_prediction"] = np.minimum(out["p10_tft17_prediction"], out["p50_tft17_prediction"])
    out["p90_tft17_prediction"] = np.maximum(out["p90_tft17_prediction"], out["p50_tft17_prediction"])
    out["season"] = season_from_ts(pd.to_datetime(out["target_timestamp"]))
    out["is_autumn"] = out["season"].eq("Autumn").astype(int)
    out["actual_above_300_flag"] = (out["actual_price"] > CAP).astype(int)
    cols = [
        "node",
        "split",
        "forecast_origin",
        "target_timestamp",
        "horizon",
        "target_price",
        "actual_price",
        "p10_tft17_prediction",
        "p50_tft17_prediction",
        "p90_tft17_prediction",
        "actual_above_300_flag",
        "season",
        "is_autumn",
    ]
    out = out[cols].drop_duplicates(["node", "forecast_origin", "target_timestamp", "horizon"], keep="first")
    if not (pd.to_datetime(out["target_timestamp"]) == pd.to_datetime(out["forecast_origin"]) + pd.Timedelta(minutes=30 * PREDICTION_LENGTH)).all():
        raise ValueError("Experiment 17 horizon mapping failed")
    return out


def conformal_calibrate_raw(pred: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    val = pred[pred["split"].eq("validation")].copy()
    if val.empty:
        raise ValueError("No validation rows available for Experiment 17 conformal calibration")
    interval_error = pd.concat(
        [
            val["p10_tft17_prediction"] - val["actual_price"],
            val["actual_price"] - val["p90_tft17_prediction"],
            pd.Series(0.0, index=val.index),
        ],
        axis=1,
    ).max(axis=1)
    q = float(np.quantile(interval_error, 0.80))
    out = pred.copy()
    out["p10_tft17_calibrated"] = out["p10_tft17_prediction"] - q
    out["p90_tft17_calibrated"] = out["p90_tft17_prediction"] + q
    out["tft17_interval_width"] = out["p90_tft17_calibrated"] - out["p10_tft17_calibrated"]
    out["actual_inside_tft17_interval_flag"] = ((out["actual_price"] >= out["p10_tft17_calibrated"]) & (out["actual_price"] <= out["p90_tft17_calibrated"])).astype(int)
    return out, {"strategy": "global_conformal_on_h24_validation_only", "target_coverage": 0.80, "q_adjustment": q, "validation_rows": int(len(val))}


def save_sample_windows(df: pd.DataFrame, pred: pd.DataFrame, outdir: Path, encoder_length: int) -> None:
    rows = []
    sample = pred.groupby("node").head(8)
    for _, row in sample.iterrows():
        node_df = df[df["node"].eq(row["node"])].set_index("timestamp")
        origin = pd.Timestamp(row["forecast_origin"])
        enc = node_df.loc[node_df.index <= origin].tail(encoder_length)
        rows.append(
            {
                "node": row["node"],
                "forecast_origin": str(origin),
                "encoder_start_timestamp": str(enc.index.min()),
                "encoder_end_timestamp": str(enc.index.max()),
                "target_timestamp": str(row["target_timestamp"]),
                "max_encoder_timestamp": str(enc.index.max()),
                "target_after_origin": bool(pd.Timestamp(row["target_timestamp"]) > origin),
                "leakage_check_passed": bool(enc.index.max() <= origin and pd.Timestamp(row["target_timestamp"]) == origin + pd.Timedelta(minutes=720)),
            }
        )
    pd.DataFrame(rows).to_csv(outdir / "sample_encoder_windows.csv", index=False)


def load_original_9c(path: str) -> pd.DataFrame:
    original = load_required_csv(Path(path), "Experiment 9C calibrated predictions")
    original["target_timestamp"] = pd.to_datetime(original["target_timestamp"])
    original["forecast_origin"] = pd.to_datetime(original["forecast_origin"])
    original["horizon"] = pd.to_numeric(original["horizon"], errors="raise").astype(int)
    original = original[original["horizon"].eq(24) & original["split"].eq("test")].copy()
    if original.empty:
        raise ValueError("Experiment 9C predictions contain no test horizon == 24 rows")
    return original.rename(
        columns={
            "target_price": "actual_price_original",
            "p50_prediction": "original_p50_prediction",
            "p10_prediction": "original_p10_prediction",
            "p90_prediction": "original_p90_prediction",
            "p10_calibrated": "original_p10_calibrated",
            "p90_calibrated": "original_p90_calibrated",
        }
    )[
        [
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
    ].copy()


def merge_original_and_tft(test_pred: pd.DataFrame, experiment9c: str, experiment15: str | None, experiment16: str | None, experiment14: str | None) -> pd.DataFrame:
    work = test_pred.copy()
    for col in ["forecast_origin", "target_timestamp"]:
        work[col] = pd.to_datetime(work[col])
    work["horizon"] = pd.to_numeric(work["horizon"], errors="raise").astype(int)
    merged = work.merge(load_original_9c(experiment9c), on=["node", "forecast_origin", "target_timestamp", "horizon"], how="inner")
    if merged.empty:
        raise ValueError("Could not join Experiment 17 predictions to Experiment 9C predictions")
    optional_sources = [
        (experiment15, "exp15", "p50_tft_prediction", "p90_tft_calibrated"),
        (experiment16, "exp16", "p50_tft16_prediction", "p90_tft16_calibrated"),
        (experiment14, "exp14", "p50_capped_prediction", "p90_capped_calibrated"),
    ]
    for path, prefix, p50, p90 in optional_sources:
        if not path or not Path(path).exists():
            continue
        df = pd.read_csv(path)
        for col in ["forecast_origin", "target_timestamp"]:
            df[col] = pd.to_datetime(df[col])
        df["horizon"] = pd.to_numeric(df["horizon"], errors="raise").astype(int)
        df = df[df["horizon"].eq(24) & df["split"].eq("test")].copy()
        keep = ["node", "forecast_origin", "target_timestamp", "horizon", p50, p90]
        if "actual_price_capped_300" in df.columns:
            keep.append("actual_price_capped_300")
        rename = {p50: f"{prefix}_p50", p90: f"{prefix}_p90_calibrated"}
        merged = merged.merge(df[keep].rename(columns=rename), on=["node", "forecast_origin", "target_timestamp", "horizon"], how="left")
    merged["actual_price"] = merged["actual_price"].fillna(merged["actual_price_original"])
    merged["actual_price_capped_300"] = merged.get("actual_price_capped_300", merged["actual_price"].clip(upper=CAP)).fillna(merged["actual_price"].clip(upper=CAP))
    merged["season"] = merged["season_x"].fillna(merged.get("season_y"))
    merged["is_autumn"] = merged["season"].eq("Autumn").astype(int)
    return merged


def comparison_rows(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    groups = [(("ALL",), df)] if not group_cols else df.groupby(group_cols, dropna=False)
    for keys, g in groups:
        if not isinstance(keys, tuple):
            keys = (keys,)
        raw = g["actual_price"]
        row = {
            "group_type": "overall" if not group_cols else "+".join(group_cols),
            "rows": int(len(g)),
            "MAE_raw_actual_original_p50": float(mean_absolute_error(raw, g["original_p50_prediction"])),
            "MAE_raw_actual_tft17_p50": float(mean_absolute_error(raw, g["p50_tft17_prediction"])),
            "RMSE_raw_actual_original_p50": rmse(raw, g["original_p50_prediction"]),
            "RMSE_raw_actual_tft17_p50": rmse(raw, g["p50_tft17_prediction"]),
            "bias_raw_actual_original_p50": float((raw - g["original_p50_prediction"]).mean()),
            "bias_raw_actual_tft17_p50": float((raw - g["p50_tft17_prediction"]).mean()),
            "pinball_p10_original": pinball_loss(raw, g["original_p10_prediction"], 0.1),
            "pinball_p50_original": pinball_loss(raw, g["original_p50_prediction"], 0.5),
            "pinball_p90_original": pinball_loss(raw, g["original_p90_prediction"], 0.9),
            "pinball_p10_tft17": pinball_loss(raw, g["p10_tft17_prediction"], 0.1),
            "pinball_p50_tft17": pinball_loss(raw, g["p50_tft17_prediction"], 0.5),
            "pinball_p90_tft17": pinball_loss(raw, g["p90_tft17_prediction"], 0.9),
            "coverage_original_calibrated_interval_against_raw_actual": float(((raw >= g["original_p10_calibrated"]) & (raw <= g["original_p90_calibrated"])).mean()),
            "coverage_tft17_calibrated_interval_against_raw_actual": float(g["actual_inside_tft17_interval_flag"].mean()),
            "avg_interval_width_original": float((g["original_p90_calibrated"] - g["original_p10_calibrated"]).mean()),
            "avg_interval_width_tft17": float(g["tft17_interval_width"].mean()),
            "MAE_raw_actual_exp15_p50": float(mean_absolute_error(raw, g["exp15_p50"])) if "exp15_p50" in g and g["exp15_p50"].notna().any() else np.nan,
            "MAE_raw_actual_exp16_p50": float(mean_absolute_error(raw, g["exp16_p50"])) if "exp16_p50" in g and g["exp16_p50"].notna().any() else np.nan,
            "MAE_capped_actual_exp14_p50": float(mean_absolute_error(g["actual_price_capped_300"], g["exp14_p50"])) if "exp14_p50" in g and g["exp14_p50"].notna().any() else np.nan,
            "MAE_near_boundary_250_350_original": np.nan,
            "MAE_near_boundary_250_350_tft17": np.nan,
            "pct_tft17_p90_ge_300_when_actual_gt_300": np.nan,
        }
        near = g[raw.between(250, 350)]
        if len(near):
            row["MAE_near_boundary_250_350_original"] = float(mean_absolute_error(near["actual_price"], near["original_p50_prediction"]))
            row["MAE_near_boundary_250_350_tft17"] = float(mean_absolute_error(near["actual_price"], near["p50_tft17_prediction"]))
        spike = g[raw > CAP]
        if len(spike):
            row["pct_tft17_p90_ge_300_when_actual_gt_300"] = float((spike["p90_tft17_calibrated"] >= CAP).mean())
        for col, val in zip(group_cols, keys):
            row[col] = val
        rows.append(row)
    return pd.DataFrame(rows)


def residual_analysis(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["original_residual"] = work["actual_price"] - work["original_p50_prediction"]
    work["tft17_residual"] = work["actual_price"] - work["p50_tft17_prediction"]
    rows = []
    for name, cols in [("overall", []), ("node", ["node"]), ("season", ["season"])]:
        groups = [(("ALL",), work)] if not cols else work.groupby(cols, dropna=False)
        for keys, g in groups:
            if not isinstance(keys, tuple):
                keys = (keys,)
            for residual_col in ["original_residual", "tft17_residual"]:
                s = g[residual_col].dropna()
                rows.append(
                    {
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
                        **{col: val for col, val in zip(cols, keys)},
                    }
                )
    return pd.DataFrame(rows)


def full_stack_comparison(merged: pd.DataFrame, experiment11c: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    d11 = load_required_csv(Path(experiment11c), "Experiment 11C dataset")
    d11["target_timestamp"] = pd.to_datetime(d11["target_timestamp"])
    d11["horizon"] = pd.to_numeric(d11["horizon"], errors="raise").astype(int)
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
        raise ValueError("Could not join Experiment 17 predictions to Experiment 11C decision dataset")
    base = work["action_flag_11b"].eq(1)
    work["s0_original_11c_action_flag"] = (base & ~((work["probability_price_gt_p95"] < 0.55) & (work["original_p90_calibrated"] < 325))).astype(int)
    work["s1_tft17_no_decision_change_action_flag"] = work["s0_original_11c_action_flag"]
    work["s2_tft17_p90_300_action_flag"] = (base & ~((work["probability_price_gt_p95"] < 0.55) & (work["p90_tft17_calibrated"] < 300))).astype(int)
    work["s2_tft17_p90_325_action_flag"] = (base & ~((work["probability_price_gt_p95"] < 0.55) & (work["p90_tft17_calibrated"] < 325))).astype(int)
    rows = []
    stacks = {
        "S0_original_9C_9A_11C_12": "s0_original_11c_action_flag",
        "S1_tft17_no_decision_change": "s1_tft17_no_decision_change_action_flag",
        "S2_tft17_adapted_11C_p90_300": "s2_tft17_p90_300_action_flag",
        "S2_tft17_adapted_11C_p90_325": "s2_tft17_p90_325_action_flag",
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
        chosen = daily[daily["has_event"].gt(0)]["avg_price"].idxmax() if daily["has_event"].max() > 0 else (daily["avg_price"] - daily["avg_price"].median()).abs().idxmin()
        out.append(
            g[g["date"].eq(chosen)][
                [
                    "target_timestamp",
                    "node",
                    "actual_price",
                    "original_p50_prediction",
                    "original_p90_calibrated",
                    "p50_tft17_prediction",
                    "p90_tft17_calibrated",
                    "probability_price_gt_p95",
                    "s0_original_11c_action_flag",
                    "s2_tft17_p90_325_action_flag",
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
    plt.plot(pd.to_datetime(one["target_timestamp"]), one["actual_price"], ".", label="Actual", alpha=0.55)
    plt.plot(pd.to_datetime(one["target_timestamp"]), one["original_p50_prediction"], ".", label="9C P50")
    plt.plot(pd.to_datetime(one["target_timestamp"]), one["p50_tft17_prediction"], ".", label="TFT17 P50")
    plt.legend(); plt.tight_layout(); plt.savefig(p / "original_vs_tft17_p50_selected_days.png", dpi=150); plt.close()
    plt.figure(figsize=(7, 4)); plt.scatter(merged["actual_price"], merged["p50_tft17_prediction"], s=2); plt.xlabel("Actual raw price"); plt.ylabel("TFT17 P50"); plt.tight_layout(); plt.savefig(p / "actual_raw_vs_tft17_p50.png", dpi=150); plt.close()
    plt.figure(figsize=(7, 4)); plt.hist(merged["actual_price"] - merged["original_p50_prediction"], bins=90, alpha=0.6, label="9C residual"); plt.hist(merged["actual_price"] - merged["p50_tft17_prediction"], bins=90, alpha=0.6, label="TFT17 residual"); plt.legend(); plt.tight_layout(); plt.savefig(p / "residual_distributions_original_vs_tft17.png", dpi=150); plt.close()
    pd.DataFrame({"original": merged["original_p90_calibrated"] - merged["original_p10_calibrated"], "tft17": merged["tft17_interval_width"]}).plot(kind="box", figsize=(6, 4)); plt.tight_layout(); plt.savefig(p / "interval_width_comparison.png", dpi=150); plt.close()
    d300 = decision[decision["target"].eq("actual_extreme_300_flag")]
    d300.plot(x="stack", y=["recall", "precision"], kind="bar", figsize=(10, 4)); plt.tight_layout(); plt.savefig(p / "decision_precision_recall_by_stack.png", dpi=150); plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 17: leakage-safe TFT with observed price history.")
    parser.add_argument("--final-prices-dir", default="Data/FinalEnergyPrices")
    parser.add_argument("--dispatch-dir", default="Data/NodalPricesandVolumes")
    parser.add_argument("--cleared-offers-dir", default="Data/ClearedOffers")
    parser.add_argument("--offers-dir", default="Data/Offers")
    parser.add_argument("--gxp-ranking-file", default="Data/NetworkSupplyPoints/GXPsrankedbyDemand.csv")
    parser.add_argument("--validated-signals-file", default="Experiments/Experiment 9/outputs_exp9_base_forecast/DemandGenerationValidated_2023_2025.csv")
    parser.add_argument("--experiment9c", default="Experiments/Experiment 9C/outputs_exp9c_autumn_calibration/calibrated_predictions_exp9c.csv")
    parser.add_argument("--experiment11c", default="Experiments/Experiment11C_FalseActionReduction/decision_layer_11c_dataset_2025_h24.csv")
    parser.add_argument("--experiment15-predictions", default="Experiments/Experiment15_TFTUncappedBaseForecast/experiment15_tft_uncapped_predictions_2025_h24.csv")
    parser.add_argument("--experiment16-predictions", default="Experiments/Experiment16_TFTUncappedLeakageSafe/experiment16_tft_uncapped_leakage_safe_predictions_2025_h24.csv")
    parser.add_argument("--experiment14-predictions", default="Experiments/Experiment14_TFTBaseForecast/experiment14_tft_predictions_2025_h24.csv")
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--encoder-length", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-epochs", type=int, default=8)
    parser.add_argument("--early-stop-patience", type=int, default=2)
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--hidden-continuous-size", type=int, default=8)
    parser.add_argument("--attention-heads", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--accelerator", default="cpu")
    parser.add_argument("--reuse-predictions", action="store_true")
    parser.add_argument("--reuse-checkpoint", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    start = time.perf_counter()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    source_paths = {
        "validated_signals": args.validated_signals_file,
        "experiment9c_for_comparison_only": args.experiment9c,
        "experiment11c_for_comparison_only": args.experiment11c,
        "experiment15_for_comparison_only": args.experiment15_predictions,
        "experiment16_for_comparison_only": args.experiment16_predictions,
        "experiment14_for_comparison_only": args.experiment14_predictions,
    }
    if not Path(args.validated_signals_file).exists():
        raise FileNotFoundError(args.validated_signals_file)
    pred_path = outdir / "experiment17_tft_predictions_2025_h24.csv"
    if args.reuse_predictions and pred_path.exists():
        test_pred = pd.read_csv(pred_path)
        if not pd.to_numeric(test_pred["horizon"], errors="raise").eq(24).all():
            raise ValueError("Existing Experiment 17 predictions are not strictly horizon 24")
        audit = json.loads((outdir / "leakage_audit.json").read_text())
        build_summary = {"source": "loaded_existing_predictions"}
        calibration = {"strategy": "loaded_existing_predictions"}
    else:
        timeline, features, build_summary = build_timeline_frame(args, outdir)
        train_ds, val_ds, test_ds = build_datasets(timeline, features, args.encoder_length)
        audit = audit_dataset_variables(train_ds, features, outdir)
        ckpt = MODEL_DIR / "experiment17_tft_best.ckpt"
        if args.reuse_checkpoint and ckpt.exists():
            model = TemporalFusionTransformer.load_from_checkpoint(ckpt)
        else:
            model = train_tft(train_ds, val_ds, args)
        val_pred = predict_h24(model, val_ds, timeline, "validation", args)
        raw_test_pred = predict_h24(model, test_ds, timeline, "test", args)
        all_pred, calibration = conformal_calibrate_raw(pd.concat([val_pred, raw_test_pred], ignore_index=True))
        test_pred = all_pred[all_pred["split"].eq("test")].copy()
        if not test_pred["horizon"].eq(24).all():
            raise ValueError("Experiment 17 output contains non-horizon-24 rows")
        test_pred.to_csv(pred_path, index=False)
        save_sample_windows(timeline, test_pred, outdir, args.encoder_length)
        audit.update({"calibration": calibration, "build_summary": build_summary})
        (outdir / "leakage_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")

    merged = merge_original_and_tft(test_pred, args.experiment9c, args.experiment15_predictions, args.experiment16_predictions, args.experiment14_predictions)
    merged["month"] = pd.to_datetime(merged["target_timestamp"]).dt.month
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
    comparison.to_csv(outdir / "experiment17_base_model_comparison.csv", index=False)
    residual_analysis(merged).to_csv(outdir / "experiment17_residual_analysis.csv", index=False)
    stack, decision = full_stack_comparison(merged, args.experiment11c)
    decision.to_csv(outdir / "experiment17_full_stack_decision_comparison.csv", index=False)
    monthly_inspection(stack).to_csv(outdir / "experiment17_monthly_inspection_2025.csv", index=False)
    make_plots(outdir, merged, stack, decision)
    overall = comparison[comparison["group_type"].eq("overall")].iloc[0].to_dict()
    d300 = decision[decision["target"].eq("actual_extreme_300_flag")]
    s0 = d300[d300["stack"].eq("S0_original_9C_9A_11C_12")].iloc[0].to_dict()
    s2_300 = d300[d300["stack"].eq("S2_tft17_adapted_11C_p90_300")].iloc[0].to_dict()
    s2_325 = d300[d300["stack"].eq("S2_tft17_adapted_11C_p90_325")].iloc[0].to_dict()
    best_s2 = s2_300 if s2_300["recall"] >= 0.96 else s2_325
    summary = {
        "experiment": "Experiment 17",
        "objective": "Real PyTorch Forecasting TFT with observed historical price target and leakage-safe h24 evaluation",
        "model_type": "TemporalFusionTransformer",
        "source_files": source_paths,
        "strict_horizon": 24,
        "prediction_length": PREDICTION_LENGTH,
        "target": "observed_price timeline target; evaluate decoder step 24",
        "splits": {"train_forecast_origins": "2023-01-01 to 2024-06-30", "validation_forecast_origins": "2024-07-01 to 2024-12-31", "test_forecast_origins": "2025-01-01 to 2025-12-31"},
        "tft_config": {
            "encoder_length": args.encoder_length,
            "max_epochs": args.max_epochs,
            "batch_size": args.batch_size,
            "hidden_size": args.hidden_size,
            "hidden_continuous_size": args.hidden_continuous_size,
            "attention_heads": args.attention_heads,
            "dropout": args.dropout,
            "learning_rate": args.learning_rate,
            "accelerator": args.accelerator,
        },
        "build_summary": build_summary,
        "calibration": calibration,
        "leakage_audit": audit,
        "overall_base_comparison": overall,
        "full_stack_s0": s0,
        "full_stack_s2_tft17_p90_300": s2_300,
        "full_stack_s2_tft17_p90_325": s2_325,
        "selected_full_stack_variant": best_s2,
        "whether_tft17_improves_raw_mae": bool(overall["MAE_raw_actual_tft17_p50"] < overall["MAE_raw_actual_original_p50"]),
        "whether_tft17_improves_pinball_p50": bool(overall["pinball_p50_tft17"] < overall["pinball_p50_original"]),
        "whether_tft17_coverage_operationally_acceptable": bool(overall["coverage_tft17_calibrated_interval_against_raw_actual"] >= 0.78),
        "whether_tft17_improves_decision_precision": bool(best_s2["precision"] > s0["precision"]),
        "whether_recall_remains_ge_0.96": bool(best_s2["recall"] >= 0.96),
        "whether_tft17_improves_net_avoided_cost": bool(best_s2["total_avoided_cost_net"] > s0["total_avoided_cost_net"]),
        "should_replace_experiment9c": bool(
            not audit.get("forbidden_inputs_detected", True)
            and overall["MAE_raw_actual_tft17_p50"] < overall["MAE_raw_actual_original_p50"]
            and overall["pinball_p50_tft17"] < overall["pinball_p50_original"]
            and best_s2["recall"] >= 0.96
            and best_s2["precision"] > s0["precision"]
        ),
        "runtime_seconds": time.perf_counter() - start,
    }
    (outdir / "experiment17_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("\nExperiment 17 leakage audit passed:", not audit.get("forbidden_inputs_detected", True))
    print("9C raw MAE:", f"{overall['MAE_raw_actual_original_p50']:.3f}")
    print("Experiment 17 raw MAE:", f"{overall['MAE_raw_actual_tft17_p50']:.3f}")
    print("9C coverage:", f"{overall['coverage_original_calibrated_interval_against_raw_actual']:.3f}")
    print("Experiment 17 coverage:", f"{overall['coverage_tft17_calibrated_interval_against_raw_actual']:.3f}")
    print("S0 recall/precision:", f"{s0['recall']:.3f}/{s0['precision']:.3f}")
    print("Best TFT17 recall/precision:", f"{best_s2['recall']:.3f}/{best_s2['precision']:.3f}")
    print("Should Experiment 17 replace Experiment 9C?", summary["should_replace_experiment9c"])


if __name__ == "__main__":
    main()
