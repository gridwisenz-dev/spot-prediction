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

from src.experiment13_capped_base_forecast import (
    CAP,
    build_supervised as build_exp13_supervised,
    decision_metrics,
    load_required_csv,
    safe_rate,
)
from src.experiment9 import NZ_SEASON_BY_MONTH, fixed_time_split


LOGGER = logging.getLogger(__name__)
OUTPUT_DIR = Path("Experiments/Experiment15_TFTUncappedBaseForecast")
MODEL_DIR = OUTPUT_DIR / "models"
QUANTILES = [0.1, 0.5, 0.9]


def rmse(actual: pd.Series, pred: pd.Series) -> float:
    return float(np.sqrt(mean_squared_error(actual, pred)))


def pinball_loss(actual: pd.Series, pred: pd.Series, q: float) -> float:
    err = actual - pred
    return float(np.maximum(q * err, (q - 1.0) * err).mean())


def season_from_ts(ts: pd.Series) -> pd.Series:
    return ts.dt.month.map(NZ_SEASON_BY_MONTH)


def prepare_tft_frame(supervised_by_node: dict[str, pd.DataFrame], features: list[str]) -> pd.DataFrame:
    frames = []
    for node, supervised in supervised_by_node.items():
        h24 = supervised[supervised["horizon"].eq(24)].copy()
        train, val, test = fixed_time_split(h24)
        h24["split"] = np.select(
            [h24.index.isin(train.index), h24.index.isin(val.index), h24.index.isin(test.index)],
            ["train", "validation", "test"],
            default="other",
        )
        h24 = h24[h24["split"].isin(["train", "validation", "test"])].copy()
        h24["node"] = node
        h24 = h24.sort_values("forecast_origin").reset_index(drop=True)
        h24["time_idx"] = np.arange(len(h24), dtype=int)
        frames.append(h24)
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        raise ValueError("No horizon 24 rows available for TFT uncapped training")
    for col in features:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        median = df.loc[df["split"].eq("train"), col].median()
        if pd.isna(median):
            median = 0.0
        df[col] = df[col].replace([np.inf, -np.inf], np.nan).fillna(float(median))
    df["target_price"] = pd.to_numeric(df["target_price"], errors="coerce")
    df = df.dropna(subset=["target_price"])
    return df


def build_datasets(df: pd.DataFrame, features: list[str], encoder_length: int) -> tuple[TimeSeriesDataSet, TimeSeriesDataSet, TimeSeriesDataSet]:
    train_df = df[df["split"].eq("train")].copy()
    if train_df.empty:
        raise ValueError("No TFT training rows available")
    common = dict(
        time_idx="time_idx",
        target="target_price",
        group_ids=["node"],
        max_encoder_length=encoder_length,
        min_encoder_length=max(12, encoder_length // 2),
        max_prediction_length=1,
        min_prediction_length=1,
        static_categoricals=["node"],
        time_varying_known_reals=["time_idx"] + features,
        time_varying_unknown_reals=["target_price"],
        categorical_encoders={"node": NaNLabelEncoder().fit(df["node"])},
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=False,
    )
    train_ds = TimeSeriesDataSet(train_df, **common)
    val_min = int(df.loc[df["split"].eq("validation"), "time_idx"].min())
    test_min = int(df.loc[df["split"].eq("test"), "time_idx"].min())
    val_ds = TimeSeriesDataSet.from_dataset(train_ds, df[df["split"].isin(["train", "validation"])].copy(), min_prediction_idx=val_min, stop_randomization=True)
    test_ds = TimeSeriesDataSet.from_dataset(train_ds, df.copy(), min_prediction_idx=test_min, stop_randomization=True)
    return train_ds, val_ds, test_ds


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
    checkpoint = pl.callbacks.ModelCheckpoint(dirpath=MODEL_DIR, filename="experiment15_tft_uncapped_best", monitor="val_loss", mode="min")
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


def predict_quantiles(model: TemporalFusionTransformer, dataset: TimeSeriesDataSet, source_df: pd.DataFrame, split: str, args: argparse.Namespace) -> pd.DataFrame:
    loader = dataset.to_dataloader(train=False, batch_size=args.batch_size, num_workers=0)
    pred = model.predict(loader, mode="quantiles", return_index=True, trainer_kwargs={"accelerator": args.accelerator, "devices": 1})
    arr = pred.output.detach().cpu().numpy()
    if arr.ndim == 3:
        arr = arr[:, 0, :]
    if arr.shape[1] != len(QUANTILES):
        raise ValueError(f"Unexpected TFT quantile prediction shape: {arr.shape}")
    idx = pred.index.copy()
    idx["time_idx"] = idx["time_idx"].astype(int)
    out = idx.merge(source_df, on=["node", "time_idx"], how="left")
    if out[["forecast_origin", "target_timestamp"]].isna().any().any():
        raise ValueError("TFT prediction index could not be joined back to source rows")
    out["split"] = split
    out["p10_tft_prediction"] = arr[:, 0]
    out["p50_tft_prediction"] = arr[:, 1]
    out["p90_tft_prediction"] = arr[:, 2]
    out["p10_tft_prediction"] = np.minimum(out["p10_tft_prediction"], out["p50_tft_prediction"])
    out["p90_tft_prediction"] = np.maximum(out["p90_tft_prediction"], out["p50_tft_prediction"])
    out["actual_price"] = out["target_price"]
    out["actual_above_300_flag"] = (out["actual_price"] > CAP).astype(int)
    out["season"] = season_from_ts(pd.to_datetime(out["target_timestamp"]))
    out["is_autumn"] = out["season"].eq("Autumn").astype(int)
    cols = [
        "node",
        "split",
        "forecast_origin",
        "target_timestamp",
        "horizon",
        "target_price",
        "p10_tft_prediction",
        "p50_tft_prediction",
        "p90_tft_prediction",
        "actual_price",
        "actual_above_300_flag",
        "season",
        "is_autumn",
    ]
    return out[cols].drop_duplicates(["node", "forecast_origin", "target_timestamp", "horizon"], keep="first").copy()


def conformal_calibrate_raw(pred: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    val = pred[pred["split"].eq("validation")].copy()
    if val.empty:
        raise ValueError("No validation rows available for uncapped conformal calibration")
    lower_error = val["p10_tft_prediction"] - val["actual_price"]
    upper_error = val["actual_price"] - val["p90_tft_prediction"]
    interval_error = pd.concat([lower_error, upper_error, pd.Series(0.0, index=val.index)], axis=1).max(axis=1)
    q = float(np.quantile(interval_error, 0.80))
    out = pred.copy()
    out["p10_tft_calibrated"] = out["p10_tft_prediction"] - q
    out["p90_tft_calibrated"] = out["p90_tft_prediction"] + q
    out["tft_interval_width"] = out["p90_tft_calibrated"] - out["p10_tft_calibrated"]
    out["actual_inside_tft_interval_flag"] = ((out["actual_price"] >= out["p10_tft_calibrated"]) & (out["actual_price"] <= out["p90_tft_calibrated"])).astype(int)
    return out, {"strategy": "global_conformal_on_raw_target", "target_coverage": 0.80, "q_adjustment": q, "validation_rows": int(len(val))}


def load_original_9c(path: str) -> pd.DataFrame:
    original = load_required_csv(Path(path), "Experiment 9C calibrated predictions")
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
    return original[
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


def merge_original_and_tft(tft_test: pd.DataFrame, experiment9c: str, experiment14: str | None) -> pd.DataFrame:
    tft_test = tft_test.copy()
    tft_test["forecast_origin"] = pd.to_datetime(tft_test["forecast_origin"])
    tft_test["target_timestamp"] = pd.to_datetime(tft_test["target_timestamp"])
    tft_test["horizon"] = pd.to_numeric(tft_test["horizon"], errors="raise").astype(int)
    original = load_original_9c(experiment9c)
    merged = tft_test.merge(original, on=["node", "forecast_origin", "target_timestamp", "horizon"], how="inner")
    if merged.empty:
        raise ValueError("Could not join TFT predictions to Experiment 9C predictions")
    if experiment14 and Path(experiment14).exists():
        capped = pd.read_csv(experiment14)
        capped["target_timestamp"] = pd.to_datetime(capped["target_timestamp"])
        capped["forecast_origin"] = pd.to_datetime(capped["forecast_origin"])
        capped["horizon"] = pd.to_numeric(capped["horizon"], errors="raise").astype(int)
        capped = capped[capped["horizon"].eq(24) & capped["split"].eq("test")].copy()
        capped_keep = [
            "node",
            "forecast_origin",
            "target_timestamp",
            "horizon",
            "p50_capped_prediction",
            "p90_capped_calibrated",
            "actual_price_capped_300",
            "actual_capped_inside_capped_interval_flag",
        ]
        merged = merged.merge(capped[capped_keep], on=["node", "forecast_origin", "target_timestamp", "horizon"], how="left")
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
        capped = g["actual_price_capped_300"]
        row = {
            "group_type": "overall" if not group_cols else "+".join(group_cols),
            "rows": int(len(g)),
            "MAE_raw_actual_original_p50": float(mean_absolute_error(raw, g["original_p50_prediction"])),
            "MAE_raw_actual_tft_p50": float(mean_absolute_error(raw, g["p50_tft_prediction"])),
            "RMSE_raw_actual_original_p50": rmse(raw, g["original_p50_prediction"]),
            "RMSE_raw_actual_tft_p50": rmse(raw, g["p50_tft_prediction"]),
            "bias_raw_actual_original_p50": float((raw - g["original_p50_prediction"]).mean()),
            "bias_raw_actual_tft_p50": float((raw - g["p50_tft_prediction"]).mean()),
            "pinball_p10_original": pinball_loss(raw, g["original_p10_prediction"], 0.1),
            "pinball_p50_original": pinball_loss(raw, g["original_p50_prediction"], 0.5),
            "pinball_p90_original": pinball_loss(raw, g["original_p90_prediction"], 0.9),
            "pinball_p10_tft": pinball_loss(raw, g["p10_tft_prediction"], 0.1),
            "pinball_p50_tft": pinball_loss(raw, g["p50_tft_prediction"], 0.5),
            "pinball_p90_tft": pinball_loss(raw, g["p90_tft_prediction"], 0.9),
            "coverage_original_calibrated_interval_against_raw_actual": float(((raw >= g["original_p10_calibrated"]) & (raw <= g["original_p90_calibrated"])).mean()),
            "coverage_tft_calibrated_interval_against_raw_actual": float(g["actual_inside_tft_interval_flag"].mean()),
            "avg_interval_width_original": float((g["original_p90_calibrated"] - g["original_p10_calibrated"]).mean()),
            "avg_interval_width_tft": float(g["tft_interval_width"].mean()),
            "std_p50_original": float(g["original_p50_prediction"].std()),
            "std_p50_tft": float(g["p50_tft_prediction"].std()),
            "MAE_capped_actual_original_p50": float(mean_absolute_error(capped, g["original_p50_prediction"])),
            "MAE_capped_actual_tft_p50": float(mean_absolute_error(capped, g["p50_tft_prediction"])),
            "MAE_capped_actual_exp14_capped_p50": np.nan,
            "coverage_exp14_capped_interval_against_capped_actual": np.nan,
            "MAE_near_boundary_250_350_original": np.nan,
            "MAE_near_boundary_250_350_tft": np.nan,
            "pct_tft_p90_ge_300_when_actual_gt_300": np.nan,
            "pct_tft_p50_ge_280": float((g["p50_tft_prediction"] >= 280).mean()),
        }
        if "p50_capped_prediction" in g.columns and g["p50_capped_prediction"].notna().any():
            row["MAE_capped_actual_exp14_capped_p50"] = float(mean_absolute_error(capped, g["p50_capped_prediction"]))
        if "actual_capped_inside_capped_interval_flag" in g.columns and g["actual_capped_inside_capped_interval_flag"].notna().any():
            row["coverage_exp14_capped_interval_against_capped_actual"] = float(g["actual_capped_inside_capped_interval_flag"].mean())
        near = g[raw.between(250, 350)]
        if len(near):
            row["MAE_near_boundary_250_350_original"] = float(mean_absolute_error(near["actual_price"], near["original_p50_prediction"]))
            row["MAE_near_boundary_250_350_tft"] = float(mean_absolute_error(near["actual_price"], near["p50_tft_prediction"]))
        spike = g[raw > CAP]
        if len(spike):
            row["pct_tft_p90_ge_300_when_actual_gt_300"] = float((spike["p90_tft_calibrated"] >= CAP).mean())
        for col, val in zip(group_cols, keys):
            row[col] = val
        rows.append(row)
    return pd.DataFrame(rows)


def residual_analysis(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["original_residual"] = work["actual_price"] - work["original_p50_prediction"]
    work["tft_uncapped_residual"] = work["actual_price"] - work["p50_tft_prediction"]
    work["exp14_capped_residual"] = work["actual_price_capped_300"] - work["p50_capped_prediction"] if "p50_capped_prediction" in work.columns else np.nan
    rows = []
    for name, cols in [("overall", []), ("node", ["node"]), ("season", ["season"])]:
        groups = [(("ALL",), work)] if not cols else work.groupby(cols, dropna=False)
        for keys, g in groups:
            if not isinstance(keys, tuple):
                keys = (keys,)
            for residual_col in ["original_residual", "tft_uncapped_residual", "exp14_capped_residual"]:
                s = g[residual_col].dropna()
                if s.empty:
                    continue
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
        raise ValueError("Could not join TFT predictions to Experiment 11C decision dataset")
    base = work["action_flag_11b"].eq(1)
    work["s0_original_11c_action_flag"] = (base & ~((work["probability_price_gt_p95"] < 0.55) & (work["original_p90_calibrated"] < 325))).astype(int)
    work["s1_tft_uncapped_no_decision_change_action_flag"] = work["s0_original_11c_action_flag"]
    work["s2_tft_uncapped_p90_300_action_flag"] = (base & ~((work["probability_price_gt_p95"] < 0.55) & (work["p90_tft_calibrated"] < 300))).astype(int)
    work["s2_tft_uncapped_p90_325_action_flag"] = (base & ~((work["probability_price_gt_p95"] < 0.55) & (work["p90_tft_calibrated"] < 325))).astype(int)
    rows = []
    stacks = {
        "S0_original_9C_9A_11C_12": "s0_original_11c_action_flag",
        "S1_tft_uncapped_no_decision_change": "s1_tft_uncapped_no_decision_change_action_flag",
        "S2_tft_uncapped_adapted_11C_p90_300": "s2_tft_uncapped_p90_300_action_flag",
        "S2_tft_uncapped_adapted_11C_p90_325": "s2_tft_uncapped_p90_325_action_flag",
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
                    "p50_tft_prediction",
                    "p90_tft_calibrated",
                    "probability_price_gt_p95",
                    "s0_original_11c_action_flag",
                    "s2_tft_uncapped_p90_325_action_flag",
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
    plt.plot(pd.to_datetime(one["target_timestamp"]), one["original_p50_prediction"], ".", label="Original 9C P50")
    plt.plot(pd.to_datetime(one["target_timestamp"]), one["p50_tft_prediction"], ".", label="TFT uncapped P50")
    plt.legend(); plt.tight_layout(); plt.savefig(p / "original_vs_tft_p50_selected_days.png", dpi=150); plt.close()
    plt.figure(figsize=(7, 4))
    plt.scatter(merged["actual_price"], merged["p50_tft_prediction"], s=2)
    plt.xlabel("Actual raw price"); plt.ylabel("TFT uncapped P50"); plt.tight_layout(); plt.savefig(p / "actual_raw_vs_tft_p50.png", dpi=150); plt.close()
    plt.figure(figsize=(7, 4))
    plt.hist(merged["actual_price"] - merged["original_p50_prediction"], bins=90, alpha=0.6, label="Original residual")
    plt.hist(merged["actual_price"] - merged["p50_tft_prediction"], bins=90, alpha=0.6, label="TFT uncapped residual")
    plt.legend(); plt.tight_layout(); plt.savefig(p / "residual_distributions_original_vs_tft.png", dpi=150); plt.close()
    season_cov = pd.DataFrame(
        {
            "season": sorted(merged["season"].dropna().unique()),
        }
    )
    season_cov["original_cov"] = season_cov["season"].map(
        merged.groupby("season").apply(lambda g: ((g["actual_price"] >= g["original_p10_calibrated"]) & (g["actual_price"] <= g["original_p90_calibrated"])).mean())
    )
    season_cov["tft_cov"] = season_cov["season"].map(merged.groupby("season")["actual_inside_tft_interval_flag"].mean())
    season_cov.plot(x="season", y=["original_cov", "tft_cov"], kind="bar", figsize=(7, 4)); plt.tight_layout(); plt.savefig(p / "calibration_coverage_by_season.png", dpi=150); plt.close()
    pd.DataFrame({"original": merged["original_p90_calibrated"] - merged["original_p10_calibrated"], "tft": merged["tft_interval_width"]}).plot(kind="box", figsize=(6, 4)); plt.tight_layout(); plt.savefig(p / "interval_width_comparison.png", dpi=150); plt.close()
    near = merged[merged["actual_price"].between(250, 350)]
    plt.figure(figsize=(7, 4)); plt.scatter(near["actual_price"], near["p50_tft_prediction"], s=4, label="TFT"); plt.scatter(near["actual_price"], near["original_p50_prediction"], s=4, label="9C"); plt.legend(); plt.tight_layout(); plt.savefig(p / "near_boundary_250_350_performance.png", dpi=150); plt.close()
    d300 = decision[decision["target"].eq("actual_extreme_300_flag")]
    d300.plot(x="stack", y=["recall", "precision"], kind="bar", figsize=(10, 4)); plt.tight_layout(); plt.savefig(p / "decision_precision_recall_by_stack.png", dpi=150); plt.close()
    stack["month"] = pd.to_datetime(stack["target_timestamp"]).dt.to_period("M").astype(str)
    stack.assign(false_s0=((stack["s0_original_11c_action_flag"] == 1) & (stack["actual_extreme_300_flag"] == 0)).astype(int), false_s2=((stack["s2_tft_uncapped_p90_325_action_flag"] == 1) & (stack["actual_extreme_300_flag"] == 0)).astype(int)).groupby("month")[["false_s0", "false_s2"]].sum().plot(kind="bar", figsize=(10, 4)); plt.tight_layout(); plt.savefig(p / "monthly_false_actions_original_vs_tft_stack.png", dpi=150); plt.close()
    stack.assign(missed_s0=((stack["s0_original_11c_action_flag"] == 0) & (stack["actual_extreme_300_flag"] == 1)).astype(int), missed_s2=((stack["s2_tft_uncapped_p90_325_action_flag"] == 0) & (stack["actual_extreme_300_flag"] == 1)).astype(int)).groupby("month")[["missed_s0", "missed_s2"]].sum().plot(kind="bar", figsize=(10, 4)); plt.tight_layout(); plt.savefig(p / "monthly_missed_events_original_vs_tft_stack.png", dpi=150); plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 15 / 14B: TFT uncapped base forecast.")
    parser.add_argument("--final-prices-dir", default="Data/FinalEnergyPrices")
    parser.add_argument("--dispatch-dir", default="Data/NodalPricesandVolumes")
    parser.add_argument("--cleared-offers-dir", default="Data/ClearedOffers")
    parser.add_argument("--offers-dir", default="Data/Offers")
    parser.add_argument("--gxp-ranking-file", default="Data/NetworkSupplyPoints/GXPsrankedbyDemand.csv")
    parser.add_argument("--validated-signals-file", default="Experiments/Experiment 9/outputs_exp9_base_forecast/DemandGenerationValidated_2023_2025.csv")
    parser.add_argument("--feature-list-file", default="Experiments/Experiment 9/outputs_exp9_base_forecast/feature_list.csv")
    parser.add_argument("--experiment9c", default="Experiments/Experiment 9C/outputs_exp9c_autumn_calibration/calibrated_predictions_exp9c.csv")
    parser.add_argument("--experiment11c", default="Experiments/Experiment11C_FalseActionReduction/decision_layer_11c_dataset_2025_h24.csv")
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
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    source_paths = {
        "validated_signals": args.validated_signals_file,
        "feature_list": args.feature_list_file,
        "experiment9c": args.experiment9c,
        "experiment11c": args.experiment11c,
        "experiment14_predictions": args.experiment14_predictions,
    }
    for label, path in source_paths.items():
        if label != "experiment14_predictions" and not Path(path).exists():
            raise FileNotFoundError(f"Required source missing for {label}: {path}")

    pred_path = outdir / "experiment15_tft_uncapped_predictions_2025_h24.csv"
    if args.reuse_predictions and pred_path.exists():
        test_pred = pd.read_csv(pred_path)
        test_pred = test_pred.drop_duplicates(["node", "forecast_origin", "target_timestamp", "horizon"], keep="first").copy()
        if not pd.to_numeric(test_pred["horizon"], errors="raise").eq(24).all():
            raise ValueError("Existing Experiment 15 predictions are not strictly horizon 24")
        test_pred.to_csv(pred_path, index=False)
        calibration = {"strategy": "loaded_existing_predictions"}
        build_summary = {"source": "loaded_existing_predictions"}
    else:
        supervised_by_node, features, build_summary = build_exp13_supervised(args, outdir)
        tft_df = prepare_tft_frame(supervised_by_node, features)
        if not tft_df["horizon"].eq(24).all():
            raise ValueError("Experiment 15 frame contains non-horizon-24 rows")
        train_ds, val_ds, test_ds = build_datasets(tft_df, features, args.encoder_length)
        best_ckpt = MODEL_DIR / "experiment15_tft_uncapped_best.ckpt"
        if args.reuse_checkpoint and best_ckpt.exists():
            model = TemporalFusionTransformer.load_from_checkpoint(best_ckpt)
        else:
            model = train_tft(train_ds, val_ds, args)
        map_cols = ["node", "time_idx", "forecast_origin", "target_timestamp", "horizon", "target_price"]
        source_map = tft_df[map_cols].copy()
        val_pred = predict_quantiles(model, val_ds, source_map, "validation", args)
        raw_test_pred = predict_quantiles(model, test_ds, source_map, "test", args)
        all_pred, calibration = conformal_calibrate_raw(pd.concat([val_pred, raw_test_pred], ignore_index=True))
        test_pred = all_pred[all_pred["split"].eq("test")].copy()
        if not test_pred["horizon"].eq(24).all():
            raise ValueError("Experiment 15 output contains non-horizon-24 rows")
        test_pred.to_csv(pred_path, index=False)

    merged = merge_original_and_tft(test_pred, args.experiment9c, args.experiment14_predictions)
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
    comparison.to_csv(outdir / "experiment15_base_model_comparison.csv", index=False)
    residuals = residual_analysis(merged)
    residuals.to_csv(outdir / "experiment15_residual_analysis.csv", index=False)
    stack, decision = full_stack_comparison(merged, args.experiment11c)
    decision.to_csv(outdir / "experiment15_full_stack_decision_comparison.csv", index=False)
    monthly_inspection(stack).to_csv(outdir / "experiment15_monthly_inspection_2025.csv", index=False)
    make_plots(outdir, merged, stack, decision)

    overall = comparison[comparison["group_type"].eq("overall")].iloc[0].to_dict()
    d300 = decision[decision["target"].eq("actual_extreme_300_flag")].copy()
    s0 = d300[d300["stack"].eq("S0_original_9C_9A_11C_12")].iloc[0].to_dict()
    s2_300 = d300[d300["stack"].eq("S2_tft_uncapped_adapted_11C_p90_300")].iloc[0].to_dict()
    s2_325 = d300[d300["stack"].eq("S2_tft_uncapped_adapted_11C_p90_325")].iloc[0].to_dict()
    best_s2 = s2_300 if (s2_300["recall"] >= 0.96 and s2_300["precision"] >= s2_325["precision"]) or s2_325["recall"] < 0.96 else s2_325
    summary = {
        "experiment": "Experiment 15 / Experiment 14B",
        "objective": "TFT uncapped/raw base forecast for horizon 24, compared against LightGBM 9C and TFT capped Experiment 14",
        "model_type": "TemporalFusionTransformer",
        "source_files": source_paths,
        "strict_horizon": 24,
        "target": "raw target_price, uncapped",
        "splits": {"train": "2023-01-01 to 2024-06-30", "validation": "2024-07-01 to 2024-12-31", "test": "2025-01-01 to 2025-12-31"},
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
        "overall_base_comparison": overall,
        "full_stack_s0": s0,
        "full_stack_s2_tft_p90_300": s2_300,
        "full_stack_s2_tft_p90_325": s2_325,
        "selected_full_stack_variant": best_s2,
        "whether_tft_uncapped_improves_raw_mae": bool(overall["MAE_raw_actual_tft_p50"] < overall["MAE_raw_actual_original_p50"]),
        "whether_tft_uncapped_improves_raw_rmse": bool(overall["RMSE_raw_actual_tft_p50"] < overall["RMSE_raw_actual_original_p50"]),
        "whether_tft_uncapped_improves_interval_coverage": bool(overall["coverage_tft_calibrated_interval_against_raw_actual"] >= overall["coverage_original_calibrated_interval_against_raw_actual"]),
        "whether_tft_uncapped_reduces_interval_width": bool(overall["avg_interval_width_tft"] < overall["avg_interval_width_original"]),
        "whether_tft_uncapped_improves_decision_precision": bool(best_s2["precision"] > s0["precision"]),
        "whether_recall_remains_ge_0.96": bool(best_s2["recall"] >= 0.96),
        "whether_tft_uncapped_improves_net_avoided_cost": bool(best_s2["total_avoided_cost_net"] > s0["total_avoided_cost_net"]),
        "should_replace_experiment9c": bool(overall["MAE_raw_actual_tft_p50"] < overall["MAE_raw_actual_original_p50"] and best_s2["recall"] >= 0.96 and best_s2["precision"] >= s0["precision"]),
        "runtime_seconds": time.perf_counter() - start,
    }
    (outdir / "experiment15_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print("\nDid TFT uncapped improve the raw base model?", summary["whether_tft_uncapped_improves_raw_mae"])
    print("9C raw MAE:", f"{overall['MAE_raw_actual_original_p50']:.3f}")
    print("TFT uncapped raw MAE:", f"{overall['MAE_raw_actual_tft_p50']:.3f}")
    print("9C raw coverage:", f"{overall['coverage_original_calibrated_interval_against_raw_actual']:.3f}")
    print("TFT uncapped raw coverage:", f"{overall['coverage_tft_calibrated_interval_against_raw_actual']:.3f}")
    print("Did TFT uncapped improve the full decision stack?", summary["whether_tft_uncapped_improves_decision_precision"])
    print("S0 recall/precision:", f"{s0['recall']:.3f}/{s0['precision']:.3f}")
    print("Best TFT stack recall/precision:", f"{best_s2['recall']:.3f}/{best_s2['precision']:.3f}")
    print("Should Experiment 15 replace Experiment 9C?", summary["should_replace_experiment9c"])


if __name__ == "__main__":
    main()
