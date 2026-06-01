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

from src.experiment13_capped_base_forecast import (
    CAP,
    comparison_rows,
    conformal_calibrate,
    full_stack_comparison,
    make_plots,
    merge_original_and_capped,
    monthly_inspection,
    residual_analysis,
)
from src.experiment13_capped_base_forecast import build_supervised as build_exp13_supervised
from src.experiment9 import fixed_time_split


LOGGER = logging.getLogger(__name__)
OUTPUT_DIR = Path("Experiments/Experiment14_TFTBaseForecast")
MODEL_DIR = OUTPUT_DIR / "models"
QUANTILES = [0.1, 0.5, 0.9]


def prepare_tft_frame(supervised_by_node: dict[str, pd.DataFrame], features: list[str]) -> pd.DataFrame:
    frames = []
    for node, supervised in supervised_by_node.items():
        h24 = supervised[supervised["horizon"].eq(24)].copy()
        train, val, test = fixed_time_split(h24)
        h24["split"] = np.select(
            [
                h24.index.isin(train.index),
                h24.index.isin(val.index),
                h24.index.isin(test.index),
            ],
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
        raise ValueError("No horizon 24 rows available for TFT training")
    for col in features:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        median = df.loc[df["split"].eq("train"), col].median()
        if pd.isna(median):
            median = 0.0
        df[col] = df[col].replace([np.inf, -np.inf], np.nan).fillna(float(median))
    df["target_price_capped_300"] = pd.to_numeric(df["target_price_capped_300"], errors="coerce").clip(upper=CAP)
    df = df.dropna(subset=["target_price_capped_300"])
    return df


def build_datasets(df: pd.DataFrame, features: list[str], encoder_length: int) -> tuple[TimeSeriesDataSet, TimeSeriesDataSet, TimeSeriesDataSet]:
    train_df = df[df["split"].eq("train")].copy()
    if train_df.empty:
        raise ValueError("No TFT training rows available")
    common = dict(
        time_idx="time_idx",
        target="target_price_capped_300",
        group_ids=["node"],
        max_encoder_length=encoder_length,
        min_encoder_length=max(12, encoder_length // 2),
        max_prediction_length=1,
        min_prediction_length=1,
        static_categoricals=["node"],
        time_varying_known_reals=["time_idx"] + features,
        time_varying_unknown_reals=["target_price_capped_300"],
        categorical_encoders={"node": NaNLabelEncoder().fit(df["node"])},
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=False,
    )
    train_ds = TimeSeriesDataSet(train_df, **common)
    val_min = int(df.loc[df["split"].eq("validation"), "time_idx"].min())
    test_min = int(df.loc[df["split"].eq("test"), "time_idx"].min())
    val_data = df[df["split"].isin(["train", "validation"])].copy()
    test_data = df.copy()
    val_ds = TimeSeriesDataSet.from_dataset(train_ds, val_data, min_prediction_idx=val_min, stop_randomization=True)
    test_ds = TimeSeriesDataSet.from_dataset(train_ds, test_data, min_prediction_idx=test_min, stop_randomization=True)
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
    checkpoint = pl.callbacks.ModelCheckpoint(dirpath=MODEL_DIR, filename="experiment14_tft_best", monitor="val_loss", mode="min")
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
    out["p10_capped_prediction"] = arr[:, 0]
    out["p50_capped_prediction"] = arr[:, 1]
    out["p90_capped_prediction"] = arr[:, 2]
    out["p10_capped_prediction"] = np.minimum(out["p10_capped_prediction"], out["p50_capped_prediction"])
    out["p90_capped_prediction"] = np.maximum(out["p90_capped_prediction"], out["p50_capped_prediction"])
    for col in ["p10_capped_prediction", "p50_capped_prediction", "p90_capped_prediction"]:
        out[col] = out[col].clip(upper=CAP)
    out["actual_price"] = out["target_price"]
    out["actual_price_capped_300"] = out["target_price_capped_300"]
    out["actual_above_300_flag"] = (out["actual_price"] > CAP).astype(int)
    out["season"] = pd.to_datetime(out["target_timestamp"]).dt.month.map({12: "Summer", 1: "Summer", 2: "Summer", 3: "Autumn", 4: "Autumn", 5: "Autumn", 6: "Winter", 7: "Winter", 8: "Winter", 9: "Spring", 10: "Spring", 11: "Spring"})
    out["is_autumn"] = out["season"].eq("Autumn").astype(int)
    cols = [
        "node",
        "split",
        "forecast_origin",
        "target_timestamp",
        "horizon",
        "target_price",
        "target_price_capped_300",
        "p10_capped_prediction",
        "p50_capped_prediction",
        "p90_capped_prediction",
        "actual_price",
        "actual_price_capped_300",
        "actual_above_300_flag",
        "season",
        "is_autumn",
    ]
    return out[cols].drop_duplicates(["node", "forecast_origin", "target_timestamp", "horizon"], keep="first").copy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 14: TFT capped base forecast.")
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
        "experiment9a": args.experiment9a,
        "experiment11c": args.experiment11c,
        "experiment12": args.experiment12,
    }
    for label, path in source_paths.items():
        if not Path(path).exists():
            raise FileNotFoundError(f"Required source missing for {label}: {path}")

    pred_path = outdir / "experiment14_tft_predictions_2025_h24.csv"
    if args.reuse_predictions and pred_path.exists():
        test_pred = pd.read_csv(pred_path)
        test_pred = test_pred.drop_duplicates(["node", "forecast_origin", "target_timestamp", "horizon"], keep="first").copy()
        if not pd.to_numeric(test_pred["horizon"], errors="raise").eq(24).all():
            raise ValueError("Existing Experiment 14 predictions are not strictly horizon 24")
        test_pred.to_csv(pred_path, index=False)
        calibration = {"strategy": "loaded_existing_predictions"}
        build_summary = {"source": "loaded_existing_predictions"}
    else:
        supervised_by_node, features, build_summary = build_exp13_supervised(args, outdir)
        tft_df = prepare_tft_frame(supervised_by_node, features)
        if not tft_df["horizon"].eq(24).all():
            raise ValueError("Experiment 14 frame contains non-horizon-24 rows")
        train_ds, val_ds, test_ds = build_datasets(tft_df, features, args.encoder_length)
        best_ckpt = MODEL_DIR / "experiment14_tft_best.ckpt"
        if args.reuse_checkpoint and best_ckpt.exists():
            model = TemporalFusionTransformer.load_from_checkpoint(best_ckpt)
        else:
            model = train_tft(train_ds, val_ds, args)
        map_cols = ["node", "time_idx", "forecast_origin", "target_timestamp", "horizon", "target_price", "target_price_capped_300"]
        source_map = tft_df[map_cols].copy()
        val_pred = predict_quantiles(model, val_ds, source_map, "validation", args)
        raw_test_pred = predict_quantiles(model, test_ds, source_map, "test", args)
        all_pred, calibration = conformal_calibrate(pd.concat([val_pred, raw_test_pred], ignore_index=True))
        test_pred = all_pred[all_pred["split"].eq("test")].copy()
        if not test_pred["horizon"].eq(24).all():
            raise ValueError("Experiment 14 output contains non-horizon-24 rows")
        test_pred.to_csv(pred_path, index=False)

    merged = merge_original_and_capped(test_pred, source_paths)
    merged["month"] = pd.to_datetime(merged["target_timestamp"]).dt.month
    merged["season"] = merged["season_x"].fillna(merged.get("season_y"))
    merged["is_autumn"] = merged["season"].eq("Autumn").astype(int)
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
    comparison.to_csv(outdir / "experiment14_base_model_comparison.csv", index=False)
    residuals = residual_analysis(merged)
    residuals.to_csv(outdir / "experiment14_residual_analysis.csv", index=False)
    stack, decision = full_stack_comparison(merged, source_paths)
    decision.to_csv(outdir / "experiment14_full_stack_decision_comparison.csv", index=False)
    inspection = monthly_inspection(stack)
    inspection.to_csv(outdir / "experiment14_monthly_inspection_2025.csv", index=False)
    make_plots(outdir, merged, stack, decision)

    overall = comparison[comparison["group_type"].eq("overall")].iloc[0].to_dict()
    d300 = decision[decision["target"].eq("actual_extreme_300_flag")]
    s0 = d300[d300["stack"].eq("S0_original_9C_9A_11C_12")].iloc[0].to_dict()
    s2 = d300[d300["stack"].eq("S2_capped_base_adapted_11C_p90_325")].iloc[0].to_dict()
    summary = {
        "experiment": "Experiment 14",
        "objective": "TFT capped-base forecast for horizon 24, keeping Experiment 13 scope/evaluation",
        "model_type": "TemporalFusionTransformer",
        "source_files": source_paths,
        "strict_horizon": 24,
        "cap": CAP,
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
        "whether_tft_capped_base_improves_normal_regime_accuracy": bool(overall["MAE_capped_actual_capped_p50"] < overall["MAE_capped_actual_original_p50"]),
        "whether_tft_capped_base_improves_calibration": bool(overall["coverage_capped_calibrated_interval_against_capped_actual"] >= overall["coverage_original_calibrated_interval_against_raw_actual"]),
        "whether_tft_capped_base_reduces_interval_width": bool(overall["avg_interval_width_capped"] < overall["avg_interval_width_original"]),
        "full_stack_s0": s0,
        "full_stack_s2_tft_p90_325": s2,
        "whether_tft_improves_decision_precision": bool(s2["precision"] > s0["precision"]),
        "whether_recall_remains_ge_0.96": bool(s2["recall"] >= 0.96),
        "whether_tft_improves_net_avoided_cost": bool(s2["total_avoided_cost_net"] > s0["total_avoided_cost_net"]),
        "should_replace_experiment9c": bool(overall["MAE_capped_actual_capped_p50"] < overall["MAE_capped_actual_original_p50"] and s2["recall"] >= 0.96 and s2["precision"] >= s0["precision"]),
        "runtime_seconds": time.perf_counter() - start,
    }
    (outdir / "experiment14_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print("\nDid TFT capping improve the base model?", summary["whether_tft_capped_base_improves_normal_regime_accuracy"])
    print("Original MAE vs capped target:", f"{overall['MAE_capped_actual_original_p50']:.3f}")
    print("TFT capped MAE vs capped target:", f"{overall['MAE_capped_actual_capped_p50']:.3f}")
    print("Original raw interval coverage:", f"{overall['coverage_original_calibrated_interval_against_raw_actual']:.3f}")
    print("TFT capped target interval coverage:", f"{overall['coverage_capped_calibrated_interval_against_capped_actual']:.3f}")
    print("Did TFT improve the full decision stack?", summary["whether_tft_improves_decision_precision"])
    print("S0 recall/precision:", f"{s0['recall']:.3f}/{s0['precision']:.3f}")
    print("S2 TFT recall/precision:", f"{s2['recall']:.3f}/{s2['precision']:.3f}")
    print("Should Experiment 14 replace Experiment 9C?", summary["should_replace_experiment9c"])


if __name__ == "__main__":
    main()
