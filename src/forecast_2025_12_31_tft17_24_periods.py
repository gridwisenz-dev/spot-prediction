from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet

from src.config import ForecastConfig
from src.experiment17_tft_observed_history_leakage_safe import (
    DECODER_CALENDAR_FEATURES,
    ENCODER_FEATURES,
    MODEL_DIR,
    PREDICTION_LENGTH,
    QUANTILES,
    add_calendar_features,
    build_datasets,
    build_timeline_frame,
)


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "Experiments/Inspection/Forecast_2025_12_31_TFT17_24_Periods"
PLOT_DIR = OUT_DIR / "graphs"
EXP17_PRED = ROOT / "Experiments/Experiment17_TFTObservedHistoryLeakageSafe/experiment17_tft_predictions_2025_h24.csv"
CKPT = ROOT / "Experiments/Experiment17_TFTObservedHistoryLeakageSafe/models/experiment17_tft_best.ckpt"
TIMELINE_CACHE = OUT_DIR / "forecast_timeline_cache.parquet"
FEATURE_CACHE = OUT_DIR / "forecast_feature_list.json"


def exp17_args() -> SimpleNamespace:
    return SimpleNamespace(
        final_prices_dir="Data/FinalEnergyPrices",
        dispatch_dir="Data/NodalPricesandVolumes",
        cleared_offers_dir="Data/ClearedOffers",
        offers_dir="Data/Offers",
        gxp_ranking_file="Data/NetworkSupplyPoints/GXPsrankedbyDemand.csv",
        validated_signals_file="Experiments/Experiment 9/outputs_exp9_base_forecast/DemandGenerationValidated_2023_2025.csv",
        top_n=3,
        start_date="2023-01-01",
        end_date="2025-12-31",
        encoder_length=96,
        batch_size=256,
        accelerator="cpu",
    )


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required input missing: {path}")


def trading_period(ts: pd.Series) -> pd.Series:
    dt = pd.to_datetime(ts)
    return (dt.dt.hour * 2 + (dt.dt.minute // 30) + 1).astype(int)


def calibration_q() -> float:
    require(EXP17_PRED)
    pred = pd.read_csv(EXP17_PRED)
    q_upper = pd.to_numeric(pred["p90_tft17_calibrated"] - pred["p90_tft17_prediction"], errors="coerce").median()
    q_lower = pd.to_numeric(pred["p10_tft17_prediction"] - pred["p10_tft17_calibrated"], errors="coerce").median()
    return float(np.nanmedian([q_upper, q_lower]))


def make_future_rows(node: str, origin_row: pd.Series, future_times: list[pd.Timestamp], features: list[str]) -> pd.DataFrame:
    rows = []
    for ts in future_times:
        row = origin_row.copy()
        row["timestamp"] = ts
        row["observed_price"] = float(origin_row["observed_price"])
        rows.append(row)
    future = pd.DataFrame(rows)
    future = add_calendar_features(
        future.drop(columns=[c for c in DECODER_CALENDAR_FEATURES if c in future.columns], errors="ignore"),
        "timestamp",
        ForecastConfig(node=node, max_horizon=PREDICTION_LENGTH),
    )
    for col in features:
        if col not in future.columns:
            future[col] = float(origin_row[col])
    return future


def predict_one_origin(
    model: TemporalFusionTransformer,
    train_ds: TimeSeriesDataSet,
    timeline: pd.DataFrame,
    features: list[str],
    node: str,
    origin: pd.Timestamp,
    q: float,
) -> dict:
    node_timeline = timeline[timeline["node"].eq(node)].sort_values("timestamp").copy()
    if origin not in set(node_timeline["timestamp"]):
        raise ValueError(f"Origin {origin} not available for node {node}")
    origin_row = node_timeline[node_timeline["timestamp"].eq(origin)].iloc[-1]
    hist = node_timeline[node_timeline["timestamp"].le(origin)].tail(96).copy()
    future_times = [origin + pd.Timedelta(minutes=30 * i) for i in range(1, PREDICTION_LENGTH + 1)]
    future = make_future_rows(node, origin_row, future_times, features)
    future["time_idx"] = np.arange(int(origin_row["time_idx"]) + 1, int(origin_row["time_idx"]) + 1 + PREDICTION_LENGTH)
    future["node"] = node
    future["split"] = "forecast_only"
    sample = pd.concat([hist, future], ignore_index=True, sort=False)
    sample = sample.sort_values("time_idx").reset_index(drop=True)
    for col in ["node", "time_idx", "timestamp", "observed_price"] + features:
        if col not in sample.columns:
            raise ValueError(f"Missing required sample column {col}")
    sample["observed_price"] = pd.to_numeric(sample["observed_price"], errors="coerce").fillna(float(origin_row["observed_price"]))
    for col in features:
        sample[col] = pd.to_numeric(sample[col], errors="coerce").replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0)

    pred_ds = TimeSeriesDataSet.from_dataset(train_ds, sample, predict=True, stop_randomization=True)
    loader = pred_ds.to_dataloader(train=False, batch_size=1, num_workers=0)
    pred = model.predict(loader, mode="quantiles", return_index=True, trainer_kwargs={"accelerator": "cpu", "devices": 1})
    arr = pred.output.detach().cpu().numpy()
    if arr.shape[1] < PREDICTION_LENGTH:
        raise ValueError(f"Unexpected prediction shape for {node} {origin}: {arr.shape}")
    h24 = arr[0, PREDICTION_LENGTH - 1, :]
    p10, p50, p90 = [float(x) for x in h24]
    p10 = min(p10, p50)
    p90 = max(p90, p50)
    target = origin + pd.Timedelta(minutes=30 * PREDICTION_LENGTH)
    return {
        "node": node,
        "forecast_origin": origin,
        "target_timestamp": target,
        "horizon": PREDICTION_LENGTH,
        "trading_period": int(target.hour * 2 + target.minute // 30 + 1),
        "p10_tft17_prediction": p10,
        "p50_tft17_prediction": p50,
        "p90_tft17_prediction": p90,
        "p10_tft17_calibrated": p10 - q,
        "p90_tft17_calibrated": p90 + q,
        "tft17_interval_width": (p90 + q) - (p10 - q),
        "action_flag_p90_ge_300": int((p90 + q) >= 300),
        "actual_price": np.nan,
        "actual_available": False,
        "feature_assumption": "future decoder market-history features frozen at forecast-origin values; calendar features advanced",
    }


def main() -> None:
    require(CKPT)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    args = exp17_args()
    if TIMELINE_CACHE.exists() and FEATURE_CACHE.exists():
        timeline = pd.read_parquet(TIMELINE_CACHE)
        features = json.loads(FEATURE_CACHE.read_text())
        build_summary = {"source": "cached_forecast_timeline", "nodes": sorted(timeline["node"].unique().tolist()), "feature_count": len(features)}
    else:
        timeline, features, build_summary = build_timeline_frame(args, OUT_DIR)
        timeline.to_parquet(TIMELINE_CACHE, index=False)
        FEATURE_CACHE.write_text(json.dumps(features, indent=2))
    train_ds, _val_ds, _test_ds = build_datasets(timeline, features, args.encoder_length)
    model = TemporalFusionTransformer.load_from_checkpoint(CKPT)
    q = calibration_q()

    origins = [pd.Timestamp("2025-12-30 12:00") + pd.Timedelta(minutes=30 * i) for i in range(PREDICTION_LENGTH)]
    nodes = sorted(timeline["node"].unique().tolist())
    rows = []
    for node in nodes:
        for origin in origins:
            rows.append(predict_one_origin(model, train_ds, timeline, features, node, origin, q))
    out = pd.DataFrame(rows).sort_values(["node", "target_timestamp"]).reset_index(drop=True)

    out.to_csv(OUT_DIR / "tft17_forecast_2025_12_31_first_24_periods.csv", index=False)

    for node, part in out.groupby("node"):
        fig, ax = plt.subplots(figsize=(12, 5), dpi=150)
        ax.plot(part["trading_period"], part["p50_tft17_prediction"], marker="o", label="TFT17 P50")
        ax.plot(part["trading_period"], part["p90_tft17_calibrated"], marker="o", label="Calibrated P90")
        ax.fill_between(part["trading_period"], part["p10_tft17_calibrated"], part["p90_tft17_calibrated"], alpha=0.18, label="Calibrated P10-P90")
        ax.axhline(300, color="#6b7280", linestyle="--", linewidth=1, label="$300 threshold")
        ax.set_title(f"{node}: TFT17 forecast for 2025-12-31 first 24 trading periods")
        ax.set_xlabel("Trading period")
        ax.set_ylabel("Price ($/MWh)")
        ax.grid(True, color="#e5e7eb")
        ax.legend()
        fig.tight_layout()
        fig.savefig(PLOT_DIR / f"{node}_tft17_forecast_2025_12_31_first_24_periods.png")
        plt.close(fig)

    summary = {
        "forecast_date": "2025-12-31",
        "periods_generated": "first 24 half-hour trading periods only, 00:00 to 11:30",
        "horizon": PREDICTION_LENGTH,
        "nodes": nodes,
        "rows": int(len(out)),
        "actuals_available": False,
        "actuals_note": "Current raw data and model outputs stop at 2025-12-30; no 2025-12-31 actuals are available in the project.",
        "model_checkpoint": str(CKPT),
        "calibration_q_from_experiment17_predictions": q,
        "forecast_mode_assumption": "For future decoder rows, non-calendar market-history features are frozen at the forecast-origin value. This avoids using unavailable future actuals, but differs from the original backtest dataset construction.",
        "outputs": {
            "csv": str(OUT_DIR / "tft17_forecast_2025_12_31_first_24_periods.csv"),
            "graphs": str(PLOT_DIR),
        },
        "build_summary": build_summary,
    }
    (OUT_DIR / "forecast_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
