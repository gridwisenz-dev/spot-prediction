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
from src.experiment9 import (
    add_validated_demand_and_tightness,
    aggregate_cleared_generation,
    aggregate_dispatch_demand,
    read_system_offers_exp9,
)
from src.experiment17_tft_observed_history_leakage_safe import (
    DECODER_CALENDAR_FEATURES,
    PREDICTION_LENGTH,
    add_calendar_features,
    build_datasets,
)


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "Data/PredictionsandAnalysis/Data"
PRED_DIR = ROOT / "Data/PredictionsandAnalysis/Predictions/2026-01-01"
ANALYSIS_DIR = PRED_DIR / "Analysis"
PLOT_DIR = PRED_DIR / "Plots"
EXP17_DIR = ROOT / "Experiments/Experiment17_TFTObservedHistoryLeakageSafe"
EXP17_CKPT = EXP17_DIR / "models/experiment17_tft_best.ckpt"
EXP17_PRED = EXP17_DIR / "experiment17_tft_predictions_2025_h24.csv"
TIMELINE_CACHE = ROOT / "Experiments/Inspection/Forecast_2025_12_31_TFT17_24_Periods/forecast_timeline_cache.parquet"
FEATURE_CACHE = ROOT / "Experiments/Inspection/Forecast_2025_12_31_TFT17_24_Periods/forecast_feature_list.json"

NODES = ["ISL0661", "PEN0331", "TWI2201"]
FORECAST_ORIGIN = pd.Timestamp("2025-12-31 23:30")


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


def load_base_timeline() -> tuple[pd.DataFrame, list[str]]:
    require(TIMELINE_CACHE)
    require(FEATURE_CACHE)
    timeline = pd.read_parquet(TIMELINE_CACHE)
    features = json.loads(FEATURE_CACHE.read_text())
    timeline["timestamp"] = pd.to_datetime(timeline["timestamp"])
    return timeline, features


def parse_trading_timestamp(df: pd.DataFrame, tp_col: str) -> pd.Series:
    return pd.to_datetime(df["TradingDate"]) + pd.to_timedelta((pd.to_numeric(df[tp_col]) - 1) * 30, unit="m")


def build_new_day_history() -> pd.DataFrame:
    for name in [
        "20251231_FinalEnergyPrices.csv",
        "20251231_DispatchNodalPricesAndVolumes.csv",
        "20251231_ClearedOffers.csv",
        "20251231_Offers.csv",
    ]:
        require(INPUT_DIR / name)

    final = pd.read_csv(INPUT_DIR / "20251231_FinalEnergyPrices.csv")
    final["timestamp"] = parse_trading_timestamp(final, "TradingPeriod")
    final = final[final["PointOfConnection"].isin(NODES)].copy()
    final = final.rename(columns={"PointOfConnection": "node", "DollarsPerMegawattHour": "price"})
    final["price"] = pd.to_numeric(final["price"], errors="coerce")
    final = final[["timestamp", "node", "price"]].dropna()

    config = ForecastConfig(
        dispatch_dir=INPUT_DIR,
        cleared_offers_dir=INPUT_DIR,
        output_dir=ANALYSIS_DIR,
        start_date="2025-12-31",
        end_date="2025-12-31",
        max_horizon=PREDICTION_LENGTH,
    )
    object.__setattr__(config, "offers_dir", INPUT_DIR)
    demand = aggregate_dispatch_demand(config)
    generation = aggregate_cleared_generation(config)
    validated = demand.merge(generation, on="timestamp", how="inner")
    offers = read_system_offers_exp9(config)
    frame = final.merge(validated, on="timestamp", how="left").merge(offers, on="timestamp", how="left")
    out = []
    for node, group in frame.sort_values(["node", "timestamp"]).groupby("node"):
        hist = add_validated_demand_and_tightness(group.drop(columns=["node"]).reset_index(drop=True))
        hist["node"] = node
        out.append(hist)
    return pd.concat(out, ignore_index=True)


def extend_timeline(base_timeline: pd.DataFrame, features: list[str], new_history: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for node in NODES:
        old = base_timeline[base_timeline["node"].eq(node)].copy()
        raw_cols = [
            "timestamp",
            "observed_price",
            "validated_system_demand_mw",
            "validated_system_generation_mw",
            "system_total_offered_mw",
            "system_weighted_avg_offer_price",
            "system_p90_offer_price",
            "system_offered_mw_below_75",
            "system_offered_mw_below_100",
            "system_offered_mw_below_150",
            "system_offered_mw_below_200",
            "headroom_75",
            "headroom_100",
            "headroom_150",
            "ratio_75",
            "ratio_100",
            "ratio_150",
        ]
        old_hist = old[[c for c in raw_cols if c in old.columns]].rename(columns={"observed_price": "price"})
        new_hist = new_history[new_history["node"].eq(node)].drop(columns=["node"]).copy()
        combined = pd.concat([old_hist, new_hist], ignore_index=True, sort=False)
        combined = combined.sort_values("timestamp").drop_duplicates("timestamp", keep="last")

        # Rebuild origin features by importing locally to avoid touching the training code path.
        from src.features import build_origin_features

        origins = build_origin_features(combined, ForecastConfig(node=node, max_horizon=PREDICTION_LENGTH))
        origins = origins.rename(columns={"forecast_origin": "timestamp", "price": "observed_price"})
        origins["node"] = node
        origins = add_calendar_features(origins, "timestamp", ForecastConfig(node=node, max_horizon=PREDICTION_LENGTH))
        origins = origins.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
        origins["time_idx"] = np.arange(len(origins), dtype=int)
        for col in features:
            if col not in origins.columns:
                origins[col] = 0.0
            origins[col] = pd.to_numeric(origins[col], errors="coerce")
            median = pd.to_numeric(base_timeline[col], errors="coerce").median() if col in base_timeline.columns else 0.0
            origins[col] = origins[col].replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(float(0.0 if pd.isna(median) else median))
        origins["split"] = np.select(
            [
                origins["timestamp"].between("2023-01-01", "2024-06-30 23:59:59"),
                origins["timestamp"].between("2024-07-01", "2024-12-31 23:59:59"),
                origins["timestamp"].between("2025-01-01", "2025-12-31 23:59:59"),
            ],
            ["train_origin", "validation_origin", "test_origin"],
            default="other",
        )
        rows.append(origins[origins["split"].ne("other")].copy())
    return pd.concat(rows, ignore_index=True)


def make_forecast_sample(timeline: pd.DataFrame, features: list[str], node: str) -> pd.DataFrame:
    node_timeline = timeline[timeline["node"].eq(node)].sort_values("timestamp").copy()
    if FORECAST_ORIGIN not in set(node_timeline["timestamp"]):
        raise RuntimeError(f"Forecast origin {FORECAST_ORIGIN} is not available for node {node}.")
    origin_row = node_timeline[node_timeline["timestamp"].eq(FORECAST_ORIGIN)].iloc[-1]
    hist = node_timeline[node_timeline["timestamp"].le(FORECAST_ORIGIN)].tail(96).copy()
    future_times = [FORECAST_ORIGIN + pd.Timedelta(minutes=30 * i) for i in range(1, PREDICTION_LENGTH + 1)]
    future_rows = []
    for ts in future_times:
        row = origin_row.copy()
        row["timestamp"] = ts
        row["observed_price"] = float(origin_row["observed_price"])
        future_rows.append(row)
    future = pd.DataFrame(future_rows)
    future = add_calendar_features(
        future.drop(columns=[c for c in DECODER_CALENDAR_FEATURES if c in future.columns], errors="ignore"),
        "timestamp",
        ForecastConfig(node=node, max_horizon=PREDICTION_LENGTH),
    )
    future["time_idx"] = np.arange(int(origin_row["time_idx"]) + 1, int(origin_row["time_idx"]) + 1 + PREDICTION_LENGTH)
    future["node"] = node
    future["split"] = "forecast_only"
    sample = pd.concat([hist, future], ignore_index=True, sort=False).sort_values("time_idx").reset_index(drop=True)
    sample["observed_price"] = pd.to_numeric(sample["observed_price"], errors="coerce").ffill().bfill()
    for col in features:
        sample[col] = pd.to_numeric(sample[col], errors="coerce").replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0)
    return sample


def main() -> None:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    require(EXP17_CKPT)

    base_timeline, features = load_base_timeline()
    new_history = build_new_day_history()
    timeline = extend_timeline(base_timeline, features, new_history)
    train_ds, _val_ds, _test_ds = build_datasets(timeline, features, encoder_length=96)
    model = TemporalFusionTransformer.load_from_checkpoint(EXP17_CKPT)
    q = calibration_q()

    forecast_rows = []
    feature_rows = []
    for node in NODES:
        sample = make_forecast_sample(timeline, features, node)
        pred_ds = TimeSeriesDataSet.from_dataset(train_ds, sample, predict=True, stop_randomization=True)
        loader = pred_ds.to_dataloader(train=False, batch_size=1, num_workers=0)
        pred = model.predict(loader, mode="quantiles", return_index=True, trainer_kwargs={"accelerator": "cpu", "devices": 1})
        arr = pred.output.detach().cpu().numpy()[0]
        for i in range(PREDICTION_LENGTH):
            target_ts = FORECAST_ORIGIN + pd.Timedelta(minutes=30 * (i + 1))
            p10, p50, p90 = [float(v) for v in arr[i, :]]
            p10 = min(p10, p50)
            p90 = max(p90, p50)
            forecast_rows.append(
                {
                    "forecast_run_date": "2026-01-01",
                    "node": node,
                    "forecast_origin": FORECAST_ORIGIN,
                    "target_timestamp": target_ts,
                    "horizon_period": i + 1,
                    "trading_period": int(target_ts.hour * 2 + target_ts.minute // 30 + 1),
                    "p10_tft17_prediction": p10,
                    "p50_tft17_prediction": p50,
                    "p90_tft17_prediction": p90,
                    "p10_tft17_calibrated": p10 - q,
                    "p90_tft17_calibrated": p90 + q,
                    "action_flag_p90_ge_300": int((p90 + q) >= 300),
                    "actual_price": np.nan,
                    "actual_available": False,
                }
            )
        future_part = sample[sample["timestamp"].gt(FORECAST_ORIGIN)].head(5).copy()
        feature_rows.append(future_part[["node", "timestamp", "time_idx", "observed_price"] + features].assign(forecast_origin=FORECAST_ORIGIN))

    forecast = pd.DataFrame(forecast_rows)
    feature_sample = pd.concat(feature_rows, ignore_index=True)
    forecast.to_csv(PRED_DIR / "forecast_12h_2026-01-01.csv", index=False)
    feature_sample.to_csv(ANALYSIS_DIR / "feature_values_top5_rows.csv", index=False)
    new_history.to_csv(ANALYSIS_DIR / "input_feature_history_2025-12-31.csv", index=False)

    for node, part in forecast.groupby("node"):
        fig, ax = plt.subplots(figsize=(12, 5), dpi=150)
        ax.plot(part["trading_period"], part["p50_tft17_prediction"], marker="o", label="TFT17 P50")
        ax.plot(part["trading_period"], part["p90_tft17_calibrated"], marker="o", label="Calibrated P90")
        ax.fill_between(part["trading_period"], part["p10_tft17_calibrated"], part["p90_tft17_calibrated"], alpha=0.18, label="P10-P90 calibrated")
        ax.axhline(300, color="#6b7280", linestyle="--", linewidth=1, label="$300 action threshold")
        ax.set_title(f"{node}: 2026-01-01 next 12-hour forecast from 2025-12-31 23:30")
        ax.set_xlabel("Trading period")
        ax.set_ylabel("Price ($/MWh)")
        ax.grid(True, color="#e5e7eb")
        ax.legend()
        fig.tight_layout()
        fig.savefig(PLOT_DIR / f"{node}_forecast_12h_2026-01-01.png")
        plt.close(fig)

    summary = {
        "forecast_run_date": "2026-01-01",
        "forecast_origin": str(FORECAST_ORIGIN),
        "target_range": [str(forecast["target_timestamp"].min()), str(forecast["target_timestamp"].max())],
        "nodes": NODES,
        "rows": int(len(forecast)),
        "model": "Experiment 17 TFT observed-history model",
        "model_checkpoint": str(EXP17_CKPT),
        "calibration_q": q,
        "action_rule": "action_flag_p90_ge_300 = 1 when p90_tft17_calibrated >= 300",
        "actuals_available": False,
        "feature_assumption": "For decoder future rows, market-history features are frozen from 2025-12-31 23:30 and calendar features are advanced through TP1-TP24.",
        "outputs": {
            "forecast_csv": str(PRED_DIR / "forecast_12h_2026-01-01.csv"),
            "analysis_folder": str(ANALYSIS_DIR),
            "feature_sample": str(ANALYSIS_DIR / "feature_values_top5_rows.csv"),
            "plots": str(PLOT_DIR),
        },
    }
    (PRED_DIR / "forecast_12h_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
