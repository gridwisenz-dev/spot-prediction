from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet

from src.config import ForecastConfig
from src.experiment9 import add_validated_demand_and_tightness
from src.experiment17_tft_observed_history_leakage_safe import (
    DECODER_CALENDAR_FEATURES,
    PREDICTION_LENGTH,
    add_calendar_features,
    build_datasets,
)
from src.features import build_origin_features


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "Data/PredictionsandAnalysis/Data"
DATA_DIR = DATA_ROOT / "January" if (DATA_ROOT / "January").exists() else DATA_ROOT
PRED_ROOT = ROOT / "Data/PredictionsandAnalysis/Predictions"
WEEK_DIR = PRED_ROOT / "Rest_2026-01-08_to_2026-01-31"
WEEK_ANALYSIS = WEEK_DIR / "Analysis"
WEEK_PLOTS = WEEK_ANALYSIS / "Plots"
EXP17_DIR = ROOT / "Experiments/Experiment17_TFTObservedHistoryLeakageSafe"
EXP17_CKPT = EXP17_DIR / "models/experiment17_tft_best.ckpt"
EXP17_PRED = EXP17_DIR / "experiment17_tft_predictions_2025_h24.csv"
TIMELINE_CACHE = ROOT / "Experiments/Inspection/Forecast_2025_12_31_TFT17_24_Periods/forecast_timeline_cache.parquet"
FEATURE_CACHE = ROOT / "Experiments/Inspection/Forecast_2025_12_31_TFT17_24_Periods/forecast_feature_list.json"

NODES = ["ISL0661", "PEN0331", "TWI2201"]


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required input missing: {path}")


def parse_timestamp(df: pd.DataFrame, date_col: str, period_col: str) -> pd.Series:
    return pd.to_datetime(df[date_col], errors="coerce") + pd.to_timedelta((pd.to_numeric(df[period_col], errors="coerce") - 1) * 30, unit="m")


def trading_period(ts: pd.Series) -> pd.Series:
    dt = pd.to_datetime(ts)
    return (dt.dt.hour * 2 + dt.dt.minute // 30 + 1).astype(int)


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
    timeline["timestamp"] = pd.to_datetime(timeline["timestamp"])
    return timeline, json.loads(FEATURE_CACHE.read_text())


def read_final_prices() -> pd.DataFrame:
    files = [DATA_DIR / "20251231_FinalEnergyPrices.csv", DATA_DIR / "202601_FinalEnergyPrices.csv"]
    for file in files:
        require(file)
    frames = []
    for file in files:
        df = pd.read_csv(file)
        df["timestamp"] = parse_timestamp(df, "TradingDate", "TradingPeriod")
        df = df[df["PointOfConnection"].isin(NODES)].copy()
        df = df.rename(columns={"PointOfConnection": "node", "DollarsPerMegawattHour": "price"})
        df["price"] = pd.to_numeric(df["price"], errors="coerce")
        frames.append(df[["timestamp", "node", "price"]].dropna())
    out = pd.concat(frames, ignore_index=True)
    out = out[(out["timestamp"] >= "2025-12-31") & (out["timestamp"] <= "2026-01-31 23:30")]
    return out.drop_duplicates(["timestamp", "node"], keep="last")


def aggregate_dispatch_demand() -> pd.DataFrame:
    frames = []
    for date in pd.date_range("2025-12-31", "2026-01-31", freq="D"):
        file = DATA_DIR / f"{date:%Y%m%d}_DispatchNodalPricesAndVolumes.csv"
        require(file)
        df = pd.read_csv(file, usecols=["TradingDate", "TradingPeriodNumber", "PointOfConnectionCode", "LoadMegawatts"])
        df["timestamp"] = parse_timestamp(df, "TradingDate", "TradingPeriodNumber")
        df["node"] = df["PointOfConnectionCode"].astype(str).str.upper()
        df["load_mw"] = pd.to_numeric(df["LoadMegawatts"], errors="coerce")
        dedup = df.groupby(["timestamp", "node"], as_index=False)["load_mw"].mean()
        frames.append(dedup.groupby("timestamp", as_index=False).agg(validated_system_demand_mw=("load_mw", "sum")))
    return pd.concat(frames, ignore_index=True).groupby("timestamp", as_index=False)["validated_system_demand_mw"].mean()


def aggregate_cleared_generation() -> pd.DataFrame:
    frames = []
    for date in pd.date_range("2025-12-31", "2026-01-31", freq="D"):
        file = DATA_DIR / f"{date:%Y%m%d}_ClearedOffers.csv"
        require(file)
        df = pd.read_csv(file, usecols=["TradingDate", "TradingPeriodNumber", "PointOfConnectionCode", "ClearedGenerationMegawatts", "ProductClass"])
        df = df[df["ProductClass"].astype(str).str.lower().eq("injection")].copy()
        df["timestamp"] = parse_timestamp(df, "TradingDate", "TradingPeriodNumber")
        df["node"] = df["PointOfConnectionCode"].astype(str).str.upper()
        df["generation_mw"] = pd.to_numeric(df["ClearedGenerationMegawatts"], errors="coerce")
        dedup = df.groupby(["timestamp", "node"], as_index=False)["generation_mw"].mean()
        frames.append(dedup.groupby("timestamp", as_index=False).agg(validated_system_generation_mw=("generation_mw", "sum")))
    return pd.concat(frames, ignore_index=True).groupby("timestamp", as_index=False)["validated_system_generation_mw"].mean()


def aggregate_offers() -> pd.DataFrame:
    thresholds = [75, 100, 150, 200]
    frames = []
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
    for date in pd.date_range("2025-12-31", "2026-01-31", freq="D"):
        file = DATA_DIR / f"{date:%Y%m%d}_Offers.csv"
        require(file)
        df = pd.read_csv(file, usecols=lambda c: c in wanted, low_memory=False)
        df["timestamp"] = parse_timestamp(df, "TradingDate", "TradingPeriod")
        if "ProductType" in df.columns:
            df = df[df["ProductType"].astype(str).str.lower().eq("energy")]
        if "ProductClass" in df.columns:
            df = df[df["ProductClass"].astype(str).str.lower().eq("injection")]
        if "UTCSubmissionDate" in df.columns and "UTCSubmissionTime" in df.columns:
            sub_ts = pd.to_datetime(df["UTCSubmissionDate"].astype(str) + " " + df["UTCSubmissionTime"].astype(str), errors="coerce")
            df = df[sub_ts.isna() | (sub_ts <= df["timestamp"])]
        if "IsLatestYesNo" in df.columns and df["IsLatestYesNo"].astype(str).str.upper().eq("Y").any():
            df = df[df["IsLatestYesNo"].astype(str).str.upper().eq("Y")]
        df["mw"] = pd.to_numeric(df["Megawatts"], errors="coerce")
        df["offer_price"] = pd.to_numeric(df["DollarsPerMegawattHour"], errors="coerce")
        df = df.dropna(subset=["timestamp", "mw", "offer_price"])
        dedupe_cols = [c for c in ["timestamp", "PointOfConnection", "Unit", "Tranche"] if c in df.columns]
        if "SubmissionOrder" in df.columns and dedupe_cols:
            df["SubmissionOrder"] = pd.to_numeric(df["SubmissionOrder"], errors="coerce")
            df = df.sort_values(["timestamp", "SubmissionOrder"]).drop_duplicates(dedupe_cols, keep="last")
        df["weighted_offer_value"] = df["mw"] * df["offer_price"]
        for threshold in thresholds:
            df[f"mw_below_{threshold}"] = np.where(df["offer_price"] <= threshold, df["mw"], 0.0)
        grouped = df.groupby("timestamp", as_index=False).agg(
            system_total_offered_mw=("mw", "sum"),
            system_weighted_offer_value=("weighted_offer_value", "sum"),
            system_p90_offer_price=("offer_price", lambda x: float(x.quantile(0.90))),
            **{f"system_offered_mw_below_{threshold}": (f"mw_below_{threshold}", "sum") for threshold in thresholds},
        )
        grouped["system_weighted_avg_offer_price"] = grouped["system_weighted_offer_value"] / grouped["system_total_offered_mw"].replace(0, np.nan)
        frames.append(grouped.drop(columns=["system_weighted_offer_value"]))
    out = pd.concat(frames, ignore_index=True)
    numeric = [c for c in out.columns if c != "timestamp"]
    return out.groupby("timestamp", as_index=False)[numeric].mean()


def build_new_history() -> pd.DataFrame:
    final = read_final_prices()
    demand = aggregate_dispatch_demand()
    generation = aggregate_cleared_generation()
    offers = aggregate_offers()
    validated = demand.merge(generation, on="timestamp", how="inner")
    frame = final.merge(validated, on="timestamp", how="left").merge(offers, on="timestamp", how="left")
    rows = []
    for node, group in frame.sort_values(["node", "timestamp"]).groupby("node"):
        hist = add_validated_demand_and_tightness(group.drop(columns=["node"]).reset_index(drop=True))
        hist["node"] = node
        rows.append(hist)
    return pd.concat(rows, ignore_index=True)


def extend_timeline(base_timeline: pd.DataFrame, features: list[str], new_history: pd.DataFrame) -> pd.DataFrame:
    rows = []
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
    for node in NODES:
        old = base_timeline[base_timeline["node"].eq(node)].copy()
        old_hist = old[[c for c in raw_cols if c in old.columns]].rename(columns={"observed_price": "price"})
        new_hist = new_history[new_history["node"].eq(node)].drop(columns=["node"]).copy()
        combined = pd.concat([old_hist, new_hist], ignore_index=True, sort=False)
        combined = combined.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
        origins = build_origin_features(combined, ForecastConfig(node=node, max_horizon=PREDICTION_LENGTH))
        origins = origins.rename(columns={"forecast_origin": "timestamp", "price": "observed_price"})
        origins["node"] = node
        origins = add_calendar_features(origins, "timestamp", ForecastConfig(node=node, max_horizon=PREDICTION_LENGTH))
        origins = origins.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
        origins["time_idx"] = np.arange(len(origins), dtype=int)
        for col in features:
            if col not in origins.columns:
                origins[col] = 0.0
            median = pd.to_numeric(base_timeline[col], errors="coerce").median() if col in base_timeline.columns else 0.0
            origins[col] = (
                pd.to_numeric(origins[col], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .ffill()
                .bfill()
                .fillna(float(0.0 if pd.isna(median) else median))
            )
        origins["split"] = np.select(
            [
                origins["timestamp"].between("2023-01-01", "2024-06-30 23:59:59"),
                origins["timestamp"].between("2024-07-01", "2024-12-31 23:59:59"),
                origins["timestamp"].between("2025-01-01", "2026-01-31 23:30:00"),
            ],
            ["train_origin", "validation_origin", "test_origin"],
            default="other",
        )
        rows.append(origins[origins["split"].ne("other")].copy())
    return pd.concat(rows, ignore_index=True)


def forecast_blocks() -> list[dict]:
    blocks = []
    # Jan 1-8 TP1 were already produced in the previous weekly run.
    day = pd.Timestamp("2026-01-08")
    blocks.append(
        {
            "target_date": day.date().isoformat(),
            "interval": "TP25-48",
            "forecast_origin": day + pd.Timedelta(hours=11, minutes=30),
            "target_start": day + pd.Timedelta(hours=12),
            "target_end": day + pd.Timedelta(hours=23, minutes=30),
        }
    )
    for day in pd.date_range("2026-01-09", "2026-01-31", freq="D"):
        blocks.append(
            {
                "target_date": day.date().isoformat(),
                "interval": "TP1-24",
                "forecast_origin": day - pd.Timedelta(minutes=30),
                "target_start": day,
                "target_end": day + pd.Timedelta(hours=11, minutes=30),
            }
        )
        blocks.append(
            {
                "target_date": day.date().isoformat(),
                "interval": "TP25-48",
                "forecast_origin": day + pd.Timedelta(hours=11, minutes=30),
                "target_start": day + pd.Timedelta(hours=12),
                "target_end": day + pd.Timedelta(hours=23, minutes=30),
            }
        )
    return blocks


def make_sample(timeline: pd.DataFrame, features: list[str], node: str, origin: pd.Timestamp) -> pd.DataFrame:
    node_timeline = timeline[timeline["node"].eq(node)].sort_values("timestamp").copy()
    if origin not in set(node_timeline["timestamp"]):
        raise RuntimeError(f"Forecast origin {origin} is unavailable for {node}.")
    origin_row = node_timeline[node_timeline["timestamp"].eq(origin)].iloc[-1]
    hist = node_timeline[node_timeline["timestamp"].le(origin)].tail(96).copy()
    future_rows = []
    for i in range(1, PREDICTION_LENGTH + 1):
        ts = origin + pd.Timedelta(minutes=30 * i)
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


def load_actuals() -> pd.DataFrame:
    actual = read_final_prices().rename(columns={"price": "actual_price"})
    actual["trading_period"] = trading_period(actual["timestamp"])
    return actual[["node", "timestamp", "trading_period", "actual_price"]]


def metrics(part: pd.DataFrame) -> dict:
    err = part["actual_price"] - part["p50_tft17_prediction"]
    action = part["action_flag_p90_ge_300"].astype(int)
    event = (part["actual_price"] > 300).astype(int)
    tp = int(((action == 1) & (event == 1)).sum())
    fp = int(((action == 1) & (event == 0)).sum())
    fn = int(((action == 0) & (event == 1)).sum())
    return {
        "rows": int(len(part)),
        "MAE": float(err.abs().mean()),
        "RMSE": float(np.sqrt(np.square(err).mean())),
        "bias_actual_minus_p50": float(err.mean()),
        "coverage_p10_p90": float(part["inside_calibrated_interval"].mean()),
        "avg_actual_price": float(part["actual_price"].mean()),
        "max_actual_price": float(part["actual_price"].max()),
        "avg_p50_prediction": float(part["p50_tft17_prediction"].mean()),
        "max_p90_calibrated": float(part["p90_tft17_calibrated"].max()),
        "actual_gt300_events": int(event.sum()),
        "action_flags": int(action.sum()),
        "false_actions": fp,
        "missed_gt300_events": fn,
        "recall_gt300": tp / (tp + fn) if (tp + fn) else np.nan,
        "precision_gt300": tp / (tp + fp) if (tp + fp) else np.nan,
    }


def write_day_interval_outputs(forecast: pd.DataFrame, block: dict) -> None:
    folder = PRED_ROOT / block["target_date"] / block["interval"]
    analysis = folder / "Analysis"
    plots = folder / "Plots"
    analysis.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)
    forecast.to_csv(folder / "forecast_vs_actual.csv", index=False)
    pd.DataFrame([{**block, **metrics(forecast)}]).to_csv(analysis / "metrics.csv", index=False)
    for node, part in forecast.groupby("node"):
        fig, ax = plt.subplots(figsize=(12, 5), dpi=150)
        x = part["trading_period"]
        ax.plot(x, part["actual_price"], marker="o", label="Actual", color="#111827", linewidth=2.1)
        ax.plot(x, part["p50_tft17_prediction"], marker="o", label="TFT17 P50", color="#2563eb", linewidth=1.8)
        ax.plot(x, part["p90_tft17_calibrated"], marker="o", label="Calibrated P90", color="#dc2626", linewidth=1.4)
        ax.fill_between(x, part["p10_tft17_calibrated"], part["p90_tft17_calibrated"], alpha=0.18, label="P10-P90")
        ax.axhline(300, color="#6b7280", linestyle="--", linewidth=1)
        ax.set_title(f"{node}: {block['target_date']} {block['interval']} forecast vs actual")
        ax.set_xlabel("Trading period")
        ax.set_ylabel("$/MWh")
        ax.grid(True, color="#e5e7eb")
        ax.legend()
        fig.tight_layout()
        fig.savefig(plots / f"{node}_forecast_vs_actual.png")
        plt.close(fig)


def make_week_plots(all_rows: pd.DataFrame) -> None:
    WEEK_PLOTS.mkdir(parents=True, exist_ok=True)
    for node, part in all_rows.groupby("node"):
        part = part.sort_values("target_timestamp")
        fig, ax = plt.subplots(figsize=(15, 6), dpi=150)
        ax.plot(part["target_timestamp"], part["actual_price"], label="Actual", color="#111827", linewidth=2)
        ax.plot(part["target_timestamp"], part["p50_tft17_prediction"], label="TFT17 P50", color="#2563eb", linewidth=1.6)
        ax.plot(part["target_timestamp"], part["p90_tft17_calibrated"], label="Calibrated P90", color="#dc2626", linewidth=1)
        ax.axhline(300, color="#6b7280", linestyle="--", linewidth=1)
        ax.set_title(f"{node}: Week forecast vs actual")
        ax.set_ylabel("$/MWh")
        ax.grid(True, color="#e5e7eb")
        ax.legend()
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(WEEK_PLOTS / f"{node}_week_forecast_vs_actual.png")
        plt.close(fig)

    all_rows["abs_error"] = (all_rows["actual_price"] - all_rows["p50_tft17_prediction"]).abs()
    top = all_rows.sort_values("abs_error", ascending=False).head(30).copy()
    fig, ax = plt.subplots(figsize=(12, 6), dpi=150)
    labels = top["node"] + " " + top["target_timestamp"].dt.strftime("%m-%d %H:%M")
    ax.barh(labels[::-1], top["abs_error"][::-1])
    ax.set_title("Largest absolute P50 errors")
    ax.set_xlabel("Absolute error ($/MWh)")
    fig.tight_layout()
    fig.savefig(WEEK_PLOTS / "largest_absolute_errors.png")
    plt.close(fig)


def main() -> None:
    for path in [EXP17_CKPT, TIMELINE_CACHE, FEATURE_CACHE]:
        require(path)
    WEEK_ANALYSIS.mkdir(parents=True, exist_ok=True)
    base_timeline, features = load_base_timeline()
    new_history = build_new_history()
    timeline = extend_timeline(base_timeline, features, new_history)
    train_ds, _val, _test = build_datasets(timeline, features, encoder_length=96)
    model = TemporalFusionTransformer.load_from_checkpoint(EXP17_CKPT)
    q = calibration_q()
    actuals = load_actuals()

    rows = []
    feature_samples = []
    blocks = forecast_blocks()
    for block in blocks:
        origin = pd.Timestamp(block["forecast_origin"])
        for node in NODES:
            sample = make_sample(timeline, features, node, origin)
            if len(feature_samples) < 10:
                future = sample[sample["timestamp"].gt(origin)].head(5).copy()
                future["forecast_origin"] = origin
                future["target_date"] = block["target_date"]
                future["interval"] = block["interval"]
                feature_samples.append(future[["node", "forecast_origin", "target_date", "interval", "timestamp", "time_idx", "observed_price"] + features])
            pred_ds = TimeSeriesDataSet.from_dataset(train_ds, sample, predict=True, stop_randomization=True)
            loader = pred_ds.to_dataloader(train=False, batch_size=1, num_workers=0)
            pred = model.predict(loader, mode="quantiles", return_index=True, trainer_kwargs={"accelerator": "cpu", "devices": 1})
            arr = pred.output.detach().cpu().numpy()[0]
            for i in range(PREDICTION_LENGTH):
                target_ts = origin + pd.Timedelta(minutes=30 * (i + 1))
                p10, p50, p90 = [float(v) for v in arr[i, :]]
                p10 = min(p10, p50)
                p90 = max(p90, p50)
                rows.append(
                    {
                        "target_date": block["target_date"],
                        "interval": block["interval"],
                        "node": node,
                        "forecast_origin": origin,
                        "target_timestamp": target_ts,
                        "horizon_period": i + 1,
                        "trading_period": int(target_ts.hour * 2 + target_ts.minute // 30 + 1),
                        "p10_tft17_prediction": p10,
                        "p50_tft17_prediction": p50,
                        "p90_tft17_prediction": p90,
                        "p10_tft17_calibrated": p10 - q,
                        "p90_tft17_calibrated": p90 + q,
                        "action_flag_p90_ge_300": int((p90 + q) >= 300),
                    }
                )
    forecast = pd.DataFrame(rows)
    forecast = forecast.merge(
        actuals.rename(columns={"timestamp": "target_timestamp"}),
        on=["node", "target_timestamp", "trading_period"],
        how="left",
    )
    if forecast["actual_price"].isna().any():
        missing = forecast[forecast["actual_price"].isna()][["target_date", "interval", "node", "target_timestamp"]].head(20)
        raise RuntimeError(f"Missing actuals after join. Examples:\n{missing}")
    forecast["prediction_error"] = forecast["actual_price"] - forecast["p50_tft17_prediction"]
    forecast["abs_prediction_error"] = forecast["prediction_error"].abs()
    forecast["inside_calibrated_interval"] = (
        (forecast["actual_price"] >= forecast["p10_tft17_calibrated"])
        & (forecast["actual_price"] <= forecast["p90_tft17_calibrated"])
    ).astype(int)
    forecast["actual_gt300_flag"] = (forecast["actual_price"] > 300).astype(int)

    for block in blocks:
        part = forecast[(forecast["target_date"].eq(block["target_date"])) & (forecast["interval"].eq(block["interval"]))].copy()
        write_day_interval_outputs(part, block)

    week_metrics = []
    week_metrics.append({"grouping": "overall", "group": "ALL", **metrics(forecast)})
    for col in ["target_date", "interval", "node"]:
        for key, part in forecast.groupby(col):
            week_metrics.append({"grouping": col, "group": key, **metrics(part)})
    week_metrics_df = pd.DataFrame(week_metrics)

    interesting = forecast.copy()
    interesting["alignment_type"] = np.select(
        [
            interesting["abs_prediction_error"] <= interesting["abs_prediction_error"].quantile(0.10),
            interesting["abs_prediction_error"] >= interesting["abs_prediction_error"].quantile(0.95),
            (interesting["actual_gt300_flag"].eq(1) & interesting["action_flag_p90_ge_300"].eq(1)),
            (interesting["actual_gt300_flag"].eq(1) & interesting["action_flag_p90_ge_300"].eq(0)),
        ],
        ["spectacular_alignment_low_error", "spectacular_misalignment_high_error", "high_price_correctly_flagged", "high_price_missed"],
        default="normal",
    )
    interesting = interesting[interesting["alignment_type"].ne("normal")].sort_values(["alignment_type", "abs_prediction_error"], ascending=[True, False])

    forecast.to_csv(WEEK_ANALYSIS / "week_forecast_vs_actual.csv", index=False)
    week_metrics_df.to_csv(WEEK_ANALYSIS / "week_metrics.csv", index=False)
    interesting.to_csv(WEEK_ANALYSIS / "interesting_alignments_and_misalignments.csv", index=False)
    new_history.to_csv(WEEK_ANALYSIS / "input_feature_history_2025-12-31_to_2026-01-07.csv", index=False)
    if feature_samples:
        pd.concat(feature_samples, ignore_index=True).to_csv(WEEK_ANALYSIS / "feature_values_sample_rows.csv", index=False)
    make_week_plots(forecast)

    summary = {
        "date_range": "2026-01-08 TP25 through 2026-01-31 TP48",
        "intervals": blocks,
        "rows": int(len(forecast)),
        "model": "Experiment 17 TFT observed-history model",
        "action_rule": "p90_tft17_calibrated >= 300",
        "overall_metrics": week_metrics_df[week_metrics_df["grouping"].eq("overall")].iloc[0].to_dict(),
        "largest_misalignments": forecast.sort_values("abs_prediction_error", ascending=False)
        .head(10)[["target_date", "interval", "node", "target_timestamp", "actual_price", "p50_tft17_prediction", "p90_tft17_calibrated", "abs_prediction_error", "action_flag_p90_ge_300"]]
        .to_dict(orient="records"),
        "best_alignments": forecast.sort_values("abs_prediction_error")
        .head(10)[["target_date", "interval", "node", "target_timestamp", "actual_price", "p50_tft17_prediction", "p90_tft17_calibrated", "abs_prediction_error", "action_flag_p90_ge_300"]]
        .to_dict(orient="records"),
        "outputs": {
            "week_analysis": str(WEEK_ANALYSIS),
            "week_forecast_vs_actual": str(WEEK_ANALYSIS / "week_forecast_vs_actual.csv"),
            "week_metrics": str(WEEK_ANALYSIS / "week_metrics.csv"),
            "interesting_cases": str(WEEK_ANALYSIS / "interesting_alignments_and_misalignments.csv"),
            "plots": str(WEEK_PLOTS),
        },
    }
    (WEEK_ANALYSIS / "week_analysis_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str)[:6000])


if __name__ == "__main__":
    main()
