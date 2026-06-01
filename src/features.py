from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import ForecastConfig


LOGGER = logging.getLogger(__name__)

PRICE_LAGS = [1, 2, 3, 6, 12, 24, 48, 96]
ROLLING_WINDOWS = [6, 12, 24, 48]
MAX_WINDOWS = [6, 12, 24, 48, 96]
SCARCITY_THRESHOLDS = [200, 300]
DEMAND_LAGS = [1, 2, 6, 12, 24, 48]
WEATHER_PLACEHOLDERS = [
    "forecast_temperature",
    "forecast_wind_speed",
    "forecast_wind_ramp",
    "forecast_rainfall",
    "temperature_anomaly",
]


def add_calendar_features(df: pd.DataFrame, time_col: str, config: ForecastConfig) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out[time_col])
    out["horizon_trading_period"] = ((ts.dt.hour * 60 + ts.dt.minute) // 30 + 1).astype(int)
    out["horizon_hour"] = ts.dt.hour + ts.dt.minute / 60.0
    out["horizon_day_of_week"] = ts.dt.dayofweek
    out["horizon_weekend"] = out["horizon_day_of_week"].isin([5, 6]).astype(int)
    out["horizon_month"] = ts.dt.month
    out["horizon_season"] = ((ts.dt.month % 12) // 3 + 1).astype(int)
    out["horizon_day_of_month"] = ts.dt.day
    out["horizon_day_of_year"] = ts.dt.dayofyear
    out["horizon_week_of_year"] = ts.dt.isocalendar().week.astype(int)
    out["horizon_quarter"] = ts.dt.quarter
    out["horizon_is_month_start"] = ts.dt.is_month_start.astype(int)
    out["horizon_is_month_end"] = ts.dt.is_month_end.astype(int)
    out["horizon_public_holiday"] = ts.dt.date.astype(str).isin(config.public_holidays).astype(int)
    out["tp_sin"] = np.sin(2 * np.pi * out["horizon_trading_period"] / 48.0)
    out["tp_cos"] = np.cos(2 * np.pi * out["horizon_trading_period"] / 48.0)
    out["dow_sin"] = np.sin(2 * np.pi * out["horizon_day_of_week"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["horizon_day_of_week"] / 7.0)
    out["month_sin"] = np.sin(2 * np.pi * out["horizon_month"] / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * out["horizon_month"] / 12.0)
    out["doy_sin"] = np.sin(2 * np.pi * out["horizon_day_of_year"] / 366.0)
    out["doy_cos"] = np.cos(2 * np.pi * out["horizon_day_of_year"] / 366.0)
    return out


def build_origin_features(history: pd.DataFrame, config: ForecastConfig) -> pd.DataFrame:
    df = history.sort_values("timestamp").drop_duplicates("timestamp", keep="last").copy()
    df = df.set_index("timestamp").asfreq("30min")
    df["node"] = config.node
    df["price_missing"] = df["price"].isna().astype(int)
    df["price"] = df["price"].ffill()

    for lag in PRICE_LAGS:
        df[f"price_lag_{lag}"] = df["price"].shift(lag)
    df["price_delta"] = df["price"].shift(1) - df["price"].shift(2)
    df["price_acceleration"] = df["price_delta"] - (df["price"].shift(2) - df["price"].shift(3))
    for window in ROLLING_WINDOWS:
        shifted = df["price"].shift(1)
        df[f"price_roll_mean_{window}"] = shifted.rolling(window, min_periods=max(2, window // 2)).mean()
        df[f"price_roll_std_{window}"] = shifted.rolling(window, min_periods=max(2, window // 2)).std()
    shifted_price = df["price"].shift(1)
    for window in MAX_WINDOWS:
        df[f"price_roll_max_{window}"] = shifted_price.rolling(window, min_periods=max(2, window // 2)).max()
    for threshold in SCARCITY_THRESHOLDS:
        high_price = (shifted_price > threshold).astype(float)
        for window in ROLLING_WINDOWS:
            df[f"price_count_gt_{threshold}_last_{window}"] = high_price.rolling(window, min_periods=max(2, window // 2)).sum()
    df["recent_max_price_24"] = df["price_roll_max_24"]
    df["recent_max_price_48"] = df["price_roll_max_48"]
    df["recent_spike_flag"] = (df["recent_max_price_24"] >= df["price"].shift(1).rolling(48, min_periods=12).quantile(0.95)).astype(int)

    for base in ["load_mw", "system_load_mw"]:
        if base in df.columns:
            df[base] = df[base].ffill()
            for lag in DEMAND_LAGS:
                df[f"{base}_lag_{lag}"] = df[base].shift(lag)
            df[f"{base}_roll_mean_24"] = df[base].shift(1).rolling(24, min_periods=6).mean()
            df[f"{base}_roll_std_24"] = df[base].shift(1).rolling(24, min_periods=6).std()
            df[f"{base}_ramp_1"] = df[base].shift(1) - df[base].shift(2)
            df[f"{base}_delta"] = df[base].shift(1) - df[base].shift(2)
            df[f"{base}_acceleration"] = df[f"{base}_delta"] - (df[base].shift(2) - df[base].shift(3))
            df[f"{base}_recent_peak_flag"] = (df[base].shift(1) >= df[base].shift(1).rolling(48, min_periods=12).quantile(0.95)).astype(int)

    supply_prefixes = (
        "system_",
        "total_offered_mw",
        "offered_mw_",
        "share_mw_",
        "weighted_avg_offer_price",
        "min_offer_price",
        "median_offer_price",
        "p75_offer_price",
        "p90_offer_price",
        "max_offer_price",
        "price_spread",
        "high_price_tail_spread",
        "low_cost_supply_ratio",
        "high_cost_supply_ratio",
        "scarcity_offer_ratio",
        "extreme_offer_ratio",
        "offer_slope_",
        "offer_count",
        "unique_participant_count",
        "unique_unit_count",
        "demand_to_",
        "headroom_",
        "total_supply_headroom",
        "scarcity_gap_",
        "scarcity_index_",
        "expensive_supply_dependence",
    )
    offer_metric_cols = [
        c
        for c in df.columns
        if c in {"total_cleared_mw", "max_cleared_offer_price", "weighted_avg_cleared_offer_price", "accepted_offer_count"}
        or c.startswith(supply_prefixes)
    ]
    for col in offer_metric_cols:
        df[col] = df[col].ffill()
        df[f"{col}_lag_1"] = df[col].shift(1)
        df[f"{col}_lag_2"] = df[col].shift(2)
        df[f"{col}_lag_6"] = df[col].shift(6)
        df[f"{col}_lag_12"] = df[col].shift(12)
        df[f"{col}_roll_mean_6"] = df[col].shift(1).rolling(6, min_periods=3).mean()
        df[f"{col}_roll_mean_12"] = df[col].shift(1).rolling(12, min_periods=6).mean()
        df[f"{col}_roll_std_12"] = df[col].shift(1).rolling(12, min_periods=6).std()
        df[f"{col}_roll_max_24"] = df[col].shift(1).rolling(24, min_periods=6).max()
        df[f"{col}_roll_mean_24"] = df[col].shift(1).rolling(24, min_periods=6).mean()
        df[f"{col}_roll_max_48"] = df[col].shift(1).rolling(48, min_periods=12).max()
    if "max_cleared_offer_price" in df.columns:
        df["recent_scarcity_proxy"] = (df["max_cleared_offer_price"].shift(1).rolling(24, min_periods=6).max() >= 500).astype(int)

    df = df.reset_index().rename(columns={"timestamp": "forecast_origin"})
    for placeholder in WEATHER_PLACEHOLDERS:
        df[placeholder] = np.nan
    return df


def make_supervised_frame(history: pd.DataFrame, config: ForecastConfig) -> pd.DataFrame:
    origins = build_origin_features(history, config)
    target = history[["timestamp", "price"]].drop_duplicates("timestamp").sort_values("timestamp")
    frames = []
    for horizon in range(1, config.max_horizon + 1):
        part = origins.copy()
        part["horizon"] = horizon
        part["target_timestamp"] = part["forecast_origin"] + pd.to_timedelta(horizon * 30, unit="m")
        part = add_calendar_features(part, "target_timestamp", config)
        part = part.merge(target.rename(columns={"timestamp": "target_timestamp", "price": "target_price"}), on="target_timestamp", how="left")
        frames.append(part)
    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["target_price"])
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    blocked = {"target_price", "target_timestamp", "forecast_origin", "timestamp", "node", "price"}
    cols = [c for c in df.columns if c not in blocked and pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().any()]
    return sorted(cols)


def latest_forecast_features(history: pd.DataFrame, config: ForecastConfig, forecast_origin: pd.Timestamp | None = None) -> pd.DataFrame:
    origins = build_origin_features(history, config)
    if forecast_origin is None:
        row = origins.sort_values("forecast_origin").tail(1)
    else:
        row = origins.loc[origins["forecast_origin"] <= forecast_origin].sort_values("forecast_origin").tail(1)
    if row.empty:
        raise ValueError("No historical rows available at or before forecast origin")
    rows = []
    for horizon in range(1, config.max_horizon + 1):
        part = row.copy()
        part["horizon"] = horizon
        part["target_timestamp"] = part["forecast_origin"] + pd.to_timedelta(horizon * 30, unit="m")
        part = add_calendar_features(part, "target_timestamp", config)
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def leakage_checks(supervised: pd.DataFrame) -> None:
    bad_time = supervised["target_timestamp"] <= supervised["forecast_origin"]
    if bad_time.any():
        raise ValueError(f"Leakage check failed: {int(bad_time.sum())} targets are not after forecast origin")
    forbidden = [c for c in supervised.columns if c.startswith("target_") and c != "target_price" and c != "target_timestamp"]
    if forbidden:
        raise ValueError(f"Leakage check failed: unexpected target-derived feature columns {forbidden}")
    weather = [c for c in WEATHER_PLACEHOLDERS if c in supervised.columns and supervised[c].notna().any()]
    if weather:
        LOGGER.warning("Weather placeholder columns contain values. Confirm these are forward forecasts, not observations: %s", weather)
