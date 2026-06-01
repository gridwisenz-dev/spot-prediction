from __future__ import annotations

import argparse
import pickle

import numpy as np
import pandas as pd

from src.config import ForecastConfig
from src.features import latest_forecast_features
from src.load_data import load_model_frame


def classify_risk(row: pd.Series) -> str:
    if row["p90"] >= 500 or row["p50"] >= 300:
        return "Extreme"
    if row["p90"] >= 300 or row["p50"] >= 200:
        return "High"
    if row["p90"] >= 200 or row["p50"] >= 120:
        return "Medium"
    return "Low"


def generate_forecast(config: ForecastConfig, forecast_origin: str | None = None) -> pd.DataFrame:
    with (config.model_dir / "model_registry.pkl").open("rb") as f:
        registry = pickle.load(f)
    history = load_model_frame(config)
    origin_ts = pd.Timestamp(forecast_origin) if forecast_origin else None
    features = latest_forecast_features(history, config, origin_ts)
    cols = registry["feature_columns"]
    rows = []
    for _, row in features.iterrows():
        horizon = int(row["horizon"])
        if horizon not in registry["models"]:
            continue
        x = row.to_frame().T.reindex(columns=cols)
        out = {
            "forecast_origin": row["forecast_origin"],
            "target_timestamp": row["target_timestamp"],
            "horizon": horizon,
            "node": config.node,
        }
        for q in registry["quantiles"]:
            out[f"p{int(q * 100)}"] = float(registry["models"][horizon][q].predict(x)[0])
        rows.append(out)
    forecast = pd.DataFrame(rows)
    forecast["p10"] = np.minimum(forecast["p10"], forecast["p50"])
    forecast["p90"] = np.maximum(forecast["p90"], forecast["p50"])
    forecast["spike_probability_proxy"] = np.clip((forecast["p90"] - forecast["p50"]) / forecast["p90"].replace(0, np.nan), 0, 1).fillna(0)
    forecast["risk"] = forecast.apply(classify_risk, axis=1)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    forecast.to_csv(config.output_dir / "latest_forecast.csv", index=False)
    return forecast


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate next 48 trading-period price forecast.")
    parser.add_argument("--final-prices-dir", default="Data/FinalEnergyPrices")
    parser.add_argument("--dispatch-dir", default="Data/NodalPricesandVolumes")
    parser.add_argument("--cleared-offers-dir", default="Data/ClearedOffers")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--node", default="ABY0111")
    parser.add_argument("--max-horizon", type=int, default=48)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--forecast-origin", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ForecastConfig.from_args(args)
    forecast = generate_forecast(config, args.forecast_origin)
    print(forecast.to_string(index=False))


if __name__ == "__main__":
    main()
