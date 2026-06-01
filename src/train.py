from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from src.config import ForecastConfig
from src.features import feature_columns, leakage_checks, make_supervised_frame
from src.load_data import load_model_frame


LOGGER = logging.getLogger(__name__)


def build_estimator(quantile: float | None, random_state: int):
    try:
        from lightgbm import LGBMRegressor

        objective = "quantile" if quantile is not None else "regression"
        kwargs = {"objective": objective, "n_estimators": 500, "learning_rate": 0.04, "num_leaves": 31, "random_state": random_state}
        if quantile is not None:
            kwargs["alpha"] = quantile
        model = LGBMRegressor(**kwargs)
    except Exception:
        if quantile is None:
            model = HistGradientBoostingRegressor(loss="squared_error", max_iter=300, learning_rate=0.04, random_state=random_state)
        else:
            model = HistGradientBoostingRegressor(loss="quantile", quantile=quantile, max_iter=300, learning_rate=0.04, random_state=random_state)
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", model)])


def time_split(df: pd.DataFrame, config: ForecastConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    origins = np.array(sorted(df["forecast_origin"].dropna().unique()))
    test_start = origins[int(len(origins) * (1 - config.test_fraction))]
    train_val = origins[origins < test_start]
    val_start = train_val[int(len(train_val) * (1 - config.validation_fraction))]
    train = df[df["forecast_origin"] < val_start].copy()
    val = df[(df["forecast_origin"] >= val_start) & (df["forecast_origin"] < test_start)].copy()
    test = df[df["forecast_origin"] >= test_start].copy()
    return train, val, test


def pinball_loss(y_true, y_pred, q: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def train_models(config: ForecastConfig) -> dict[str, object]:
    history = load_model_frame(config)
    supervised = make_supervised_frame(history, config)
    leakage_checks(supervised)
    train, val, test = time_split(supervised, config)
    cols = feature_columns(train)
    config.model_dir.mkdir(parents=True, exist_ok=True)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    registry: dict[str, object] = {"feature_columns": cols, "quantiles": config.quantiles, "max_horizon": config.max_horizon, "models": {}}
    metrics = []
    for horizon in range(1, config.max_horizon + 1):
        h_train = train[train["horizon"] == horizon]
        h_val = val[val["horizon"] == horizon]
        if len(h_train) < 100:
            LOGGER.warning("Skipping horizon %s: only %s training rows", horizon, len(h_train))
            continue
        x_train, y_train = h_train[cols], h_train["target_price"]
        registry["models"][horizon] = {}
        for q in config.quantiles:
            model = build_estimator(q, config.random_state)
            model.fit(x_train, y_train)
            registry["models"][horizon][q] = model
            if len(h_val):
                pred = model.predict(h_val[cols])
                metrics.append({"horizon": horizon, "quantile": q, "pinball_loss": pinball_loss(h_val["target_price"], pred, q)})
        point = build_estimator(None, config.random_state)
        point.fit(x_train, y_train)
        registry["models"][horizon]["point"] = point
        if len(h_val):
            pred = point.predict(h_val[cols])
            metrics.append({"horizon": horizon, "quantile": "point", "mae": mean_absolute_error(h_val["target_price"], pred)})

    with (config.model_dir / "model_registry.pkl").open("wb") as f:
        pickle.dump(registry, f)
    supervised.to_parquet(config.output_dir / "supervised_frame.parquet", index=False)
    train.to_parquet(config.output_dir / "train_frame.parquet", index=False)
    val.to_parquet(config.output_dir / "validation_frame.parquet", index=False)
    test.to_parquet(config.output_dir / "test_frame.parquet", index=False)
    pd.DataFrame(metrics).to_csv(config.output_dir / "validation_metrics.csv", index=False)
    (config.model_dir / "training_metadata.json").write_text(
        json.dumps(
            {
                "node": config.node,
                "feature_columns": cols,
                "train_rows": len(train),
                "validation_rows": len(val),
                "test_rows": len(test),
                "train_origin_min": str(train["forecast_origin"].min()),
                "train_origin_max": str(train["forecast_origin"].max()),
                "test_origin_min": str(test["forecast_origin"].min()),
                "test_origin_max": str(test["forecast_origin"].max()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return registry


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train leakage-safe Gridwise price forecasting models.")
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
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = ForecastConfig.from_args(parse_args())
    train_models(config)


if __name__ == "__main__":
    main()
