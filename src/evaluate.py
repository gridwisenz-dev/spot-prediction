from __future__ import annotations

import argparse
import json
import logging
import os
import pickle

os.makedirs("outputs/.matplotlib", exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", "outputs/.matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, mean_absolute_error, mean_squared_error

from src.config import ForecastConfig


LOGGER = logging.getLogger(__name__)
HORIZON_BUCKETS = [(1, 6), (7, 12), (13, 24), (25, 48)]


def pinball_loss(y_true, y_pred, q: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def smape(y_true, y_pred) -> float:
    denom = np.abs(y_true) + np.abs(y_pred)
    return float(np.mean(np.where(denom == 0, 0, 2 * np.abs(y_pred - y_true) / denom)))


def load_registry(config: ForecastConfig):
    with (config.model_dir / "model_registry.pkl").open("rb") as f:
        return pickle.load(f)


def predict_frame(df: pd.DataFrame, registry) -> pd.DataFrame:
    cols = registry["feature_columns"]
    rows = []
    for horizon, group in df.groupby("horizon"):
        if horizon not in registry["models"]:
            continue
        out = group[["forecast_origin", "target_timestamp", "horizon", "target_price", "horizon_trading_period", "horizon_season"]].copy()
        for q in registry["quantiles"]:
            out[f"p{int(q * 100)}"] = registry["models"][horizon][q].predict(group[cols])
        if "point" in registry["models"][horizon]:
            out["point"] = registry["models"][horizon]["point"].predict(group[cols])
        rows.append(out)
    pred = pd.concat(rows, ignore_index=True).sort_values(["forecast_origin", "horizon"])
    pred["p10"], pred["p50"], pred["p90"] = np.minimum(pred["p10"], pred["p50"]), pred["p50"], np.maximum(pred["p90"], pred["p50"])
    return pred


def evaluate(config: ForecastConfig) -> pd.DataFrame:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    registry = load_registry(config)
    test = pd.read_parquet(config.output_dir / "test_frame.parquet")
    train = pd.read_parquet(config.output_dir / "train_frame.parquet")
    supervised = pd.read_parquet(config.output_dir / "supervised_frame.parquet")
    pred = predict_frame(test, registry)
    spike_threshold = float(train["target_price"].quantile(0.95))
    pred["actual_spike"] = pred["target_price"] >= spike_threshold
    pred["predicted_spike"] = pred["p90"] >= spike_threshold
    baseline_predictions = build_baseline_predictions(pred, test, supervised)
    comparison = compare_models_and_baselines(pred, baseline_predictions, spike_threshold, config)
    bucket_comparison = compare_by_horizon_bucket(pred, baseline_predictions, spike_threshold, config)
    metrics = {
        "mae_p50": mean_absolute_error(pred["target_price"], pred["p50"]),
        "rmse_p50": float(np.sqrt(mean_squared_error(pred["target_price"], pred["p50"]))),
        "smape_p50": smape(pred["target_price"], pred["p50"]),
        "pinball_p10": pinball_loss(pred["target_price"], pred["p10"], 0.1),
        "pinball_p50": pinball_loss(pred["target_price"], pred["p50"], 0.5),
        "pinball_p90": pinball_loss(pred["target_price"], pred["p90"], 0.9),
        "p10_p90_coverage": float(((pred["target_price"] >= pred["p10"]) & (pred["target_price"] <= pred["p90"])).mean()),
        "spike_threshold_train_p95": spike_threshold,
        "spike_recall": float(((pred["actual_spike"]) & (pred["predicted_spike"])).sum() / max(1, pred["actual_spike"].sum())),
    }
    for threshold in config.spike_fixed_thresholds:
        actual = pred["target_price"] >= threshold
        detected = pred["p90"] >= threshold
        metrics[f"spike_recall_{int(threshold)}"] = float((actual & detected).sum() / max(1, actual.sum()))
    pred.to_csv(config.output_dir / "test_predictions.csv", index=False)
    baseline_predictions.to_csv(config.output_dir / "baseline_predictions.csv", index=False)
    comparison.to_csv(config.output_dir / "model_baseline_comparison.csv", index=False)
    bucket_comparison.to_csv(config.output_dir / "horizon_bucket_comparison.csv", index=False)
    (config.output_dir / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    make_plots(pred, registry, config)
    cm = confusion_matrix(pred["actual_spike"], pred["predicted_spike"], labels=[False, True])
    pd.DataFrame(cm, index=["actual_no_spike", "actual_spike"], columns=["pred_no_spike", "pred_spike"]).to_csv(config.output_dir / "spike_confusion_matrix.csv")
    print(json.dumps(metrics, indent=2))
    print(comparison.to_string(index=False))
    print(bucket_comparison.to_string(index=False))
    return pred


def build_baseline_predictions(pred: pd.DataFrame, test: pd.DataFrame, supervised: pd.DataFrame) -> pd.DataFrame:
    price_history = (
        supervised[["forecast_origin", "price"]]
        .dropna()
        .drop_duplicates("forecast_origin")
        .set_index("forecast_origin")["price"]
        .sort_index()
    )
    out = pred[["forecast_origin", "target_timestamp", "horizon", "target_price"]].copy()
    test_keys = test[["forecast_origin", "target_timestamp", "horizon", "price_roll_mean_48"]].copy()
    out = out.merge(test_keys, on=["forecast_origin", "target_timestamp", "horizon"], how="left")
    out["same_trading_period_yesterday"] = out["target_timestamp"].sub(pd.Timedelta(days=1)).map(price_history)
    out["same_trading_period_last_week"] = out["target_timestamp"].sub(pd.Timedelta(days=7)).map(price_history)
    out["rolling_average_48"] = out["price_roll_mean_48"]
    return out.drop(columns=["price_roll_mean_48"])


def compare_models_and_baselines(
    pred: pd.DataFrame,
    baseline_predictions: pd.DataFrame,
    spike_threshold: float,
    config: ForecastConfig,
) -> pd.DataFrame:
    rows = [
        _metric_row(
            name="gridwise_model",
            actual=pred["target_price"],
            p50=pred["p50"],
            p10=pred["p10"],
            p90=pred["p90"],
            spike_threshold=spike_threshold,
            spike_signal=pred["p90"],
            config=config,
            coverage_count=len(pred),
        )
    ]
    for col in ["same_trading_period_yesterday", "same_trading_period_last_week", "rolling_average_48"]:
        valid = baseline_predictions.dropna(subset=[col, "target_price"])
        rows.append(
            _metric_row(
                name=col,
                actual=valid["target_price"],
                p50=valid[col],
                p10=valid[col],
                p90=valid[col],
                spike_threshold=spike_threshold,
                spike_signal=valid[col],
                config=config,
                coverage_count=len(valid),
            )
        )
    return pd.DataFrame(rows)


def horizon_bucket(horizon: int) -> str:
    for start, end in HORIZON_BUCKETS:
        if start <= horizon <= end:
            return f"{start}-{end}"
    return "other"


def compare_by_horizon_bucket(
    pred: pd.DataFrame,
    baseline_predictions: pd.DataFrame,
    spike_threshold: float,
    config: ForecastConfig,
) -> pd.DataFrame:
    rows = []
    pred_bucketed = pred.assign(horizon_bucket=pred["horizon"].map(horizon_bucket))
    for bucket, group in pred_bucketed.groupby("horizon_bucket", sort=False):
        rows.append(
            _metric_row(
                name="gridwise_model",
                actual=group["target_price"],
                p50=group["p50"],
                p10=group["p10"],
                p90=group["p90"],
                spike_threshold=spike_threshold,
                spike_signal=group["p90"],
                config=config,
                coverage_count=len(group),
                horizon_bucket_name=bucket,
            )
        )
    baseline_bucketed = baseline_predictions.assign(horizon_bucket=baseline_predictions["horizon"].map(horizon_bucket))
    for col in ["same_trading_period_yesterday", "same_trading_period_last_week"]:
        for bucket, group in baseline_bucketed.groupby("horizon_bucket", sort=False):
            valid = group.dropna(subset=[col, "target_price"])
            rows.append(
                _metric_row(
                    name=col,
                    actual=valid["target_price"],
                    p50=valid[col],
                    p10=valid[col],
                    p90=valid[col],
                    spike_threshold=spike_threshold,
                    spike_signal=valid[col],
                    config=config,
                    coverage_count=len(valid),
                    horizon_bucket_name=bucket,
                )
            )
    order = {f"{start}-{end}": i for i, (start, end) in enumerate(HORIZON_BUCKETS)}
    out = pd.DataFrame(rows)
    out["_bucket_order"] = out["horizon_bucket"].map(order).fillna(999)
    out["_model_order"] = out["model"].map({"gridwise_model": 0, "same_trading_period_yesterday": 1, "same_trading_period_last_week": 2}).fillna(99)
    return out.sort_values(["_bucket_order", "_model_order"]).drop(columns=["_bucket_order", "_model_order"])


def _metric_row(
    name: str,
    actual: pd.Series,
    p50: pd.Series,
    p10: pd.Series,
    p90: pd.Series,
    spike_threshold: float,
    spike_signal: pd.Series,
    config: ForecastConfig,
    coverage_count: int,
    horizon_bucket_name: str | None = None,
) -> dict[str, float | int | str]:
    if len(actual) == 0:
        row: dict[str, float | int | str] = {"model": name, "rows_evaluated": 0}
        if horizon_bucket_name is not None:
            row["horizon_bucket"] = horizon_bucket_name
        return row
    actual_spike = actual >= spike_threshold
    predicted_spike = spike_signal >= spike_threshold
    row: dict[str, float | int | str] = {
        "model": name,
        "rows_evaluated": coverage_count,
        "mae": mean_absolute_error(actual, p50),
        "rmse": float(np.sqrt(mean_squared_error(actual, p50))),
        "pinball_p10": pinball_loss(actual, p10, 0.1),
        "pinball_p50": pinball_loss(actual, p50, 0.5),
        "pinball_p90": pinball_loss(actual, p90, 0.9),
        "pinball_mean": float(np.mean([pinball_loss(actual, p10, 0.1), pinball_loss(actual, p50, 0.5), pinball_loss(actual, p90, 0.9)])),
        "p10_p90_coverage": float(((actual >= p10) & (actual <= p90)).mean()),
        "spike_recall_train_p95": float((actual_spike & predicted_spike).sum() / max(1, actual_spike.sum())),
    }
    if horizon_bucket_name is not None:
        row = {"horizon_bucket": horizon_bucket_name, **row}
    for threshold in config.spike_fixed_thresholds:
        fixed_actual = actual >= threshold
        fixed_predicted = spike_signal >= threshold
        row[f"spike_recall_{int(threshold)}"] = float((fixed_actual & fixed_predicted).sum() / max(1, fixed_actual.sum()))
    return row


def make_plots(pred: pd.DataFrame, registry, config: ForecastConfig) -> None:
    plot_dir = config.output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    sample = pred.sort_values("target_timestamp").tail(48 * 14)
    plt.figure(figsize=(14, 5))
    plt.plot(sample["target_timestamp"], sample["target_price"], label="Actual", linewidth=1)
    plt.plot(sample["target_timestamp"], sample["p50"], label="P50", linewidth=1)
    plt.fill_between(sample["target_timestamp"], sample["p10"], sample["p90"], alpha=0.25, label="P10-P90")
    plt.legend()
    plt.title("Actual vs P10/P50/P90 forecasts")
    plt.tight_layout()
    plt.savefig(plot_dir / "actual_vs_interval.png", dpi=160)
    plt.close()

    pred.assign(abs_error=(pred["target_price"] - pred["p50"]).abs()).groupby("horizon_trading_period")["abs_error"].mean().plot(kind="bar", figsize=(12, 4))
    plt.title("Mean absolute error by trading period")
    plt.tight_layout()
    plt.savefig(plot_dir / "error_by_trading_period.png", dpi=160)
    plt.close()

    pred.assign(abs_error=(pred["target_price"] - pred["p50"]).abs()).groupby("horizon_season")["abs_error"].mean().plot(kind="bar", figsize=(7, 4))
    plt.title("Mean absolute error by season")
    plt.tight_layout()
    plt.savefig(plot_dir / "error_by_season.png", dpi=160)
    plt.close()

    feature_importance = extract_feature_importance(registry)
    if not feature_importance.empty:
        feature_importance.head(30).sort_values("importance").plot(kind="barh", x="feature", y="importance", legend=False, figsize=(9, 8))
        plt.title("Tree feature importance")
        plt.tight_layout()
        plt.savefig(plot_dir / "feature_importance.png", dpi=160)
        plt.close()
        feature_importance.to_csv(config.output_dir / "feature_importance.csv", index=False)


def extract_feature_importance(registry) -> pd.DataFrame:
    cols = registry["feature_columns"]
    rows = []
    for horizon, models in registry["models"].items():
        model = models.get(0.5)
        if not model:
            continue
        raw = model.named_steps["model"]
        if hasattr(raw, "feature_importances_"):
            for feature, importance in zip(cols, raw.feature_importances_):
                rows.append({"horizon": horizon, "feature": feature, "importance": importance})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).groupby("feature", as_index=False)["importance"].mean().sort_values("importance", ascending=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Gridwise price forecasting models.")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--node", default="ABY0111")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    evaluate(ForecastConfig(output_dir=args.output_dir, model_dir=args.model_dir, node=args.node))


if __name__ == "__main__":
    main()
