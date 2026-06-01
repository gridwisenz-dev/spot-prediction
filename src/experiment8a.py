from __future__ import annotations

import argparse
import json
import logging
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ForecastConfig
from src.experiment4 import read_cleared_offers, read_final_prices, read_offers, read_top_gxps
from src.experiment6 import INVALID_FEATURE_PREFIXES, validation_report
from src.experiment7 import (
    CANDIDATE_FEATURES,
    VALIDATION_COLUMNS,
    build_histories,
)
from src.features import WEATHER_PLACEHOLDERS, leakage_checks, make_supervised_frame
from src.train import time_split


LOGGER = logging.getLogger(__name__)
warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

TARGETS = {
    "p95": "extreme_p95_flag",
    "gt300": "extreme_300_flag",
}
PROB_COLUMNS = {
    "p95": "probability_price_gt_p95",
    "gt300": "probability_price_gt_300",
}
HORIZON_BUCKETS = [(1, 6, "1-6"), (7, 12, "7-12"), (13, 24, "13-24")]


def risk_label(probability: float) -> str:
    if probability < 0.20:
        return "Low"
    if probability < 0.50:
        return "Medium"
    if probability < 0.80:
        return "High"
    return "Extreme"


def horizon_bucket(horizon: int) -> str:
    for low, high, label in HORIZON_BUCKETS:
        if low <= horizon <= high:
            return label
    return "other"


def available_features(df: pd.DataFrame) -> list[str]:
    cols = [c for c in CANDIDATE_FEATURES if c in df.columns and pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().any()]
    invalid = [c for c in cols if c == "sum_LoadMegawatts" or any(c.startswith(prefix) for prefix in INVALID_FEATURE_PREFIXES)]
    if invalid:
        raise ValueError(f"Invalid Experiment 8A features selected: {invalid}")
    return cols


def build_lgbm_classifier(y: pd.Series, random_state: int, n_estimators: int):
    from lightgbm import LGBMClassifier

    positives = int(y.sum())
    negatives = int(len(y) - positives)
    scale_pos_weight = negatives / positives if positives else 1.0
    model = LGBMClassifier(
        objective="binary",
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=30,
        random_state=random_state,
        verbosity=-1,
        n_jobs=1,
        scale_pos_weight=scale_pos_weight,
    )
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", model)])


def build_logistic_classifier(random_state: int):
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=random_state)),
        ]
    )


def train_classifier_registry(train: pd.DataFrame, features: list[str], target_col: str, args: argparse.Namespace, model_type: str) -> dict[str, object]:
    registry = {"feature_columns": features, "target_col": target_col, "model_type": model_type, "models": {}, "max_horizon": args.max_horizon}
    for horizon in range(1, args.max_horizon + 1):
        h_train = train[train["horizon"] == horizon]
        if len(h_train) < args.min_train_rows or h_train[target_col].nunique() < 2:
            continue
        if model_type == "lightgbm":
            model = build_lgbm_classifier(h_train[target_col], args.random_state, args.n_estimators)
        elif model_type == "logistic":
            model = build_logistic_classifier(args.random_state)
        else:
            raise ValueError(f"Unknown model_type {model_type}")
        model.fit(h_train[features], h_train[target_col])
        registry["models"][horizon] = model
    return registry


def predict_registry(test: pd.DataFrame, registry: dict[str, object], prob_col: str) -> pd.DataFrame:
    rows = []
    features = registry["feature_columns"]
    for horizon, group in test.groupby("horizon"):
        model = registry["models"].get(int(horizon))
        if model is None:
            continue
        out = group[["node", "forecast_origin", "target_timestamp", "horizon", "target_price", "extreme_p95_flag", "extreme_300_flag"]].copy()
        out[prob_col] = model.predict_proba(group[features])[:, 1]
        rows.append(out)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def binary_metrics(df: pd.DataFrame, target_col: str, prob_col: str, prefix: dict[str, object]) -> dict[str, object]:
    y = df[target_col].astype(int)
    prob = df[prob_col].astype(float)
    pred = (prob >= 0.5).astype(int)
    out = dict(prefix)
    out.update(
        {
            "rows": int(len(df)),
            "positives": int(y.sum()),
            "positive_rate": float(y.mean()),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, prob)) if y.nunique() > 1 else np.nan,
            "pr_auc": float(average_precision_score(y, prob)) if y.nunique() > 1 else np.nan,
            "brier_score": float(brier_score_loss(y, prob)),
        }
    )
    n_top = max(1, int(np.ceil(len(df) * 0.10)))
    top = df.assign(_prob=prob).sort_values("_prob", ascending=False).head(n_top)
    rest = df.assign(_prob=prob).sort_values("_prob", ascending=False).iloc[n_top:]
    out.update(
        {
            "top10_recall": float(top[target_col].sum() / y.sum()) if y.sum() else np.nan,
            "top10_precision": float(top[target_col].mean()),
            "avg_price_top10_risk": float(top["target_price"].mean()),
            "avg_price_rest": float(rest["target_price"].mean()) if len(rest) else np.nan,
        }
    )
    return out


def confusion_rows(df: pd.DataFrame, target_col: str, prob_col: str, prefix: dict[str, object]) -> list[dict[str, object]]:
    y = df[target_col].astype(int)
    pred = (df[prob_col] >= 0.5).astype(int)
    labels = [(0, 0, "tn"), (0, 1, "fp"), (1, 0, "fn"), (1, 1, "tp")]
    rows = []
    for actual, predicted, label in labels:
        row = dict(prefix)
        row.update({"cell": label, "actual": actual, "predicted": predicted, "count": int(((y == actual) & (pred == predicted)).sum())})
        rows.append(row)
    return rows


def lightgbm_importance(registry: dict[str, object], node: str, target_name: str) -> pd.DataFrame:
    rows = []
    features = registry["feature_columns"]
    for horizon, model in registry["models"].items():
        raw = model.named_steps["model"]
        if hasattr(raw, "feature_importances_"):
            for feature, importance in zip(features, raw.feature_importances_):
                rows.append({"node": node, "target": target_name, "horizon": horizon, "feature": feature, "importance": importance})
    return pd.DataFrame(rows)


def prepare_supervised(args: argparse.Namespace, output_dir: Path) -> tuple[dict[str, pd.DataFrame], list[str], dict[str, object]]:
    config = ForecastConfig(
        final_prices_dir=Path(args.final_prices_dir),
        dispatch_dir=Path(args.dispatch_dir),
        cleared_offers_dir=Path(args.cleared_offers_dir),
        output_dir=output_dir,
        model_dir=Path(args.model_dir),
        start_date=args.start_date,
        end_date=args.end_date,
        max_horizon=args.max_horizon,
    )
    object.__setattr__(config, "offers_dir", Path(args.offers_dir))
    object.__setattr__(config, "validated_signals_file", Path(args.validated_signals_file))
    nodes = read_top_gxps(Path(args.gxp_ranking_file), args.top_n)
    histories, assumptions = build_histories(config, nodes)
    supervised_by_node = {}
    sample_frames = []
    for node in nodes:
        supervised = make_supervised_frame(histories[node], ForecastConfig(node=node, max_horizon=args.max_horizon)).drop(columns=WEATHER_PLACEHOLDERS, errors="ignore")
        supervised["node"] = node
        leakage_checks(supervised)
        report = validation_report(supervised)
        if report["errors"]:
            raise ValueError(f"Experiment 8A validation failed for {node}: {report['errors']}")
        sample = supervised[["node", "forecast_origin", "target_price"] + [c for c in VALIDATION_COLUMNS if c in supervised.columns]].head(10)
        sample_frames.append(sample)
        supervised_by_node[node] = supervised
    pd.concat(sample_frames, ignore_index=True).to_csv(output_dir / "feature_sample.csv", index=False)
    return supervised_by_node, nodes, assumptions


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 8A: extreme price risk classifier.")
    parser.add_argument("--final-prices-dir", default="Data/FinalEnergyPrices")
    parser.add_argument("--dispatch-dir", default="Data/NodalPricesandVolumes")
    parser.add_argument("--cleared-offers-dir", default="Data/ClearedOffers")
    parser.add_argument("--offers-dir", default="Data/Offers")
    parser.add_argument("--gxp-ranking-file", default="Data/NetworkSupplyPoints/GXPsrankedbyDemand.csv")
    parser.add_argument("--validated-signals-file", default="Data/NetworkSupplyPoints/DemandGenerationValidated_2023.csv")
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--max-horizon", type=int, default=24)
    parser.add_argument("--n-estimators", type=int, default=50)
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default="2023-12-31")
    parser.add_argument("--output-dir", default="outputs_exp8a")
    parser.add_argument("--model-dir", default="models_exp8a")
    parser.add_argument("--min-train-rows", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    start = time.perf_counter()
    output_dir = Path(args.output_dir)
    model_dir = Path(args.model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    for path in output_dir.glob("*.csv"):
        path.unlink()
    for path in output_dir.glob("*.json"):
        path.unlink()

    supervised_by_node, nodes, assumptions = prepare_supervised(args, output_dir)
    combined_train_parts = []
    features = None
    for node, supervised in supervised_by_node.items():
        train, _, _ = time_split(supervised, ForecastConfig(node=node, max_horizon=args.max_horizon))
        combined_train_parts.append(train)
        features = available_features(train)
    combined_train = pd.concat(combined_train_parts, ignore_index=True)
    features = available_features(combined_train)
    pd.DataFrame({"feature": features}).to_csv(output_dir / "feature_list.csv", index=False)

    target_rows = []
    metric_rows = []
    horizon_rows = []
    confusion = []
    risk_prediction_frames = []
    importance_frames = []
    runtime_rows = []
    for node, supervised in supervised_by_node.items():
        node_start = time.perf_counter()
        train, val, test = time_split(supervised, ForecastConfig(node=node, max_horizon=args.max_horizon))
        p95_threshold = float(train["target_price"].quantile(0.95))
        for frame in [train, val, test]:
            frame["extreme_p95_flag"] = (frame["target_price"] > p95_threshold).astype(int)
            frame["extreme_300_flag"] = (frame["target_price"] > 300.0).astype(int)
        for split_name, frame in [("train", train), ("validation", val), ("test", test)]:
            for target_name, target_col in TARGETS.items():
                positives = int(frame[target_col].sum())
                target_rows.append(
                    {
                        "node": node,
                        "split": split_name,
                        "target": target_name,
                        "threshold": p95_threshold if target_name == "p95" else 300.0,
                        "rows": int(len(frame)),
                        "positives": positives,
                        "positive_rate": float(frame[target_col].mean()),
                    }
                )
        node_predictions = None
        for model_type in ["lightgbm", "logistic"]:
            target_predictions = []
            for target_name, target_col in TARGETS.items():
                registry = train_classifier_registry(train, features, target_col, args, model_type)
                (model_dir / node).mkdir(parents=True, exist_ok=True)
                with (model_dir / node).joinpath(f"{model_type}_{target_name}_registry.pkl").open("wb") as f:
                    pickle.dump(registry, f)
                prob_col = PROB_COLUMNS[target_name]
                pred = predict_registry(test, registry, prob_col)
                pred["model_type"] = model_type
                pred["target_model"] = target_name
                target_predictions.append(pred)
                prefix = {"node": node, "model_type": model_type, "target": target_name}
                metric_rows.append(binary_metrics(pred, target_col, prob_col, prefix))
                for bucket, group in pred.assign(horizon_bucket=pred["horizon"].map(horizon_bucket)).groupby("horizon_bucket"):
                    horizon_rows.append(binary_metrics(group, target_col, prob_col, {**prefix, "horizon_bucket": bucket}))
                confusion.extend(confusion_rows(pred, target_col, prob_col, prefix))
                if model_type == "lightgbm":
                    importance_frames.append(lightgbm_importance(registry, node, target_name))
            if model_type == "lightgbm":
                p95_pred = target_predictions[0].drop(columns=["target_model"])
                gt300_pred = target_predictions[1][["forecast_origin", "target_timestamp", "horizon", PROB_COLUMNS["gt300"]]]
                node_predictions = p95_pred.merge(gt300_pred, on=["forecast_origin", "target_timestamp", "horizon"], how="left")
                node_predictions["risk_label"] = node_predictions[PROB_COLUMNS["p95"]].map(risk_label)
        if node_predictions is not None:
            risk_prediction_frames.append(node_predictions)
        runtime_rows.append({"node": node, "runtime_seconds": time.perf_counter() - node_start})
        LOGGER.info("Finished %s", node)

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(output_dir / "node_level_metrics.csv", index=False)
    metrics.groupby(["model_type", "target"], as_index=False).mean(numeric_only=True).to_csv(output_dir / "aggregate_metrics.csv", index=False)
    pd.DataFrame(horizon_rows).to_csv(output_dir / "horizon_metrics.csv", index=False)
    pd.DataFrame(confusion).to_csv(output_dir / "confusion_matrix.csv", index=False)
    pd.DataFrame(target_rows).to_csv(output_dir / "target_summary.csv", index=False)
    predictions = pd.concat(risk_prediction_frames, ignore_index=True)
    predictions.to_csv(output_dir / "risk_predictions.csv", index=False)
    predictions.sort_values(PROB_COLUMNS["p95"], ascending=False).head(200).to_csv(output_dir / "top_risk_periods.csv", index=False)
    importance = pd.concat(importance_frames, ignore_index=True)
    importance_agg = importance.groupby(["target", "feature"], as_index=False)["importance"].mean().sort_values(["target", "importance"], ascending=[True, False])
    importance_agg.to_csv(output_dir / "feature_importance.csv", index=False)
    runtime_rows.append({"node": "__TOTAL__", "runtime_seconds": time.perf_counter() - start})
    pd.DataFrame(runtime_rows).to_csv(output_dir / "runtime_log.csv", index=False)

    summary = {
        "experiment": "Experiment 8A",
        "nodes": nodes,
        "features": features,
        "feature_count": len(features),
        "weather_features_used": False,
        "validated_signals_file": args.validated_signals_file,
        "aggregate_metrics": pd.read_csv(output_dir / "aggregate_metrics.csv").to_dict(orient="records"),
        "top20_lightgbm_features": importance_agg.groupby("target").head(20).to_dict(orient="records"),
        "tightness_features": importance_agg[importance_agg["feature"].str.contains("headroom_|ratio_", regex=True)].to_dict(orient="records"),
        "training_runtime_seconds": time.perf_counter() - start,
        **assumptions,
    }
    (output_dir / "experiment8a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(pd.read_csv(output_dir / "target_summary.csv").to_string(index=False))
    print("\nAggregate metrics")
    print(pd.read_csv(output_dir / "aggregate_metrics.csv").to_string(index=False))
    print("\nTop LightGBM features")
    print(importance_agg.groupby("target").head(20).to_string(index=False))


if __name__ == "__main__":
    main()
