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
from src.experiment4 import read_top_gxps
from src.experiment9 import (
    CANDIDATE_FEATURES,
    FEATURE_SAMPLE_COLUMNS,
    INVALID_FEATURE_PREFIXES,
    build_histories,
    fixed_time_split,
    horizon_bucket,
    read_validated_system_signals,
    season_from_timestamp,
    validate_feature_table,
)
from src.features import WEATHER_PLACEHOLDERS, leakage_checks, make_supervised_frame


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
THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80]
TOP_BANDS = [0.05, 0.10, 0.20]
SCHEME_B_BINS = [-np.inf, 0.10, 0.25, 0.40, np.inf]
SCHEME_B_LABELS = ["Low", "Medium", "High", "Extreme"]


def available_features(df: pd.DataFrame) -> list[str]:
    cols = [c for c in CANDIDATE_FEATURES if c in df.columns and pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().any()]
    invalid = [c for c in cols if c == "sum_LoadMegawatts" or any(c.startswith(prefix) for prefix in INVALID_FEATURE_PREFIXES)]
    if invalid:
        raise ValueError(f"Invalid Experiment 9A features selected: {invalid}")
    return cols


def build_lgbm_classifier(y: pd.Series, random_state: int, n_estimators: int) -> tuple[Pipeline, float]:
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
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", model)]), float(scale_pos_weight)


def build_logistic_classifier(random_state: int) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=random_state)),
        ]
    )


def train_classifier_registry(
    train: pd.DataFrame,
    features: list[str],
    target_col: str,
    args: argparse.Namespace,
    model_type: str,
) -> tuple[dict[str, object], pd.DataFrame]:
    registry = {"feature_columns": features, "target_col": target_col, "model_type": model_type, "models": {}, "max_horizon": args.max_horizon}
    rows = []
    for horizon in range(1, args.max_horizon + 1):
        h_train = train[train["horizon"] == horizon]
        positives = int(h_train[target_col].sum())
        negatives = int(len(h_train) - positives)
        scale_pos_weight = negatives / positives if positives else 1.0
        rows.append(
            {
                "horizon": horizon,
                "model_type": model_type,
                "target_col": target_col,
                "positive_count": positives,
                "negative_count": negatives,
                "positive_rate": float(h_train[target_col].mean()) if len(h_train) else np.nan,
                "scale_pos_weight": float(scale_pos_weight),
            }
        )
        if len(h_train) < args.min_train_rows or h_train[target_col].nunique() < 2:
            continue
        if model_type == "lightgbm":
            model, scale_pos_weight = build_lgbm_classifier(h_train[target_col], args.random_state, args.n_estimators)
        elif model_type == "logistic":
            model = build_logistic_classifier(args.random_state)
        else:
            raise ValueError(f"Unknown model_type {model_type}")
        model.fit(h_train[features], h_train[target_col])
        registry["models"][horizon] = model
    return registry, pd.DataFrame(rows)


def predict_registry(df: pd.DataFrame, registry: dict[str, object], prob_col: str, node: str, split: str) -> pd.DataFrame:
    rows = []
    features = registry["feature_columns"]
    for horizon, group in df.groupby("horizon"):
        model = registry["models"].get(int(horizon))
        if model is None:
            continue
        out = group[["forecast_origin", "target_timestamp", "horizon", "target_price", "extreme_p95_flag", "extreme_300_flag"]].copy()
        out[prob_col] = model.predict_proba(group[features])[:, 1]
        rows.append(out)
    if not rows:
        return pd.DataFrame()
    pred = pd.concat(rows, ignore_index=True)
    pred.insert(0, "node", node)
    pred.insert(1, "split", split)
    pred["horizon_bucket"] = pred["horizon"].map(horizon_bucket)
    pred["season"] = season_from_timestamp(pd.to_datetime(pred["target_timestamp"]))
    return pred


def safe_auc(y: pd.Series, prob: pd.Series) -> float:
    return float(roc_auc_score(y, prob)) if y.nunique() > 1 else np.nan


def safe_pr_auc(y: pd.Series, prob: pd.Series) -> float:
    return float(average_precision_score(y, prob)) if y.nunique() > 1 else np.nan


def binary_metrics(df: pd.DataFrame, target_col: str, prob_col: str, threshold: float, prefix: dict[str, object]) -> dict[str, object]:
    y = df[target_col].astype(int)
    prob = df[prob_col].astype(float)
    pred = (prob >= threshold).astype(int)
    out = dict(prefix)
    out.update(
        {
            "rows": int(len(df)),
            "positives": int(y.sum()),
            "positive_rate": float(y.mean()) if len(y) else np.nan,
            "threshold": float(threshold),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "roc_auc": safe_auc(y, prob),
            "pr_auc": safe_pr_auc(y, prob),
            "brier_score": float(brier_score_loss(y, prob)) if len(y) else np.nan,
        }
    )
    for band in TOP_BANDS:
        n_top = max(1, int(np.ceil(len(df) * band)))
        top = df.assign(_prob=prob).sort_values("_prob", ascending=False).head(n_top)
        rest = df.assign(_prob=prob).sort_values("_prob", ascending=False).iloc[n_top:]
        out[f"recall_top_{int(band * 100)}pct"] = float(top[target_col].sum() / y.sum()) if y.sum() else np.nan
        out[f"precision_top_{int(band * 100)}pct"] = float(top[target_col].mean()) if len(top) else np.nan
        out[f"avg_price_top_{int(band * 100)}pct"] = float(top["target_price"].mean()) if len(top) else np.nan
        out[f"avg_price_rest_top_{int(band * 100)}pct"] = float(rest["target_price"].mean()) if len(rest) else np.nan
        out[f"price_uplift_top_{int(band * 100)}pct"] = (
            float(top["target_price"].mean() - rest["target_price"].mean()) if len(top) and len(rest) else np.nan
        )
    return out


def threshold_sweep(df: pd.DataFrame, group_cols: list[str] | None = None) -> pd.DataFrame:
    rows = []
    groups = [("overall", "all", df)]
    if group_cols:
        for col in group_cols:
            groups += [(col, key, group) for key, group in df.groupby(col, dropna=False, sort=False)]
    for group_type, group_value, group in groups:
        y = group["extreme_p95_flag"].astype(int)
        for threshold in THRESHOLDS:
            pred = group[PROB_COLUMNS["p95"]] >= threshold
            fp = int(((y == 0) & pred).sum())
            tn = int(((y == 0) & (~pred)).sum())
            flagged = group.loc[pred]
            rest = group.loc[~pred]
            avg_flagged = float(flagged["target_price"].mean()) if len(flagged) else np.nan
            avg_rest = float(rest["target_price"].mean()) if len(rest) else np.nan
            rows.append(
                {
                    "group_type": group_type,
                    "group_value": group_value,
                    "threshold": threshold,
                    "rows": int(len(group)),
                    "positives": int(y.sum()),
                    "recall": float(recall_score(y, pred.astype(int), zero_division=0)),
                    "precision": float(precision_score(y, pred.astype(int), zero_division=0)),
                    "f1": float(f1_score(y, pred.astype(int), zero_division=0)),
                    "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else np.nan,
                    "periods_flagged": int(pred.sum()),
                    "pct_periods_flagged": float(pred.mean() * 100),
                    "avg_actual_price_flagged": avg_flagged,
                    "avg_actual_price_not_flagged": avg_rest,
                    "price_uplift": avg_flagged - avg_rest if pd.notna(avg_flagged) and pd.notna(avg_rest) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def select_threshold(sweep: pd.DataFrame) -> dict[str, object]:
    overall = sweep[sweep["group_type"].eq("overall")].copy()
    candidates = overall[(overall["recall"] >= 0.60) & (overall["precision"] >= 0.10) & (overall["price_uplift"] > 0)]
    if candidates.empty:
        candidates = overall[(overall["recall"] >= 0.50) & (overall["price_uplift"] > 0)]
    if candidates.empty:
        candidates = overall
    selected = candidates.sort_values(["f1", "recall", "price_uplift"], ascending=False).head(1).iloc[0].to_dict()
    return selected


def scheme_b_labels(prob: pd.Series) -> pd.Series:
    return pd.cut(prob, bins=SCHEME_B_BINS, labels=SCHEME_B_LABELS, right=False).astype(str)


def risk_label_summary(df: pd.DataFrame, split: str) -> pd.DataFrame:
    rows = []
    tmp = df.copy()
    tmp["risk_label"] = scheme_b_labels(tmp[PROB_COLUMNS["p95"]])
    for label in SCHEME_B_LABELS:
        group = tmp[tmp["risk_label"].eq(label)]
        rows.append(
            {
                "split": split,
                "risk_label": label,
                "count": int(len(group)),
                "pct_periods": float(len(group) / len(tmp) * 100) if len(tmp) else np.nan,
                "avg_actual_price": float(group["target_price"].mean()) if len(group) else np.nan,
                "median_actual_price": float(group["target_price"].median()) if len(group) else np.nan,
                "p90_actual_price": float(group["target_price"].quantile(0.90)) if len(group) else np.nan,
                "p95_event_rate": float(group["extreme_p95_flag"].mean()) if len(group) else np.nan,
                "gt300_event_rate": float(group["extreme_300_flag"].mean()) if len(group) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def confusion_rows(df: pd.DataFrame, target_col: str, prob_col: str, threshold: float, prefix: dict[str, object]) -> list[dict[str, object]]:
    y = df[target_col].astype(int)
    pred = (df[prob_col] >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    labels = [("tn", 0, 0, cm[0, 0]), ("fp", 0, 1, cm[0, 1]), ("fn", 1, 0, cm[1, 0]), ("tp", 1, 1, cm[1, 1])]
    rows = []
    for cell, actual, predicted, count in labels:
        row = dict(prefix)
        row.update({"threshold": threshold, "cell": cell, "actual": actual, "predicted": predicted, "count": int(count)})
        rows.append(row)
    return rows


def lightgbm_importance(registry: dict[str, object], node: str, target_name: str) -> pd.DataFrame:
    rows = []
    features = registry["feature_columns"]
    for horizon, model in registry["models"].items():
        raw = model.named_steps["model"]
        for feature, importance in zip(features, raw.feature_importances_):
            rows.append({"node": node, "target": target_name, "horizon": horizon, "feature": feature, "importance": float(importance)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 9A: calibrated high-price risk classifier.")
    parser.add_argument("--final-prices-dir", default="Data/FinalEnergyPrices")
    parser.add_argument("--dispatch-dir", default="Data/NodalPricesandVolumes")
    parser.add_argument("--cleared-offers-dir", default="Data/ClearedOffers")
    parser.add_argument("--offers-dir", default="Data/Offers")
    parser.add_argument("--gxp-ranking-file", default="Data/NetworkSupplyPoints/GXPsrankedbyDemand.csv")
    parser.add_argument("--validated-signals-file", default="Experiments/Experiment 9/outputs_exp9_base_forecast/DemandGenerationValidated_2023_2025.csv")
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--max-horizon", type=int, default=24)
    parser.add_argument("--n-estimators", type=int, default=80)
    parser.add_argument("--min-train-rows", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--output-dir", default="Experiments/Experiment 9A/outputs_exp9a_risk_model")
    parser.add_argument("--model-dir", default="Experiments/Experiment 9A/models_exp9a_risk_model")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_start = time.perf_counter()
    output_dir = Path(args.output_dir)
    model_dir = Path(args.model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    config = ForecastConfig(
        final_prices_dir=Path(args.final_prices_dir),
        dispatch_dir=Path(args.dispatch_dir),
        cleared_offers_dir=Path(args.cleared_offers_dir),
        output_dir=output_dir,
        model_dir=model_dir,
        start_date=args.start_date,
        end_date=args.end_date,
        max_horizon=args.max_horizon,
    )
    object.__setattr__(config, "offers_dir", Path(args.offers_dir))

    nodes = read_top_gxps(Path(args.gxp_ranking_file), args.top_n)
    validated = read_validated_system_signals(Path(args.validated_signals_file), config)
    histories = build_histories(config, nodes, validated)

    supervised_by_node = {}
    train_frames = []
    feature_samples = []
    validation_reports = {}
    for node in nodes:
        supervised = make_supervised_frame(histories[node], ForecastConfig(node=node, max_horizon=args.max_horizon)).drop(
            columns=WEATHER_PLACEHOLDERS, errors="ignore"
        )
        supervised["node"] = node
        leakage_checks(supervised)
        report = validate_feature_table(supervised)
        validation_reports[node] = report
        if report["errors"]:
            raise ValueError(f"Experiment 9A pre-train validation failed for {node}: {report['errors']}")
        sample = supervised[["node"] + FEATURE_SAMPLE_COLUMNS].head(10)
        feature_samples.append(sample)
        train, val, test = fixed_time_split(supervised)
        if min(len(train), len(val), len(test)) == 0:
            raise ValueError(f"Missing split rows for {node}: train={len(train)} val={len(val)} test={len(test)}")
        train_frames.append(train)
        supervised_by_node[node] = supervised
    pd.concat(feature_samples, ignore_index=True).to_csv(output_dir / "feature_sample.csv", index=False)

    features = available_features(pd.concat(train_frames, ignore_index=True))
    pd.DataFrame({"feature": features}).to_csv(output_dir / "feature_list.csv", index=False)

    positive_rows = []
    imbalance_rows = []
    metric_rows = []
    horizon_rows = []
    seasonal_rows = []
    confusion = []
    importance_frames = []
    runtime_rows = []
    lgbm_val_frames = []
    lgbm_test_frames = []

    for node, supervised in supervised_by_node.items():
        node_start = time.perf_counter()
        train, val, test = fixed_time_split(supervised)
        p95_threshold = float(train["target_price"].quantile(0.95))
        for split_name, frame in [("train", train), ("validation", val), ("test", test)]:
            frame["extreme_p95_flag"] = (frame["target_price"] > p95_threshold).astype(int)
            frame["extreme_300_flag"] = (frame["target_price"] > 300.0).astype(int)
            for target_name, target_col in TARGETS.items():
                positive_rows.append(
                    {
                        "node": node,
                        "split": split_name,
                        "target": target_name,
                        "threshold": p95_threshold if target_name == "p95" else 300.0,
                        "rows": int(len(frame)),
                        "positives": int(frame[target_col].sum()),
                        "positive_rate": float(frame[target_col].mean()),
                    }
                )

        node_predictions = {"validation": None, "test": None}
        for model_type in ["lightgbm", "logistic"]:
            val_target_preds = {}
            test_target_preds = {}
            for target_name, target_col in TARGETS.items():
                registry, imbalance = train_classifier_registry(train, features, target_col, args, model_type)
                imbalance.insert(0, "node", node)
                imbalance.insert(1, "target", target_name)
                imbalance_rows.append(imbalance)
                node_model_dir = model_dir / node
                node_model_dir.mkdir(parents=True, exist_ok=True)
                with (node_model_dir / f"{model_type}_{target_name}_registry.pkl").open("wb") as f:
                    pickle.dump(registry, f)
                prob_col = PROB_COLUMNS[target_name]
                val_pred = predict_registry(val, registry, prob_col, node, "validation")
                test_pred = predict_registry(test, registry, prob_col, node, "test")
                val_target_preds[target_name] = val_pred
                test_target_preds[target_name] = test_pred
                default_threshold = 0.50
                for split_name, pred in [("validation", val_pred), ("test", test_pred)]:
                    prefix = {"node": node, "split": split_name, "model_type": model_type, "target": target_name}
                    metric_rows.append(binary_metrics(pred, target_col, prob_col, default_threshold, prefix))
                    for bucket, group in pred.groupby("horizon_bucket", dropna=False, sort=False):
                        horizon_rows.append(binary_metrics(group, target_col, prob_col, default_threshold, {**prefix, "horizon_bucket": bucket}))
                    for season, group in pred.groupby("season", dropna=False, sort=False):
                        seasonal_rows.append(binary_metrics(group, target_col, prob_col, default_threshold, {**prefix, "season": season}))
                    confusion.extend(confusion_rows(pred, target_col, prob_col, default_threshold, prefix))
                if model_type == "lightgbm":
                    importance_frames.append(lightgbm_importance(registry, node, target_name))
            if model_type == "lightgbm":
                for split_name, target_preds in [("validation", val_target_preds), ("test", test_target_preds)]:
                    p95 = target_preds["p95"].drop(columns=["model_type"], errors="ignore") if "model_type" in target_preds["p95"].columns else target_preds["p95"]
                    gt300 = target_preds["gt300"][["forecast_origin", "target_timestamp", "horizon", PROB_COLUMNS["gt300"]]]
                    merged = p95.merge(gt300, on=["forecast_origin", "target_timestamp", "horizon"], how="left")
                    node_predictions[split_name] = merged
        lgbm_val_frames.append(node_predictions["validation"])
        lgbm_test_frames.append(node_predictions["test"])
        runtime_rows.append({"node": node, "runtime_seconds": time.perf_counter() - node_start})
        LOGGER.info("Finished Experiment 9A node %s", node)

    val_pred_all = pd.concat(lgbm_val_frames, ignore_index=True)
    test_pred_all = pd.concat(lgbm_test_frames, ignore_index=True)
    sweep = threshold_sweep(val_pred_all, ["node", "horizon_bucket"])
    selected = select_threshold(sweep)
    selected_threshold = float(selected["threshold"])
    selected_thresholds = {"p95": selected, "gt300": {"threshold": 0.50, "note": "reported at default threshold; not used for operational labels"}}

    validation_metrics = []
    test_metrics = []
    for target_name, target_col in TARGETS.items():
        prob_col = PROB_COLUMNS[target_name]
        threshold = selected_threshold if target_name == "p95" else 0.50
        validation_metrics.append(binary_metrics(val_pred_all, target_col, prob_col, threshold, {"split": "validation", "model_type": "lightgbm", "target": target_name}))
        test_metrics.append(binary_metrics(test_pred_all, target_col, prob_col, threshold, {"split": "test", "model_type": "lightgbm", "target": target_name}))
    pd.DataFrame(validation_metrics).to_csv(output_dir / "validation_classifier_metrics.csv", index=False)
    pd.DataFrame(test_metrics).to_csv(output_dir / "test_classifier_metrics.csv", index=False)

    pd.DataFrame(metric_rows).to_csv(output_dir / "node_level_classifier_metrics.csv", index=False)
    pd.concat(imbalance_rows, ignore_index=True).to_csv(output_dir / "class_imbalance_by_horizon.csv", index=False)
    pd.DataFrame(positive_rows).to_csv(output_dir / "target_positive_rate_summary.csv", index=False)
    sweep.to_csv(output_dir / "threshold_sweep_validation.csv", index=False)
    (output_dir / "selected_thresholds.json").write_text(json.dumps(selected_thresholds, indent=2), encoding="utf-8")

    risk_label_summary(val_pred_all, "validation").to_csv(output_dir / "risk_label_scheme_validation.csv", index=False)
    risk_label_summary(test_pred_all, "test").to_csv(output_dir / "risk_label_scheme_test.csv", index=False)

    final_horizon_rows = []
    final_seasonal_rows = []
    for split_name, pred in [("validation", val_pred_all), ("test", test_pred_all)]:
        for target_name, target_col in TARGETS.items():
            prob_col = PROB_COLUMNS[target_name]
            threshold = selected_threshold if target_name == "p95" else 0.50
            for bucket, group in pred.groupby("horizon_bucket", dropna=False, sort=False):
                final_horizon_rows.append(binary_metrics(group, target_col, prob_col, threshold, {"split": split_name, "target": target_name, "horizon_bucket": bucket}))
            for season, group in pred.groupby("season", dropna=False, sort=False):
                final_seasonal_rows.append(binary_metrics(group, target_col, prob_col, threshold, {"split": split_name, "target": target_name, "season": season}))
    pd.DataFrame(final_horizon_rows).to_csv(output_dir / "horizon_bucket_classifier_metrics.csv", index=False)
    pd.DataFrame(final_seasonal_rows).to_csv(output_dir / "seasonal_classifier_metrics.csv", index=False)

    final_confusion = []
    for split_name, pred in [("validation", val_pred_all), ("test", test_pred_all)]:
        final_confusion.extend(confusion_rows(pred, "extreme_p95_flag", PROB_COLUMNS["p95"], selected_threshold, {"split": split_name, "target": "p95", "model_type": "lightgbm"}))
        final_confusion.extend(confusion_rows(pred, "extreme_300_flag", PROB_COLUMNS["gt300"], 0.50, {"split": split_name, "target": "gt300", "model_type": "lightgbm"}))
    pd.DataFrame(confusion + final_confusion).to_csv(output_dir / "confusion_matrices.csv", index=False)

    importance = pd.concat(importance_frames, ignore_index=True)
    importance_agg = importance.groupby(["target", "feature"], as_index=False)["importance"].mean().sort_values(["target", "importance"], ascending=[True, False])
    importance_agg.to_csv(output_dir / "feature_importance_classifier.csv", index=False)

    for pred in [val_pred_all, test_pred_all]:
        pred["risk_label"] = scheme_b_labels(pred[PROB_COLUMNS["p95"]])
    risk_predictions = pd.concat([val_pred_all, test_pred_all], ignore_index=True)[
        [
            "node",
            "split",
            "forecast_origin",
            "target_timestamp",
            "horizon",
            "target_price",
            PROB_COLUMNS["p95"],
            PROB_COLUMNS["gt300"],
            "risk_label",
            "extreme_p95_flag",
            "extreme_300_flag",
        ]
    ].rename(columns={"extreme_p95_flag": "actual_extreme_p95_flag", "extreme_300_flag": "actual_extreme_300_flag"})
    risk_predictions.to_csv(output_dir / "risk_predictions.csv", index=False)
    test_pred_all.sort_values(PROB_COLUMNS["p95"], ascending=False).head(500).to_csv(output_dir / "top_risk_periods.csv", index=False)

    runtime_rows.append({"node": "__TOTAL__", "runtime_seconds": time.perf_counter() - run_start})
    pd.DataFrame(runtime_rows).to_csv(output_dir / "runtime_log.csv", index=False)

    summary = {
        "experiment": "Experiment 9A",
        "data_range": {"start": args.start_date, "end": args.end_date},
        "splits": {
            "train": "2023-01-01 to 2024-06-30",
            "validation": "2024-07-01 to 2024-12-31",
            "test": "2025-01-01 to 2025-12-31",
        },
        "nodes": nodes,
        "feature_count": len(features),
        "features": features,
        "weather_features_used": False,
        "validated_signals_file": args.validated_signals_file,
        "selected_p95_threshold_from_validation": selected,
        "validation_classifier_metrics": validation_metrics,
        "test_classifier_metrics": test_metrics,
        "risk_label_validation": pd.read_csv(output_dir / "risk_label_scheme_validation.csv").to_dict(orient="records"),
        "risk_label_test": pd.read_csv(output_dir / "risk_label_scheme_test.csv").to_dict(orient="records"),
        "positive_rates": pd.DataFrame(positive_rows).to_dict(orient="records"),
        "top20_features": importance_agg.groupby("target").head(20).to_dict(orient="records"),
        "tightness_features_in_importance": importance_agg[importance_agg["feature"].str.contains("headroom_|ratio_", regex=True)].to_dict(orient="records"),
        "pretrain_validation": validation_reports,
        "runtime_seconds": time.perf_counter() - run_start,
    }
    (output_dir / "experiment9a_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print("\nExperiment 9A positive class rates")
    print(pd.DataFrame(positive_rows).to_string(index=False))
    print("\nSelected validation threshold")
    print(json.dumps(selected, indent=2))
    print("\nValidation classifier metrics")
    print(pd.DataFrame(validation_metrics).to_string(index=False))
    print("\nTest classifier metrics")
    print(pd.DataFrame(test_metrics).to_string(index=False))
    print("\nScheme B test labels")
    print(pd.read_csv(output_dir / "risk_label_scheme_test.csv").to_string(index=False))
    print("\nTop 20 LightGBM features")
    print(importance_agg.groupby("target").head(20).to_string(index=False))


if __name__ == "__main__":
    main()
