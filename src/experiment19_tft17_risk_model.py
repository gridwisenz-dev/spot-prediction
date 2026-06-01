from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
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

from src.experiment18b_evt_tft17_residuals import load_or_generate_exp17_predictions


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "Experiments/Experiment19_TFT17RiskModel"
MODEL_DIR = OUT_DIR / "models"
PLOT_DIR = OUT_DIR / "diagnostic_plots"

EXP9A = ROOT / "Experiments/Experiment 9A/outputs_exp9a_risk_model/risk_predictions.csv"
EXP18 = ROOT / "Experiments/Experiment18_StackCalibration/rule_comparison.csv"
EXP18B_CACHE = ROOT / "Experiments/Experiment18B_EVT_TFT17Residuals/experiment17_validation_and_test_predictions_h24.csv"

TARGETS = {
    "p95": "actual_extreme_p95_flag",
    "gt300": "actual_extreme_300_flag",
}

FEATURES = [
    "p10_tft17_prediction",
    "p50_tft17_prediction",
    "p90_tft17_prediction",
    "p10_tft17_calibrated",
    "p90_tft17_calibrated",
    "tft17_interval_width",
    "tft17_upper_width",
    "tft17_lower_width",
    "tft17_p90_minus_p50",
    "tft17_p50_minus_p10",
    "probability_price_gt_p95_9a",
    "probability_price_gt_300_9a",
    "risk_label_ordinal_9a",
    "trading_period",
    "tp_sin",
    "tp_cos",
    "month",
    "month_sin",
    "month_cos",
    "is_autumn",
    "season_autumn",
    "season_winter",
    "season_spring",
    "season_summer",
]


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required input missing: {path}")


def trading_period(ts: pd.Series) -> pd.Series:
    dt = pd.to_datetime(ts)
    return (dt.dt.hour * 2 + (dt.dt.minute // 30) + 1).astype(int)


def load_dataset() -> pd.DataFrame:
    require(EXP9A)
    tft = load_or_generate_exp17_predictions()
    risk = pd.read_csv(EXP9A, parse_dates=["forecast_origin", "target_timestamp"])
    tft["target_timestamp"] = pd.to_datetime(tft["target_timestamp"])
    tft["forecast_origin"] = pd.to_datetime(tft["forecast_origin"])

    tft = tft[tft["horizon"].eq(24)].copy()
    risk = risk[risk["horizon"].eq(24)].copy()
    if sorted(tft["horizon"].unique().tolist()) != [24] or sorted(risk["horizon"].unique().tolist()) != [24]:
        raise RuntimeError("Experiment 19 requires horizon 24 only.")

    keep_risk = [
        "node",
        "forecast_origin",
        "target_timestamp",
        "horizon",
        "probability_price_gt_p95",
        "probability_price_gt_300",
        "risk_label",
        "actual_extreme_p95_flag",
        "actual_extreme_300_flag",
    ]
    df = tft.merge(risk[keep_risk], on=["node", "forecast_origin", "target_timestamp", "horizon"], how="inner")
    if df.empty:
        raise RuntimeError("No joined rows between Experiment 17 predictions and Experiment 9A risk output.")

    df = df.rename(
        columns={
            "probability_price_gt_p95": "probability_price_gt_p95_9a",
            "probability_price_gt_300": "probability_price_gt_300_9a",
            "risk_label": "risk_label_9a",
        }
    )
    df["trading_period"] = trading_period(df["target_timestamp"])
    df["month"] = df["target_timestamp"].dt.month
    df["tp_sin"] = np.sin(2 * np.pi * df["trading_period"] / 48.0)
    df["tp_cos"] = np.cos(2 * np.pi * df["trading_period"] / 48.0)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)
    df["tft17_interval_width"] = df["p90_tft17_calibrated"] - df["p10_tft17_calibrated"]
    df["tft17_upper_width"] = df["p90_tft17_calibrated"] - df["p50_tft17_prediction"]
    df["tft17_lower_width"] = df["p50_tft17_prediction"] - df["p10_tft17_calibrated"]
    df["tft17_p90_minus_p50"] = df["p90_tft17_calibrated"] - df["p50_tft17_prediction"]
    df["tft17_p50_minus_p10"] = df["p50_tft17_prediction"] - df["p10_tft17_calibrated"]
    risk_map = {"Low": 0, "Medium": 1, "High": 2, "Extreme": 3}
    df["risk_label_ordinal_9a"] = df["risk_label_9a"].map(risk_map).fillna(0)
    season = df["season"].astype(str).str.lower()
    df["season_autumn"] = season.eq("autumn").astype(int)
    df["season_winter"] = season.eq("winter").astype(int)
    df["season_spring"] = season.eq("spring").astype(int)
    df["season_summer"] = season.eq("summer").astype(int)
    df["actual_extreme_p95_flag"] = df["actual_extreme_p95_flag"].astype(int)
    df["actual_extreme_300_flag"] = df["actual_extreme_300_flag"].astype(int)
    df = df.replace([np.inf, -np.inf], np.nan)
    return df.sort_values(["forecast_origin", "node"]).reset_index(drop=True)


def split_meta(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    val = df[df["split"].eq("validation")].copy()
    test = df[(df["split"].eq("test")) & (df["target_timestamp"].dt.year.eq(2025))].copy()
    if val.empty or test.empty:
        raise RuntimeError("Experiment 19 requires Experiment 17 validation predictions and 2025 test predictions.")
    ordered_origins = np.array(sorted(val["forecast_origin"].dropna().unique()))
    cut = ordered_origins[int(np.floor((len(ordered_origins) - 1) * 0.70))]
    train = val[val["forecast_origin"] <= cut].copy()
    cal = val[val["forecast_origin"] > cut].copy()
    if train.empty or cal.empty:
        raise RuntimeError("Could not create chronological meta-train/meta-calibration split from validation rows.")
    return train, cal, test


def classification_metrics(y: pd.Series, prob: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (prob >= threshold).astype(int)
    out = {
        "threshold": float(threshold),
        "rows": int(len(y)),
        "positives": int(y.sum()),
        "positive_rate": float(y.mean()),
        "predicted_positive": int(pred.sum()),
        "predicted_positive_rate": float(pred.mean()),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, prob)),
    }
    if y.nunique() > 1:
        out["roc_auc"] = float(roc_auc_score(y, prob))
        out["pr_auc"] = float(average_precision_score(y, prob))
    else:
        out["roc_auc"] = np.nan
        out["pr_auc"] = np.nan
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out.update({"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)})
    return out


def binary_rule_metrics(y: pd.Series, pred: pd.Series | np.ndarray) -> dict[str, float]:
    pred_arr = np.asarray(pred).astype(int)
    y_arr = y.astype(int)
    tn, fp, fn, tp = confusion_matrix(y_arr, pred_arr, labels=[0, 1]).ravel()
    return {
        "threshold": 0.5,
        "rows": int(len(y_arr)),
        "positives": int(y_arr.sum()),
        "positive_rate": float(y_arr.mean()),
        "predicted_positive": int(pred_arr.sum()),
        "predicted_positive_rate": float(pred_arr.mean()),
        "recall": float(recall_score(y_arr, pred_arr, zero_division=0)),
        "precision": float(precision_score(y_arr, pred_arr, zero_division=0)),
        "f1": float(f1_score(y_arr, pred_arr, zero_division=0)),
        "brier": float(brier_score_loss(y_arr, pred_arr)),
        "roc_auc": float(roc_auc_score(y_arr, pred_arr)) if y_arr.nunique() > 1 else np.nan,
        "pr_auc": float(average_precision_score(y_arr, pred_arr)) if y_arr.nunique() > 1 else np.nan,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def top_band_metrics(frame: pd.DataFrame, prob_col: str, target_col: str, pct: float) -> dict[str, float]:
    n = max(1, int(np.ceil(len(frame) * pct)))
    ranked = frame.sort_values(prob_col, ascending=False).copy()
    flagged = ranked.index[:n]
    action = pd.Series(0, index=frame.index)
    action.loc[flagged] = 1
    actual = frame[target_col].astype(int)
    tp = int(((action == 1) & (actual == 1)).sum())
    fp = int(((action == 1) & (actual == 0)).sum())
    fn = int(((action == 0) & (actual == 1)).sum())
    return {
        "top_pct": pct,
        "flagged_rows": n,
        "recall": tp / max(1, int(actual.sum())),
        "precision": tp / max(1, int(action.sum())),
        "false_positives": fp,
        "missed_events": fn,
        "avg_actual_price_flagged": float(frame.loc[action.eq(1), "actual_price"].mean()),
        "avg_actual_price_not_flagged": float(frame.loc[action.eq(0), "actual_price"].mean()),
    }


def threshold_sweep(frame: pd.DataFrame, prob_col: str, target_col: str, thresholds: list[float]) -> pd.DataFrame:
    rows = []
    y = frame[target_col].astype(int)
    for th in thresholds:
        m = classification_metrics(y, frame[prob_col].to_numpy(), th)
        pred = frame[prob_col] >= th
        m.update(
            {
                "avg_actual_price_flagged": float(frame.loc[pred, "actual_price"].mean()) if pred.any() else np.nan,
                "avg_actual_price_not_flagged": float(frame.loc[~pred, "actual_price"].mean()) if (~pred).any() else np.nan,
            }
        )
        m["price_uplift"] = m["avg_actual_price_flagged"] - m["avg_actual_price_not_flagged"]
        rows.append(m)
    return pd.DataFrame(rows)


def train_models(train: pd.DataFrame, target_col: str) -> dict[str, object]:
    X = train[FEATURES].fillna(train[FEATURES].median(numeric_only=True))
    y = train[target_col].astype(int)
    pos = int(y.sum())
    neg = int((1 - y).sum())
    scale_pos_weight = neg / max(1, pos)
    lgbm = LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.04,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=40,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    lgbm.fit(X, y)
    logistic = Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ]
    )
    logistic.fit(X, y)
    return {
        "lightgbm": lgbm,
        "logistic": logistic,
        "feature_medians": train[FEATURES].median(numeric_only=True).to_dict(),
        "scale_pos_weight": scale_pos_weight,
        "positive_count": pos,
        "negative_count": neg,
    }


def predict_model(model: object, frame: pd.DataFrame, medians: dict[str, float]) -> np.ndarray:
    X = frame[FEATURES].fillna(pd.Series(medians))
    return model.predict_proba(X)[:, 1]


def select_threshold(cal: pd.DataFrame, prob_col: str, target_col: str) -> dict[str, float]:
    thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80]
    sweep = threshold_sweep(cal, prob_col, target_col, thresholds)
    eligible = sweep[sweep["recall"] >= 0.90].copy()
    if target_col == "actual_extreme_300_flag":
        eligible = sweep[sweep["recall"] >= 0.96].copy()
    if eligible.empty:
        chosen = sweep.sort_values(["f1", "price_uplift"], ascending=False).iloc[0]
    else:
        chosen = eligible.sort_values(["precision", "price_uplift"], ascending=False).iloc[0]
    return chosen.to_dict()


def risk_label(prob: pd.Series) -> pd.Series:
    return pd.cut(
        prob,
        [-np.inf, 0.10, 0.25, 0.40, np.inf],
        labels=["Low", "Medium", "High", "Extreme"],
        right=False,
    ).astype(str)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    train, cal, test = split_meta(df)

    predictions = test[
        [
            "node",
            "forecast_origin",
            "target_timestamp",
            "horizon",
            "actual_price",
            "target_price",
            "season",
            "is_autumn",
            "probability_price_gt_p95_9a",
            "probability_price_gt_300_9a",
            "risk_label_9a",
            "actual_extreme_p95_flag",
            "actual_extreme_300_flag",
            "p50_tft17_prediction",
            "p90_tft17_calibrated",
            "tft17_interval_width",
        ]
    ].copy()
    metrics_rows = []
    sweep_rows = []
    top_rows = []
    positive_rows = []
    feature_rows = []
    selected_thresholds = {}

    for target_name, target_col in TARGETS.items():
        trained = train_models(train, target_col)
        for model_name in ["lightgbm", "logistic"]:
            prob_col = f"probability_{target_name}_exp19_{model_name}"
            cal[prob_col] = predict_model(trained[model_name], cal, trained["feature_medians"])
            test[prob_col] = predict_model(trained[model_name], test, trained["feature_medians"])
            predictions[prob_col] = test[prob_col].values

            selected = select_threshold(cal, prob_col, target_col)
            selected_thresholds[f"{target_name}_{model_name}"] = selected
            metrics_rows.append(
                {
                    "split": "test",
                    "target_name": target_name,
                    "target_col": target_col,
                    "model_type": model_name,
                    **classification_metrics(test[target_col].astype(int), test[prob_col].to_numpy(), selected["threshold"]),
                }
            )
            sweep = threshold_sweep(cal, prob_col, target_col, [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80])
            sweep.insert(0, "target_name", target_name)
            sweep.insert(1, "model_type", model_name)
            sweep_rows.append(sweep)
            for pct in [0.05, 0.10, 0.20]:
                top_rows.append({"target_name": target_name, "model_type": model_name, **top_band_metrics(test, prob_col, target_col, pct)})

        positive_rows.extend(
            [
                {
                    "target_name": target_name,
                    "split": split_name,
                    "rows": int(len(part)),
                    "positives": int(part[target_col].sum()),
                    "positive_rate": float(part[target_col].mean()),
                }
                for split_name, part in [("meta_train_2024_validation_first70pct", train), ("threshold_calibration_2024_validation_last30pct", cal), ("test_2025", test)]
            ]
        )
        model_file = MODEL_DIR / f"exp19_{target_name}_models.pkl"
        with model_file.open("wb") as f:
            pickle.dump(trained, f)
        importances = pd.Series(trained["lightgbm"].feature_importances_, index=FEATURES).sort_values(ascending=False)
        for feature, importance in importances.items():
            feature_rows.append({"target_name": target_name, "feature": feature, "importance": float(importance)})

    predictions["risk_label_exp19_p95_lightgbm"] = risk_label(predictions["probability_p95_exp19_lightgbm"])

    # Baselines on the same 2025 rows.
    baseline_specs = [
        ("9A_p95_threshold_0.35", "probability_price_gt_p95_9a", "actual_extreme_p95_flag", 0.35, "probability"),
        ("9A_gt300_threshold_0.50", "probability_price_gt_300_9a", "actual_extreme_300_flag", 0.50, "probability"),
        ("TFT17_p90_ge_300", "p90_tft17_calibrated", "actual_extreme_300_flag", 300.0, "binary_rule"),
    ]
    for name, col, target_col, th, metric_kind in baseline_specs:
        metric_payload = (
            classification_metrics(test[target_col].astype(int), test[col].to_numpy(), th)
            if metric_kind == "probability"
            else binary_rule_metrics(test[target_col].astype(int), test[col] >= th)
        )
        metrics_rows.append(
            {
                "split": "test",
                "target_name": "baseline",
                "target_col": target_col,
                "model_type": name,
                **metric_payload,
            }
        )

    metrics = pd.DataFrame(metrics_rows)
    sweeps = pd.concat(sweep_rows, ignore_index=True)
    top = pd.DataFrame(top_rows)
    positive = pd.DataFrame(positive_rows)
    feature_importance = pd.DataFrame(feature_rows)

    # Operational action comparison for actual > $300.
    action_rows = []
    for name, action in {
        "9A_p95_ge_0.35": test["probability_price_gt_p95_9a"] >= 0.35,
        "TFT17_p90_ge_300": test["p90_tft17_calibrated"] >= 300,
        "Exp19_p95_lightgbm_selected": test["probability_p95_exp19_lightgbm"] >= selected_thresholds["p95_lightgbm"]["threshold"],
        "Exp19_gt300_lightgbm_selected": test["probability_gt300_exp19_lightgbm"] >= selected_thresholds["gt300_lightgbm"]["threshold"],
        "Exp19_combo_or": (test["probability_p95_exp19_lightgbm"] >= selected_thresholds["p95_lightgbm"]["threshold"])
        | (test["probability_gt300_exp19_lightgbm"] >= selected_thresholds["gt300_lightgbm"]["threshold"])
        | (test["p90_tft17_calibrated"] >= 300),
    }.items():
        tmp_prob = action.astype(float).to_numpy()
        m = classification_metrics(test["actual_extreme_300_flag"].astype(int), tmp_prob, 0.5)
        m.update({"rule": name, "target_col": "actual_extreme_300_flag"})
        action_rows.append(m)
    action_comparison = pd.DataFrame(action_rows)

    df.to_csv(OUT_DIR / "experiment19_stacked_risk_dataset.csv", index=False)
    predictions.to_csv(OUT_DIR / "risk_predictions_exp19.csv", index=False)
    metrics.to_csv(OUT_DIR / "test_classifier_metrics.csv", index=False)
    sweeps.to_csv(OUT_DIR / "threshold_sweep_calibration.csv", index=False)
    top.to_csv(OUT_DIR / "top_risk_band_metrics.csv", index=False)
    positive.to_csv(OUT_DIR / "target_positive_rate_summary.csv", index=False)
    feature_importance.to_csv(OUT_DIR / "feature_importance_exp19.csv", index=False)
    action_comparison.to_csv(OUT_DIR / "action_rule_comparison.csv", index=False)
    (OUT_DIR / "selected_thresholds_exp19.json").write_text(json.dumps(selected_thresholds, indent=2))

    d300 = action_comparison.sort_values("precision")
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ax.scatter(d300["recall"], d300["precision"], s=70)
    for _, row in d300.iterrows():
        ax.annotate(row["rule"], (row["recall"], row["precision"]), fontsize=8)
    ax.set_xlabel("Recall > $300")
    ax.set_ylabel("Precision > $300")
    ax.grid(True, color="#e5e7eb")
    ax.set_title("Experiment 19 Action Rule Comparison")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "action_rule_precision_recall.png")
    plt.close(fig)

    fi = feature_importance[feature_importance["target_name"].eq("p95")].head(20)
    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    ax.barh(fi["feature"][::-1], fi["importance"][::-1])
    ax.set_title("Experiment 19 P95 LightGBM Feature Importance")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "p95_feature_importance.png")
    plt.close(fig)

    summary = {
        "experiment": "Experiment 19 - stacked risk model using Experiment 17 forecast outputs",
        "model_training": "LightGBM and logistic classifiers trained on the first 70% of Experiment 17 validation predictions; thresholds selected on the last 30%; final evaluation on 2025 test only.",
        "uses_2025_for_training_or_threshold_tuning": False,
        "horizon": 24,
        "rows": {"all_joined": int(len(df)), "meta_train": int(len(train)), "threshold_calibration": int(len(cal)), "test_2025": int(len(test))},
        "features": FEATURES,
        "selected_thresholds": selected_thresholds,
        "best_test_metrics": metrics.to_dict(orient="records"),
        "action_rule_comparison": action_comparison.to_dict(orient="records"),
        "outputs": {
            "dataset": str(OUT_DIR / "experiment19_stacked_risk_dataset.csv"),
            "predictions": str(OUT_DIR / "risk_predictions_exp19.csv"),
            "metrics": str(OUT_DIR / "test_classifier_metrics.csv"),
            "threshold_sweep": str(OUT_DIR / "threshold_sweep_calibration.csv"),
            "feature_importance": str(OUT_DIR / "feature_importance_exp19.csv"),
            "action_rule_comparison": str(OUT_DIR / "action_rule_comparison.csv"),
            "models": str(MODEL_DIR),
        },
    }
    (OUT_DIR / "experiment19_summary.json").write_text(json.dumps(summary, indent=2))
    source_log = {
        "source_files": {
            "experiment17_predictions": str(EXP18B_CACHE if EXP18B_CACHE.exists() else ROOT / "Experiments/Experiment17_TFTObservedHistoryLeakageSafe/experiment17_tft_predictions_2025_h24.csv"),
            "experiment9a_risk_predictions": str(EXP9A),
        },
        "leakage_controls": {
            "horizon_filter": "Strict horizon == 24 for Experiment 17 and Experiment 9A inputs.",
            "test_policy": "2025 rows are used only for final evaluation and output predictions.",
            "meta_training_policy": "The stacked classifier is trained on the first 70% of Experiment 17 validation predictions and threshold-calibrated on the last 30%. This avoids using in-sample Experiment 17 training predictions as classifier features.",
            "excluded_inputs": "No 9C, 11C, EVT, actual future prices, or 2025 target information are used as model inputs.",
            "known_limitation": "The calibration slice has very few positive high-price events, so selected thresholds are chronologically valid but statistically thin.",
        },
    }
    (OUT_DIR / "data_sources_and_leakage_log.json").write_text(json.dumps(source_log, indent=2))
    print(json.dumps(summary, indent=2)[:6000])


if __name__ == "__main__":
    main()
