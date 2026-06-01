from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import confusion_matrix, mean_absolute_error, mean_squared_error, precision_score, recall_score


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "Experiments/Experiment22_EnsembleRefinement"
PLOT_DIR = OUT_DIR / "diagnostic_plots"

EXP17_VAL_TEST = ROOT / "Experiments/Experiment18B_EVT_TFT17Residuals/experiment17_validation_and_test_predictions_h24.csv"
PRED_ROOT = ROOT / "Data/PredictionsandAnalysis/Predictions"

NODES = ["ISL0661", "PEN0331", "TWI2201"]
RANDOM_STATE = 2026


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required input missing: {path}")


def rmse(y: pd.Series, pred: pd.Series) -> float:
    return float(np.sqrt(mean_squared_error(y, pred)))


def trading_period(ts: pd.Series) -> pd.Series:
    dt = pd.to_datetime(ts)
    return (dt.dt.hour * 2 + dt.dt.minute // 30 + 1).astype(int)


def season_from_month(month: pd.Series) -> pd.Series:
    return month.map(
        {
            12: "Summer",
            1: "Summer",
            2: "Summer",
            3: "Autumn",
            4: "Autumn",
            5: "Autumn",
            6: "Winter",
            7: "Winter",
            8: "Winter",
            9: "Spring",
            10: "Spring",
            11: "Spring",
        }
    )


def add_meta_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    out["target_timestamp"] = pd.to_datetime(out["target_timestamp"])
    out["forecast_origin"] = pd.to_datetime(out["forecast_origin"])
    out["trading_period"] = trading_period(out["target_timestamp"])
    out["month"] = out["target_timestamp"].dt.month
    if "season" not in out.columns:
        out["season"] = season_from_month(out["month"])
    out["is_autumn"] = out["season"].astype(str).eq("Autumn").astype(int)
    out["tp_sin"] = np.sin(2 * np.pi * out["trading_period"] / 48.0)
    out["tp_cos"] = np.cos(2 * np.pi * out["trading_period"] / 48.0)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12.0)
    out["is_weekend"] = out["target_timestamp"].dt.dayofweek.isin([5, 6]).astype(int)

    out["p50_floor0"] = out["p50_tft17_prediction"].clip(lower=0)
    out["p90_floor0"] = out["p90_tft17_calibrated"].clip(lower=0)
    out["p10_floor0"] = out["p10_tft17_calibrated"].clip(lower=0)
    out["tft17_interval_width"] = out["p90_tft17_calibrated"] - out["p10_tft17_calibrated"]
    out["tft17_upper_width"] = out["p90_tft17_calibrated"] - out["p50_tft17_prediction"]
    out["tft17_lower_width"] = out["p50_tft17_prediction"] - out["p10_tft17_calibrated"]
    out["p90_minus_p50"] = out["p90_tft17_calibrated"] - out["p50_tft17_prediction"]
    out["p50_minus_p10"] = out["p50_tft17_prediction"] - out["p10_tft17_calibrated"]

    for node in NODES:
        out[f"node_{node}"] = out["node"].eq(node).astype(int)
    for season in ["Summer", "Autumn", "Winter", "Spring"]:
        out[f"season_{season.lower()}"] = out["season"].astype(str).eq(season).astype(int)

    feature_cols = [
        "p10_tft17_prediction",
        "p50_tft17_prediction",
        "p90_tft17_prediction",
        "p10_tft17_calibrated",
        "p90_tft17_calibrated",
        "p50_floor0",
        "p90_floor0",
        "tft17_interval_width",
        "tft17_upper_width",
        "tft17_lower_width",
        "p90_minus_p50",
        "p50_minus_p10",
        "trading_period",
        "tp_sin",
        "tp_cos",
        "month",
        "month_sin",
        "month_cos",
        "is_weekend",
        "is_autumn",
    ] + [f"node_{n}" for n in NODES] + [f"season_{s}" for s in ["summer", "autumn", "winter", "spring"]]

    for col in feature_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        out[col] = out[col].fillna(out[col].median() if out[col].notna().any() else 0.0)
    return out, feature_cols


def load_validation_test() -> pd.DataFrame:
    require(EXP17_VAL_TEST)
    df = pd.read_csv(EXP17_VAL_TEST, parse_dates=["forecast_origin", "target_timestamp"])
    df = df[df["horizon"].eq(24) & df["node"].isin(NODES)].copy()
    if sorted(df["horizon"].dropna().unique().tolist()) != [24]:
        raise RuntimeError("Experiment 22 requires horizon 24 only.")
    if set(df["split"].unique()) != {"validation", "test"}:
        raise RuntimeError("Expected Experiment17 validation and test rows.")
    df["actual_price"] = pd.to_numeric(df["actual_price"], errors="coerce")
    df = df.dropna(subset=["actual_price"])
    return df.sort_values(["target_timestamp", "node"]).reset_index(drop=True)


def chronological_meta_split(val: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    origins = np.array(sorted(val["forecast_origin"].dropna().unique()))
    cut_idx = int(np.floor(len(origins) * 0.70))
    cut = pd.Timestamp(origins[cut_idx])
    train = val[val["forecast_origin"] <= cut].copy()
    cal = val[val["forecast_origin"] > cut].copy()
    if train.empty or cal.empty:
        raise RuntimeError("Could not build chronological 2024 meta train/calibration split.")
    return train, cal


def train_components(train: pd.DataFrame, feature_cols: list[str]) -> dict:
    x = train[feature_cols]
    residual_target = (train["actual_price"] - train["p50_tft17_prediction"]).clip(lower=-200, upper=600)
    models: dict[str, object] = {}
    models["residual_regressor"] = LGBMRegressor(
        n_estimators=350,
        learning_rate=0.035,
        num_leaves=31,
        min_child_samples=80,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="huber",
        random_state=RANDOM_STATE,
        verbosity=-1,
    ).fit(x, residual_target)
    for threshold in [50, 100, 300]:
        y = (train["actual_price"] >= threshold).astype(int)
        pos = int(y.sum())
        neg = int((1 - y).sum())
        scale_pos_weight = neg / max(1, pos)
        models[f"classifier_ge_{threshold}"] = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.035,
            num_leaves=31,
            min_child_samples=80,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE + threshold,
            verbosity=-1,
        ).fit(x, y)
    return models


def apply_components(df: pd.DataFrame, feature_cols: list[str], models: dict, thresholds: dict | None = None) -> pd.DataFrame:
    out = df.copy()
    x = out[feature_cols]
    out["residual_correction_pred"] = models["residual_regressor"].predict(x)
    out["p50_ensemble_prediction"] = (out["p50_tft17_prediction"] + out["residual_correction_pred"]).clip(lower=0)
    shift = out["p50_ensemble_prediction"] - out["p50_tft17_prediction"]
    out["p10_ensemble_calibrated"] = (out["p10_tft17_calibrated"] + shift).clip(upper=out["p50_ensemble_prediction"])
    out["p90_ensemble_calibrated"] = np.maximum(out["p90_tft17_calibrated"] + shift, out["p50_ensemble_prediction"])
    for threshold in [50, 100, 300]:
        out[f"probability_ge_{threshold}_ensemble"] = models[f"classifier_ge_{threshold}"].predict_proba(x)[:, 1]
    if thresholds:
        out["watch_flag_ensemble"] = (
            (out["probability_ge_50_ensemble"] >= thresholds["prob_ge50_watch"])
            | (out["probability_ge_100_ensemble"] >= thresholds["prob_ge100_watch"])
        ).astype(int)
        out["action_flag_ensemble"] = (
            (out["p90_ensemble_calibrated"] >= thresholds["p90_action_threshold"])
            | (out["probability_ge_300_ensemble"] >= thresholds["prob_ge300_action"])
        ).astype(int)
    return out


def action_metrics(df: pd.DataFrame, action_col: str, target_col: str = "actual_gt300_flag") -> dict:
    y = df[target_col].astype(int)
    pred = df[action_col].astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "action_rule": action_col,
        "rows": int(len(df)),
        "events": int(y.sum()),
        "actions": int(pred.sum()),
        "true_actions": int(tp),
        "false_actions": int(fp),
        "missed_events": int(fn),
        "recall_gt300": float(recall_score(y, pred, zero_division=0)),
        "precision_gt300": float(precision_score(y, pred, zero_division=0)),
        "false_positive_rate": float(fp / max(1, fp + tn)),
    }


def regression_metrics(df: pd.DataFrame, pred_col: str, p10_col: str, p90_col: str, group_cols: list[str] | None = None) -> pd.DataFrame:
    rows = []
    groups = [(("ALL",), df)] if not group_cols else df.groupby(group_cols, dropna=False)
    for keys, g in groups:
        if not isinstance(keys, tuple):
            keys = (keys,)
        actual = g["actual_price"]
        pred = g[pred_col]
        row = {
            "grouping": "overall" if not group_cols else "+".join(group_cols),
            "rows": int(len(g)),
            "MAE": float(mean_absolute_error(actual, pred)),
            "RMSE": rmse(actual, pred),
            "bias_actual_minus_prediction": float((actual - pred).mean()),
            "coverage_p10_p90": float(((actual >= g[p10_col]) & (actual <= g[p90_col])).mean()),
            "avg_actual_price": float(actual.mean()),
            "avg_prediction": float(pred.mean()),
            "max_actual_price": float(actual.max()),
            "actual_gt300_events": int((actual >= 300).sum()),
        }
        if group_cols:
            for col, val in zip(group_cols, keys):
                row[col] = val
        rows.append(row)
    return pd.DataFrame(rows)


def add_price_band(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["price_band"] = pd.cut(
        out["actual_price"],
        bins=[-np.inf, 10, 50, 100, 200, 300, np.inf],
        labels=["0-10", "10-50", "50-100", "100-200", "200-300", ">300"],
    )
    return out


def tune_thresholds(cal: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    cal = cal.copy()
    if "actual_gt300_flag" not in cal.columns:
        cal["actual_gt300_flag"] = (cal["actual_price"] >= 300).astype(int)
    rows = []
    for p90_th in [250, 275, 300, 325, 350]:
        for p300_th in [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60]:
            action = ((cal["p90_ensemble_calibrated"] >= p90_th) | (cal["probability_ge_300_ensemble"] >= p300_th)).astype(int)
            tmp = cal.copy()
            tmp["candidate_action"] = action
            m = action_metrics(tmp, "candidate_action")
            missed_cost = 5
            false_cost = 1
            m.update(
                {
                    "p90_action_threshold": p90_th,
                    "prob_ge300_action": p300_th,
                    "weighted_error_cost": m["missed_events"] * missed_cost + m["false_actions"] * false_cost,
                }
            )
            rows.append(m)
    grid = pd.DataFrame(rows).sort_values(["weighted_error_cost", "missed_events", "false_actions"]).reset_index(drop=True)
    high_recall = grid[grid["recall_gt300"] >= 0.96]
    selected = high_recall.iloc[0].to_dict() if not high_recall.empty else grid.iloc[0].to_dict()
    thresholds = {
        "p90_action_threshold": float(selected["p90_action_threshold"]),
        "prob_ge300_action": float(selected["prob_ge300_action"]),
        "prob_ge50_watch": 0.50,
        "prob_ge100_watch": 0.50,
        "selection_basis": "min_cost_with_recall_ge_0.96" if not high_recall.empty else "min_cost_no_recall_feasible",
    }
    return thresholds, grid


def load_2026_operational_outputs() -> pd.DataFrame:
    files = sorted(PRED_ROOT.glob("2026-01-*/TP*/forecast_vs_actual.csv")) + sorted(PRED_ROOT.glob("2026-02-*/TP*/forecast_vs_actual.csv"))
    if not files:
        raise FileNotFoundError("No Jan-Feb 2026 forecast_vs_actual.csv files found.")
    frames = []
    for file in files:
        df = pd.read_csv(file, parse_dates=["forecast_origin", "target_timestamp"])
        df["source_file"] = str(file)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out = out[out["node"].isin(NODES)].copy()
    out = out.drop_duplicates(["node", "target_timestamp"], keep="last")
    out = out[(out["target_timestamp"] >= "2026-01-01") & (out["target_timestamp"] <= "2026-02-28 23:30:00")]
    out["actual_price"] = pd.to_numeric(out["actual_price"], errors="coerce")
    out = out.dropna(subset=["actual_price"])
    out["season"] = season_from_month(out["target_timestamp"].dt.month)
    out["split"] = "jan_feb_2026"
    if len(out) < 7000:
        raise RuntimeError(f"Unexpectedly few Jan-Feb 2026 rows after loading/deduping: {len(out)}")
    return out.sort_values(["target_timestamp", "node"]).reset_index(drop=True)


def save_plots(test: pd.DataFrame, jan_feb: pd.DataFrame) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    for label, df in [("2025_test", test), ("jan_feb_2026", jan_feb)]:
        for node, part in df.groupby("node"):
            part = part.sort_values("target_timestamp")
            fig, ax = plt.subplots(figsize=(15, 6), dpi=150)
            ax.plot(part["target_timestamp"], part["actual_price"], label="Actual", color="#111827", linewidth=1.6)
            ax.plot(part["target_timestamp"], part["p50_tft17_prediction"], label="TFT17 P50", color="#2563eb", linewidth=1.0, alpha=0.75)
            ax.plot(part["target_timestamp"], part["p50_ensemble_prediction"], label="Ensemble P50", color="#059669", linewidth=1.0, alpha=0.85)
            ax.axhline(300, color="#6b7280", linestyle="--", linewidth=1)
            ax.set_title(f"{label}: {node} actual vs TFT17 and ensemble")
            ax.set_ylabel("$/MWh")
            ax.grid(True, color="#e5e7eb")
            ax.legend()
            fig.autofmt_xdate()
            fig.tight_layout()
            fig.savefig(PLOT_DIR / f"{label}_{node}_actual_vs_predictions.png")
            plt.close(fig)

    comp = []
    for name, df in [("2025", test), ("Jan-Feb 2026", jan_feb)]:
        for model, pred in [("TFT17", "p50_tft17_prediction"), ("Ensemble", "p50_ensemble_prediction")]:
            for band, g in add_price_band(df).groupby("price_band", observed=True):
                comp.append({"period": name, "model": model, "price_band": str(band), "MAE": mean_absolute_error(g["actual_price"], g[pred])})
    comp_df = pd.DataFrame(comp)
    fig, ax = plt.subplots(figsize=(12, 6), dpi=150)
    pivot = comp_df[comp_df["period"].eq("Jan-Feb 2026")].pivot(index="price_band", columns="model", values="MAE")
    pivot.plot(kind="bar", ax=ax)
    ax.set_title("Jan-Feb 2026 MAE by actual price band")
    ax.set_ylabel("MAE ($/MWh)")
    ax.grid(True, axis="y", color="#e5e7eb")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "jan_feb_2026_mae_by_price_band.png")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plan = """# Experiment 22 Ensemble Refinement

Plan:
1. Keep Experiment 17 TFT as the base forecaster; do not retrain it in this experiment.
2. Train separate meta-components on 2024 validation predictions only:
   - residual correction regressor for P50,
   - >=50 classifier for monitoring,
   - >=100 classifier for moderate-price regime,
   - >=300 classifier for action risk.
3. Select action thresholds on a later chronological slice of 2024 only.
4. Evaluate once on 2025.
5. Apply unchanged to Jan-Feb 2026 operational forecasts and compare with current TFT17.

Leakage controls:
- 2025 and 2026 are not used for training or threshold selection.
- Only TFT17 forecast outputs, calendar encodings, node, and season are used as meta-model inputs.
- Actual prices are used only as supervised targets during 2024 training/calibration and for evaluation.
"""
    (OUT_DIR / "experiment22_plan.md").write_text(plan, encoding="utf-8")

    base = load_validation_test()
    base, feature_cols = add_meta_features(base)
    val = base[base["split"].eq("validation")].copy()
    test = base[base["split"].eq("test")].copy()
    meta_train, meta_cal = chronological_meta_split(val)
    models = train_components(meta_train, feature_cols)
    meta_cal = apply_components(meta_cal, feature_cols, models)
    thresholds, threshold_grid = tune_thresholds(meta_cal)
    threshold_grid.to_csv(OUT_DIR / "threshold_selection_grid_2024_calibration.csv", index=False)
    (OUT_DIR / "selected_thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")

    test = apply_components(test, feature_cols, models, thresholds)
    test["actual_gt300_flag"] = (test["actual_price"] >= 300).astype(int)
    test["tft17_action_flag"] = (test["p90_tft17_calibrated"] >= 300).astype(int)
    test["tft17_inside_interval"] = ((test["actual_price"] >= test["p10_tft17_calibrated"]) & (test["actual_price"] <= test["p90_tft17_calibrated"])).astype(int)
    test["ensemble_inside_interval"] = ((test["actual_price"] >= test["p10_ensemble_calibrated"]) & (test["actual_price"] <= test["p90_ensemble_calibrated"])).astype(int)

    jan_feb = load_2026_operational_outputs()
    jan_feb, _ = add_meta_features(jan_feb)
    jan_feb = apply_components(jan_feb, feature_cols, models, thresholds)
    jan_feb["actual_gt300_flag"] = (jan_feb["actual_price"] >= 300).astype(int)
    jan_feb["tft17_action_flag"] = (jan_feb["p90_tft17_calibrated"] >= 300).astype(int)
    jan_feb["tft17_inside_interval"] = ((jan_feb["actual_price"] >= jan_feb["p10_tft17_calibrated"]) & (jan_feb["actual_price"] <= jan_feb["p90_tft17_calibrated"])).astype(int)
    jan_feb["ensemble_inside_interval"] = ((jan_feb["actual_price"] >= jan_feb["p10_ensemble_calibrated"]) & (jan_feb["actual_price"] <= jan_feb["p90_ensemble_calibrated"])).astype(int)

    model_rows = []
    for period, df in [("2025_test", test), ("jan_feb_2026", jan_feb)]:
        for model_name, pred, p10, p90, action in [
            ("TFT17_baseline", "p50_tft17_prediction", "p10_tft17_calibrated", "p90_tft17_calibrated", "tft17_action_flag"),
            ("Experiment22_ensemble", "p50_ensemble_prediction", "p10_ensemble_calibrated", "p90_ensemble_calibrated", "action_flag_ensemble"),
        ]:
            overall = regression_metrics(df, pred, p10, p90)
            overall["period"] = period
            overall["model"] = model_name
            a = action_metrics(df, action)
            for k, v in a.items():
                overall[k] = v
            model_rows.append(overall)
            by_node = regression_metrics(df, pred, p10, p90, ["node"])
            by_node["period"] = period
            by_node["model"] = model_name
            by_node.to_csv(OUT_DIR / f"{period}_{model_name}_metrics_by_node.csv", index=False)
            by_band = regression_metrics(add_price_band(df), pred, p10, p90, ["price_band"])
            by_band["period"] = period
            by_band["model"] = model_name
            by_band.to_csv(OUT_DIR / f"{period}_{model_name}_metrics_by_price_band.csv", index=False)
            by_month = regression_metrics(df.assign(month=df["target_timestamp"].dt.to_period("M").astype(str)), pred, p10, p90, ["month"])
            by_month["period"] = period
            by_month["model"] = model_name
            by_month.to_csv(OUT_DIR / f"{period}_{model_name}_metrics_by_month.csv", index=False)
    metrics_df = pd.concat(model_rows, ignore_index=True)
    metrics_df.to_csv(OUT_DIR / "experiment22_model_comparison_metrics.csv", index=False)

    test.to_csv(OUT_DIR / "experiment22_predictions_2025_test_h24.csv", index=False)
    jan_feb.to_csv(OUT_DIR / "experiment22_jan_feb_2026_forecast_vs_actual.csv", index=False)

    interesting = jan_feb.copy()
    interesting["tft17_abs_error"] = (interesting["actual_price"] - interesting["p50_tft17_prediction"]).abs()
    interesting["ensemble_abs_error"] = (interesting["actual_price"] - interesting["p50_ensemble_prediction"]).abs()
    interesting["ensemble_error_improvement"] = interesting["tft17_abs_error"] - interesting["ensemble_abs_error"]
    interesting["case_type"] = np.select(
        [
            interesting["ensemble_error_improvement"] >= interesting["ensemble_error_improvement"].quantile(0.98),
            interesting["ensemble_error_improvement"] <= interesting["ensemble_error_improvement"].quantile(0.02),
            interesting["actual_gt300_flag"].eq(1),
            interesting["action_flag_ensemble"].eq(1) | interesting["tft17_action_flag"].eq(1),
        ],
        ["ensemble_big_improvement", "ensemble_big_degradation", "actual_gt300_event", "action_flagged_case"],
        default="normal",
    )
    interesting = interesting[interesting["case_type"].ne("normal")].sort_values(["case_type", "ensemble_abs_error"], ascending=[True, False])
    interesting.to_csv(OUT_DIR / "experiment22_interesting_jan_feb_2026_cases.csv", index=False)

    feature_importance = pd.DataFrame(
        {
            "feature": feature_cols,
            "residual_regressor_importance": models["residual_regressor"].feature_importances_,
            "classifier_ge_50_importance": models["classifier_ge_50"].feature_importances_,
            "classifier_ge_100_importance": models["classifier_ge_100"].feature_importances_,
            "classifier_ge_300_importance": models["classifier_ge_300"].feature_importances_,
        }
    ).sort_values("classifier_ge_300_importance", ascending=False)
    feature_importance.to_csv(OUT_DIR / "feature_importance.csv", index=False)

    split_summary = pd.DataFrame(
        [
            {
                "split": name,
                "rows": len(df),
                "min_target_timestamp": df["target_timestamp"].min(),
                "max_target_timestamp": df["target_timestamp"].max(),
                "gt50_events": int((df["actual_price"] >= 50).sum()),
                "gt100_events": int((df["actual_price"] >= 100).sum()),
                "gt300_events": int((df["actual_price"] >= 300).sum()),
            }
            for name, df in [("2024_meta_train", meta_train), ("2024_threshold_calibration", meta_cal), ("2025_test", test), ("jan_feb_2026_analysis", jan_feb)]
        ]
    )
    split_summary.to_csv(OUT_DIR / "training_validation_test_summary.csv", index=False)

    save_plots(test, jan_feb)

    summary = {
        "experiment": "Experiment22_EnsembleRefinement",
        "training_design": {
            "base_model": "Experiment17 TFT, unchanged",
            "meta_train": "first 70% of Experiment17 2024 H2 validation predictions",
            "threshold_calibration": "last 30% of Experiment17 2024 H2 validation predictions",
            "test": "2025 h24 predictions",
            "operational_analysis": "Jan-Feb 2026 existing forecast outputs",
            "horizon": 24,
        },
        "selected_thresholds": thresholds,
        "feature_count": len(feature_cols),
        "features": feature_cols,
        "metrics": metrics_df.to_dict(orient="records"),
        "outputs": {
            "folder": str(OUT_DIR),
            "comparison_metrics": str(OUT_DIR / "experiment22_model_comparison_metrics.csv"),
            "jan_feb_predictions": str(OUT_DIR / "experiment22_jan_feb_2026_forecast_vs_actual.csv"),
            "interesting_cases": str(OUT_DIR / "experiment22_interesting_jan_feb_2026_cases.csv"),
            "plots": str(PLOT_DIR),
        },
    }
    (OUT_DIR / "experiment22_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str)[:7000])


if __name__ == "__main__":
    main()
