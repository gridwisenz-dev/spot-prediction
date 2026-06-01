from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "Experiments/Experiment21_TFT17OnlyCalibration"
PLOT_DIR = OUT_DIR / "diagnostic_plots"

EXP17 = ROOT / "Experiments/Experiment17_TFTObservedHistoryLeakageSafe/experiment17_tft_predictions_2025_h24.csv"
EXP20_THRESHOLDS = ROOT / "Experiments/Experiment20_TFT17CalibrationActionLockdown/p90_action_threshold_results.csv"

P90_THRESHOLDS = [200, 225, 250, 275, 300, 325, 350, 375, 400, 425, 450]


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required input missing: {path}")


def trading_period(ts: pd.Series) -> pd.Series:
    dt = pd.to_datetime(ts)
    return (dt.dt.hour * 2 + (dt.dt.minute // 30) + 1).astype(int)


def load_tft17() -> pd.DataFrame:
    require(EXP17)
    df = pd.read_csv(EXP17, parse_dates=["forecast_origin", "target_timestamp"])
    df = df[(df["horizon"].eq(24)) & (df["split"].eq("test"))].copy()
    if df.empty:
        raise RuntimeError("Experiment 21 requires Experiment 17 horizon == 24 test rows. No fallback allowed.")
    if sorted(df["horizon"].unique().tolist()) != [24]:
        raise RuntimeError("Experiment 21 must use horizon == 24 only.")

    df["actual_extreme_300_flag"] = (df["actual_price"] > 300).astype(int)
    df["actual_extreme_p95_flag"] = df.get("actual_extreme_p95_flag", df["actual_extreme_300_flag"]).astype(int)
    df["trading_period"] = trading_period(df["target_timestamp"])
    df["month"] = df["target_timestamp"].dt.month
    df["date"] = df["target_timestamp"].dt.date.astype(str)
    df["interval_width"] = df["p90_tft17_calibrated"] - df["p10_tft17_calibrated"]
    df["inside_interval"] = (
        (df["actual_price"] >= df["p10_tft17_calibrated"]) & (df["actual_price"] <= df["p90_tft17_calibrated"])
    ).astype(int)
    df["p50_error"] = df["actual_price"] - df["p50_tft17_prediction"]
    df["abs_p50_error"] = df["p50_error"].abs()
    df["price_regime"] = pd.cut(
        df["actual_price"],
        bins=[-np.inf, 150, 250, 300, 350, np.inf],
        labels=["lt150", "150_250", "250_300", "300_350", "gt350"],
        right=False,
    ).astype(str)
    return df.sort_values(["node", "target_timestamp"]).reset_index(drop=True)


def evaluate_action(df: pd.DataFrame, action: pd.Series, target_col: str = "actual_extreme_300_flag") -> dict[str, float]:
    a = action.astype(int)
    y = df[target_col].astype(int)
    tp = int(((a == 1) & (y == 1)).sum())
    fp = int(((a == 1) & (y == 0)).sum())
    fn = int(((a == 0) & (y == 1)).sum())
    tn = int(((a == 0) & (y == 0)).sum())
    shifted = a * 0.05
    baseline_cost = df["actual_price"] * 0.5
    avoided_gross = df["actual_price"] * shifted * 0.5
    false_penalty = np.where(y.eq(0), 25 * shifted, 0.0)
    avoided_net = avoided_gross - false_penalty
    return {
        "rows": int(len(df)),
        "actions": int(a.sum()),
        "actual_events": int(y.sum()),
        "correct_actions": tp,
        "false_actions": fp,
        "missed_events": fn,
        "true_negatives": tn,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "false_negative_rate": fn / (fn + tp) if (fn + tp) else 0.0,
        "avg_actual_price_when_action": float(df.loc[a.eq(1), "actual_price"].mean()) if a.sum() else np.nan,
        "avg_actual_price_when_no_action": float(df.loc[a.eq(0), "actual_price"].mean()) if (a == 0).sum() else np.nan,
        "total_baseline_cost": float(baseline_cost.sum()),
        "total_avoided_cost_gross": float(avoided_gross.sum()),
        "total_false_alarm_penalty": float(false_penalty.sum()),
        "total_avoided_cost_net": float(avoided_net.sum()),
        "avoided_cost_pct_of_baseline": float(avoided_net.sum() / baseline_cost.sum() * 100),
    }


def threshold_sweep(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for threshold in P90_THRESHOLDS:
        action = df["p90_tft17_calibrated"] >= threshold
        for target_col in ["actual_extreme_300_flag", "actual_extreme_p95_flag"]:
            rows.append(
                {
                    "rule": f"tft17_p90_ge_{threshold}",
                    "p90_threshold": threshold,
                    "target": target_col,
                    **evaluate_action(df, action, target_col),
                }
            )
    return pd.DataFrame(rows)


def group_metrics(df: pd.DataFrame, action: pd.Series) -> pd.DataFrame:
    work = df.copy()
    work["action"] = action.astype(int).values
    rows = []
    for grouping, cols in [
        ("overall", []),
        ("node", ["node"]),
        ("season", ["season"]),
        ("month", ["month"]),
        ("price_regime", ["price_regime"]),
        ("trading_period", ["trading_period"]),
    ]:
        grouped = [(("ALL",), work)] if not cols else work.groupby(cols, dropna=False)
        for key, part in grouped:
            if not isinstance(key, tuple):
                key = (key,)
            row = {"grouping": grouping}
            for col, value in zip(cols or ["all"], key):
                row[col] = value
            row.update(evaluate_action(part, part["action"], "actual_extreme_300_flag"))
            row.update(
                {
                    "interval_coverage": float(part["inside_interval"].mean()),
                    "mean_interval_width": float(part["interval_width"].mean()),
                    "mae_p50": float(part["abs_p50_error"].mean()),
                    "p90_ge300_rate": float((part["p90_tft17_calibrated"] >= 300).mean()),
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def compare_to_evt(thresholds: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    tft300 = thresholds[
        (thresholds["target"].eq("actual_extreme_300_flag")) & (thresholds["p90_threshold"].eq(300))
    ].iloc[0].to_dict()
    rows.append({"configuration": "TFT17_only_p90_ge_300", **tft300})

    eligible = thresholds[(thresholds["target"].eq("actual_extreme_300_flag")) & (thresholds["recall"] >= 0.96)]
    best_precision = eligible.sort_values(["precision", "total_avoided_cost_net"], ascending=False).iloc[0].to_dict()
    rows.append({"configuration": "TFT17_only_best_precision_recall_ge_0.96", **best_precision})

    if EXP20_THRESHOLDS.exists():
        exp20 = pd.read_csv(EXP20_THRESHOLDS)
        evt = exp20[
            (exp20["rule"].eq("p90_with_evt_confirmation"))
            & (exp20["target"].eq("actual_extreme_300_flag"))
            & (exp20["p90_threshold"].eq(300))
        ].sort_values(["precision", "total_avoided_cost_net"], ascending=False)
        if not evt.empty:
            rows.append({"configuration": "Experiment20_best_EVT_confirmed", **evt.iloc[0].to_dict()})

    comparison = pd.DataFrame(rows)
    base = comparison[comparison["configuration"].eq("TFT17_only_p90_ge_300")].iloc[0]
    for col in ["actions", "false_actions", "missed_events", "recall", "precision", "total_avoided_cost_net"]:
        comparison[f"delta_vs_tft17_only_p90_300_{col}"] = comparison[col] - base[col]
    return comparison


def make_plots(thresholds: pd.DataFrame, group: pd.DataFrame) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    p = thresholds[thresholds["target"].eq("actual_extreme_300_flag")].sort_values("p90_threshold")
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.plot(p["p90_threshold"], p["recall"], marker="o", label="Recall")
    ax.plot(p["p90_threshold"], p["precision"], marker="o", label="Precision")
    ax.set_title("TFT17-only P90 Threshold Calibration")
    ax.set_xlabel("Calibrated P90 threshold")
    ax.set_ylabel("Metric")
    ax.grid(True, color="#e5e7eb")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "tft17_only_threshold_precision_recall.png")
    plt.close(fig)

    season = group[group["grouping"].eq("season")].sort_values("season")
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.bar(season["season"].astype(str), season["precision"], label="Precision")
    ax.plot(season["season"].astype(str), season["recall"], color="#dc2626", marker="o", label="Recall")
    ax.set_title("TFT17-only P90 >= 300 by Season")
    ax.set_ylabel("Metric")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "tft17_only_season_precision_recall.png")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_tft17()
    thresholds = threshold_sweep(df)
    selected_action = df["p90_tft17_calibrated"] >= 300
    grouped = group_metrics(df, selected_action)
    comparison = compare_to_evt(thresholds, df)

    decision = df.copy()
    decision["tft17_only_action_flag"] = selected_action.astype(int)
    decision["tft17_only_rule"] = "p90_tft17_calibrated >= 300"
    decision["false_action_flag"] = ((decision["tft17_only_action_flag"] == 1) & (decision["actual_extreme_300_flag"] == 0)).astype(int)
    decision["missed_event_flag"] = ((decision["tft17_only_action_flag"] == 0) & (decision["actual_extreme_300_flag"] == 1)).astype(int)

    thresholds.to_csv(OUT_DIR / "tft17_only_threshold_sweep.csv", index=False)
    grouped.to_csv(OUT_DIR / "tft17_only_group_metrics.csv", index=False)
    comparison.to_csv(OUT_DIR / "tft17_only_vs_evt_comparison.csv", index=False)
    decision.to_csv(OUT_DIR / "tft17_only_decision_dataset_2025_h24.csv", index=False)
    make_plots(thresholds, grouped)

    tft300 = comparison[comparison["configuration"].eq("TFT17_only_p90_ge_300")].iloc[0].to_dict()
    evt = comparison[comparison["configuration"].eq("Experiment20_best_EVT_confirmed")]
    evt_dict = evt.iloc[0].to_dict() if not evt.empty else None
    summary = {
        "experiment": "Experiment 21 - TFT17-only calibration check",
        "purpose": "Check whether dropping EVT materially degrades action calibration/performance.",
        "training_performed": False,
        "source_file": str(EXP17),
        "horizon": 24,
        "rows": int(len(df)),
        "recommended_tft17_only_rule": "Action when p90_tft17_calibrated >= 300",
        "tft17_only_p90_300": tft300,
        "evt_confirmed_comparison": evt_dict,
        "conclusion": (
            "No marked degradation from dropping EVT."
            if evt_dict is None
            or (
                tft300["recall"] >= evt_dict["recall"]
                and tft300["total_avoided_cost_net"] >= evt_dict["total_avoided_cost_net"]
                and (evt_dict["precision"] - tft300["precision"]) < 0.01
            )
            else "EVT confirmation has a measurable benefit; inspect comparison table."
        ),
        "outputs": {
            "threshold_sweep": str(OUT_DIR / "tft17_only_threshold_sweep.csv"),
            "group_metrics": str(OUT_DIR / "tft17_only_group_metrics.csv"),
            "comparison": str(OUT_DIR / "tft17_only_vs_evt_comparison.csv"),
            "decision_dataset": str(OUT_DIR / "tft17_only_decision_dataset_2025_h24.csv"),
            "plots": str(PLOT_DIR),
        },
    }
    (OUT_DIR / "experiment21_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2)[:5000])


if __name__ == "__main__":
    main()
