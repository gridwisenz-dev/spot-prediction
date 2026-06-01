from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "Experiments/Experiment20_TFT17CalibrationActionLockdown"
PLOT_DIR = OUT_DIR / "diagnostic_plots"

EXP17 = ROOT / "Experiments/Experiment17_TFTObservedHistoryLeakageSafe/experiment17_tft_predictions_2025_h24.csv"
EXP18B = ROOT / "Experiments/Experiment18B_EVT_TFT17Residuals/evt18b_predictions_2025_h24.csv"

P90_THRESHOLDS = [225, 250, 275, 300, 325, 350, 375, 400]
EVT_P75_THRESHOLDS = [250, 275, 300, 325, 350]
EVT_P90_THRESHOLDS = [300, 350, 400, 450]


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required input missing: {path}")


def trading_period(ts: pd.Series) -> pd.Series:
    dt = pd.to_datetime(ts)
    return (dt.dt.hour * 2 + (dt.dt.minute // 30) + 1).astype(int)


def smape(actual: pd.Series, pred: pd.Series) -> float:
    denom = (actual.abs() + pred.abs()).replace(0, np.nan)
    return float((2 * (actual - pred).abs() / denom).mean())


def load_dataset() -> pd.DataFrame:
    for path in [EXP17, EXP18B]:
        require(path)

    base = pd.read_csv(EXP17, parse_dates=["forecast_origin", "target_timestamp"])
    evt = pd.read_csv(EXP18B, parse_dates=["forecast_origin", "target_timestamp"])

    base = base[(base["horizon"].eq(24)) & (base["split"].eq("test"))].copy()
    evt = evt[evt["horizon"].eq(24)].copy()
    if base.empty or evt.empty:
        raise RuntimeError("Experiment 20 requires horizon == 24 rows from Experiment 17 and Experiment 18B.")
    if sorted(base["horizon"].unique().tolist()) != [24] or sorted(evt["horizon"].unique().tolist()) != [24]:
        raise RuntimeError("Experiment 20 must use horizon == 24 only. No fallback is allowed.")

    evt_keep = [
        "node",
        "forecast_origin",
        "target_timestamp",
        "horizon",
        "probability_price_gt_p95",
        "risk_label",
        "evt_tail_price_p75_exp18b",
        "evt_tail_price_p90_exp18b",
        "evt_tail_price_p95_exp18b",
        "fallback_used_exp18b",
    ]
    df = base.merge(evt[evt_keep], on=["node", "forecast_origin", "target_timestamp", "horizon"], how="inner")
    if df.empty:
        raise RuntimeError("No rows after joining Experiment 17 and Experiment 18B.")

    df["actual_extreme_300_flag"] = (df["actual_price"] > 300).astype(int)
    if "actual_above_300_flag" in df.columns:
        df["actual_above_300_flag"] = df["actual_above_300_flag"].astype(int)
    df["actual_inside_tft17_interval_flag"] = (
        (df["actual_price"] >= df["p10_tft17_calibrated"]) & (df["actual_price"] <= df["p90_tft17_calibrated"])
    ).astype(int)
    df["trading_period"] = trading_period(df["target_timestamp"])
    df["month"] = df["target_timestamp"].dt.month
    df["date"] = df["target_timestamp"].dt.date.astype(str)
    df["p50_error"] = df["actual_price"] - df["p50_tft17_prediction"]
    df["abs_p50_error"] = df["p50_error"].abs()
    df["interval_width"] = df["p90_tft17_calibrated"] - df["p10_tft17_calibrated"]
    df["p90_headroom_to_300"] = df["p90_tft17_calibrated"] - 300
    df["price_regime"] = pd.cut(
        df["actual_price"],
        bins=[-np.inf, 150, 250, 300, 350, np.inf],
        labels=["lt150", "150_250", "250_300", "300_350", "gt350"],
        right=False,
    ).astype(str)
    return df.sort_values(["node", "target_timestamp"]).reset_index(drop=True)


def evaluate_flag(frame: pd.DataFrame, action: pd.Series, target_col: str) -> dict[str, float]:
    a = action.astype(int)
    y = frame[target_col].astype(int)
    tp = int(((a == 1) & (y == 1)).sum())
    fp = int(((a == 1) & (y == 0)).sum())
    fn = int(((a == 0) & (y == 1)).sum())
    tn = int(((a == 0) & (y == 0)).sum())
    return {
        "rows": int(len(frame)),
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
        "avg_actual_price_when_action": float(frame.loc[a.eq(1), "actual_price"].mean()) if a.sum() else np.nan,
        "avg_actual_price_when_no_action": float(frame.loc[a.eq(0), "actual_price"].mean()) if (a == 0).sum() else np.nan,
        "median_actual_price_when_action": float(frame.loc[a.eq(1), "actual_price"].median()) if a.sum() else np.nan,
    }


def simulation(frame: pd.DataFrame, action: pd.Series) -> dict[str, float]:
    a = action.astype(int)
    shifted = a * 0.05
    baseline_cost = frame["actual_price"] * 0.5
    avoided_gross = frame["actual_price"] * shifted * 0.5
    false_penalty = np.where(frame["actual_extreme_300_flag"].eq(0), 25 * shifted, 0.0)
    avoided_net = avoided_gross - false_penalty
    return {
        "total_baseline_cost": float(baseline_cost.sum()),
        "total_avoided_cost_gross": float(avoided_gross.sum()),
        "total_false_alarm_penalty": float(false_penalty.sum()),
        "total_avoided_cost_net": float(avoided_net.sum()),
        "avoided_cost_pct_of_baseline": float(avoided_net.sum() / baseline_cost.sum() * 100),
    }


def threshold_lockdown(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    target_cols = ["actual_extreme_300_flag", "actual_above_300_flag"]
    target_cols = [c for c in target_cols if c in df.columns]
    for p90_threshold in P90_THRESHOLDS:
        action = df["p90_tft17_calibrated"] >= p90_threshold
        for target_col in target_cols:
            rows.append(
                {
                    "rule": f"p90_calibrated_ge_{p90_threshold}",
                    "p90_threshold": p90_threshold,
                    "evt_p75_threshold": np.nan,
                    "evt_p90_threshold": np.nan,
                    "target": target_col,
                    **evaluate_flag(df, action, target_col),
                    **simulation(df, action),
                }
            )

    for p90_threshold in P90_THRESHOLDS:
        for evt_p75_threshold in EVT_P75_THRESHOLDS:
            for evt_p90_threshold in EVT_P90_THRESHOLDS:
                # EVT confirms severity; it does not trigger independently.
                action = (df["p90_tft17_calibrated"] >= p90_threshold) & (
                    (df["evt_tail_price_p75_exp18b"] >= evt_p75_threshold)
                    | (df["evt_tail_price_p90_exp18b"] >= evt_p90_threshold)
                )
                rows.append(
                    {
                        "rule": "p90_with_evt_confirmation",
                        "p90_threshold": p90_threshold,
                        "evt_p75_threshold": evt_p75_threshold,
                        "evt_p90_threshold": evt_p90_threshold,
                        "target": "actual_extreme_300_flag",
                        **evaluate_flag(df, action, "actual_extreme_300_flag"),
                        **simulation(df, action),
                    }
                )

    results = pd.DataFrame(rows)
    eligible = results[(results["target"].eq("actual_extreme_300_flag")) & (results["recall"] >= 0.96)].copy()
    if eligible.empty:
        selected = results[results["target"].eq("actual_extreme_300_flag")].sort_values(
            ["recall", "precision", "total_avoided_cost_net"], ascending=False
        ).head(1)
    else:
        selected = eligible.sort_values(["precision", "total_avoided_cost_net"], ascending=False).head(1)
    return results, selected


def coverage_summary(df: pd.DataFrame, group_cols: list[str], label: str) -> pd.DataFrame:
    rows = []
    grouped = [(("ALL",), df)] if not group_cols else df.groupby(group_cols, dropna=False)
    for key, part in grouped:
        if not isinstance(key, tuple):
            key = (key,)
        row = {"grouping": label, "rows": int(len(part))}
        for col, value in zip(group_cols or ["all"], key):
            row[col] = value
        row.update(
            {
                "coverage": float(part["actual_inside_tft17_interval_flag"].mean()),
                "mean_interval_width": float(part["interval_width"].mean()),
                "median_interval_width": float(part["interval_width"].median()),
                "p90_interval_width": float(part["interval_width"].quantile(0.90)),
                "mae_p50": float(part["abs_p50_error"].mean()),
                "rmse_p50": float(np.sqrt(np.mean(np.square(part["p50_error"])))),
                "smape_p50": smape(part["actual_price"], part["p50_tft17_prediction"]),
                "actual_gt300_rate": float(part["actual_extreme_300_flag"].mean()),
                "p90_ge300_rate": float((part["p90_tft17_calibrated"] >= 300).mean()),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def daily_inspection(df: pd.DataFrame, selected_action: pd.Series) -> pd.DataFrame:
    work = df.copy()
    work["selected_action_flag"] = selected_action.astype(int).values
    daily = (
        work.groupby(["month", "date"])
        .agg(events=("actual_extreme_300_flag", "sum"), avg_price=("actual_price", "mean"), rows=("actual_price", "size"))
        .reset_index()
    )
    selected_dates = []
    for month, part in daily.groupby("month"):
        event_days = part[part["events"] > 0]
        if not event_days.empty:
            chosen = event_days.sort_values(["events", "avg_price"], ascending=False).iloc[0]
        else:
            median_price = part["avg_price"].median()
            chosen = part.assign(distance=(part["avg_price"] - median_price).abs()).sort_values("distance").iloc[0]
        selected_dates.append(str(chosen["date"]))
    return work[work["date"].isin(selected_dates)].copy()


def make_plots(df: pd.DataFrame, threshold_results: pd.DataFrame, selected_action: pd.Series) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    p90_only = threshold_results[
        (threshold_results["rule"].str.startswith("p90_calibrated_ge_")) & (threshold_results["target"].eq("actual_extreme_300_flag"))
    ].sort_values("p90_threshold")
    ax.plot(p90_only["p90_threshold"], p90_only["recall"], marker="o", label="Recall")
    ax.plot(p90_only["p90_threshold"], p90_only["precision"], marker="o", label="Precision")
    ax.set_xlabel("P90 calibrated threshold")
    ax.set_ylabel("Metric")
    ax.set_title("P90 Threshold Precision/Recall")
    ax.grid(True, color="#e5e7eb")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "p90_threshold_precision_recall.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    df.boxplot(column="p90_tft17_calibrated", by="price_regime", ax=ax, grid=False)
    ax.set_title("Calibrated P90 by Actual Price Regime")
    ax.figure.suptitle("")
    ax.set_xlabel("Actual price regime")
    ax.set_ylabel("P90 calibrated")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "p90_by_actual_price_regime.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    monthly = df.assign(action=selected_action.astype(int).values).groupby("month").agg(
        actions=("action", "sum"),
        actual_gt300=("actual_extreme_300_flag", "sum"),
    )
    monthly.plot(kind="bar", ax=ax)
    ax.set_title("Monthly Actions vs Actual > $300 Events")
    ax.set_xlabel("Month")
    ax.set_ylabel("Rows")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "monthly_actions_vs_events.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    widths = df.groupby("season")["interval_width"].mean().sort_index()
    widths.plot(kind="bar", ax=ax)
    ax.set_title("Mean Calibrated Interval Width by Season")
    ax.set_ylabel("$/MWh")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "interval_width_by_season.png")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()

    threshold_results, selected = threshold_lockdown(df)
    chosen = selected.iloc[0].to_dict()
    if chosen["rule"] == "p90_with_evt_confirmation":
        selected_action = (df["p90_tft17_calibrated"] >= chosen["p90_threshold"]) & (
            (df["evt_tail_price_p75_exp18b"] >= chosen["evt_p75_threshold"])
            | (df["evt_tail_price_p90_exp18b"] >= chosen["evt_p90_threshold"])
        )
    else:
        selected_action = df["p90_tft17_calibrated"] >= chosen["p90_threshold"]

    final = df.copy()
    final["selected_action_flag"] = selected_action.astype(int)
    final["selected_rule"] = chosen["rule"]
    final["selected_p90_threshold"] = chosen["p90_threshold"]
    final["false_action_flag"] = ((final["selected_action_flag"] == 1) & (final["actual_extreme_300_flag"] == 0)).astype(int)
    final["missed_event_flag"] = ((final["selected_action_flag"] == 0) & (final["actual_extreme_300_flag"] == 1)).astype(int)
    final["correct_action_flag"] = ((final["selected_action_flag"] == 1) & (final["actual_extreme_300_flag"] == 1)).astype(int)

    coverage = pd.concat(
        [
            coverage_summary(df, [], "overall"),
            coverage_summary(df, ["node"], "node"),
            coverage_summary(df, ["season"], "season"),
            coverage_summary(df, ["month"], "month"),
            coverage_summary(df, ["price_regime"], "actual_price_regime"),
            coverage_summary(df, ["trading_period"], "trading_period"),
        ],
        ignore_index=True,
    )
    action_by_group = pd.concat(
        [
            pd.DataFrame([{**{"grouping": "overall", "all": "ALL"}, **evaluate_flag(final, final["selected_action_flag"], "actual_extreme_300_flag")}]),
            *[
                pd.DataFrame(
                    [
                        {**{"grouping": group, group: key}, **evaluate_flag(part, part["selected_action_flag"], "actual_extreme_300_flag")}
                        for key, part in final.groupby(group, dropna=False)
                    ]
                )
                for group in ["node", "season", "month", "price_regime"]
            ],
        ],
        ignore_index=True,
    )
    inspection = daily_inspection(final, final["selected_action_flag"])

    final.to_csv(OUT_DIR / "experiment20_decision_dataset_2025_h24.csv", index=False)
    threshold_results.to_csv(OUT_DIR / "p90_action_threshold_results.csv", index=False)
    coverage.to_csv(OUT_DIR / "calibration_coverage_by_regime.csv", index=False)
    action_by_group.to_csv(OUT_DIR / "selected_action_performance_by_group.csv", index=False)
    selected.to_csv(OUT_DIR / "selected_action_rule.csv", index=False)
    inspection.to_csv(OUT_DIR / "monthly_inspection_selected_rule_2025.csv", index=False)

    make_plots(df, threshold_results, final["selected_action_flag"])

    p90_300 = threshold_results[
        (threshold_results["rule"].eq("p90_calibrated_ge_300")) & (threshold_results["target"].eq("actual_extreme_300_flag"))
    ].iloc[0].to_dict()
    selected_precision_gain = chosen["precision"] - p90_300["precision"]
    selected_recall_loss = p90_300["recall"] - chosen["recall"]
    selected_net_cost_delta = chosen["total_avoided_cost_net"] - p90_300["total_avoided_cost_net"]
    use_simple_default = (
        chosen["rule"] == "p90_with_evt_confirmation"
        and selected_precision_gain < 0.01
        and selected_net_cost_delta <= 0
        and selected_recall_loss >= 0
    )
    operational_rule = p90_300 if use_simple_default else chosen
    operational_rule_df = pd.DataFrame([{**operational_rule, "reason": "simple_p90_300_preferred" if use_simple_default else "selected_by_threshold_search"}])
    operational_rule_df.to_csv(OUT_DIR / "recommended_operational_rule.csv", index=False)
    if use_simple_default:
        recommended_rule_text = "Action when calibrated TFT17 P90 >= 300. Keep EVT as severity context, not a mandatory action gate."
    elif operational_rule["rule"] != "p90_with_evt_confirmation":
        recommended_rule_text = f"Action when calibrated TFT17 P90 >= {operational_rule['p90_threshold']}."
    else:
        recommended_rule_text = (
            f"Action when calibrated TFT17 P90 >= {operational_rule['p90_threshold']} "
            "and residual EVT confirms severity."
        )
    summary = {
        "experiment": "Experiment 20 - TFT17 calibration and action threshold lockdown",
        "purpose": "Validate calibrated TFT17 P90 as the production action signal and choose a simple threshold without retraining.",
        "source_files": {
            "experiment17_tft17_predictions": str(EXP17),
            "experiment18b_tft17_residual_evt": str(EXP18B),
        },
        "horizon": 24,
        "training_performed": False,
        "rows": int(len(df)),
        "overall_interval_coverage": float(df["actual_inside_tft17_interval_flag"].mean()),
        "overall_mean_interval_width": float(df["interval_width"].mean()),
        "p90_300_rule": p90_300,
        "selected_rule": chosen,
        "selected_vs_p90_300": {
            "precision_gain": float(selected_precision_gain),
            "recall_loss": float(selected_recall_loss),
            "net_avoided_cost_delta": float(selected_net_cost_delta),
        },
        "recommended_operational_rule": operational_rule,
        "selected_rule_plain_english": (
            f"Action when calibrated TFT17 P90 >= {chosen['p90_threshold']}"
            if chosen["rule"] != "p90_with_evt_confirmation"
            else f"Action when calibrated TFT17 P90 >= {chosen['p90_threshold']} and residual EVT confirms severity."
        ),
        "recommended_rule_plain_english": recommended_rule_text,
        "selection_policy": "Choose the highest precision rule with recall >= 0.96 for actual > $300; if none, choose the highest-recall fallback.",
        "recommendation": "Use the simplest selected P90 threshold if it is close to the P90 >= 300 rule; keep EVT as severity context rather than mandatory trigger unless the selected rule explicitly improves precision without recall loss.",
        "outputs": {
            "decision_dataset": str(OUT_DIR / "experiment20_decision_dataset_2025_h24.csv"),
            "threshold_results": str(OUT_DIR / "p90_action_threshold_results.csv"),
            "coverage_by_regime": str(OUT_DIR / "calibration_coverage_by_regime.csv"),
            "selected_rule": str(OUT_DIR / "selected_action_rule.csv"),
            "recommended_operational_rule": str(OUT_DIR / "recommended_operational_rule.csv"),
            "plots": str(PLOT_DIR),
        },
    }
    (OUT_DIR / "experiment20_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2)[:6000])


if __name__ == "__main__":
    main()
