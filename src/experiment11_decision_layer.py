from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


RISK_LEVEL_ORDER = {"LOW": 0, "WATCH": 1, "HIGH": 2, "EXTREME": 3}
SCENARIOS = {
    "conservative_operations": {"missed_event_cost": 10, "false_alarm_cost": 1},
    "balanced": {"missed_event_cost": 5, "false_alarm_cost": 1},
    "alarm_fatigue": {"missed_event_cost": 5, "false_alarm_cost": 2},
}


def load_selected_threshold(path: Path) -> float:
    if not path.exists():
        return 0.35
    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        return float(data["p95"]["threshold"])
    except Exception:
        return 0.35


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required source file does not exist: {path}")


def trading_period(ts: pd.Series) -> pd.Series:
    return ((ts.dt.hour * 60 + ts.dt.minute) // 30 + 1).astype(int)


def clip01(series: pd.Series) -> pd.Series:
    return series.clip(lower=0, upper=1)


def rule_label(trigger_count: int) -> str:
    if trigger_count == 0:
        return "LOW"
    if trigger_count == 1:
        return "WATCH"
    if trigger_count == 2:
        return "HIGH"
    return "EXTREME"


def score_label(score: float) -> str:
    if score < 0.25:
        return "LOW"
    if score < 0.45:
        return "WATCH"
    if score < 0.70:
        return "HIGH"
    return "EXTREME"


def build_dataset(evt_file: Path, base_file: Path, risk_file: Path, selected_threshold: float) -> pd.DataFrame:
    require_file(evt_file)
    require_file(base_file)
    require_file(risk_file)

    evt = pd.read_csv(evt_file, parse_dates=["target_timestamp"])
    base = pd.read_csv(base_file, parse_dates=["forecast_origin", "target_timestamp"])
    risk = pd.read_csv(risk_file, parse_dates=["forecast_origin", "target_timestamp"])
    for name, frame in [("EVT", evt), ("9C base", base), ("9A risk", risk)]:
        if "horizon" not in frame.columns or not frame["horizon"].eq(24).any():
            raise ValueError(f"{name} source has no horizon == 24 rows. Experiment 11 does not fall back to another horizon.")

    evt = evt[evt["horizon"].eq(24)].copy()
    evt = evt[evt["target_timestamp"].dt.year.eq(2025)].copy()
    if evt.empty:
        raise ValueError("No 2025 horizon == 24 EVT rows available")

    df = evt.rename(columns={"risk_label": "original_risk_label"}).copy()
    df["trading_period"] = trading_period(df["target_timestamp"])
    df["p50_error"] = df["actual_price"] - df["p50_prediction"]
    df["abs_p50_error"] = df["p50_error"].abs()
    df["calibrated_interval_width"] = df["p90_calibrated_final"] - df["p10_calibrated_final"]
    df["p90_above_300_flag"] = (df["p90_calibrated_final"] >= 300).astype(int)
    df["evt_tail_p90_above_300_flag"] = (df["tail_p90_price_if_extreme"] >= 300).astype(int)
    df["evt_tail_p95_above_350_flag"] = (df["tail_p95_price_if_extreme"] >= 350).astype(int)
    df["risk_prob_above_threshold_flag"] = (df["probability_price_gt_p95"] >= selected_threshold).astype(int)

    df["risk_trigger"] = df["risk_prob_above_threshold_flag"].astype(bool)
    df["uncertainty_trigger"] = df["p90_above_300_flag"].astype(bool)
    df["evt_trigger"] = (df["evt_tail_p90_above_300_flag"].eq(1) | df["evt_tail_p95_above_350_flag"].eq(1))
    trigger_count = df[["risk_trigger", "uncertainty_trigger", "evt_trigger"]].sum(axis=1)
    df["any_warning_flag"] = (trigger_count >= 1).astype(int)
    df["strong_warning_flag"] = (trigger_count >= 2).astype(int)
    df["all_signals_warning_flag"] = (trigger_count == 3).astype(int)
    df["rule_decision_label"] = trigger_count.map(rule_label)

    df["risk_component"] = df["probability_price_gt_p95"]
    df["uncertainty_component"] = clip01((df["p90_calibrated_final"] - 150) / 300)
    df["evt_component"] = clip01((df["tail_p90_price_if_extreme"] - 250) / 400)
    df["decision_score"] = 0.50 * df["risk_component"] + 0.25 * df["uncertainty_component"] + 0.25 * df["evt_component"]
    df["score_decision_label"] = df["decision_score"].map(score_label)

    return df


def binary_metrics(actual: pd.Series, pred: pd.Series) -> dict[str, float | int]:
    actual = actual.astype(int)
    pred = pred.astype(int)
    tp = int(((actual == 1) & (pred == 1)).sum())
    fp = int(((actual == 0) & (pred == 1)).sum())
    fn = int(((actual == 1) & (pred == 0)).sum())
    tn = int(((actual == 0) & (pred == 0)).sum())
    return {
        "recall": float(tp / max(1, tp + fn)),
        "precision": float(tp / max(1, tp + fp)),
        "false_positive_rate": float(fp / max(1, fp + tn)),
        "false_negative_rate": float(fn / max(1, tp + fn)),
        "number_warnings": int(pred.sum()),
        "number_actual_events": int(actual.sum()),
        "missed_events": fn,
        "false_alarms": fp,
    }


def threshold_optimisation(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    risk_thresholds = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    uncertainty_thresholds = [250, 300, 350, 400]
    evt_p90_thresholds = [250, 300, 350, 400]
    evt_p95_thresholds = [300, 350, 400, 450]
    for risk_t, unc_t, evt90_t, evt95_t in product(risk_thresholds, uncertainty_thresholds, evt_p90_thresholds, evt_p95_thresholds):
        risk = df["probability_price_gt_p95"] >= risk_t
        uncertainty = df["p90_calibrated_final"] >= unc_t
        evt = (df["tail_p90_price_if_extreme"] >= evt90_t) | (df["tail_p95_price_if_extreme"] >= evt95_t)
        trigger_count = pd.concat([risk, uncertainty, evt], axis=1).sum(axis=1)
        flags = {"any_warning": trigger_count >= 1, "strong_warning": trigger_count >= 2}
        for warning_type, pred in flags.items():
            for target_name, actual_col in [("actual_gt300", "actual_extreme_300_flag"), ("actual_p95", "actual_extreme_p95_flag")]:
                metrics = binary_metrics(df[actual_col], pred)
                for scenario, costs in SCENARIOS.items():
                    row = {
                        "scenario": scenario,
                        "warning_type": warning_type,
                        "target": target_name,
                        "risk_probability_threshold": risk_t,
                        "uncertainty_p90_threshold": unc_t,
                        "evt_tail_p90_threshold": evt90_t,
                        "evt_tail_p95_threshold": evt95_t,
                        **metrics,
                        **costs,
                    }
                    row["weighted_error_cost"] = metrics["missed_events"] * costs["missed_event_cost"] + metrics["false_alarms"] * costs["false_alarm_cost"]
                    rows.append(row)
    results = pd.DataFrame(rows)
    best = (
        results.sort_values(["scenario", "target", "warning_type", "weighted_error_cost", "missed_events", "false_alarms"])
        .groupby(["scenario", "target", "warning_type"], as_index=False)
        .head(1)
    )
    return results, best


def action_from_label(label: str) -> float:
    if label == "HIGH":
        return 0.05
    if label == "EXTREME":
        return 0.10
    return 0.0


def simulate_policy(df: pd.DataFrame, label_col: str = "rule_decision_label") -> pd.DataFrame:
    out = df.copy()
    out["decision_label_used"] = out[label_col]
    out["baseline_load_mw"] = 1.0
    out["shift_fraction"] = out["decision_label_used"].map(action_from_label)
    out["shifted_load_mw"] = out["baseline_load_mw"] * out["shift_fraction"]
    out["baseline_cost"] = out["actual_price"] * out["baseline_load_mw"] * 0.5
    out["avoided_cost_gross"] = out["actual_price"] * out["shifted_load_mw"] * 0.5
    out["action_taken_flag"] = (out["shifted_load_mw"] > 0).astype(int)
    out["actual_event_flag"] = out["actual_extreme_300_flag"].astype(int)
    shifted_mwh = out["shifted_load_mw"] * 0.5
    out["false_alarm_penalty"] = np.where((out["action_taken_flag"] == 1) & (out["actual_event_flag"] == 0), 25.0 * shifted_mwh, 0.0)
    out["avoided_cost_net"] = out["avoided_cost_gross"] - out["false_alarm_penalty"]
    out["correct_action_flag"] = ((out["action_taken_flag"] == 1) & (out["actual_event_flag"] == 1)).astype(int)
    out["missed_event_flag"] = ((out["action_taken_flag"] == 0) & (out["actual_event_flag"] == 1)).astype(int)
    out["false_action_flag"] = ((out["action_taken_flag"] == 1) & (out["actual_event_flag"] == 0)).astype(int)
    return out


def simulation_summary(sim: pd.DataFrame, group_cols: list[str] | None = None) -> pd.DataFrame:
    if not group_cols:
        groups = [("overall", "ALL", sim)]
        out_cols = {"group_type": "overall", "group_value": "ALL"}
    else:
        groups = []
        for keys, group in sim.groupby(group_cols, dropna=False, sort=False):
            groups.append((group_cols, keys, group))
        out_cols = None
    rows = []
    for descriptor, keys, group in groups:
        actual = group["actual_event_flag"].astype(int)
        action = group["action_taken_flag"].astype(int)
        tp = int(((actual == 1) & (action == 1)).sum())
        fp = int(((actual == 0) & (action == 1)).sum())
        fn = int(((actual == 1) & (action == 0)).sum())
        row = {
            "total_baseline_cost": float(group["baseline_cost"].sum()),
            "total_avoided_cost_gross": float(group["avoided_cost_gross"].sum()),
            "total_false_alarm_penalty": float(group["false_alarm_penalty"].sum()),
            "total_avoided_cost_net": float(group["avoided_cost_net"].sum()),
            "avoided_cost_pct_of_baseline": float(group["avoided_cost_net"].sum() / max(1e-9, group["baseline_cost"].sum()) * 100),
            "number_action_periods": int(action.sum()),
            "number_correct_action_periods": tp,
            "number_false_action_periods": fp,
            "number_missed_event_periods": fn,
            "recall_actual_300_events": float(tp / max(1, tp + fn)),
            "precision_action_taken": float(tp / max(1, tp + fp)),
            "average_price_when_action_taken": float(group.loc[action == 1, "actual_price"].mean()) if action.sum() else np.nan,
            "average_price_when_no_action": float(group.loc[action == 0, "actual_price"].mean()) if (action == 0).sum() else np.nan,
        }
        if out_cols is not None:
            row.update(out_cols)
        else:
            if not isinstance(keys, tuple):
                keys = (keys,)
            for col, key in zip(group_cols, keys):
                row[col] = key
            row["group_type"] = "+".join(group_cols)
        rows.append(row)
    return pd.DataFrame(rows)


def label_performance(df: pd.DataFrame, label_col: str) -> dict[str, object]:
    action = df[label_col].isin(["HIGH", "EXTREME"]).astype(int)
    gt300 = df["actual_extreme_300_flag"].astype(int)
    p95 = df["actual_extreme_p95_flag"].astype(int)
    return {
        "label_type": label_col,
        "gt300": binary_metrics(gt300, action),
        "p95": binary_metrics(p95, action),
    }


def make_plots(output_dir: Path, df: pd.DataFrame, sim: pd.DataFrame) -> None:
    plot_dir = output_dir / "diagnostic_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    sample = df.sort_values("target_timestamp")
    if len(sample) > 5000:
        sample = sample.iloc[:: max(1, len(sample) // 5000)]
    plt.figure(figsize=(12, 5))
    plt.plot(sample["target_timestamp"], sample["actual_price"], label="Actual", linewidth=0.8)
    plt.plot(sample["target_timestamp"], sample["p50_prediction"], label="P50", linewidth=0.8)
    plt.title("Actual price vs P50 prediction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "actual_vs_p50_with_decision_labels.png", dpi=150)
    plt.close()

    for col, name in [
        ("actual_price", "actual_price_distribution_by_decision_label.png"),
        ("probability_price_gt_p95", "risk_probability_distribution_by_decision_label.png"),
        ("p90_calibrated_final", "calibrated_p90_distribution_by_decision_label.png"),
        ("tail_p90_price_if_extreme", "evt_tail_p90_distribution_by_decision_label.png"),
    ]:
        df.boxplot(column=col, by="rule_decision_label", figsize=(8, 5))
        plt.suptitle("")
        plt.title(col)
        plt.tight_layout()
        plt.savefig(plot_dir / name, dpi=150)
        plt.close()

    cm = confusion_matrix(sim["actual_event_flag"], sim["action_taken_flag"], labels=[0, 1])
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.xticks([0, 1], ["No action", "Action"])
    plt.yticks([0, 1], ["No >300", ">300"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.title("Actual > $300 vs action taken")
    plt.tight_layout()
    plt.savefig(plot_dir / "confusion_matrix_actual_300_vs_action.png", dpi=150)
    plt.close()

    monthly = sim.assign(month=sim["target_timestamp"].dt.to_period("M").astype(str)).groupby("month").agg(
        avoided_cost_net=("avoided_cost_net", "sum"),
        missed_events=("missed_event_flag", "sum"),
    )
    monthly["avoided_cost_net"].plot(kind="bar", figsize=(10, 4), title="Monthly avoided cost net")
    plt.tight_layout()
    plt.savefig(plot_dir / "monthly_avoided_cost.png", dpi=150)
    plt.close()
    monthly["missed_events"].plot(kind="bar", figsize=(10, 4), title="Monthly missed event count")
    plt.tight_layout()
    plt.savefig(plot_dir / "monthly_missed_event_count.png", dpi=150)
    plt.close()

    autumn = simulation_summary(sim, ["is_autumn"])
    autumn.plot(x="is_autumn", y=["recall_actual_300_events", "precision_action_taken"], kind="bar", figsize=(7, 4))
    plt.title("Autumn vs non-Autumn performance")
    plt.tight_layout()
    plt.savefig(plot_dir / "autumn_vs_non_autumn_performance.png", dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 11: decision-grade Gridwise price intelligence layer.")
    parser.add_argument("--evt-file", default="Experiments/Experiment10_EVT/evt_test_predictions_2025_h24.csv")
    parser.add_argument("--base-file", default="Experiments/Experiment 9C/outputs_exp9c_autumn_calibration/calibrated_predictions_exp9c.csv")
    parser.add_argument("--risk-file", default="Experiments/Experiment 9A/outputs_exp9a_risk_model/risk_predictions.csv")
    parser.add_argument("--selected-thresholds", default="Experiments/Experiment 9A/outputs_exp9a_risk_model/selected_thresholds.json")
    parser.add_argument("--output-dir", default="Experiments/Experiment11_DecisionLayer")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_threshold = load_selected_threshold(Path(args.selected_thresholds))
    df = build_dataset(Path(args.evt_file), Path(args.base_file), Path(args.risk_file), selected_threshold)
    dataset_cols = [
        "target_timestamp",
        "node",
        "horizon",
        "trading_period",
        "actual_price",
        "p50_prediction",
        "p10_prediction",
        "p90_prediction",
        "p10_calibrated_final",
        "p90_calibrated_final",
        "probability_price_gt_p95",
        "probability_price_gt_300",
        "original_risk_label",
        "evt_active_flag",
        "expected_tail_price_if_extreme",
        "tail_p90_price_if_extreme",
        "tail_p95_price_if_extreme",
        "actual_extreme_p95_flag",
        "actual_extreme_300_flag",
        "actual_above_evt_threshold_flag",
        "season",
        "is_autumn",
        "p50_error",
        "abs_p50_error",
        "calibrated_interval_width",
        "p90_above_300_flag",
        "evt_tail_p90_above_300_flag",
        "evt_tail_p95_above_350_flag",
        "risk_prob_above_threshold_flag",
        "risk_trigger",
        "uncertainty_trigger",
        "evt_trigger",
        "any_warning_flag",
        "strong_warning_flag",
        "all_signals_warning_flag",
        "rule_decision_label",
        "decision_score",
        "score_decision_label",
    ]
    df[dataset_cols].to_csv(output_dir / "decision_layer_dataset_2025_h24.csv", index=False)

    optimisation, best_thresholds = threshold_optimisation(df)
    optimisation.to_csv(output_dir / "threshold_optimisation_results.csv", index=False)
    best_thresholds.to_csv(output_dir / "threshold_optimisation_best_by_scenario.csv", index=False)

    rule_perf = label_performance(df, "rule_decision_label")
    score_perf = label_performance(df, "score_decision_label")
    selected_label_col = "rule_decision_label"
    if score_perf["gt300"]["recall"] >= rule_perf["gt300"]["recall"] and score_perf["gt300"]["precision"] > rule_perf["gt300"]["precision"]:
        selected_label_col = "score_decision_label"
    sim = simulate_policy(df, selected_label_col)
    sim.to_csv(output_dir / "decision_simulation_2025_h24.csv", index=False)
    summary_frames = [
        simulation_summary(sim),
        simulation_summary(sim, ["node"]),
        simulation_summary(sim.assign(month=sim["target_timestamp"].dt.month), ["month"]),
        simulation_summary(sim, ["season"]),
        simulation_summary(sim, ["is_autumn"]),
        simulation_summary(sim, ["decision_label_used"]),
    ]
    sim_summary = pd.concat(summary_frames, ignore_index=True, sort=False)
    sim_summary.to_csv(output_dir / "decision_simulation_summary.csv", index=False)

    make_plots(output_dir, df, sim)

    overall = sim_summary[sim_summary["group_type"].eq("overall")].iloc[0].to_dict()
    autumn_rows = sim_summary[(sim_summary["group_type"].eq("is_autumn")) & (sim_summary["is_autumn"].eq(1))]
    autumn_perf = autumn_rows.iloc[0].to_dict() if not autumn_rows.empty else {}
    summary = {
        "source_files": {
            "evt_file": args.evt_file,
            "base_file": args.base_file,
            "risk_file": args.risk_file,
            "selected_thresholds": args.selected_thresholds,
        },
        "horizon": 24,
        "selected_risk_threshold": selected_threshold,
        "operational_high_price_threshold": 300,
        "best_threshold_combinations": best_thresholds.to_dict(orient="records"),
        "recommended_default_decision_rule": "Rule-based: LOW/WATCH/HIGH/EXTREME by count of risk, uncertainty, and EVT triggers.",
        "rule_based_performance": rule_perf,
        "score_based_performance": score_perf,
        "selected_simulation_label": selected_label_col,
        "rule_or_score_better": selected_label_col,
        "overall_simulation": overall,
        "autumn_performance": autumn_perf,
        "operational_recommendation": "Pilot-grade for decision support and manual review, not yet autonomous dispatch. Use HIGH/EXTREME for operational action and WATCH for monitoring.",
        "what_to_improve_next": [
            "Reduce false actions by tuning thresholds on a business-cost objective.",
            "Improve Autumn calibration and high-price feature signal.",
            "Replace static EVT trigger with a calibrated EVT severity score if more tail data becomes available.",
        ],
    }
    (output_dir / "experiment11_decision_layer_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print("\nRecommended decision rule")
    print(summary["recommended_default_decision_rule"])
    print("\nExpected operational trade-off")
    print(json.dumps({k: overall[k] for k in ["total_avoided_cost_net", "number_action_periods", "number_false_action_periods", "number_missed_event_periods", "recall_actual_300_events", "precision_action_taken"]}, indent=2))
    print("\nWhether this is pilot-grade")
    print(summary["operational_recommendation"])
    print("\nWhat should be improved next")
    print("\n".join(f"- {item}" for item in summary["what_to_improve_next"]))


if __name__ == "__main__":
    main()
