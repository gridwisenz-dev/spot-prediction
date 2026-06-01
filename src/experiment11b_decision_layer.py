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


RISK_THRESHOLD_DEFAULT = 0.35
RISK_ORDER = {"LOW": 0, "WATCH": 1, "HIGH": 2, "EXTREME": 3}


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file missing: {path}")


def selected_threshold(path: Path) -> float:
    if not path.exists():
        return RISK_THRESHOLD_DEFAULT
    try:
        return float(json.loads(path.read_text(encoding="utf-8"))["p95"]["threshold"])
    except Exception:
        return RISK_THRESHOLD_DEFAULT


def infer_residual_evt_columns(df: pd.DataFrame) -> dict[str, str]:
    mapping = {}
    for q in ["50", "75", "90", "95"]:
        candidates = [f"evt_tail_p{q}_residual", f"residual_evt_tail_p{q}", f"tail_p{q}_residual"]
        found = next((c for c in candidates if c in df.columns), None)
        if found is None:
            raise ValueError(f"Could not find residual EVT p{q} column. Tried {candidates}")
        mapping[f"residual_evt_tail_p{q}"] = found
    return mapping


def load_dataset(base_path: Path, risk_path: Path, evt12_path: Path, exp11_path: Path | None, threshold: float) -> tuple[pd.DataFrame, dict]:
    for path in [base_path, risk_path, evt12_path]:
        require(path)
    base = pd.read_csv(base_path, parse_dates=["forecast_origin", "target_timestamp"])
    risk = pd.read_csv(risk_path, parse_dates=["forecast_origin", "target_timestamp"])
    evt = pd.read_csv(evt12_path, parse_dates=["target_timestamp"])
    evt_horizon_inferred = False
    if "horizon" not in evt.columns and "h24" in evt12_path.name.lower():
        evt["horizon"] = 24
        evt_horizon_inferred = True
    for name, df in [("9C", base), ("9A", risk), ("12", evt)]:
        if "horizon" not in df.columns or not df["horizon"].eq(24).any():
            raise ValueError(f"Experiment {name} input has no horizon == 24 rows. No fallback allowed.")
    base = base[base["horizon"].eq(24) & base.get("split", "test").eq("test")].copy()
    risk = risk[risk["horizon"].eq(24) & risk.get("split", "test").eq("test")].copy()
    evt = evt[evt["target_timestamp"].dt.year.eq(2025)].copy()
    if "target_price" in base.columns:
        base = base.rename(columns={"target_price": "actual_price"})
    if "p10_calibrated_final" not in base.columns:
        base["p10_calibrated_final"] = base.get("p10_calibrated", base.get("p10_conformal"))
    if "p90_calibrated_final" not in base.columns:
        base["p90_calibrated_final"] = base.get("p90_calibrated", base.get("p90_conformal"))
    if "is_autumn" not in base.columns:
        base["is_autumn"] = base["season"].eq("Autumn").astype(int)

    residual_map = infer_residual_evt_columns(evt)
    evt_keep = ["target_timestamp", "node"] + list(residual_map.values())
    evt = evt[evt_keep].rename(columns={v: k for k, v in residual_map.items()})
    risk_keep = ["node", "forecast_origin", "target_timestamp", "horizon", "probability_price_gt_p95", "probability_price_gt_300", "risk_label", "actual_extreme_p95_flag", "actual_extreme_300_flag"]
    df = base.merge(risk[risk_keep], on=["node", "forecast_origin", "target_timestamp", "horizon"], how="inner")
    df = df.merge(evt, on=["node", "target_timestamp"], how="inner")
    if df.empty:
        raise ValueError("No joined rows for Experiment 11B")
    df = df[df["target_timestamp"].dt.year.eq(2025)].copy()
    df = df.rename(columns={"risk_label": "original_risk_label"})

    if exp11_path and exp11_path.exists():
        exp11 = pd.read_csv(exp11_path, parse_dates=["target_timestamp"])
        exp11 = exp11[exp11["horizon"].eq(24)][["node", "target_timestamp", "rule_decision_label"]].rename(columns={"rule_decision_label": "decision_label_11"})
        df = df.merge(exp11, on=["node", "target_timestamp"], how="left")
        df["action_flag_11"] = df["decision_label_11"].isin(["HIGH", "EXTREME"]).astype(int)
    else:
        df["decision_label_11"] = np.nan
        df["action_flag_11"] = np.nan

    df["p50_error"] = df["actual_price"] - df["p50_prediction"]
    df["abs_p50_error"] = df["p50_error"].abs()
    df["interval_width"] = df["p90_calibrated_final"] - df["p10_calibrated_final"]
    df["risk_trigger"] = df["probability_price_gt_p95"] >= threshold
    df["uncertainty_trigger"] = df["p90_calibrated_final"] >= 300
    df["primary_warning_flag"] = df["risk_trigger"] | df["uncertainty_trigger"]
    for q in ["75", "90", "95"]:
        df[f"evt_adjusted_price_p{q}"] = df["p50_prediction"] + df[f"residual_evt_tail_p{q}"]
    df["evt_delta_p90"] = df["evt_adjusted_price_p90"] - df["p50_prediction"]
    df["evt_severity_band"] = pd.cut(
        df["evt_adjusted_price_p90"],
        bins=[-np.inf, 300, 400, 600, np.inf],
        labels=["MANAGEABLE", "HIGH", "SEVERE", "EXTREME"],
        right=False,
    ).astype(str)
    df["decision_label_11b"] = decision_labels(df)
    df["action_flag_11b"] = df["decision_label_11b"].isin(["HIGH", "EXTREME"]).astype(int)
    df["monitor_flag_11b"] = df["decision_label_11b"].eq("WATCH").astype(int)
    mappings = {"residual_evt_columns": residual_map, "risk_threshold": threshold, "evt_horizon_inferred_from_filename": evt_horizon_inferred}
    return df, mappings


def decision_labels(df: pd.DataFrame) -> pd.Series:
    trigger_count = df[["risk_trigger", "uncertainty_trigger"]].sum(axis=1)
    labels = pd.Series("LOW", index=df.index)
    primary = df["primary_warning_flag"]
    manageable_high = df["evt_severity_band"].isin(["MANAGEABLE", "HIGH"])
    labels.loc[primary & trigger_count.eq(1) & manageable_high] = "WATCH"
    labels.loc[primary & (trigger_count.eq(2) | df["evt_severity_band"].eq("SEVERE"))] = "HIGH"
    labels.loc[primary & df["evt_severity_band"].eq("EXTREME")] = "EXTREME"
    return labels


def metrics(df: pd.DataFrame, action: pd.Series, actual_col: str, rule_name: str) -> dict:
    actual = df[actual_col].astype(int)
    action = action.astype(int)
    tp = int(((actual == 1) & (action == 1)).sum())
    fp = int(((actual == 0) & (action == 1)).sum())
    fn = int(((actual == 1) & (action == 0)).sum())
    tn = int(((actual == 0) & (action == 0)).sum())
    return {
        "rule": rule_name,
        "target": actual_col,
        "recall": tp / max(1, tp + fn),
        "precision": tp / max(1, tp + fp),
        "false_positive_rate": fp / max(1, fp + tn),
        "false_negative_rate": fn / max(1, tp + fn),
        "action_periods": int(action.sum()),
        "false_action_periods": fp,
        "missed_event_periods": fn,
        "avg_actual_price_when_action": float(df.loc[action.eq(1), "actual_price"].mean()) if action.sum() else np.nan,
        "avg_actual_price_when_no_action": float(df.loc[action.eq(0), "actual_price"].mean()) if action.eq(0).sum() else np.nan,
    }


def compare_rules(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    rules = {
        "experiment11": df["action_flag_11"].fillna(0).astype(int),
        "experiment11b": df["action_flag_11b"],
        "risk_only": (df["probability_price_gt_p95"] >= threshold).astype(int),
        "uncertainty_only": (df["p90_calibrated_final"] >= 300).astype(int),
        "residual_evt_only_info": (df["evt_adjusted_price_p90"] >= 300).astype(int),
    }
    rows = []
    for name, action in rules.items():
        for target in ["actual_extreme_300_flag", "actual_extreme_p95_flag"]:
            rows.append(metrics(df, action, target, name))
    return pd.DataFrame(rows)


def shift_fraction(label: str) -> float:
    return 0.05 if label == "HIGH" else 0.10 if label == "EXTREME" else 0.0


def simulate(df: pd.DataFrame, label_col: str = "decision_label_11b") -> pd.DataFrame:
    out = df.copy()
    out["shifted_load_mw"] = out[label_col].map(shift_fraction)
    out["baseline_cost"] = out["actual_price"] * 0.5
    out["avoided_cost_gross"] = out["actual_price"] * out["shifted_load_mw"] * 0.5
    out["false_alarm_penalty"] = np.where((out["shifted_load_mw"] > 0) & (out["actual_extreme_300_flag"] == 0), 25 * out["shifted_load_mw"] * 0.5, 0.0)
    out["avoided_cost_net"] = out["avoided_cost_gross"] - out["false_alarm_penalty"]
    out["action_taken_flag"] = (out["shifted_load_mw"] > 0).astype(int)
    out["correct_action_flag"] = ((out["action_taken_flag"] == 1) & (out["actual_extreme_300_flag"] == 1)).astype(int)
    out["missed_event_flag"] = ((out["action_taken_flag"] == 0) & (out["actual_extreme_300_flag"] == 1)).astype(int)
    out["false_action_flag"] = ((out["action_taken_flag"] == 1) & (out["actual_extreme_300_flag"] == 0)).astype(int)
    return out


def sim_summary(sim: pd.DataFrame) -> dict:
    tp = int(sim["correct_action_flag"].sum())
    fp = int(sim["false_action_flag"].sum())
    fn = int(sim["missed_event_flag"].sum())
    return {
        "total_baseline_cost": float(sim["baseline_cost"].sum()),
        "total_avoided_cost_gross": float(sim["avoided_cost_gross"].sum()),
        "total_false_alarm_penalty": float(sim["false_alarm_penalty"].sum()),
        "total_avoided_cost_net": float(sim["avoided_cost_net"].sum()),
        "avoided_cost_pct_of_baseline": float(sim["avoided_cost_net"].sum() / sim["baseline_cost"].sum() * 100),
        "action_periods": int(sim["action_taken_flag"].sum()),
        "monitor_periods": int(sim["monitor_flag_11b"].sum()) if "monitor_flag_11b" in sim else np.nan,
        "correct_action_periods": tp,
        "false_action_periods": fp,
        "missed_event_periods": fn,
        "recall_actual_300_events": tp / max(1, tp + fn),
        "precision_action_taken": tp / max(1, tp + fp),
        "avg_actual_price_when_action_taken": float(sim.loc[sim["action_taken_flag"].eq(1), "actual_price"].mean()) if sim["action_taken_flag"].sum() else np.nan,
        "avg_actual_price_when_no_action": float(sim.loc[sim["action_taken_flag"].eq(0), "actual_price"].mean()) if sim["action_taken_flag"].eq(0).sum() else np.nan,
    }


def threshold_sensitivity(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for risk_t, unc_t, high_b, severe_b, extreme_b in product([0.25, 0.30, 0.35, 0.40, 0.45], [250, 300, 350], [300, 350], [400, 450, 500], [600, 700]):
        tmp = df.copy()
        tmp["risk_trigger"] = tmp["probability_price_gt_p95"] >= risk_t
        tmp["uncertainty_trigger"] = tmp["p90_calibrated_final"] >= unc_t
        tmp["primary_warning_flag"] = tmp["risk_trigger"] | tmp["uncertainty_trigger"]
        tmp["evt_severity_band"] = pd.cut(tmp["evt_adjusted_price_p90"], [-np.inf, high_b, severe_b, extreme_b, np.inf], labels=["MANAGEABLE", "HIGH", "SEVERE", "EXTREME"], right=False).astype(str)
        tmp["decision_label_11b"] = decision_labels(tmp)
        sim = simulate(tmp)
        summ = sim_summary(sim)
        m = metrics(tmp, sim["action_taken_flag"], "actual_extreme_300_flag", "11b_threshold")
        row = {"risk_threshold": risk_t, "uncertainty_threshold": unc_t, "evt_high_boundary": high_b, "evt_severe_boundary": severe_b, "evt_extreme_boundary": extreme_b, **m, **summ}
        rows.append(row)
    res = pd.DataFrame(rows)
    best = pd.DataFrame([
        {"scenario": "high_recall", **res.sort_values(["recall", "precision"], ascending=[False, False]).iloc[0].to_dict()},
        {"scenario": "balanced", **res.assign(score=res["recall"] * res["precision"]).sort_values(["score", "total_avoided_cost_net"], ascending=False).iloc[0].drop(labels=["score"]).to_dict()},
        {"scenario": "alarm_fatigue", **res.sort_values(["false_action_periods", "missed_event_periods", "total_avoided_cost_net"], ascending=[True, True, False]).iloc[0].to_dict()},
    ])
    return res, best


def make_plots(outdir: Path, df: pd.DataFrame, sim: pd.DataFrame, comparison: pd.DataFrame) -> None:
    p = outdir / "diagnostic_plots"
    p.mkdir(parents=True, exist_ok=True)
    df.boxplot(column="actual_price", by="decision_label_11b", figsize=(8, 5)); plt.suptitle(""); plt.tight_layout(); plt.savefig(p / "actual_price_by_decision_label_11b.png", dpi=150); plt.close()
    df.boxplot(column="actual_price", by="evt_severity_band", figsize=(8, 5)); plt.suptitle(""); plt.tight_layout(); plt.savefig(p / "evt_severity_band_vs_actual_price.png", dpi=150); plt.close()
    cm = confusion_matrix(sim["actual_extreme_300_flag"], sim["action_taken_flag"], labels=[0, 1])
    plt.figure(figsize=(5, 4)); plt.imshow(cm, cmap="Blues"); plt.xticks([0,1],["No action","Action"]); plt.yticks([0,1],["No >300",">300"])
    for i in range(2):
        for j in range(2): plt.text(j, i, str(cm[i,j]), ha="center", va="center")
    plt.tight_layout(); plt.savefig(p / "confusion_action_vs_actual_300.png", dpi=150); plt.close()
    monthly = sim.assign(month=sim["target_timestamp"].dt.to_period("M").astype(str)).groupby("month").agg(actions=("action_taken_flag","sum"), actual_300=("actual_extreme_300_flag","sum"), false_actions=("false_action_flag","sum"), missed=("missed_event_flag","sum"))
    monthly[["actions","actual_300"]].plot(kind="bar", figsize=(10,4)); plt.tight_layout(); plt.savefig(p / "monthly_action_periods_vs_actual_300.png", dpi=150); plt.close()
    monthly["false_actions"].plot(kind="bar", figsize=(10,4)); plt.tight_layout(); plt.savefig(p / "monthly_false_actions.png", dpi=150); plt.close()
    monthly["missed"].plot(kind="bar", figsize=(10,4)); plt.tight_layout(); plt.savefig(p / "monthly_missed_events.png", dpi=150); plt.close()
    comp = comparison[comparison["target"].eq("actual_extreme_300_flag") & comparison["rule"].isin(["experiment11","experiment11b"])].set_index("rule")[["recall","precision"]]
    comp.plot(kind="bar", figsize=(7,4)); plt.tight_layout(); plt.savefig(p / "experiment11_vs_11b_precision_recall.png", dpi=150); plt.close()
    aut = pd.DataFrame([{"is_autumn": k, **metrics(g, g["action_flag_11b"], "actual_extreme_300_flag", "11b")} for k, g in df.groupby("is_autumn")])
    aut.plot(x="is_autumn", y=["recall","precision"], kind="bar", figsize=(7,4)); plt.tight_layout(); plt.savefig(p / "autumn_vs_non_autumn_decision_performance.png", dpi=150); plt.close()
    high_days = df[df["actual_extreme_300_flag"].eq(1)].assign(date=df["target_timestamp"].dt.date).groupby("date").size().sort_values(ascending=False).head(3).index
    for d in high_days:
        g = df[df["target_timestamp"].dt.date.eq(d)].sort_values(["node","target_timestamp"])
        plt.figure(figsize=(10,4)); plt.plot(g["target_timestamp"], g["actual_price"], ".", label="actual"); plt.title(f"Representative high-risk day {d}"); plt.tight_layout(); plt.savefig(p / f"price_curve_{d}.png", dpi=150); plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 11B decision layer with residual EVT severity.")
    parser.add_argument("--base-file", default="Experiments/Experiment 9C/outputs_exp9c_autumn_calibration/calibrated_predictions_exp9c.csv")
    parser.add_argument("--risk-file", default="Experiments/Experiment 9A/outputs_exp9a_risk_model/risk_predictions.csv")
    parser.add_argument("--evt12-file", default="Experiments/Experiment12_EVT/evt12_predictions_2025_h24.csv")
    parser.add_argument("--exp11-file", default="Experiments/Experiment11_DecisionLayer/decision_layer_dataset_2025_h24.csv")
    parser.add_argument("--selected-thresholds", default="Experiments/Experiment 9A/outputs_exp9a_risk_model/selected_thresholds.json")
    parser.add_argument("--output-dir", default="Experiments/Experiment11B_DecisionLayer_EVTSeverity")
    args = parser.parse_args()
    outdir = Path(args.output_dir); outdir.mkdir(parents=True, exist_ok=True)
    threshold = selected_threshold(Path(args.selected_thresholds))
    df, mappings = load_dataset(Path(args.base_file), Path(args.risk_file), Path(args.evt12_file), Path(args.exp11_file), threshold)
    cols = ["target_timestamp","node","horizon","actual_price","p50_prediction","p10_calibrated_final","p90_calibrated_final","probability_price_gt_p95","probability_price_gt_300","original_risk_label","actual_extreme_p95_flag","actual_extreme_300_flag","season","is_autumn","residual_evt_tail_p50","residual_evt_tail_p75","residual_evt_tail_p90","residual_evt_tail_p95","p50_error","abs_p50_error","interval_width","risk_trigger","uncertainty_trigger","primary_warning_flag","evt_adjusted_price_p75","evt_adjusted_price_p90","evt_adjusted_price_p95","evt_delta_p90","evt_severity_band","decision_label_11b","action_flag_11b","monitor_flag_11b","decision_label_11","action_flag_11"]
    df[cols].to_csv(outdir / "decision_layer_11b_dataset_2025_h24.csv", index=False)
    comparison = compare_rules(df, threshold); comparison.to_csv(outdir / "decision_layer_11b_comparison_summary.csv", index=False)
    sim = simulate(df); sim.to_csv(outdir / "decision_simulation_11b_2025_h24.csv", index=False)
    summ = sim_summary(sim)
    exp11_sim_path = Path("Experiments/Experiment11_DecisionLayer/decision_simulation_summary.csv")
    if exp11_sim_path.exists():
        exp11 = pd.read_csv(exp11_sim_path)
        exp11_overall = exp11[exp11["group_type"].eq("overall")].iloc[0].to_dict()
        summ.update({
            "difference_net_avoided_cost_vs_exp11": summ["total_avoided_cost_net"] - exp11_overall["total_avoided_cost_net"],
            "reduction_false_action_periods_vs_exp11": exp11_overall["number_false_action_periods"] - summ["false_action_periods"],
            "change_recall_vs_exp11": summ["recall_actual_300_events"] - exp11_overall["recall_actual_300_events"],
            "change_precision_vs_exp11": summ["precision_action_taken"] - exp11_overall["precision_action_taken"],
        })
    pd.DataFrame([summ]).to_csv(outdir / "decision_simulation_11b_summary.csv", index=False)
    sens, best = threshold_sensitivity(df); sens.to_csv(outdir / "decision_11b_threshold_sensitivity.csv", index=False); best.to_csv(outdir / "decision_11b_best_thresholds.csv", index=False)
    make_plots(outdir, df, sim, comparison)
    exp11_row = comparison[(comparison["rule"].eq("experiment11")) & (comparison["target"].eq("actual_extreme_300_flag"))].iloc[0].to_dict()
    exp11b_row = comparison[(comparison["rule"].eq("experiment11b")) & (comparison["target"].eq("actual_extreme_300_flag"))].iloc[0].to_dict()
    autumn = metrics(df[df["is_autumn"].eq(1)], df.loc[df["is_autumn"].eq(1), "action_flag_11b"], "actual_extreme_300_flag", "11b_autumn")
    summary = {
        "source_files": vars(args),
        "column_mappings": mappings,
        "reduced_false_actions_vs_experiment11": bool(exp11b_row["false_action_periods"] < exp11_row["false_action_periods"]),
        "recall_remained_acceptable": bool(exp11b_row["recall"] >= 0.90),
        "precision_improved": bool(exp11b_row["precision"] > exp11_row["precision"]),
        "net_avoided_cost_comparison": summ,
        "best_threshold_settings": best.to_dict(orient="records"),
        "autumn_performance": autumn,
        "recommended_operational_rule": "Use risk and calibrated uncertainty as triggers; use residual EVT only to escalate severity after a primary warning exists.",
        "should_replace_experiment11": bool(exp11b_row["precision"] > exp11_row["precision"] and summ.get("total_avoided_cost_net", 0) > 0),
    }
    (outdir / "experiment11b_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("\nRecommended rule")
    print(summary["recommended_operational_rule"])
    print("\nTrade-off versus Experiment 11")
    print(json.dumps({k: summary[k] for k in ["reduced_false_actions_vs_experiment11", "precision_improved", "recall_remained_acceptable"]}, indent=2))
    print("\nOperational interpretation")
    print("EVT is now a severity escalator, not a standalone warning trigger.")
    print("\nWhether pilot-grade")
    print("Pilot-grade for manual decision support if the false-action burden is acceptable.")
    print("\nNext improvement needed")
    print("Tune thresholds using customer-specific load flexibility and actual action costs.")


if __name__ == "__main__":
    main()
