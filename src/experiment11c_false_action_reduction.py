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


SCENARIOS = {
    "conservative": {"missed_event_cost": 10, "false_action_cost": 1},
    "balanced": {"missed_event_cost": 5, "false_action_cost": 1},
    "alarm_fatigue": {"missed_event_cost": 5, "false_action_cost": 2},
}


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file missing: {path}")


def load_dataset(path: Path) -> pd.DataFrame:
    require(path)
    df = pd.read_csv(path, parse_dates=["target_timestamp"])
    required = {
        "target_timestamp", "node", "actual_price", "p50_prediction", "p90_calibrated_final",
        "probability_price_gt_p95", "decision_label_11b", "evt_severity_band",
        "actual_extreme_300_flag", "actual_extreme_p95_flag", "season", "is_autumn",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"11B dataset missing required columns: {sorted(missing)}")
    if "horizon" not in df.columns:
        raise ValueError("11B dataset must include horizon to confirm horizon == 24")
    if not df["horizon"].eq(24).all():
        raise ValueError("Experiment 11C requires horizon == 24 only")
    if "action_flag_11b" not in df.columns:
        df["action_flag_11b"] = df["decision_label_11b"].isin(["HIGH", "EXTREME"]).astype(int)
    for q in ["75", "90", "95"]:
        col = f"evt_adjusted_price_p{q}"
        residual = f"residual_evt_tail_p{q}"
        if col not in df.columns:
            if residual not in df.columns:
                raise ValueError(f"Missing both {col} and {residual}")
            df[col] = df["p50_prediction"] + df[residual]
    df["baseline_action_flag"] = df["action_flag_11b"].astype(int)
    df["baseline_false_action_flag"] = ((df["baseline_action_flag"] == 1) & (df["actual_extreme_300_flag"] == 0)).astype(int)
    df["baseline_correct_action_flag"] = ((df["baseline_action_flag"] == 1) & (df["actual_extreme_300_flag"] == 1)).astype(int)
    df["baseline_missed_event_flag"] = ((df["baseline_action_flag"] == 0) & (df["actual_extreme_300_flag"] == 1)).astype(int)
    df["weak_risk_band_flag"] = df["probability_price_gt_p95"].between(0.35, 0.45, inclusive="left").astype(int)
    df["strong_risk_flag"] = (df["probability_price_gt_p95"] >= 0.45).astype(int)
    df["very_strong_risk_flag"] = (df["probability_price_gt_p95"] >= 0.55).astype(int)
    df["weak_uncertainty_flag"] = df["p90_calibrated_final"].between(300, 320, inclusive="left").astype(int)
    df["strong_uncertainty_flag"] = (df["p90_calibrated_final"] >= 320).astype(int)
    df["very_strong_uncertainty_flag"] = (df["p90_calibrated_final"] >= 350).astype(int)
    df["meaningful_evt_severity_flag"] = (df["evt_adjusted_price_p75"] >= 300).astype(int)
    df["strong_evt_severity_flag"] = (df["evt_adjusted_price_p90"] >= 350).astype(int)
    df["weak_action_candidate_flag"] = (
        (df["baseline_action_flag"] == 1)
        & (df["probability_price_gt_p95"] < 0.45)
        & (df["p90_calibrated_final"] < 320)
        & (df["evt_adjusted_price_p75"] < 300)
    ).astype(int)
    return df


def metrics(df: pd.DataFrame, action: pd.Series, name: str, target_col: str = "actual_extreme_300_flag") -> dict:
    actual = df[target_col].astype(int)
    action = action.astype(int)
    tp = int(((actual == 1) & (action == 1)).sum())
    fp = int(((actual == 0) & (action == 1)).sum())
    fn = int(((actual == 1) & (action == 0)).sum())
    base_fp = int(df["baseline_false_action_flag"].sum())
    base_actions = int(df["baseline_action_flag"].sum())
    base_recall = int(df["baseline_correct_action_flag"].sum()) / max(1, int(df["actual_extreme_300_flag"].sum()))
    base_precision = int(df["baseline_correct_action_flag"].sum()) / max(1, base_actions)
    downgraded = (df["baseline_action_flag"] == 1) & (action == 0)
    return {
        "rule": name,
        "target": target_col,
        "action_periods": int(action.sum()),
        "correct_action_periods": tp,
        "false_action_periods": fp,
        "missed_event_periods": fn,
        "recall_actual_300": tp / max(1, int(actual.sum())),
        "precision_actual_300": tp / max(1, int(action.sum())),
        "false_action_reduction_vs_baseline": base_fp - fp,
        "false_action_reduction_pct_vs_baseline": (base_fp - fp) / max(1, base_fp) * 100,
        "action_reduction_pct_vs_baseline": (base_actions - int(action.sum())) / max(1, base_actions) * 100,
        "recall_loss_vs_baseline": base_recall - (tp / max(1, int(actual.sum()))),
        "precision_gain_vs_baseline": (tp / max(1, int(action.sum()))) - base_precision,
        "avg_actual_price_when_action": float(df.loc[action.eq(1), "actual_price"].mean()) if action.sum() else np.nan,
        "avg_actual_price_when_downgraded": float(df.loc[downgraded, "actual_price"].mean()) if downgraded.any() else np.nan,
        "downgraded_rows": int(downgraded.sum()),
        "downgraded_false_actions": int((downgraded & (df["actual_extreme_300_flag"] == 0)).sum()),
        "downgraded_true_events": int((downgraded & (df["actual_extreme_300_flag"] == 1)).sum()),
    }


def named_actions(df: pd.DataFrame) -> dict[str, pd.Series]:
    base = df["baseline_action_flag"].eq(1)
    risk = df["probability_price_gt_p95"]
    p90 = df["p90_calibrated_final"]
    evt75 = df["evt_adjusted_price_p75"]
    evt90 = df["evt_adjusted_price_p90"]
    return {
        "A_baseline_11B": base.astype(int),
        "B_strong_risk_or_evt_confirmation": (base & ((risk >= 0.45) | ((risk >= 0.35) & (evt75 >= 300)))).astype(int),
        "C_strong_risk_or_uncertainty_confirmation": (base & ((risk >= 0.45) | ((risk >= 0.35) & (p90 >= 320)))).astype(int),
        "D_balanced_filter": (base & ((risk >= 0.45) | ((risk >= 0.35) & (evt75 >= 300)) | ((risk >= 0.35) & (p90 >= 320)))).astype(int),
        "E_stricter_filter": (base & ((risk >= 0.50) | ((risk >= 0.40) & (evt75 >= 300) & (p90 >= 320)))).astype(int),
        "F_high_recall_safeguard": (base & ((risk >= 0.45) | (p90 >= 350) | (evt90 >= 400))).astype(int),
        # Extra 11C candidate: downgrade only borderline-risk actions where the calibrated upper band is also only marginal.
        "G_precision_guardrail": (base & ~((risk < 0.55) & (p90 < 325))).astype(int),
    }


def shift_fraction(row: pd.Series) -> float:
    if row["action"] == 0:
        return 0.0
    band = str(row.get("evt_severity_band", "HIGH"))
    if band == "EXTREME":
        return 0.10
    if band == "SEVERE":
        return 0.075
    return 0.05


def simulate(df: pd.DataFrame, action: pd.Series, rule: str) -> tuple[pd.DataFrame, dict]:
    out = df.copy()
    out["rule"] = rule
    out["action"] = action.astype(int)
    out["shifted_load_mw"] = out.apply(shift_fraction, axis=1)
    out["baseline_cost"] = out["actual_price"] * 0.5
    out["avoided_cost_gross"] = out["actual_price"] * out["shifted_load_mw"] * 0.5
    out["false_alarm_penalty"] = np.where((out["action"] == 1) & (out["actual_extreme_300_flag"] == 0), 25 * out["shifted_load_mw"] * 0.5, 0.0)
    out["avoided_cost_net"] = out["avoided_cost_gross"] - out["false_alarm_penalty"]
    m = metrics(df, action, rule)
    summary = {
        "rule": rule,
        "total_baseline_cost": float(out["baseline_cost"].sum()),
        "total_avoided_cost_gross": float(out["avoided_cost_gross"].sum()),
        "total_false_alarm_penalty": float(out["false_alarm_penalty"].sum()),
        "total_avoided_cost_net": float(out["avoided_cost_net"].sum()),
        "avoided_cost_pct_of_baseline": float(out["avoided_cost_net"].sum() / out["baseline_cost"].sum() * 100),
        "net_avoided_cost_change_vs_11b": np.nan,
        "avg_actual_price_when_action_taken": float(out.loc[out["action"] == 1, "actual_price"].mean()) if out["action"].sum() else np.nan,
        "avg_actual_price_when_downgraded": m["avg_actual_price_when_downgraded"],
        "number_downgraded_rows": m["downgraded_rows"],
        **{k: m[k] for k in ["action_periods", "false_action_periods", "missed_event_periods", "recall_actual_300", "precision_actual_300", "false_action_reduction_pct_vs_baseline"]},
    }
    return out, summary


def grid_search(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    base = df["baseline_action_flag"].eq(1)
    for strong, moderate, p90_t, evt75_t, evt90_t in product([0.40,0.45,0.50,0.55], [0.30,0.35,0.40], [300,320,350,375], [275,300,325,350], [350,400,450]):
        action = base & (
            (df["probability_price_gt_p95"] >= strong)
            | ((df["probability_price_gt_p95"] >= moderate) & (df["p90_calibrated_final"] >= p90_t))
            | ((df["probability_price_gt_p95"] >= moderate) & (df["evt_adjusted_price_p75"] >= evt75_t))
            | (df["evt_adjusted_price_p90"] >= evt90_t)
        )
        _, sim_s = simulate(df, action.astype(int), "grid")
        m = metrics(df, action.astype(int), "grid")
        row = {"strong_risk_threshold": strong, "moderate_risk_threshold": moderate, "p90_threshold": p90_t, "evt_p75_threshold": evt75_t, "evt_p90_threshold": evt90_t, **m, **sim_s}
        for scenario, costs in SCENARIOS.items():
            row[f"weighted_error_cost_{scenario}"] = m["missed_event_periods"] * costs["missed_event_cost"] + m["false_action_periods"] * costs["false_action_cost"]
        rows.append(row)
    res = pd.DataFrame(rows)
    best_rows = []
    for scenario in SCENARIOS:
        col = f"weighted_error_cost_{scenario}"
        best_rows.append({"scenario": scenario, "selection": "min_weighted_error_cost", **res.sort_values(col).iloc[0].to_dict()})
        eligible96 = res[res["recall_actual_300"] >= 0.96]
        if not eligible96.empty:
            best_rows.append({"scenario": scenario, "selection": "best_with_recall_ge_0.96", **eligible96.sort_values([col, "precision_actual_300"]).iloc[0].to_dict()})
        eligible97 = res[res["recall_actual_300"] >= 0.97]
        if not eligible97.empty:
            best_rows.append({"scenario": scenario, "selection": "best_with_recall_ge_0.97", **eligible97.sort_values([col, "precision_actual_300"]).iloc[0].to_dict()})
        best_rows.append({"scenario": scenario, "selection": "max_net_avoided_cost", **res.sort_values("total_avoided_cost_net", ascending=False).iloc[0].to_dict()})
    return res, pd.DataFrame(best_rows)


def removed_analysis(df: pd.DataFrame, actions: dict[str, pd.Series]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, breakdowns = [], []
    for rule, action in actions.items():
        downgraded = (df["baseline_action_flag"] == 1) & (action == 0)
        kept = (action == 1)
        d = df[downgraded]
        rows.append({
            "rule": rule,
            "rows_downgraded_from_action_to_watch": int(downgraded.sum()),
            "downgraded_false_actions": int((downgraded & (df["actual_extreme_300_flag"] == 0)).sum()),
            "downgraded_true_events": int((downgraded & (df["actual_extreme_300_flag"] == 1)).sum()),
            "percent_downgraded_that_were_false": float((d["actual_extreme_300_flag"].eq(0)).mean() * 100) if len(d) else np.nan,
            "avg_probability_price_gt_p95_downgraded": float(d["probability_price_gt_p95"].mean()) if len(d) else np.nan,
            "avg_p90_calibrated_downgraded": float(d["p90_calibrated_final"].mean()) if len(d) else np.nan,
            "avg_evt_adjusted_price_p75_downgraded": float(d["evt_adjusted_price_p75"].mean()) if len(d) else np.nan,
            "avg_actual_price_downgraded": float(d["actual_price"].mean()) if len(d) else np.nan,
            "avg_actual_price_kept_actions": float(df.loc[kept, "actual_price"].mean()) if kept.any() else np.nan,
        })
        for col in ["node", "season", "is_autumn", "decision_label_11b", "evt_severity_band"]:
            b = d.groupby(col).size().reset_index(name="rows")
            b["rule"] = rule
            b["breakdown"] = col
            breakdowns.append(b.rename(columns={col: "value"}))
        m = d.assign(month=d["target_timestamp"].dt.month).groupby("month").size().reset_index(name="rows")
        m["rule"] = rule; m["breakdown"] = "month"; m = m.rename(columns={"month": "value"}); breakdowns.append(m)
    return pd.DataFrame(rows), pd.concat(breakdowns, ignore_index=True) if breakdowns else pd.DataFrame()


def make_plots(outdir: Path, comparison: pd.DataFrame, sim_summary: pd.DataFrame, removed: pd.DataFrame, df: pd.DataFrame, rec_rule: str, rec_action: pd.Series) -> None:
    p = outdir / "diagnostic_plots"; p.mkdir(parents=True, exist_ok=True)
    comp = comparison[comparison["target"].eq("actual_extreme_300_flag")]
    plt.figure(figsize=(7,5)); plt.scatter(comp["recall_actual_300"], comp["precision_actual_300"]); 
    for _, r in comp.iterrows(): plt.text(r["recall_actual_300"], r["precision_actual_300"], r["rule"], fontsize=7)
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.tight_layout(); plt.savefig(p / "precision_vs_recall_by_rule.png", dpi=150); plt.close()
    plt.figure(figsize=(7,5)); plt.scatter(comp["false_action_reduction_pct_vs_baseline"], comp["recall_loss_vs_baseline"]); plt.xlabel("False action reduction %"); plt.ylabel("Recall loss"); plt.tight_layout(); plt.savefig(p / "false_action_reduction_vs_recall_loss.png", dpi=150); plt.close()
    sim_summary.plot(x="rule", y="total_avoided_cost_net", kind="bar", figsize=(9,4)); plt.tight_layout(); plt.savefig(p / "net_avoided_cost_by_rule.png", dpi=150); plt.close()
    sim_summary.plot(x="rule", y="action_periods", kind="bar", figsize=(9,4)); plt.tight_layout(); plt.savefig(p / "action_periods_by_rule.png", dpi=150); plt.close()
    removed.plot(x="rule", y=["downgraded_false_actions","downgraded_true_events"], kind="bar", figsize=(9,4)); plt.tight_layout(); plt.savefig(p / "downgraded_false_vs_true_events.png", dpi=150); plt.close()
    d = df[(df["baseline_action_flag"] == 1) & (rec_action == 0)]
    for col in ["probability_price_gt_p95", "p90_calibrated_final", "evt_adjusted_price_p75"]:
        plt.figure(figsize=(7,4)); plt.hist(d[col], bins=40); plt.title(f"{col} for downgraded rows"); plt.tight_layout(); plt.savefig(p / f"hist_{col}_downgraded.png", dpi=150); plt.close()
    monthly = df.assign(action=rec_action, month=df["target_timestamp"].dt.to_period("M").astype(str))
    monthly["false_after"] = ((monthly["action"] == 1) & (monthly["actual_extreme_300_flag"] == 0)).astype(int)
    monthly["false_before"] = monthly["baseline_false_action_flag"]
    monthly.groupby("month")[["false_before","false_after"]].sum().plot(kind="bar", figsize=(10,4)); plt.tight_layout(); plt.savefig(p / "monthly_false_actions_before_vs_after.png", dpi=150); plt.close()
    aut = pd.DataFrame([metrics(g, rec_action.loc[g.index], "rec", "actual_extreme_300_flag") | {"is_autumn": k} for k, g in df.groupby("is_autumn")])
    aut.plot(x="is_autumn", y=["recall_actual_300","precision_actual_300"], kind="bar", figsize=(7,4)); plt.tight_layout(); plt.savefig(p / "autumn_vs_non_autumn_performance.png", dpi=150); plt.close()
    high_days = df[df["actual_extreme_300_flag"].eq(1)].assign(date=df["target_timestamp"].dt.date).groupby("date").size().sort_values(ascending=False).head(3).index
    for day in high_days:
        g = df[df["target_timestamp"].dt.date.eq(day)].sort_values("target_timestamp")
        plt.figure(figsize=(10,4)); plt.plot(g["target_timestamp"], g["actual_price"], ".", label="actual"); plt.title(f"Kept vs downgraded actions {day}"); plt.tight_layout(); plt.savefig(p / f"price_curve_kept_downgraded_{day}.png", dpi=150); plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 11C false action reduction.")
    parser.add_argument("--input", default="Experiments/Experiment11B_DecisionLayer_EVTSeverity/decision_layer_11b_dataset_2025_h24.csv")
    parser.add_argument("--output-dir", default="Experiments/Experiment11C_FalseActionReduction")
    args = parser.parse_args()
    outdir = Path(args.output_dir); outdir.mkdir(parents=True, exist_ok=True)
    df = load_dataset(Path(args.input))
    df.to_csv(outdir / "decision_layer_11c_dataset_2025_h24.csv", index=False)
    actions = named_actions(df)
    comp_rows = []
    for rule, action in actions.items():
        comp_rows.append(metrics(df, action, rule, "actual_extreme_300_flag"))
        comp_rows.append(metrics(df, action, rule, "actual_extreme_p95_flag"))
    comparison = pd.DataFrame(comp_rows); comparison.to_csv(outdir / "decision_11c_rule_comparison.csv", index=False)
    grid, best_grid = grid_search(df); grid.to_csv(outdir / "decision_11c_threshold_grid.csv", index=False); best_grid.to_csv(outdir / "decision_11c_best_thresholds.csv", index=False)
    eligible = comparison[(comparison["target"] == "actual_extreme_300_flag") & (comparison["recall_actual_300"] >= 0.96)].copy()
    if eligible.empty:
        rec = comparison[comparison["target"] == "actual_extreme_300_flag"].sort_values(["recall_actual_300", "precision_actual_300"], ascending=False).iloc[0]
    else:
        rec = eligible.sort_values(["precision_actual_300", "action_periods"], ascending=[False, True]).iloc[0]
    rec_rule = rec["rule"]
    sim_frames, sim_summaries = [], []
    sim_actions = dict(actions)
    best_bal = best_grid[(best_grid["scenario"] == "balanced") & (best_grid["selection"] == "best_with_recall_ge_0.96")]
    if not best_bal.empty:
        r = best_bal.iloc[0]
        action = df["baseline_action_flag"].eq(1) & ((df["probability_price_gt_p95"] >= r["strong_risk_threshold"]) | ((df["probability_price_gt_p95"] >= r["moderate_risk_threshold"]) & (df["p90_calibrated_final"] >= r["p90_threshold"])) | ((df["probability_price_gt_p95"] >= r["moderate_risk_threshold"]) & (df["evt_adjusted_price_p75"] >= r["evt_p75_threshold"])) | (df["evt_adjusted_price_p90"] >= r["evt_p90_threshold"]))
        sim_actions["recommended_grid_rule"] = action.astype(int)
    for rule, action in sim_actions.items():
        s, sm = simulate(df, action, rule); sim_frames.append(s); sim_summaries.append(sm)
    sim_all = pd.concat(sim_frames, ignore_index=True); sim_sum = pd.DataFrame(sim_summaries)
    base_net = float(sim_sum.loc[sim_sum["rule"].eq("A_baseline_11B"), "total_avoided_cost_net"].iloc[0])
    sim_sum["net_avoided_cost_change_vs_11b"] = sim_sum["total_avoided_cost_net"] - base_net
    sim_all.to_csv(outdir / "decision_simulation_11c_2025_h24.csv", index=False)
    sim_sum.to_csv(outdir / "decision_simulation_11c_summary.csv", index=False)
    removed, removed_breakdown = removed_analysis(df, sim_actions); removed.to_csv(outdir / "decision_11c_removed_action_analysis.csv", index=False); removed_breakdown.to_csv(outdir / "decision_11c_removed_action_breakdowns.csv", index=False)
    rec_action = sim_actions[rec_rule]
    make_plots(outdir, comparison, sim_sum, removed, df, rec_rule, rec_action)
    base = comparison[(comparison["rule"] == "A_baseline_11B") & (comparison["target"] == "actual_extreme_300_flag")].iloc[0].to_dict()
    after = comparison[(comparison["rule"] == rec_rule) & (comparison["target"] == "actual_extreme_300_flag")].iloc[0].to_dict()
    summary = {
        "source_files": {"input": args.input},
        "baseline_11b_metrics": base,
        "recommended_11c_rule": rec_rule,
        "recommended_thresholds": best_bal.to_dict(orient="records"),
        "false_action_reduction_achieved": after["false_action_reduction_vs_baseline"],
        "false_action_reduction_pct": after["false_action_reduction_pct_vs_baseline"],
        "recall_before": base["recall_actual_300"],
        "recall_after": after["recall_actual_300"],
        "precision_before": base["precision_actual_300"],
        "precision_after": after["precision_actual_300"],
        "recall_retained": after["recall_actual_300"],
        "precision_improvement": after["precision_gain_vs_baseline"],
        "net_avoided_cost_impact": sim_sum[sim_sum["rule"].eq(rec_rule)].to_dict(orient="records"),
        "safely_removed_patterns": removed[removed["rule"].eq(rec_rule)].to_dict(orient="records"),
        "true_events_lost": after["missed_event_periods"] - base["missed_event_periods"],
        "autumn_performance": metrics(df[df["is_autumn"].eq(1)], rec_action.loc[df["is_autumn"].eq(1)], rec_rule, "actual_extreme_300_flag"),
        "should_replace_11b_for_action_selection": bool(after["recall_actual_300"] >= 0.96 and after["precision_actual_300"] > base["precision_actual_300"]),
        "operational_interpretation": "11C downgrades weak 11B actions to WATCH; EVT remains a confirmation/filter, not an independent trigger.",
    }
    (outdir / "experiment11c_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("\nBaseline false actions", int(base["false_action_periods"]))
    print("False actions removed", int(after["false_action_reduction_vs_baseline"]))
    print("Percentage reduction", f"{after['false_action_reduction_pct_vs_baseline']:.2f}%")
    print("Recall before vs after", f"{base['recall_actual_300']:.3f} -> {after['recall_actual_300']:.3f}")
    print("Precision before vs after", f"{base['precision_actual_300']:.3f} -> {after['precision_actual_300']:.3f}")
    print("Recommended rule", rec_rule)
    print("Recommended next step: validate this threshold against customer-specific flexibility and action costs.")


if __name__ == "__main__":
    main()
