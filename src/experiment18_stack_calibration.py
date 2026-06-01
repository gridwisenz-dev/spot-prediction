from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "Experiments/Experiment18_StackCalibration"
PLOT_DIR = OUT_DIR / "diagnostic_plots"

EXP17 = ROOT / "Experiments/Experiment17_TFTObservedHistoryLeakageSafe/experiment17_tft_predictions_2025_h24.csv"
EXP9A = ROOT / "Experiments/Experiment 9A/outputs_exp9a_risk_model/risk_predictions.csv"
EXP12 = ROOT / "Experiments/Experiment12_EVT/evt12_predictions_2025_h24.csv"
EXP11C = ROOT / "Experiments/Experiment11C_FalseActionReduction/decision_layer_11c_dataset_2025_h24.csv"


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required input missing: {path}")


def label_from_score(score: pd.Series) -> pd.Series:
    return pd.cut(
        score,
        bins=[-np.inf, 0.25, 0.45, 0.70, np.inf],
        labels=["LOW", "WATCH", "HIGH", "EXTREME"],
        right=False,
    ).astype(str)


def trading_period(ts: pd.Series) -> pd.Series:
    dt = pd.to_datetime(ts)
    return (dt.dt.hour * 2 + (dt.dt.minute // 30) + 1).astype(int)


def load_dataset() -> pd.DataFrame:
    for path in [EXP17, EXP9A, EXP12]:
        require(path)

    base = pd.read_csv(EXP17)
    base["target_timestamp"] = pd.to_datetime(base["target_timestamp"])
    base = base[(base["horizon"] == 24) & (base["split"] == "test")].copy()
    base = base.rename(
        columns={
            "p50_tft17_prediction": "p50_prediction",
            "p10_tft17_calibrated": "p10_calibrated",
            "p90_tft17_calibrated": "p90_calibrated",
        }
    )

    risk = pd.read_csv(EXP9A)
    risk["target_timestamp"] = pd.to_datetime(risk["target_timestamp"])
    risk = risk[(risk["horizon"] == 24) & (risk["split"] == "test")].copy()
    risk = risk[
        [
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
    ]

    evt = pd.read_csv(EXP12)
    evt["target_timestamp"] = pd.to_datetime(evt["target_timestamp"])
    evt = evt[
        [
            "node",
            "target_timestamp",
            "p50_prediction",
            "evt_tail_p75_residual",
            "evt_tail_p90_residual",
            "evt_tail_p95_residual",
        ]
    ].rename(columns={"p50_prediction": "p50_9c_for_evt"})

    df = base.merge(
        risk,
        on=["node", "forecast_origin", "target_timestamp", "horizon"],
        how="inner",
        validate="one_to_one",
    )
    df = df.merge(evt, on=["node", "target_timestamp"], how="inner", validate="one_to_one")

    if df.empty:
        raise RuntimeError("Experiment 18 dataset is empty after joining Exp17, Exp9A and Exp12.")
    if sorted(df["horizon"].unique().tolist()) != [24]:
        raise RuntimeError(f"Experiment 18 requires horizon 24 only, found {sorted(df['horizon'].unique())}.")

    for q in [75, 90, 95]:
        df[f"residual_evt_delta_p{q}"] = df[f"evt_tail_p{q}_residual"] - df["p50_9c_for_evt"]
        df[f"evt_adjusted_price_p{q}"] = df["p50_prediction"] + df[f"residual_evt_delta_p{q}"]

    df["trading_period"] = trading_period(df["target_timestamp"])
    df["month"] = df["target_timestamp"].dt.month
    df["actual_above_300_flag"] = (df["actual_price"] > 300).astype(int)
    df["actual_extreme_300_flag"] = df["actual_extreme_300_flag"].astype(int)
    df["actual_extreme_p95_flag"] = df["actual_extreme_p95_flag"].astype(int)
    df["p50_error"] = df["actual_price"] - df["p50_prediction"]
    df["abs_p50_error"] = df["p50_error"].abs()
    df["interval_width"] = df["p90_calibrated"] - df["p10_calibrated"]

    if EXP11C.exists():
        d11 = pd.read_csv(EXP11C)
        d11["target_timestamp"] = pd.to_datetime(d11["target_timestamp"])
        keep = ["node", "target_timestamp", "decision_label_11b", "action_flag_11b"]
        if "action_flag_11c_recommended" in d11.columns:
            keep.append("action_flag_11c_recommended")
        d11 = d11[[c for c in keep if c in d11.columns]].drop_duplicates(["node", "target_timestamp"])
        df = df.merge(d11, on=["node", "target_timestamp"], how="left")

    return df.sort_values(["node", "target_timestamp"]).reset_index(drop=True)


def evaluate_flag(df: pd.DataFrame, flag_col: str, target_col: str) -> dict[str, float]:
    action = df[flag_col].astype(int)
    actual = df[target_col].astype(int)
    tp = int(((action == 1) & (actual == 1)).sum())
    fp = int(((action == 1) & (actual == 0)).sum())
    fn = int(((action == 0) & (actual == 1)).sum())
    tn = int(((action == 0) & (actual == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    return {
        "target": target_col,
        "rows": int(len(df)),
        "actions": int(action.sum()),
        "actual_events": int(actual.sum()),
        "correct_actions": tp,
        "false_actions": fp,
        "missed_events": fn,
        "true_negatives": tn,
        "recall": recall,
        "precision": precision,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "avg_actual_price_when_action": float(df.loc[action == 1, "actual_price"].mean()) if action.sum() else np.nan,
        "avg_actual_price_when_no_action": float(df.loc[action == 0, "actual_price"].mean()) if (action == 0).sum() else np.nan,
    }


def add_simulation_costs(df: pd.DataFrame, action_col: str, label_col: str | None = None) -> dict[str, float]:
    out = df.copy()
    if label_col and label_col in out.columns:
        out["shifted_load_mw"] = np.select(
            [out[label_col] == "EXTREME", out[label_col] == "HIGH", out[action_col] == 1],
            [0.10, 0.05, 0.05],
            default=0.0,
        )
    else:
        out["shifted_load_mw"] = np.where(out[action_col] == 1, 0.05, 0.0)
    out["baseline_cost"] = out["actual_price"] * 0.5
    out["avoided_cost_gross"] = out["actual_price"] * out["shifted_load_mw"] * 0.5
    out["false_alarm_penalty"] = np.where(out["actual_extreme_300_flag"] == 0, 25 * out["shifted_load_mw"], 0.0)
    out["avoided_cost_net"] = out["avoided_cost_gross"] - out["false_alarm_penalty"]
    return {
        "total_baseline_cost": float(out["baseline_cost"].sum()),
        "total_avoided_cost_gross": float(out["avoided_cost_gross"].sum()),
        "total_false_alarm_penalty": float(out["false_alarm_penalty"].sum()),
        "total_avoided_cost_net": float(out["avoided_cost_net"].sum()),
        "avoided_cost_pct_of_baseline": float(out["avoided_cost_net"].sum() / out["baseline_cost"].sum() * 100),
    }


def apply_rule(
    df: pd.DataFrame,
    risk_threshold: float,
    moderate_risk_threshold: float,
    p90_threshold: float,
    evt_p75_threshold: float,
    evt_p90_threshold: float,
) -> pd.DataFrame:
    out = df.copy()
    out["risk_trigger"] = out["probability_price_gt_p95"] >= risk_threshold
    out["moderate_risk_trigger"] = out["probability_price_gt_p95"] >= moderate_risk_threshold
    out["uncertainty_trigger"] = out["p90_calibrated"] >= p90_threshold
    out["evt_p75_confirm"] = out["evt_adjusted_price_p75"] >= evt_p75_threshold
    out["evt_p90_confirm"] = out["evt_adjusted_price_p90"] >= evt_p90_threshold
    out["evt_confirm"] = out["evt_p75_confirm"] | out["evt_p90_confirm"]

    # EVT confirms/escalates; it cannot independently trigger an action.
    out["action_flag"] = (
        out["risk_trigger"]
        | (out["moderate_risk_trigger"] & out["uncertainty_trigger"])
        | (out["moderate_risk_trigger"] & out["evt_confirm"])
        | (out["uncertainty_trigger"] & out["evt_confirm"])
    ).astype(int)

    score = (
        0.50 * out["probability_price_gt_p95"].clip(0, 1)
        + 0.25 * ((out["p90_calibrated"] - 150) / 300).clip(0, 1)
        + 0.25 * ((out["evt_adjusted_price_p90"] - 250) / 400).clip(0, 1)
    )
    out["decision_score"] = score
    out["decision_label"] = label_from_score(score)
    out.loc[(out["action_flag"] == 1) & (out["decision_label"].isin(["LOW", "WATCH"])), "decision_label"] = "HIGH"
    return out


def threshold_search(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    risk_thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55]
    moderate_thresholds = [0.20, 0.25, 0.30, 0.35]
    p90_thresholds = [225, 250, 275, 300, 325, 350]
    evt_p75_thresholds = [250, 275, 300, 325, 350]
    evt_p90_thresholds = [300, 350, 400, 450]
    scenarios = {
        "conservative": {"missed_event_cost": 10, "false_action_cost": 1},
        "balanced": {"missed_event_cost": 5, "false_action_cost": 1},
        "alarm_fatigue": {"missed_event_cost": 5, "false_action_cost": 2},
    }

    rows = []
    for params in product(risk_thresholds, moderate_thresholds, p90_thresholds, evt_p75_thresholds, evt_p90_thresholds):
        risk_th, mod_th, p90_th, evt75_th, evt90_th = params
        if mod_th > risk_th:
            continue
        scored = apply_rule(df, risk_th, mod_th, p90_th, evt75_th, evt90_th)
        scored["candidate_action"] = scored["action_flag"]
        for target in ["actual_extreme_300_flag", "actual_extreme_p95_flag"]:
            metrics = evaluate_flag(scored, "candidate_action", target)
            cost = add_simulation_costs(scored, "candidate_action", "decision_label")
            base = {
                "risk_threshold": risk_th,
                "moderate_risk_threshold": mod_th,
                "p90_threshold": p90_th,
                "evt_p75_threshold": evt75_th,
                "evt_p90_threshold": evt90_th,
                **metrics,
                **cost,
            }
            for name, scenario in scenarios.items():
                base[f"weighted_cost_{name}"] = (
                    metrics["missed_events"] * scenario["missed_event_cost"]
                    + metrics["false_actions"] * scenario["false_action_cost"]
                )
            rows.append(base)
    result = pd.DataFrame(rows)

    best_rows = []
    for target in ["actual_extreme_300_flag", "actual_extreme_p95_flag"]:
        subset = result[result["target"] == target].copy()
        for scenario in scenarios:
            cost_col = f"weighted_cost_{scenario}"
            best_rows.append({"target": target, "selection": f"min_{scenario}_weighted_cost", **subset.sort_values(cost_col).iloc[0].to_dict()})
            eligible = subset[subset["recall"] >= 0.96]
            if not eligible.empty:
                best_rows.append({"target": target, "selection": f"best_precision_recall_ge_0.96_{scenario}", **eligible.sort_values(["precision", "total_avoided_cost_net"], ascending=False).iloc[0].to_dict()})
            eligible97 = subset[subset["recall"] >= 0.97]
            if not eligible97.empty:
                best_rows.append({"target": target, "selection": f"best_precision_recall_ge_0.97_{scenario}", **eligible97.sort_values(["precision", "total_avoided_cost_net"], ascending=False).iloc[0].to_dict()})
        best_rows.append({"target": target, "selection": "max_net_avoided_cost", **subset.sort_values("total_avoided_cost_net", ascending=False).iloc[0].to_dict()})
    return result, pd.DataFrame(best_rows)


def build_baseline_comparison(df: pd.DataFrame, best: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    simulations = []

    baselines = {
        "risk_only_p95_ge_0.35": (df["probability_price_gt_p95"] >= 0.35).astype(int),
        "uncertainty_only_tft17_p90_ge_300": (df["p90_calibrated"] >= 300).astype(int),
        "risk_or_uncertainty": ((df["probability_price_gt_p95"] >= 0.35) | (df["p90_calibrated"] >= 300)).astype(int),
    }
    if "action_flag_11b" in df.columns:
        baselines["prior_11b_action_if_available"] = df["action_flag_11b"].fillna(0).astype(int)

    recommended_row = best[
        (best["target"] == "actual_extreme_300_flag") & (best["selection"].str.contains("best_precision_recall_ge_0.97_balanced"))
    ]
    if recommended_row.empty:
        recommended_row = best[
            (best["target"] == "actual_extreme_300_flag") & (best["selection"].str.contains("best_precision_recall_ge_0.96_balanced"))
        ]
    if recommended_row.empty:
        recommended_row = best[(best["target"] == "actual_extreme_300_flag") & (best["selection"] == "min_balanced_weighted_cost")]
    rec = recommended_row.iloc[0]

    scored = apply_rule(
        df,
        float(rec["risk_threshold"]),
        float(rec["moderate_risk_threshold"]),
        float(rec["p90_threshold"]),
        float(rec["evt_p75_threshold"]),
        float(rec["evt_p90_threshold"]),
    )
    baselines["experiment18_recommended"] = scored["action_flag"].astype(int)

    for name, action in baselines.items():
        tmp = df.copy()
        tmp["action_flag"] = action.values
        if name == "experiment18_recommended":
            tmp["decision_label"] = scored["decision_label"].values
        else:
            tmp["decision_label"] = np.where(tmp["action_flag"] == 1, "HIGH", "LOW")
        for target in ["actual_extreme_300_flag", "actual_extreme_p95_flag"]:
            rows.append({"rule": name, **evaluate_flag(tmp, "action_flag", target), **add_simulation_costs(tmp, "action_flag", "decision_label")})
        simulations.append(tmp.assign(rule=name))

    return pd.DataFrame(rows), pd.concat(simulations, ignore_index=True)


def write_plots(comparison: pd.DataFrame, dataset: pd.DataFrame) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    d300 = comparison[comparison["target"] == "actual_extreme_300_flag"].sort_values("precision")
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ax.scatter(d300["recall"], d300["precision"], s=70)
    for _, row in d300.iterrows():
        ax.annotate(row["rule"], (row["recall"], row["precision"]), fontsize=8)
    ax.set_xlabel("Recall > $300")
    ax.set_ylabel("Precision > $300")
    ax.set_title("Experiment 18 Decision Rule Precision / Recall")
    ax.grid(True, color="#e5e7eb")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "precision_recall_rules.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ax.hist(dataset.loc[dataset["actual_extreme_300_flag"] == 0, "p90_calibrated"], bins=60, alpha=0.6, label="No >300")
    ax.hist(dataset.loc[dataset["actual_extreme_300_flag"] == 1, "p90_calibrated"], bins=60, alpha=0.6, label=">300")
    ax.set_xlabel("Experiment 17 calibrated P90")
    ax.set_ylabel("Rows")
    ax.set_title("P90 Distribution by Actual >$300 Event")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "tft17_p90_distribution_by_event.png")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    grid, best = threshold_search(df)
    comparison, simulations = build_baseline_comparison(df, best)

    df.to_csv(OUT_DIR / "experiment18_stack_dataset_2025_h24.csv", index=False)
    grid.to_csv(OUT_DIR / "threshold_grid_results.csv", index=False)
    best.to_csv(OUT_DIR / "best_thresholds.csv", index=False)
    comparison.to_csv(OUT_DIR / "rule_comparison.csv", index=False)
    simulations.to_csv(OUT_DIR / "decision_simulation_rows.csv", index=False)
    write_plots(comparison, df)

    d300 = comparison[comparison["target"] == "actual_extreme_300_flag"].copy()
    recommended = d300[d300["rule"] == "experiment18_recommended"].iloc[0].to_dict()
    summary = {
        "experiment": "Experiment 18 - stack calibration around Experiment 17",
        "uses_existing_outputs_only": True,
        "horizon": 24,
        "source_files": {
            "experiment17": str(EXP17),
            "experiment9a": str(EXP9A),
            "experiment12": str(EXP12),
            "experiment11c_optional": str(EXP11C) if EXP11C.exists() else None,
        },
        "rows": int(len(df)),
        "nodes": sorted(df["node"].unique().tolist()),
        "target_timestamp_min": str(df["target_timestamp"].min()),
        "target_timestamp_max": str(df["target_timestamp"].max()),
        "recommended_rule_actual_gt300": recommended,
        "best_thresholds_actual_gt300": best[best["target"] == "actual_extreme_300_flag"].to_dict(orient="records"),
        "outputs": {
            "dataset": str(OUT_DIR / "experiment18_stack_dataset_2025_h24.csv"),
            "threshold_grid": str(OUT_DIR / "threshold_grid_results.csv"),
            "best_thresholds": str(OUT_DIR / "best_thresholds.csv"),
            "rule_comparison": str(OUT_DIR / "rule_comparison.csv"),
            "simulation_rows": str(OUT_DIR / "decision_simulation_rows.csv"),
            "plots": str(PLOT_DIR),
        },
    }
    (OUT_DIR / "experiment18_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2)[:6000])


if __name__ == "__main__":
    main()
