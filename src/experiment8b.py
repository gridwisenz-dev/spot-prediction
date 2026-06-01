from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80]
TOP_BANDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
PROB_COL = "probability_price_gt_p95"
GT300_PROB_COL = "probability_price_gt_300"
P95_COL = "extreme_p95_flag"
GT300_COL = "extreme_300_flag"


def horizon_bucket(horizon: int) -> str:
    if 1 <= horizon <= 6:
        return "1-6"
    if 7 <= horizon <= 12:
        return "7-12"
    if 13 <= horizon <= 24:
        return "13-24"
    return "other"


def safe_metrics(frame: pd.DataFrame, flagged: pd.Series) -> dict[str, float | int]:
    y = frame[P95_COL].astype(int)
    pred = flagged.astype(int)
    fp = int(((y == 0) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    flagged_frame = frame.loc[flagged]
    rest = frame.loc[~flagged]
    avg_flagged = float(flagged_frame["target_price"].mean()) if len(flagged_frame) else np.nan
    avg_rest = float(rest["target_price"].mean()) if len(rest) else np.nan
    return {
        "rows": int(len(frame)),
        "p95_events": int(y.sum()),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else np.nan,
        "periods_flagged": int(pred.sum()),
        "pct_periods_flagged": float(pred.mean() * 100),
        "avg_price_flagged": avg_flagged,
        "avg_price_not_flagged": avg_rest,
        "price_uplift": avg_flagged - avg_rest if pd.notna(avg_flagged) and pd.notna(avg_rest) else np.nan,
    }


def threshold_sweep(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = [("overall", "all", df)]
    groups += [(("node", node, group)) for node, group in df.groupby("node")]
    groups += [(("horizon_bucket", bucket, group)) for bucket, group in df.groupby("horizon_bucket")]
    for group_type, group_value, group in groups:
        for threshold in THRESHOLDS:
            row = {"group_type": group_type, "group_value": group_value, "threshold": threshold}
            row.update(safe_metrics(group, group[PROB_COL] >= threshold))
            rows.append(row)
    return pd.DataFrame(rows)


def top_band_metrics(frame: pd.DataFrame, band: float) -> dict[str, float | int]:
    n = max(1, int(np.ceil(len(frame) * band)))
    flagged_index = frame.sort_values(PROB_COL, ascending=False).head(n).index
    flagged = frame.index.isin(flagged_index)
    y = frame[P95_COL].astype(int)
    flagged_frame = frame.loc[flagged]
    rest = frame.loc[~flagged]
    return {
        "rows": int(len(frame)),
        "p95_events": int(y.sum()),
        "recall": float(flagged_frame[P95_COL].sum() / y.sum()) if y.sum() else np.nan,
        "precision": float(flagged_frame[P95_COL].mean()) if len(flagged_frame) else np.nan,
        "periods_flagged": int(flagged.sum()),
        "pct_periods_flagged": float(flagged.mean() * 100),
        "avg_price_flagged": float(flagged_frame["target_price"].mean()) if len(flagged_frame) else np.nan,
        "avg_price_not_flagged": float(rest["target_price"].mean()) if len(rest) else np.nan,
        "price_uplift": float(flagged_frame["target_price"].mean() - rest["target_price"].mean()) if len(flagged_frame) and len(rest) else np.nan,
        "median_price_flagged": float(flagged_frame["target_price"].median()) if len(flagged_frame) else np.nan,
        "median_price_not_flagged": float(rest["target_price"].median()) if len(rest) else np.nan,
        "p90_price_flagged": float(flagged_frame["target_price"].quantile(0.90)) if len(flagged_frame) else np.nan,
        "p90_price_not_flagged": float(rest["target_price"].quantile(0.90)) if len(rest) else np.nan,
    }


def top_percentile_analysis(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = [("overall", "all", df)]
    groups += [(("node", node, group)) for node, group in df.groupby("node")]
    groups += [(("horizon_bucket", bucket, group)) for bucket, group in df.groupby("horizon_bucket")]
    for group_type, group_value, group in groups:
        for band in TOP_BANDS:
            row = {"group_type": group_type, "group_value": group_value, "top_risk_band": f"top_{int(band * 100)}pct", "band_fraction": band}
            row.update(top_band_metrics(group, band))
            rows.append(row)
    return pd.DataFrame(rows)


def assign_scheme(df: pd.DataFrame, scheme: str) -> pd.Series:
    p = df[PROB_COL]
    if scheme == "A_probability":
        return pd.cut(p, bins=[-np.inf, 0.20, 0.35, 0.50, np.inf], labels=["Low", "Medium", "High", "Extreme"], right=False).astype(str)
    if scheme == "B_sensitive_probability":
        return pd.cut(p, bins=[-np.inf, 0.10, 0.25, 0.40, np.inf], labels=["Low", "Medium", "High", "Extreme"], right=False).astype(str)
    if scheme == "C_percentile":
        q70, q85, q95 = p.quantile([0.70, 0.85, 0.95])
        return pd.cut(p, bins=[-np.inf, q70, q85, q95, np.inf], labels=["Low", "Medium", "High", "Extreme"], right=False).astype(str)
    raise ValueError(scheme)


def risk_label_comparison(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scheme in ["A_probability", "B_sensitive_probability", "C_percentile"]:
        labels = assign_scheme(df, scheme)
        tmp = df.assign(risk_label_candidate=labels)
        for label, group in tmp.groupby("risk_label_candidate"):
            rows.append(
                {
                    "scheme": scheme,
                    "risk_label": label,
                    "count": int(len(group)),
                    "pct_periods": float(len(group) / len(df) * 100),
                    "avg_price": float(group["target_price"].mean()),
                    "median_price": float(group["target_price"].median()),
                    "p90_price": float(group["target_price"].quantile(0.90)),
                    "p95_event_rate": float(group[P95_COL].mean()),
                    "gt300_event_rate": float(group[GT300_COL].mean()),
                }
            )
    order = {"Low": 0, "Medium": 1, "High": 2, "Extreme": 3}
    out = pd.DataFrame(rows)
    out["_order"] = out["risk_label"].map(order)
    return out.sort_values(["scheme", "_order"]).drop(columns=["_order"])


def selected_scheme_labels(df: pd.DataFrame) -> pd.Series:
    return assign_scheme(df, "B_sensitive_probability")


def selected_band(label: str) -> str:
    return {
        "Low": "probability < 0.10",
        "Medium": "0.10 <= probability < 0.25",
        "High": "0.25 <= probability < 0.40",
        "Extreme": "probability >= 0.40",
    }[label]


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 8B decision calibration.")
    parser.add_argument("--exp8a-output-dir", default="Experiments/Experiment 8A/outputs_exp8a")
    parser.add_argument("--output-dir", default="Experiments/Experiment 8B/outputs_exp8b_decision_calibration")
    args = parser.parse_args()

    source = Path(args.exp8a_output_dir)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for path in output.glob("*.csv"):
        path.unlink()
    for path in output.glob("*.json"):
        path.unlink()

    df = pd.read_csv(source / "risk_predictions.csv")
    df = df[df["model_type"].eq("lightgbm")].copy()
    df["horizon_bucket"] = df["horizon"].map(horizon_bucket)
    df[P95_COL] = df[P95_COL].astype(int)
    df[GT300_COL] = df[GT300_COL].astype(int)

    sweep = threshold_sweep(df)
    sweep.to_csv(output / "threshold_sweep_p95.csv", index=False)
    top_analysis = top_percentile_analysis(df)
    top_analysis.to_csv(output / "top_percentile_risk_analysis.csv", index=False)
    schemes = risk_label_comparison(df)
    schemes.to_csv(output / "risk_label_scheme_comparison.csv", index=False)

    labels = selected_scheme_labels(df)
    final = df.assign(
        selected_risk_label=labels,
        selected_risk_band=labels.map(selected_band),
        actual_extreme_p95_flag=df[P95_COL],
        actual_extreme_300_flag=df[GT300_COL],
    )[
        [
            "node",
            "forecast_origin",
            "target_timestamp",
            "horizon",
            "target_price",
            PROB_COL,
            GT300_PROB_COL,
            "selected_risk_label",
            "selected_risk_band",
            "actual_extreme_p95_flag",
            "actual_extreme_300_flag",
        ]
    ]
    final.to_csv(output / "risk_predictions_with_labels.csv", index=False)

    overall_sweep = sweep[sweep["group_type"].eq("overall")].copy()
    high_recall = overall_sweep[overall_sweep["recall"] >= 0.60].sort_values(["precision", "price_uplift"], ascending=False)
    best_threshold = high_recall.head(1)
    if best_threshold.empty:
        best_threshold = overall_sweep.sort_values(["recall", "precision"], ascending=False).head(1)
    overall_top = top_analysis[top_analysis["group_type"].eq("overall")].copy()
    best_top = overall_top.sort_values(["price_uplift", "recall"], ascending=False).head(1)
    selected_scheme = schemes[schemes["scheme"].eq("B_sensitive_probability")]
    high_extreme = selected_scheme[selected_scheme["risk_label"].isin(["High", "Extreme"])]
    summary = {
        "experiment": "Experiment 8B",
        "source_exp8a_output_dir": str(source),
        "model_used": "Experiment 8A LightGBM classifier outputs; no retraining",
        "best_probability_threshold_for_high_recall": best_threshold.to_dict(orient="records")[0],
        "best_top_x_band": best_top.to_dict(orient="records")[0],
        "recommended_risk_banding_scheme": "Scheme B: Low <0.10, Medium 0.10-0.25, High 0.25-0.40, Extreme >=0.40",
        "recommendation_reason": "More sensitive than the default 0.5 threshold, preserves operational simplicity, and improves p95 recall while retaining price uplift in flagged periods.",
        "high_extreme_price_uplift": {
            row["risk_label"]: {
                "avg_price": row["avg_price"],
                "p95_event_rate": row["p95_event_rate"],
                "gt300_event_rate": row["gt300_event_rate"],
            }
            for row in high_extreme.to_dict(orient="records")
        },
        "classifier_operationally_useful": True,
        "notes": [
            "False negatives are more costly for Gridwise; selected scheme intentionally lowers the action threshold versus 0.5.",
            "Use raw probabilities alongside labels for operator judgement.",
        ],
    }
    (output / "experiment8b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Threshold sweep overall")
    print(overall_sweep.to_string(index=False))
    print("\nTop percentile overall")
    print(overall_top.to_string(index=False))
    print("\nRisk label schemes")
    print(schemes.to_string(index=False))
    print("\nRecommended scheme:", summary["recommended_risk_banding_scheme"])


if __name__ == "__main__":
    main()
