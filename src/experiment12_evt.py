from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import genpareto


THRESHOLD = 300.0
MIN_EXCEEDANCES = 100
TAIL_Q = [0.50, 0.75, 0.90, 0.95]
VARIANTS = ["global", "seasonal", "risk_conditional", "residual", "combined_conditional"]
RISK_BUCKET_MAP = {"Low": "Low/Medium", "Medium": "Low/Medium", "High": "High/Extreme", "Extreme": "High/Extreme"}
NZ_SEASON_BY_MONTH = {12: "Summer", 1: "Summer", 2: "Summer", 3: "Autumn", 4: "Autumn", 5: "Autumn", 6: "Winter", 7: "Winter", 8: "Winter", 9: "Spring", 10: "Spring", 11: "Spring"}


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file missing: {path}")


def load_data(base_path: Path, risk_path: Path) -> pd.DataFrame:
    require(base_path)
    require(risk_path)
    base = pd.read_csv(base_path, parse_dates=["forecast_origin", "target_timestamp"])
    risk = pd.read_csv(risk_path, parse_dates=["forecast_origin", "target_timestamp"])
    if not base["horizon"].eq(24).any() or not risk["horizon"].eq(24).any():
        raise ValueError("Experiment 12 requires horizon == 24 in both input files. No fallback allowed.")
    base = base[base["horizon"].eq(24)].copy()
    risk = risk[risk["horizon"].eq(24)].copy()
    if "target_price" in base.columns:
        base = base.rename(columns={"target_price": "actual_price"})
    if "p10_calibrated_final" not in base.columns:
        base["p10_calibrated_final"] = base.get("p10_calibrated", base.get("p10_conformal"))
    if "p90_calibrated_final" not in base.columns:
        base["p90_calibrated_final"] = base.get("p90_calibrated", base.get("p90_conformal"))
    if "season" not in base.columns:
        base["season"] = base["target_timestamp"].dt.month.map(NZ_SEASON_BY_MONTH)
    if "is_autumn" not in base.columns:
        base["is_autumn"] = base["season"].eq("Autumn").astype(int)
    keep_risk = ["node", "forecast_origin", "target_timestamp", "horizon", "probability_price_gt_p95", "risk_label", "actual_extreme_p95_flag", "actual_extreme_300_flag"]
    df = base.merge(risk[keep_risk], on=["node", "forecast_origin", "target_timestamp", "horizon"], how="inner")
    if df.empty:
        raise ValueError("No joined horizon == 24 rows between 9C and 9A")
    df["risk_bucket"] = df["risk_label"].map(RISK_BUCKET_MAP).fillna("Low/Medium")
    df["residual"] = df["actual_price"] - df["p50_prediction"]
    df["actual_above_300_flag"] = (df["actual_price"] > THRESHOLD).astype(int)
    return df


def fit_gpd(values: pd.Series, threshold: float = THRESHOLD) -> dict[str, float] | None:
    excess = pd.to_numeric(values, errors="coerce").dropna()
    excess = excess[excess > 0]
    if len(excess) < MIN_EXCEEDANCES:
        return None
    shape, loc, scale = genpareto.fit(excess.to_numpy(), floc=0)
    out = {"shape": float(shape), "scale": float(scale), "exceedances": int(len(excess))}
    for q in TAIL_Q:
        out[f"tail_p{int(q*100)}"] = float(threshold + genpareto.ppf(q, shape, loc=0, scale=scale))
    return out


def segment_key(row: pd.Series, variant: str, fallback_level: int = 0) -> tuple:
    if variant == "global":
        return ("GLOBAL",)
    if variant == "seasonal":
        return ("Autumn" if row["is_autumn"] == 1 else "Non-Autumn",)
    if variant == "risk_conditional":
        return (row["risk_bucket"],)
    if variant == "combined_conditional":
        if fallback_level == 0:
            return (row["node"], "Autumn" if row["is_autumn"] == 1 else "Non-Autumn", row["risk_bucket"])
        if fallback_level == 1:
            return ("Autumn" if row["is_autumn"] == 1 else "Non-Autumn", row["risk_bucket"])
        if fallback_level == 2:
            return (row["risk_bucket"],)
        return ("GLOBAL",)
    return ("GLOBAL",)


def fit_variant_models(cal: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[tuple, dict]], list[dict]]:
    registry: dict[str, dict[tuple, dict]] = {v: {} for v in VARIANTS}
    rows, logs = [], []

    def add_model(variant: str, key: tuple, subset: pd.DataFrame, values: pd.Series, threshold_for_tail: float, fallback: str, segment_definition: str):
        fitted = fit_gpd(values, threshold_for_tail)
        obs = int(len(subset))
        exc = int((values > 0).sum())
        if fitted is None:
            logs.append({"variant": variant, "segment": "|".join(map(str, key)), "observations": obs, "exceedances": exc, "message": "insufficient exceedances"})
            return
        model = {**fitted, "threshold": threshold_for_tail, "observations": obs, "fallback_level_used": fallback, "segment_definition": segment_definition}
        registry[variant][key] = model
        rows.append({
            "variant": variant,
            "segment_definition": segment_definition,
            "node": key[0] if variant == "combined_conditional" and len(key) == 3 else np.nan,
            "season": next((x for x in key if x in ["Autumn", "Non-Autumn"]), np.nan),
            "risk_bucket": next((x for x in key if x in ["Low/Medium", "High/Extreme"]), np.nan),
            "threshold": threshold_for_tail,
            "observations": obs,
            "exceedances": exc,
            "exceedance_rate": exc / max(1, obs),
            "shape": model["shape"],
            "scale": model["scale"],
            "fallback_level_used": fallback,
        })

    add_model("global", ("GLOBAL",), cal, cal["actual_price"] - THRESHOLD, THRESHOLD, "global", "all rows")
    for is_autumn, group in cal.groupby("is_autumn"):
        key = ("Autumn" if is_autumn == 1 else "Non-Autumn",)
        add_model("seasonal", key, group, group["actual_price"] - THRESHOLD, THRESHOLD, "direct", "season")
    for bucket, group in cal.groupby("risk_bucket"):
        add_model("risk_conditional", (bucket,), group, group["actual_price"] - THRESHOLD, THRESHOLD, "direct", "risk_bucket")
    add_model("residual", ("GLOBAL",), cal[(cal["actual_price"] > THRESHOLD) & (cal["residual"] > 0)], cal.loc[(cal["actual_price"] > THRESHOLD) & (cal["residual"] > 0), "residual"], 0.0, "global", "positive residual and price > 300")

    for (node, is_autumn, bucket), group in cal.groupby(["node", "is_autumn", "risk_bucket"]):
        key = (node, "Autumn" if is_autumn == 1 else "Non-Autumn", bucket)
        add_model("combined_conditional", key, group, group["actual_price"] - THRESHOLD, THRESHOLD, "node+season+risk_bucket", "node+season+risk_bucket")
    for (is_autumn, bucket), group in cal.groupby(["is_autumn", "risk_bucket"]):
        key = ("Autumn" if is_autumn == 1 else "Non-Autumn", bucket)
        add_model("combined_conditional", key, group, group["actual_price"] - THRESHOLD, THRESHOLD, "season+risk_bucket", "season+risk_bucket")
    for bucket, group in cal.groupby("risk_bucket"):
        add_model("combined_conditional", (bucket,), group, group["actual_price"] - THRESHOLD, THRESHOLD, "risk_bucket", "risk_bucket")
    registry["combined_conditional"][("GLOBAL",)] = registry["global"][("GLOBAL",)]
    return pd.DataFrame(rows), registry, logs


def lookup_model(row: pd.Series, variant: str, registry: dict[str, dict[tuple, dict]]) -> tuple[dict, str]:
    if variant == "global" or variant == "residual":
        return registry[variant][("GLOBAL",)], "global"
    if variant == "seasonal":
        key = segment_key(row, variant)
        return registry[variant].get(key, registry["global"][("GLOBAL",)]), "direct" if key in registry[variant] else "global"
    if variant == "risk_conditional":
        key = segment_key(row, variant)
        return registry[variant].get(key, registry["global"][("GLOBAL",)]), "direct" if key in registry[variant] else "global"
    for level, name in [(0, "node+season+risk_bucket"), (1, "season+risk_bucket"), (2, "risk_bucket"), (3, "global")]:
        key = segment_key(row, "combined_conditional", level)
        if key in registry["combined_conditional"]:
            return registry["combined_conditional"][key], name
    return registry["global"][("GLOBAL",)], "global"


def predict(test: pd.DataFrame, registry: dict[str, dict[tuple, dict]]) -> pd.DataFrame:
    out = test[["target_timestamp", "node", "actual_price", "p50_prediction", "risk_label", "probability_price_gt_p95", "season", "is_autumn", "risk_bucket", "actual_above_300_flag"]].copy()
    for variant in VARIANTS:
        vals = {q: [] for q in TAIL_Q}
        fallbacks = []
        for _, row in test.iterrows():
            model, fallback = lookup_model(row, variant, registry)
            fallbacks.append(fallback)
            for q in TAIL_Q:
                val = model[f"tail_p{int(q*100)}"]
                if variant == "residual":
                    val = row["p50_prediction"] + val
                vals[q].append(val)
        for q in TAIL_Q:
            out[f"evt_tail_p{int(q*100)}_{variant}"] = vals[q]
        out[f"fallback_used_{variant}"] = fallbacks
    return out


def evaluate_variant(pred: pd.DataFrame, variant: str, subset_name: str, subset: pd.DataFrame, model_summary: pd.DataFrame) -> dict:
    tail90 = subset[f"evt_tail_p90_{variant}"]
    tail95 = subset[f"evt_tail_p95_{variant}"]
    actual = subset["actual_price"]
    exceed = subset["actual_above_300_flag"].eq(1)
    pred_exceed = tail90 >= THRESHOLD
    seg_shapes = model_summary.loc[model_summary["variant"].eq(variant), "shape"]
    fallback_cols = [c for c in subset.columns if c == f"fallback_used_{variant}"]
    fallback_rate = float((subset[fallback_cols[0]] != "direct").mean()) if fallback_cols else 0.0
    return {
        "variant": variant,
        "subset": subset_name,
        "rows": int(len(subset)),
        "actual_exceedances": int(exceed.sum()),
        "coverage_tail_p90": float((actual <= tail90).mean()),
        "coverage_tail_p95": float((actual <= tail95).mean()),
        "MAE_tail_vs_actual_gt300_only": float((actual[exceed] - subset.loc[exceed, f"evt_tail_p50_{variant}"]).abs().mean()) if exceed.any() else np.nan,
        "MAE_p50_baseline_gt300_only": float((actual[exceed] - subset.loc[exceed, "p50_prediction"]).abs().mean()) if exceed.any() else np.nan,
        "recall_gt300_tail_p90_signal": float((pred_exceed & exceed).sum() / max(1, exceed.sum())),
        "precision_gt300_tail_p90_signal": float((pred_exceed & exceed).sum() / max(1, pred_exceed.sum())),
        "shape_parameter_variance": float(seg_shapes.var()) if len(seg_shapes) > 1 else 0.0,
        "data_sufficiency_score": float(1.0 - fallback_rate),
        "fallback_rate": fallback_rate,
    }


def evaluate(pred: pd.DataFrame, model_summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    subsets = {
        "overall": pred,
        "autumn": pred[pred["is_autumn"].eq(1)],
        "high_risk": pred[pred["risk_bucket"].eq("High/Extreme")],
    }
    for variant in VARIANTS:
        for name, subset in subsets.items():
            if subset.empty:
                continue
            rows.append(evaluate_variant(pred, variant, name, subset, model_summary))
    eval_df = pd.DataFrame(rows)
    comp = eval_df[eval_df["subset"].eq("overall")].copy()
    comp["stability_score"] = 1 / (1 + comp["shape_parameter_variance"].fillna(0))
    comp = comp[["variant", "coverage_tail_p90", "coverage_tail_p95", "MAE_tail_vs_actual_gt300_only", "recall_gt300_tail_p90_signal", "precision_gt300_tail_p90_signal", "stability_score", "data_sufficiency_score"]]
    return eval_df, comp


def make_plots(outdir: Path, cal: pd.DataFrame, pred: pd.DataFrame) -> None:
    plot_dir = outdir / "evt12_diagnostic_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    excess = cal.loc[cal["actual_price"] > THRESHOLD, "actual_price"] - THRESHOLD
    plt.figure(figsize=(8, 5)); plt.hist(excess, bins=50); plt.title("Exceedance histogram > $300"); plt.tight_layout(); plt.savefig(plot_dir / "exceedance_histogram_global.png", dpi=150); plt.close()
    sorted_excess = np.sort(excess)
    probs = (np.arange(1, len(sorted_excess)+1)-0.5)/len(sorted_excess)
    shape, loc, scale = genpareto.fit(sorted_excess, floc=0)
    theoretical = genpareto.ppf(probs, shape, loc=0, scale=scale)
    plt.figure(figsize=(6, 6)); plt.scatter(theoretical, sorted_excess, s=6, alpha=.5); plt.plot([0, max(sorted_excess)], [0, max(sorted_excess)], color="black"); plt.title("QQ plot global > $300"); plt.tight_layout(); plt.savefig(plot_dir / "qq_plot_global.png", dpi=150); plt.close()
    plt.figure(figsize=(7,5)); plt.scatter(pred["actual_price"], pred["evt_tail_p90_global"], s=5, alpha=.3); plt.xlabel("Actual"); plt.ylabel("Global EVT p90"); plt.tight_layout(); plt.savefig(plot_dir / "actual_vs_tail_p90_scatter.png", dpi=150); plt.close()
    plt.figure(figsize=(7,5)); plt.scatter(cal["actual_price"], cal["actual_price"]-cal["p50_prediction"], s=5, alpha=.3); plt.xlabel("Price"); plt.ylabel("Residual"); plt.tight_layout(); plt.savefig(plot_dir / "residual_vs_price.png", dpi=150); plt.close()
    pred.boxplot(column="evt_tail_p90_combined_conditional", by="is_autumn", figsize=(7,5)); plt.suptitle(""); plt.title("Autumn vs non-Autumn tail estimates"); plt.tight_layout(); plt.savefig(plot_dir / "autumn_vs_non_autumn_tail.png", dpi=150); plt.close()
    pred.boxplot(column="evt_tail_p90_combined_conditional", by="risk_bucket", figsize=(7,5)); plt.suptitle(""); plt.title("Risk bucket tail estimates"); plt.tight_layout(); plt.savefig(plot_dir / "risk_bucket_tail_comparison.png", dpi=150); plt.close()
    pred[[f"evt_tail_p90_{v}" for v in VARIANTS]].plot(kind="box", figsize=(10,5)); plt.title("Distribution of tail p90 estimates"); plt.tight_layout(); plt.savefig(plot_dir / "tail_estimate_distribution.png", dpi=150); plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 12: EVT robustness and conditional tail modelling.")
    parser.add_argument("--base-file", default="Experiments/Experiment 9C/outputs_exp9c_autumn_calibration/calibrated_predictions_exp9c.csv")
    parser.add_argument("--risk-file", default="Experiments/Experiment 9A/outputs_exp9a_risk_model/risk_predictions.csv")
    parser.add_argument("--output-dir", default="Experiments/Experiment12_EVT")
    args = parser.parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    df = load_data(Path(args.base_file), Path(args.risk_file))
    cal = df[df["split"].eq("validation")].copy()
    test = df[df["split"].eq("test") & df["target_timestamp"].dt.year.eq(2025)].copy()
    if cal.empty or test.empty:
        raise ValueError("Need validation rows for EVT fitting and 2025 test rows for evaluation")
    model_summary, registry, logs = fit_variant_models(cal)
    pred = predict(test, registry)
    eval_df, comp = evaluate(pred, model_summary)
    make_plots(outdir, cal, pred)
    model_summary.to_csv(outdir / "evt12_model_summary.csv", index=False)
    pred.to_csv(outdir / "evt12_predictions_2025_h24.csv", index=False)
    eval_df.to_csv(outdir / "evt12_evaluation_summary.csv", index=False)
    comp.to_csv(outdir / "evt12_variant_comparison.csv", index=False)
    (outdir / "evt12_fallback_logs.json").write_text(json.dumps(logs, indent=2, default=str), encoding="utf-8")
    overall = eval_df[eval_df["subset"].eq("overall")].sort_values(["MAE_tail_vs_actual_gt300_only", "fallback_rate"]).iloc[0]
    autumn = eval_df[eval_df["subset"].eq("autumn")].sort_values(["MAE_tail_vs_actual_gt300_only", "fallback_rate"]).iloc[0]
    high = eval_df[eval_df["subset"].eq("high_risk")].sort_values(["MAE_tail_vs_actual_gt300_only", "fallback_rate"]).iloc[0]
    global_mae = float(eval_df[(eval_df["variant"]=="global") & (eval_df["subset"]=="overall")]["MAE_tail_vs_actual_gt300_only"].iloc[0])
    residual_mae = float(eval_df[(eval_df["variant"]=="residual") & (eval_df["subset"]=="overall")]["MAE_tail_vs_actual_gt300_only"].iloc[0])
    summary = {
        "source_files": {"base_file": args.base_file, "risk_file": args.risk_file},
        "horizon": 24,
        "threshold": THRESHOLD,
        "min_exceedances": MIN_EXCEEDANCES,
        "best_performing_variant_overall": overall.to_dict(),
        "best_performing_variant_autumn": autumn.to_dict(),
        "best_performing_variant_high_risk": high.to_dict(),
        "conditional_evt_outperforms_global": bool(float(overall["MAE_tail_vs_actual_gt300_only"]) < global_mae and overall["variant"] != "global"),
        "residual_evt_improves_tail_estimation": bool(residual_mae < global_mae),
        "recommended_evt_configuration": str(overall["variant"]),
        "fallback_log_count": len(logs),
    }
    (outdir / "experiment12_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("\nRecommended EVT model")
    print(summary["recommended_evt_configuration"])
    print("\nWhy it is better")
    print(f"Lowest overall conditional MAE on >$300 rows: {overall['MAE_tail_vs_actual_gt300_only']:.2f}")
    print("\nWhere it still fails")
    print("EVT tail estimates remain conservative and should be used as severity context, not a point forecast.")
    print("\nWhether to replace Experiment 10 EVT")
    print("Yes for robustness testing if the selected variant improves MAE; otherwise keep fixed-$300 global EVT as simpler baseline.")
    print("\nVariant comparison")
    print(comp.to_string(index=False))


if __name__ == "__main__":
    main()
