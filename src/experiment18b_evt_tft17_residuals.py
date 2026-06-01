from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import genpareto

from pytorch_forecasting import TemporalFusionTransformer

from src.experiment17_tft_observed_history_leakage_safe import (
    build_datasets,
    build_timeline_frame,
    conformal_calibrate_raw,
    predict_h24,
)


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "Experiments/Experiment18B_EVT_TFT17Residuals"
PLOT_DIR = OUT_DIR / "diagnostic_plots"

EXP17 = ROOT / "Experiments/Experiment17_TFTObservedHistoryLeakageSafe/experiment17_tft_predictions_2025_h24.csv"
EXP17_CKPT = ROOT / "Experiments/Experiment17_TFTObservedHistoryLeakageSafe/models/experiment17_tft_best.ckpt"
EXP9A = ROOT / "Experiments/Experiment 9A/outputs_exp9a_risk_model/risk_predictions.csv"
EXP12_MODEL = ROOT / "Experiments/Experiment12_EVT/evt12_model_summary.csv"
EXP12_EVAL = ROOT / "Experiments/Experiment12_EVT/evt12_evaluation_summary.csv"

THRESHOLD = 300.0
MIN_EXCEEDANCES = 100
TAIL_Q = [0.50, 0.75, 0.90, 0.95]
RISK_BUCKET_MAP = {"Low": "Low/Medium", "Medium": "Low/Medium", "High": "High/Extreme", "Extreme": "High/Extreme"}


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required input missing: {path}")


def exp17_args() -> SimpleNamespace:
    return SimpleNamespace(
        final_prices_dir="Data/FinalEnergyPrices",
        dispatch_dir="Data/NodalPricesandVolumes",
        cleared_offers_dir="Data/ClearedOffers",
        offers_dir="Data/Offers",
        gxp_ranking_file="Data/NetworkSupplyPoints/GXPsrankedbyDemand.csv",
        validated_signals_file="Experiments/Experiment 9/outputs_exp9_base_forecast/DemandGenerationValidated_2023_2025.csv",
        experiment9c="Experiments/Experiment 9C/outputs_exp9c_autumn_calibration/calibrated_predictions_exp9c.csv",
        experiment11c="Experiments/Experiment11C_FalseActionReduction/decision_layer_11c_dataset_2025_h24.csv",
        experiment15_predictions="Experiments/Experiment15_TFTUncappedBaseForecast/experiment15_tft_uncapped_predictions_2025_h24.csv",
        experiment16_predictions="Experiments/Experiment16_TFTUncappedLeakageSafe/experiment16_tft_uncapped_leakage_safe_predictions_2025_h24.csv",
        experiment14_predictions="Experiments/Experiment14_TFTBaseForecast/experiment14_tft_predictions_2025_h24.csv",
        top_n=3,
        start_date="2023-01-01",
        end_date="2025-12-31",
        output_dir=str(OUT_DIR),
        encoder_length=96,
        batch_size=256,
        max_epochs=8,
        early_stop_patience=2,
        hidden_size=16,
        hidden_continuous_size=8,
        attention_heads=1,
        dropout=0.10,
        learning_rate=0.01,
        accelerator="cpu",
        reuse_predictions=False,
        reuse_checkpoint=True,
    )


def load_or_generate_exp17_predictions() -> pd.DataFrame:
    """Experiment 17 only saved test rows; generate validation predictions from the saved checkpoint if needed."""
    require(EXP17)
    test = pd.read_csv(EXP17, parse_dates=["forecast_origin", "target_timestamp"])
    if test["split"].eq("validation").any():
        return test

    cache = OUT_DIR / "experiment17_validation_and_test_predictions_h24.csv"
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["forecast_origin", "target_timestamp"])

    require(EXP17_CKPT)
    args = exp17_args()
    timeline, features, _summary = build_timeline_frame(args, OUT_DIR)
    _train_ds, val_ds, _test_ds = build_datasets(timeline, features, args.encoder_length)
    model = TemporalFusionTransformer.load_from_checkpoint(EXP17_CKPT)
    val_pred = predict_h24(model, val_ds, timeline, "validation", args)
    all_pred, _calibration = conformal_calibrate_raw(pd.concat([val_pred, test], ignore_index=True))
    all_pred.to_csv(cache, index=False)
    return all_pred


def load_data() -> pd.DataFrame:
    for path in [EXP9A]:
        require(path)
    base = load_or_generate_exp17_predictions()
    risk = pd.read_csv(EXP9A, parse_dates=["forecast_origin", "target_timestamp"])

    if not base["horizon"].eq(24).any() or not risk["horizon"].eq(24).any():
        raise RuntimeError("Experiment 18B requires horizon == 24. No fallback allowed.")

    base = base[base["horizon"].eq(24)].copy()
    risk = risk[risk["horizon"].eq(24)].copy()
    base = base.rename(
        columns={
            "p50_tft17_prediction": "p50_prediction",
            "p10_tft17_calibrated": "p10_calibrated",
            "p90_tft17_calibrated": "p90_calibrated",
        }
    )
    keep_risk = [
        "node",
        "forecast_origin",
        "target_timestamp",
        "horizon",
        "probability_price_gt_p95",
        "risk_label",
        "actual_extreme_p95_flag",
        "actual_extreme_300_flag",
    ]
    df = base.merge(risk[keep_risk], on=["node", "forecast_origin", "target_timestamp", "horizon"], how="inner")
    if df.empty:
        raise RuntimeError("No joined rows between Experiment 17 and Experiment 9A.")
    df["risk_bucket"] = df["risk_label"].map(RISK_BUCKET_MAP).fillna("Low/Medium")
    df["actual_above_300_flag"] = (df["actual_price"] > THRESHOLD).astype(int)
    df["residual_tft17"] = df["actual_price"] - df["p50_prediction"]
    return df


def fit_gpd(excess: pd.Series, threshold: float) -> dict[str, float] | None:
    values = pd.to_numeric(excess, errors="coerce").dropna()
    values = values[values > 0]
    if len(values) < MIN_EXCEEDANCES:
        return None
    shape, loc, scale = genpareto.fit(values.to_numpy(), floc=0)
    out = {"shape": float(shape), "scale": float(scale), "exceedances": int(len(values))}
    for q in TAIL_Q:
        out[f"tail_p{int(q * 100)}"] = float(threshold + genpareto.ppf(q, shape, loc=0, scale=scale))
    return out


def add_model(rows: list[dict], registry: dict[tuple, dict], key: tuple, subset: pd.DataFrame, fallback: str) -> None:
    values = subset["residual_tft17"]
    fitted = fit_gpd(values, threshold=0.0)
    obs = int(len(subset))
    exc = int((values > 0).sum())
    if fitted is None:
        rows.append(
            {
                "segment": "|".join(map(str, key)),
                "observations": obs,
                "exceedances": exc,
                "exceedance_rate": exc / max(1, obs),
                "fallback_level_used": "insufficient",
                "shape": np.nan,
                "scale": np.nan,
            }
        )
        return
    model = {
        **fitted,
        "threshold": 0.0,
        "observations": obs,
        "fallback_level_used": fallback,
    }
    registry[key] = model
    rows.append(
        {
            "segment": "|".join(map(str, key)),
            "node": key[0] if len(key) == 3 else np.nan,
            "season": next((x for x in key if x in ["Autumn", "Non-Autumn"]), np.nan),
            "risk_bucket": next((x for x in key if x in ["Low/Medium", "High/Extreme"]), np.nan),
            "threshold": 0.0,
            "observations": obs,
            "exceedances": exc,
            "exceedance_rate": exc / max(1, obs),
            "shape": model["shape"],
            "scale": model["scale"],
            "fallback_level_used": fallback,
            **{f"residual_tail_p{int(q*100)}": model[f"tail_p{int(q*100)}"] for q in TAIL_Q},
        }
    )


def fit_models(cal: pd.DataFrame) -> tuple[pd.DataFrame, dict[tuple, dict], list[dict]]:
    # Fit only on positive residuals during high-price periods; this keeps EVT focused on "worse than TFT expected".
    tail_cal = cal[(cal["actual_price"] > THRESHOLD) & (cal["residual_tft17"] > 0)].copy()
    registry: dict[tuple, dict] = {}
    rows: list[dict] = []
    logs: list[dict] = []

    add_model(rows, registry, ("GLOBAL",), tail_cal, "global")

    for (is_autumn, bucket), subset in tail_cal.groupby(["is_autumn", "risk_bucket"]):
        key = ("Autumn" if is_autumn == 1 else "Non-Autumn", bucket)
        add_model(rows, registry, key, subset, "season+risk_bucket")

    for bucket, subset in tail_cal.groupby("risk_bucket"):
        key = (bucket,)
        add_model(rows, registry, key, subset, "risk_bucket")

    for (node, is_autumn, bucket), subset in tail_cal.groupby(["node", "is_autumn", "risk_bucket"]):
        key = (node, "Autumn" if is_autumn == 1 else "Non-Autumn", bucket)
        add_model(rows, registry, key, subset, "node+season+risk_bucket")

    if ("GLOBAL",) not in registry:
        raise RuntimeError("Global Experiment 18B residual EVT could not be fit; insufficient exceedances.")

    for row in rows:
        if row.get("fallback_level_used") == "insufficient":
            logs.append(row)

    return pd.DataFrame(rows), registry, logs


def lookup(row: pd.Series, registry: dict[tuple, dict]) -> tuple[dict, str]:
    keys = [
        (row["node"], "Autumn" if row["is_autumn"] == 1 else "Non-Autumn", row["risk_bucket"]),
        ("Autumn" if row["is_autumn"] == 1 else "Non-Autumn", row["risk_bucket"]),
        (row["risk_bucket"],),
        ("GLOBAL",),
    ]
    labels = ["node+season+risk_bucket", "season+risk_bucket", "risk_bucket", "global"]
    for key, label in zip(keys, labels):
        if key in registry:
            return registry[key], label
    raise RuntimeError("No EVT fallback model found.")


def predict(test: pd.DataFrame, registry: dict[tuple, dict]) -> pd.DataFrame:
    out = test[
        [
            "target_timestamp",
            "node",
            "forecast_origin",
            "horizon",
            "actual_price",
            "p50_prediction",
            "p10_calibrated",
            "p90_calibrated",
            "probability_price_gt_p95",
            "risk_label",
            "risk_bucket",
            "season",
            "is_autumn",
            "actual_above_300_flag",
            "actual_extreme_p95_flag",
            "actual_extreme_300_flag",
            "residual_tft17",
        ]
    ].copy()
    fallbacks = []
    for q in TAIL_Q:
        out[f"residual_evt_tail_p{int(q * 100)}_exp18b"] = np.nan
        out[f"evt_tail_price_p{int(q * 100)}_exp18b"] = np.nan
    for idx, row in out.iterrows():
        model, fallback = lookup(row, registry)
        fallbacks.append(fallback)
        for q in TAIL_Q:
            residual_tail = model[f"tail_p{int(q * 100)}"]
            out.at[idx, f"residual_evt_tail_p{int(q * 100)}_exp18b"] = residual_tail
            out.at[idx, f"evt_tail_price_p{int(q * 100)}_exp18b"] = row["p50_prediction"] + residual_tail
    out["fallback_used_exp18b"] = fallbacks
    return out


def evaluate_subset(pred: pd.DataFrame, name: str, subset: pd.DataFrame, model_summary: pd.DataFrame) -> dict:
    actual = subset["actual_price"]
    exceed = subset["actual_above_300_flag"].eq(1)
    tail_p50 = subset["evt_tail_price_p50_exp18b"]
    tail_p90 = subset["evt_tail_price_p90_exp18b"]
    tail_p95 = subset["evt_tail_price_p95_exp18b"]
    signal = tail_p90 >= THRESHOLD
    shapes = model_summary["shape"].dropna()
    return {
        "variant": "tft17_residual_evt",
        "subset": name,
        "rows": int(len(subset)),
        "actual_exceedances": int(exceed.sum()),
        "coverage_tail_p90": float((actual <= tail_p90).mean()),
        "coverage_tail_p95": float((actual <= tail_p95).mean()),
        "MAE_tail_vs_actual_gt300_only": float((actual[exceed] - tail_p50[exceed]).abs().mean()) if exceed.any() else np.nan,
        "MAE_p50_baseline_gt300_only": float((actual[exceed] - subset.loc[exceed, "p50_prediction"]).abs().mean()) if exceed.any() else np.nan,
        "recall_gt300_tail_p90_signal": float((signal & exceed).sum() / max(1, exceed.sum())),
        "precision_gt300_tail_p90_signal": float((signal & exceed).sum() / max(1, signal.sum())),
        "shape_parameter_variance": float(shapes.var()) if len(shapes) > 1 else 0.0,
        "data_sufficiency_score": float((subset["fallback_used_exp18b"] != "global").mean()),
        "fallback_rate": float((subset["fallback_used_exp18b"] == "global").mean()),
        "mean_tail_p50": float(tail_p50.mean()),
        "mean_tail_p90": float(tail_p90.mean()),
        "mean_tail_p95": float(tail_p95.mean()),
    }


def evaluate(pred: pd.DataFrame, model_summary: pd.DataFrame) -> pd.DataFrame:
    subsets = {
        "overall": pred,
        "autumn": pred[pred["is_autumn"].eq(1)],
        "non_autumn": pred[pred["is_autumn"].eq(0)],
        "high_risk": pred[pred["risk_bucket"].eq("High/Extreme")],
        "low_medium_risk": pred[pred["risk_bucket"].eq("Low/Medium")],
    }
    return pd.DataFrame([evaluate_subset(pred, name, subset, model_summary) for name, subset in subsets.items() if not subset.empty])


def compare_to_exp12(new_eval: pd.DataFrame, new_model: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    require(EXP12_EVAL)
    require(EXP12_MODEL)
    old_eval = pd.read_csv(EXP12_EVAL)
    old_resid = old_eval[old_eval["variant"].eq("residual")].copy()
    new = new_eval.copy()
    new["source"] = "Experiment18B_TFT17_residual"
    old_resid["source"] = "Experiment12_9C_residual"
    metric_cols = [
        "source",
        "variant",
        "subset",
        "rows",
        "actual_exceedances",
        "coverage_tail_p90",
        "coverage_tail_p95",
        "MAE_tail_vs_actual_gt300_only",
        "MAE_p50_baseline_gt300_only",
        "recall_gt300_tail_p90_signal",
        "precision_gt300_tail_p90_signal",
        "fallback_rate",
    ]
    stacked = pd.concat([old_resid[metric_cols], new[metric_cols]], ignore_index=True)

    rows = []
    for subset in sorted(set(old_resid["subset"]).intersection(set(new["subset"]))):
        old_row = old_resid[old_resid["subset"].eq(subset)].iloc[0]
        new_row = new[new["subset"].eq(subset)].iloc[0]
        rows.append(
            {
                "subset": subset,
                "old_MAE_tail": old_row["MAE_tail_vs_actual_gt300_only"],
                "new_MAE_tail": new_row["MAE_tail_vs_actual_gt300_only"],
                "MAE_tail_change": new_row["MAE_tail_vs_actual_gt300_only"] - old_row["MAE_tail_vs_actual_gt300_only"],
                "old_baseline_MAE_p50": old_row["MAE_p50_baseline_gt300_only"],
                "new_baseline_MAE_p50": new_row["MAE_p50_baseline_gt300_only"],
                "baseline_MAE_p50_change": new_row["MAE_p50_baseline_gt300_only"] - old_row["MAE_p50_baseline_gt300_only"],
                "old_coverage_p90": old_row["coverage_tail_p90"],
                "new_coverage_p90": new_row["coverage_tail_p90"],
                "coverage_p90_change": new_row["coverage_tail_p90"] - old_row["coverage_tail_p90"],
                "old_precision_tail_signal": old_row["precision_gt300_tail_p90_signal"],
                "new_precision_tail_signal": new_row["precision_gt300_tail_p90_signal"],
                "precision_tail_signal_change": new_row["precision_gt300_tail_p90_signal"] - old_row["precision_gt300_tail_p90_signal"],
            }
        )
    delta = pd.DataFrame(rows)
    return stacked, delta


def make_plots(cal: pd.DataFrame, pred: pd.DataFrame, comparison_delta: pd.DataFrame) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    vals = cal.loc[(cal["actual_price"] > THRESHOLD) & (cal["residual_tft17"] > 0), "residual_tft17"]
    ax.hist(vals, bins=60, color="#2563eb", alpha=0.75)
    ax.set_title("Experiment 18B Positive TFT17 Residuals During >$300 Events")
    ax.set_xlabel("actual - TFT17 P50")
    ax.set_ylabel("Rows")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "tft17_positive_residual_exceedance_histogram.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.scatter(pred["actual_price"], pred["evt_tail_price_p90_exp18b"], s=5, alpha=0.3)
    ax.plot([0, pred["actual_price"].max()], [0, pred["actual_price"].max()], color="#111827", linewidth=1)
    ax.set_title("Actual Price vs Experiment 18B EVT Tail P90")
    ax.set_xlabel("Actual price")
    ax.set_ylabel("EVT tail p90 price")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "actual_vs_exp18b_tail_p90.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    plot = comparison_delta.set_index("subset")[["old_MAE_tail", "new_MAE_tail"]]
    plot.plot(kind="bar", ax=ax)
    ax.set_title("Residual EVT MAE: Experiment 12 vs 18B")
    ax.set_ylabel("MAE on actual > $300")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "evt_mae_comparison_exp12_vs_exp18b.png")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    cal = df[df["split"].eq("validation")].copy()
    test = df[(df["split"].eq("test")) & (df["target_timestamp"].dt.year.eq(2025))].copy()
    if cal.empty or test.empty:
        raise RuntimeError("Need validation rows for fitting and 2025 test rows for evaluation.")

    model_summary, registry, logs = fit_models(cal)
    pred = predict(test, registry)
    eval_df = evaluate(pred, model_summary)
    comparison, delta = compare_to_exp12(eval_df, model_summary)
    make_plots(cal, pred, delta)

    model_summary.to_csv(OUT_DIR / "evt18b_model_summary.csv", index=False)
    pred.to_csv(OUT_DIR / "evt18b_predictions_2025_h24.csv", index=False)
    eval_df.to_csv(OUT_DIR / "evt18b_evaluation_summary.csv", index=False)
    comparison.to_csv(OUT_DIR / "evt18b_vs_evt12_comparison.csv", index=False)
    delta.to_csv(OUT_DIR / "evt18b_vs_evt12_delta.csv", index=False)
    (OUT_DIR / "evt18b_fallback_logs.json").write_text(json.dumps(logs, indent=2))

    overall_delta = delta[delta["subset"].eq("overall")].iloc[0].to_dict()
    summary = {
        "experiment": "Experiment 18B - EVT recalibrated on Experiment 17 residuals",
        "uses_existing_outputs_only": True,
        "horizon": 24,
        "threshold": THRESHOLD,
        "fit_definition": "Fit GPD on validation rows where actual_price > 300 and residual_tft17 = actual_price - TFT17_P50 > 0.",
        "rows": {
            "calibration": int(len(cal)),
            "test": int(len(test)),
        },
        "source_files": {
            "experiment17": str(EXP17),
            "experiment9a": str(EXP9A),
            "experiment12_model_comparison": str(EXP12_MODEL),
            "experiment12_eval_comparison": str(EXP12_EVAL),
        },
        "overall_delta_vs_experiment12_residual_evt": overall_delta,
        "does_tft17_residual_evt_improve_tail_mae": bool(overall_delta["MAE_tail_change"] < 0),
        "does_tft17_base_reduce_gt300_baseline_mae": bool(overall_delta["baseline_MAE_p50_change"] < 0),
        "outputs": {
            "model_summary": str(OUT_DIR / "evt18b_model_summary.csv"),
            "predictions": str(OUT_DIR / "evt18b_predictions_2025_h24.csv"),
            "evaluation": str(OUT_DIR / "evt18b_evaluation_summary.csv"),
            "comparison": str(OUT_DIR / "evt18b_vs_evt12_comparison.csv"),
            "delta": str(OUT_DIR / "evt18b_vs_evt12_delta.csv"),
            "plots": str(PLOT_DIR),
        },
    }
    (OUT_DIR / "experiment18b_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
