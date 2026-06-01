from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "Experiments/Experiment18B_EVT_TFT17Residuals/evt18b_predictions_2025_h24.csv"
OUT_DIR = ROOT / "Experiments/Inspection/EVT_Benefit_Scenarios_2025"
PLOT_DIR = OUT_DIR / "graphs"

RANDOM_SEED = 20260529
N_PER_NODE = 20


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required input missing: {path}")


def main() -> None:
    require(INPUT)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT, parse_dates=["forecast_origin", "target_timestamp"])
    df = df[df["horizon"].eq(24)].copy()
    if df.empty:
        raise RuntimeError("No horizon == 24 rows found in Experiment 18B predictions.")

    # EVT is a tail severity layer, so inspect periods where it can matter most.
    candidates = df[df["actual_price"].gt(300)].copy()
    if candidates.empty:
        raise RuntimeError("No actual > $300 rows found for EVT benefit inspection.")

    samples = []
    for node, part in candidates.groupby("node"):
        n = min(N_PER_NODE, len(part))
        sample = part.sample(n=n, random_state=RANDOM_SEED).sort_values("target_timestamp").copy()
        sample["sample_rank_for_plot"] = range(1, len(sample) + 1)
        samples.append(sample)

    selected = pd.concat(samples, ignore_index=True)
    selected["actual_minus_tft17_p50"] = selected["actual_price"] - selected["p50_prediction"]
    selected["actual_minus_evt_tail_p90"] = selected["actual_price"] - selected["evt_tail_price_p90_exp18b"]
    selected["actual_minus_evt_tail_p95"] = selected["actual_price"] - selected["evt_tail_price_p95_exp18b"]
    selected["evt_p90_abs_error"] = selected["actual_minus_evt_tail_p90"].abs()
    selected["tft17_p50_abs_error"] = selected["actual_minus_tft17_p50"].abs()
    selected["evt_p90_error_improvement_vs_p50"] = selected["tft17_p50_abs_error"] - selected["evt_p90_abs_error"]

    keep_cols = [
        "node",
        "sample_rank_for_plot",
        "forecast_origin",
        "target_timestamp",
        "horizon",
        "season",
        "is_autumn",
        "risk_label",
        "risk_bucket",
        "probability_price_gt_p95",
        "actual_price",
        "p50_prediction",
        "p10_calibrated",
        "p90_calibrated",
        "residual_tft17",
        "evt_tail_price_p50_exp18b",
        "evt_tail_price_p75_exp18b",
        "evt_tail_price_p90_exp18b",
        "evt_tail_price_p95_exp18b",
        "fallback_used_exp18b",
        "actual_minus_tft17_p50",
        "actual_minus_evt_tail_p90",
        "actual_minus_evt_tail_p95",
        "tft17_p50_abs_error",
        "evt_p90_abs_error",
        "evt_p90_error_improvement_vs_p50",
    ]
    selected[keep_cols].to_csv(OUT_DIR / "evt_benefit_random_20_per_gxp_2025.csv", index=False)

    summary = (
        selected.groupby("node")
        .agg(
            sampled_rows=("actual_price", "size"),
            avg_actual_price=("actual_price", "mean"),
            avg_tft17_p50=("p50_prediction", "mean"),
            avg_evt_tail_p90=("evt_tail_price_p90_exp18b", "mean"),
            avg_evt_tail_p95=("evt_tail_price_p95_exp18b", "mean"),
            avg_tft17_p50_abs_error=("tft17_p50_abs_error", "mean"),
            avg_evt_p90_abs_error=("evt_p90_abs_error", "mean"),
            avg_evt_p90_error_improvement_vs_p50=("evt_p90_error_improvement_vs_p50", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(OUT_DIR / "evt_benefit_random_20_summary_by_gxp.csv", index=False)

    for node, part in selected.groupby("node"):
        part = part.sort_values("sample_rank_for_plot")
        labels = part["target_timestamp"].dt.strftime("%Y-%m-%d\n%H:%M")
        x = part["sample_rank_for_plot"]

        fig, ax = plt.subplots(figsize=(15, 7), dpi=150)
        ax.plot(x, part["actual_price"], marker="o", linewidth=2.2, label="Actual price", color="#111827")
        ax.plot(x, part["p50_prediction"], marker="o", linewidth=1.7, label="TFT17 P50", color="#2563eb")
        ax.plot(x, part["evt_tail_price_p90_exp18b"], marker="o", linewidth=1.8, label="Residual EVT tail P90", color="#dc2626")
        ax.plot(x, part["evt_tail_price_p95_exp18b"], marker="o", linewidth=1.5, label="Residual EVT tail P95", color="#7c2d12")
        ax.fill_between(
            x,
            part["evt_tail_price_p75_exp18b"],
            part["evt_tail_price_p95_exp18b"],
            color="#fca5a5",
            alpha=0.20,
            label="EVT P75-P95 band",
        )
        ax.axhline(300, color="#6b7280", linestyle="--", linewidth=1, label="$300 threshold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_title(f"{node}: 20 Random 2025 High-Price Scenarios - Actual vs Residual EVT Severity")
        ax.set_xlabel("Selected scenario target timestamp")
        ax.set_ylabel("Price ($/MWh)")
        ax.grid(True, color="#e5e7eb", linewidth=0.8)
        ax.legend(loc="upper left", ncols=2)
        fig.tight_layout()
        fig.savefig(PLOT_DIR / f"{node}_evt_actual_vs_predicted_20_scenarios.png")
        plt.close(fig)

    print(f"Saved scenario CSV: {OUT_DIR / 'evt_benefit_random_20_per_gxp_2025.csv'}")
    print(f"Saved summary CSV: {OUT_DIR / 'evt_benefit_random_20_summary_by_gxp.csv'}")
    print(f"Saved graphs under: {PLOT_DIR}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
