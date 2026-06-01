from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


SEASON_ORDER = ["Summer", "Autumn", "Winter", "Spring"]
SEASON_COLORS = {
    "Summer": "#d95f02",
    "Autumn": "#7570b3",
    "Winter": "#1b9e77",
    "Spring": "#66a61e",
}


def season_from_month(month: int) -> str:
    if month in (12, 1, 2):
        return "Summer"
    if month in (3, 4, 5):
        return "Autumn"
    if month in (6, 7, 8):
        return "Winter"
    return "Spring"


def build_profile(df: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(df["target_timestamp"])
    df = df.copy()
    df["hour_of_day"] = ts.dt.hour
    df["trading_period"] = ((ts.dt.hour * 60 + ts.dt.minute) // 30 + 1).astype(int)
    df["season"] = ts.dt.month.map(season_from_month)
    df["is_high"] = df["selected_risk_label"].eq("High").astype(int)
    df["is_extreme"] = df["selected_risk_label"].eq("Extreme").astype(int)
    profile = (
        df.groupby(["season", "trading_period"], as_index=False)
        .agg(
            avg_probability_p95=("probability_price_gt_p95", "mean"),
            pct_high=("is_high", lambda s: float(s.mean() * 100)),
            pct_extreme=("is_extreme", lambda s: float(s.mean() * 100)),
            avg_actual_price=("target_price", "mean"),
            p95_event_rate=("actual_extreme_p95_flag", lambda s: float(s.mean() * 100)),
            rows=("target_price", "size"),
        )
    )
    profile["season"] = pd.Categorical(profile["season"], categories=SEASON_ORDER, ordered=True)
    return profile.sort_values(["season", "trading_period"])


def plot_line(profile: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    available = [season for season in SEASON_ORDER if season in set(profile["season"].astype(str))]
    for season in available:
        subset = profile[profile["season"].astype(str).eq(season)]
        ax.plot(
            subset["trading_period"],
            subset["avg_probability_p95"],
            label=season,
            color=SEASON_COLORS[season],
            linewidth=2,
        )
    ax.set_title("Typical Day Price-Risk Profile by Season")
    ax.set_xlabel("Trading period")
    ax.set_ylabel("Average probability price > p95")
    ax.set_xlim(1, 48)
    ax.grid(True, alpha=0.25)
    ax.legend(title="Season")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_heatmap(profile: pd.DataFrame, output: Path) -> None:
    heat = profile.pivot(index="season", columns="trading_period", values="avg_probability_p95")
    available = [season for season in SEASON_ORDER if season in set(profile["season"].astype(str))]
    heat = heat.reindex(available)
    fig, ax = plt.subplots(figsize=(14, 4.5))
    im = ax.imshow(heat.values, aspect="auto", cmap="YlOrRd")
    ax.set_title("Seasonal Daily Risk Heatmap")
    ax.set_xlabel("Trading period")
    ax.set_ylabel("Season")
    ax.set_xticks(list(range(0, 48, 4)))
    ax.set_xticklabels([str(i) for i in range(1, 49, 4)])
    ax.set_yticks(range(len(available)))
    ax.set_yticklabels(available)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Average probability price > p95")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def insights(profile: pd.DataFrame) -> dict[str, object]:
    rows = []
    available = [season for season in SEASON_ORDER if season in set(profile["season"].astype(str))]
    for season in available:
        subset = profile[profile["season"].astype(str).eq(season)]
        if subset.empty:
            continue
        peak = subset.sort_values("avg_probability_p95", ascending=False).head(3)
        low = subset.sort_values("avg_probability_p95", ascending=True).head(3)
        rows.append(
            {
                "season": season,
                "peak_periods": peak[["trading_period", "avg_probability_p95", "pct_extreme", "avg_actual_price"]].to_dict(orient="records"),
                "lowest_periods": low[["trading_period", "avg_probability_p95", "pct_extreme", "avg_actual_price"]].to_dict(orient="records"),
                "peak_probability": float(peak["avg_probability_p95"].iloc[0]),
                "lowest_probability": float(low["avg_probability_p95"].iloc[0]),
            }
        )
    peak_period_sets = [tuple(item["trading_period"] for item in row["peak_periods"]) for row in rows]
    return {
        "by_season": rows,
        "available_seasons": available,
        "missing_seasons": [season for season in SEASON_ORDER if season not in available],
        "note": "Profile is based on Experiment 8B risk_predictions_with_labels.csv, which contains the Experiment 8A test window only.",
        "peaks_consistent": len(set(peak_period_sets)) == 1,
        "highest_season": max(rows, key=lambda r: r["peak_probability"])["season"] if rows else None,
        "lowest_season": min(rows, key=lambda r: r["peak_probability"])["season"] if rows else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 8B seasonal daily risk profiles.")
    parser.add_argument("--input-file", default="Experiments/Experiment 8B/outputs_exp8b_decision_calibration/risk_predictions_with_labels.csv")
    parser.add_argument("--output-dir", default="Experiments/Experiment 8B/outputs_exp8b_decision_calibration")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input_file)
    profile = build_profile(df)
    profile.to_csv(output_dir / "seasonal_daily_risk_profile.csv", index=False)
    plot_line(profile, output_dir / "seasonal_risk_line_plot.png")
    plot_heatmap(profile, output_dir / "seasonal_risk_heatmap.png")
    summary = insights(profile)
    (output_dir / "seasonal_daily_risk_profile_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for row in summary["by_season"]:
        print(f"\n{row['season']}")
        print("Peak risk periods:")
        for item in row["peak_periods"]:
            print(
                f"  TP {int(item['trading_period'])}: "
                f"avg_prob={item['avg_probability_p95']:.3f}, "
                f"pct_extreme={item['pct_extreme']:.1f}%, "
                f"avg_price={item['avg_actual_price']:.2f}"
            )
        print("Lowest risk periods:")
        for item in row["lowest_periods"]:
            print(
                f"  TP {int(item['trading_period'])}: "
                f"avg_prob={item['avg_probability_p95']:.3f}, "
                f"pct_extreme={item['pct_extreme']:.1f}%, "
                f"avg_price={item['avg_actual_price']:.2f}"
            )
    print(f"\nHighest seasonal peak: {summary['highest_season']}")
    print(f"Lowest seasonal peak: {summary['lowest_season']}")
    print(f"Peak periods consistent across seasons: {summary['peaks_consistent']}")


if __name__ == "__main__":
    main()
