from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.experiment4 import read_top_gxps
from src.load_data import discover_csv_files, parse_trading_datetime, standardize_column_name


THRESHOLDS = [50, 75, 100, 125, 150, 175, 200, 250, 300, 400, 500]
EPSILON = 1e-6


def read_locked_validated_signals(path: Path, start_date: str, end_date: str) -> pd.DataFrame:
    df = pd.read_csv(path).rename(columns=standardize_column_name)
    required = {"tradingdate", "tradingperiodnumber", "validated_system_demand_mw", "validated_system_generation_mw"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path} is missing required columns: {sorted(required - set(df.columns))}")
    df = parse_trading_datetime(df)
    df["validated_system_demand_mw"] = pd.to_numeric(df["validated_system_demand_mw"], errors="coerce")
    df["validated_system_generation_mw"] = pd.to_numeric(df["validated_system_generation_mw"], errors="coerce")
    df = df[(df["timestamp"] >= pd.Timestamp(start_date)) & (df["timestamp"] < pd.Timestamp(end_date) + pd.Timedelta(days=1))]
    return df[["timestamp", "validated_system_demand_mw", "validated_system_generation_mw"]].drop_duplicates("timestamp", keep="last")


def read_top3_average_price(final_prices_dir: Path, ranking_file: Path, top_n: int, start_date: str, end_date: str) -> tuple[pd.DataFrame, list[str]]:
    nodes = read_top_gxps(ranking_file, top_n)
    node_set = set(nodes)
    frames = []
    for file in discover_csv_files(final_prices_dir, start_date=start_date, end_date=end_date):
        df = pd.read_csv(file, low_memory=False).rename(columns=standardize_column_name)
        df = parse_trading_datetime(df)
        df = df.rename(columns={"pointofconnection": "node", "dollarspermegawatthour": "price"})
        if not {"timestamp", "node", "price"}.issubset(df.columns):
            continue
        df["node"] = df["node"].astype(str).str.upper()
        df = df[df["node"].isin(node_set)]
        if df.empty:
            continue
        df["price"] = pd.to_numeric(df["price"], errors="coerce")
        frames.append(df[["timestamp", "node", "price"]])
    if not frames:
        raise ValueError("No final price rows found for top GXPs")
    prices = pd.concat(frames, ignore_index=True).drop_duplicates(["timestamp", "node"], keep="last")
    return prices.groupby("timestamp", as_index=False).agg(top3_avg_price=("price", "mean")), nodes


def read_system_offer_thresholds(offers_dir: Path, start_date: str, end_date: str) -> pd.DataFrame:
    rows = []
    schema = None
    for file in discover_csv_files(offers_dir, start_date=start_date, end_date=end_date):
        df = pd.read_csv(file, low_memory=False).rename(columns=standardize_column_name)
        schema = schema or {"file": str(file), "columns": df.columns.tolist()}
        df = parse_trading_datetime(df)
        rename = {
            "megawatts": "mw",
            "dollarspermegawatthour": "offer_price",
            "islatestyesno": "is_latest",
            "submissionorder": "submission_order",
            "utcsubmissiondate": "submission_date",
            "utcsubmissiontime": "submission_time",
            "producttype": "product_type",
            "productclass": "product_class",
            "pointofconnection": "node",
            "unit": "unit",
            "tranche": "tranche",
        }
        df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
        if not {"timestamp", "mw", "offer_price"}.issubset(df.columns):
            continue
        if "product_type" in df.columns:
            df = df[df["product_type"].astype(str).str.lower().eq("energy")]
        if "product_class" in df.columns:
            df = df[df["product_class"].astype(str).str.lower().eq("injection")]
        if "submission_date" in df.columns and "submission_time" in df.columns:
            df["submission_ts"] = pd.to_datetime(df["submission_date"].astype(str) + " " + df["submission_time"].astype(str), errors="coerce")
            df = df[df["submission_ts"].isna() | (df["submission_ts"] <= df["timestamp"])]
        if "is_latest" in df.columns and df["is_latest"].astype(str).str.upper().eq("Y").any():
            df = df[df["is_latest"].astype(str).str.upper().eq("Y")]
        if df.empty:
            continue
        df["mw"] = pd.to_numeric(df["mw"], errors="coerce")
        df["offer_price"] = pd.to_numeric(df["offer_price"], errors="coerce")
        dedupe_cols = [c for c in ["timestamp", "node", "unit", "tranche"] if c in df.columns]
        if "submission_order" in df.columns and dedupe_cols:
            df["submission_order"] = pd.to_numeric(df["submission_order"], errors="coerce")
            df = df.sort_values(["timestamp", "submission_order"]).drop_duplicates(dedupe_cols, keep="last")
        grouped = df.dropna(subset=["mw", "offer_price"]).groupby("timestamp")
        for timestamp, group in grouped:
            row = {"timestamp": timestamp}
            for threshold in THRESHOLDS:
                row[f"offered_mw_below_{threshold}"] = float(group.loc[group["offer_price"] <= threshold, "mw"].sum())
            rows.append(row)
    if not rows:
        raise ValueError("No offer rows available for threshold audit")
    out = pd.DataFrame(rows).groupby("timestamp", as_index=False).sum(numeric_only=True)
    out.attrs["schema"] = schema
    return out


def safe_corr(left: pd.Series, right: pd.Series) -> float:
    valid = left.notna() & right.notna()
    if valid.sum() < 2:
        return np.nan
    return float(left.loc[valid].corr(right.loc[valid]))


def run_audit(args: argparse.Namespace) -> pd.DataFrame:
    signals = read_locked_validated_signals(Path(args.validated_signals_file), args.start_date, args.end_date)
    prices, nodes = read_top3_average_price(Path(args.final_prices_dir), Path(args.gxp_ranking_file), args.top_n, args.start_date, args.end_date)
    offers = read_system_offer_thresholds(Path(args.offers_dir), args.start_date, args.end_date)
    joined = signals.merge(prices, on="timestamp", how="inner").merge(offers, on="timestamp", how="inner")
    rows = []
    for threshold in THRESHOLDS:
        offer_col = f"offered_mw_below_{threshold}"
        offered = joined[offer_col]
        headroom = offered - joined["validated_system_demand_mw"]
        ratio = joined["validated_system_demand_mw"] / (offered + EPSILON)
        scarcity = joined["validated_system_demand_mw"] > offered
        rows.append(
            {
                "threshold": threshold,
                "rows": int(len(joined)),
                "mean_offered_mw_below_threshold": float(offered.mean()),
                "mean_headroom": float(headroom.mean()),
                "p10_headroom": float(headroom.quantile(0.10)),
                "p50_headroom": float(headroom.quantile(0.50)),
                "p90_headroom": float(headroom.quantile(0.90)),
                "scarcity_flag_pct": float(scarcity.mean() * 100),
                "headroom_price_corr": safe_corr(headroom, joined["top3_avg_price"]),
                "ratio_price_corr": safe_corr(ratio, joined["top3_avg_price"]),
                "avg_price_when_scarcity_1": float(joined.loc[scarcity, "top3_avg_price"].mean()) if scarcity.any() else np.nan,
                "avg_price_when_scarcity_0": float(joined.loc[~scarcity, "top3_avg_price"].mean()) if (~scarcity).any() else np.nan,
                "ratio_mean": float(ratio.mean()),
                "ratio_p10": float(ratio.quantile(0.10)),
                "ratio_p50": float(ratio.quantile(0.50)),
                "ratio_p90": float(ratio.quantile(0.90)),
                "headroom_crosses_zero": bool((headroom < 0).any() and (headroom > 0).any()),
                "preferred_flag_range": bool(5 <= scarcity.mean() * 100 <= 30),
            }
        )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "supply_threshold_sensitivity.csv", index=False)
    metadata = {
        "top_n": args.top_n,
        "nodes": nodes,
        "start_date": args.start_date,
        "end_date": args.end_date,
        "validated_signals_file": args.validated_signals_file,
        "price_signal": "mean FinalEnergyPrices price across top-n GXPs by timestamp",
        "rows_joined": int(len(joined)),
        "thresholds": THRESHOLDS,
        "offers_schema": offers.attrs.get("schema"),
        "training_run": False,
    }
    (output_dir / "audit_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 6 supply threshold sensitivity audit.")
    parser.add_argument("--final-prices-dir", default="Data/FinalEnergyPrices")
    parser.add_argument("--offers-dir", default="Data/Offers")
    parser.add_argument("--gxp-ranking-file", default="Data/NetworkSupplyPoints/GXPsrankedbyDemand.csv")
    parser.add_argument("--validated-signals-file", default="Data/NetworkSupplyPoints/DemandGenerationValidated_2023.csv")
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default="2023-12-31")
    parser.add_argument("--output-dir", default="outputs_exp6_threshold_audit")
    args = parser.parse_args()
    summary = run_audit(args)
    print(summary.to_string(index=False))
    preferred = summary[summary["preferred_flag_range"] & summary["headroom_crosses_zero"]].copy()
    if preferred.empty:
        preferred = summary.sort_values(["scarcity_flag_pct", "ratio_price_corr"], ascending=[False, False]).head(3)
    print("\nCandidate thresholds:")
    print(preferred[["threshold", "scarcity_flag_pct", "mean_headroom", "p10_headroom", "p50_headroom", "p90_headroom", "headroom_price_corr", "ratio_price_corr"]].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
