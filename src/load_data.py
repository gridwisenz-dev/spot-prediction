from __future__ import annotations

import argparse
import calendar
import json
import logging
import re
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.config import ForecastConfig


LOGGER = logging.getLogger(__name__)


CANONICAL_COLUMNS = {
    "trading_date": ("tradingdate", "date"),
    "trading_period": ("tradingperiod", "tradingperiodnumber", "period"),
    "node": ("pointofconnection", "pointofconnectioncode", "node", "location"),
    "price": ("dollarspermegawatthour", "price", "finalprice"),
    "load_mw": ("loadmegawatts", "loadmw", "demand", "demandmw"),
    "initial_mw": ("initialmegawatts",),
    "generation_mw": ("generationmegawatts", "generationmw"),
    "cleared_generation_mw": ("clearedgenerationmegawatts",),
    "cleared_fir_mw": ("clearedfirmegawatts",),
    "cleared_sir_mw": ("clearedsirmegawatts",),
    "offer_price": ("offerprice", "clearedofferprice", "price", "dollarspermegawatthour"),
    "participant": ("participantcode",),
    "product_class": ("productclass",),
    "island": ("island",),
}


def standardize_column_name(name: str) -> str:
    name = re.sub(r"[^0-9a-zA-Z]+", "_", name.strip()).strip("_").lower()
    return name


def _date_bounds(start_date: str | None, end_date: str | None) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    start = pd.Timestamp(start_date) if start_date else None
    end = pd.Timestamp(end_date) if end_date else None
    return start, end


def _file_overlaps_date_range(file: Path, start: pd.Timestamp | None, end: pd.Timestamp | None) -> bool:
    if start is None and end is None:
        return True
    match = re.search(r"(20\d{2})(\d{2})(\d{2})?", file.name)
    if not match:
        return True
    year = int(match.group(1))
    month = int(match.group(2))
    day_text = match.group(3)
    if day_text:
        file_start = file_end = pd.Timestamp(year=year, month=month, day=int(day_text))
    else:
        file_start = pd.Timestamp(year=year, month=month, day=1)
        file_end = pd.Timestamp(year=year, month=month, day=calendar.monthrange(year, month)[1])
    if start is not None and file_end < start.normalize():
        return False
    if end is not None and file_start > end.normalize():
        return False
    return True


def discover_csv_files(path: Path, max_files: int | None = None, start_date: str | None = None, end_date: str | None = None) -> list[Path]:
    start, end = _date_bounds(start_date, end_date)
    files = sorted(path.glob("**/*.csv"))
    files = [file for file in files if _file_overlaps_date_range(file, start, end)]
    return files[:max_files] if max_files else files


def detect_schema(files: Iterable[Path], dataset_name: str) -> dict[str, object]:
    files = list(files)
    if not files:
        raise FileNotFoundError(f"No CSV files found for {dataset_name}")
    sample = files[0]
    header = pd.read_csv(sample, nrows=0).columns.tolist()
    normalized = {re.sub(r"[^0-9a-zA-Z]+", "", c).lower(): c for c in header}
    mapping: dict[str, str] = {}
    for canonical, candidates in CANONICAL_COLUMNS.items():
        if canonical == "offer_price" and dataset_name != "ClearedOffers":
            continue
        for candidate in candidates:
            if candidate in normalized:
                mapping[canonical] = normalized[candidate]
                break
    proposed_join_keys = [k for k in ("trading_date", "trading_period", "node") if k in mapping]
    schema = {
        "dataset": dataset_name,
        "sample_file": str(sample),
        "detected_columns": header,
        "proposed_mapping": mapping,
        "proposed_join_keys": proposed_join_keys,
        "files": len(files),
    }
    print(json.dumps(schema, indent=2, default=str))
    return schema


def read_csv_folder(
    path: Path,
    dataset_name: str,
    max_files: int | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    files = discover_csv_files(path, max_files=max_files, start_date=start_date, end_date=end_date)
    schema = detect_schema(files, dataset_name)
    frames = []
    for file in files:
        frame = pd.read_csv(file, low_memory=False)
        frame["source_file"] = str(file)
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    raw = raw.rename(columns={c: standardize_column_name(c) for c in raw.columns})
    schema["standardized_columns"] = raw.columns.tolist()
    return raw, schema


def _column(df: pd.DataFrame, *names: str) -> str | None:
    present = set(df.columns)
    for name in names:
        standardized = standardize_column_name(name)
        if standardized in present:
            return standardized
    return None


def parse_trading_datetime(df: pd.DataFrame) -> pd.DataFrame:
    date_col = _column(df, "trading_date", "tradingdate")
    period_col = _column(df, "trading_period", "tradingperiod", "tradingperiodnumber")
    if not date_col or not period_col:
        raise ValueError(f"Trading date/period columns missing from {df.columns.tolist()}")
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col], errors="coerce")
    out[period_col] = pd.to_numeric(out[period_col], errors="coerce")
    bad = out[date_col].isna() | out[period_col].isna() | ~out[period_col].between(1, 50)
    if bad.any():
        LOGGER.warning("Dropping %s rows with invalid trading date/period", int(bad.sum()))
        out = out.loc[~bad].copy()
    out["trading_period"] = out[period_col].astype(int)
    out["timestamp"] = out[date_col] + pd.to_timedelta((out["trading_period"] - 1) * 30, unit="m")
    return out


def load_final_prices(config: ForecastConfig) -> pd.DataFrame:
    raw, _ = read_csv_folder(config.final_prices_dir, "FinalEnergyPrices", config.max_files_per_dataset, config.start_date, config.end_date)
    df = parse_trading_datetime(raw)
    node_col = _column(df, "point_of_connection", "pointofconnection", "pointofconnectioncode")
    price_col = _column(df, "dollars_per_megawatt_hour", "dollarspermegawatthour", "price")
    if not node_col or not price_col:
        raise ValueError("FinalEnergyPrices must include node and price columns")
    df = df.rename(columns={node_col: "node", price_col: "price"})
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.loc[df["node"].astype(str).str.upper() == config.node.upper(), ["timestamp", "trading_period", "node", "price"]]
    return _dedupe_period(df, ["timestamp", "node"], "FinalEnergyPrices")


def load_dispatch(config: ForecastConfig) -> pd.DataFrame:
    raw, _ = read_csv_folder(config.dispatch_dir, "DispatchNodalPricesAndVolumes", config.max_files_per_dataset, config.start_date, config.end_date)
    df = parse_trading_datetime(raw)
    rename = {}
    for src, dst in [
        (_column(df, "pointofconnectioncode", "pointofconnection"), "node"),
        (_column(df, "loadmegawatts"), "load_mw"),
        (_column(df, "initialmegawatts"), "initial_mw"),
        (_column(df, "generationmegawatts"), "generation_mw"),
        (_column(df, "dollarspermegawatthour"), "dispatch_price"),
    ]:
        if src:
            rename[src] = dst
    df = df.rename(columns=rename)
    numeric = [c for c in ["load_mw", "initial_mw", "generation_mw", "dispatch_price"] if c in df.columns]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    node_df = df.loc[df["node"].astype(str).str.upper() == config.node.upper(), ["timestamp", "node", *numeric]].copy()
    node_df = _dedupe_period(node_df, ["timestamp", "node"], "Dispatch selected node")
    system = df.groupby("timestamp", as_index=False).agg(
        system_load_mw=("load_mw", "sum") if "load_mw" in df else ("timestamp", "size"),
        system_generation_mw=("generation_mw", "sum") if "generation_mw" in df else ("timestamp", "size"),
    )
    out = node_df.merge(system, on="timestamp", how="left")
    return out


def load_cleared_offers(config: ForecastConfig) -> pd.DataFrame:
    raw, _ = read_csv_folder(config.cleared_offers_dir, "ClearedOffers", config.max_files_per_dataset, config.start_date, config.end_date)
    df = parse_trading_datetime(raw)
    rename = {}
    for src, dst in [
        (_column(df, "pointofconnectioncode", "pointofconnection"), "node"),
        (_column(df, "clearedgenerationmegawatts"), "cleared_generation_mw"),
        (_column(df, "clearedfirmegawatts"), "cleared_fir_mw"),
        (_column(df, "clearedsirmegawatts"), "cleared_sir_mw"),
        (_column(df, "offerprice", "clearedofferprice"), "offer_price"),
    ]:
        if src:
            rename[src] = dst
    df = df.rename(columns=rename)
    for col in ["cleared_generation_mw", "cleared_fir_mw", "cleared_sir_mw", "offer_price"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    agg_spec = {"total_cleared_mw": ("cleared_generation_mw", "sum")}
    if "offer_price" in df.columns:
        agg_spec.update(
            max_cleared_offer_price=("offer_price", "max"),
            accepted_offer_count=("offer_price", "count"),
        )
    else:
        LOGGER.warning("ClearedOffers has no offer price column; price-based offer features will be omitted")
    offers = df.groupby("timestamp", as_index=False).agg(**agg_spec)
    if "offer_price" in df.columns:
        tmp = df[["timestamp", "cleared_generation_mw", "offer_price"]].dropna()
        weighted = tmp.assign(wx=tmp["cleared_generation_mw"] * tmp["offer_price"]).groupby("timestamp").agg(
            weighted_offer_num=("wx", "sum"), weighted_offer_den=("cleared_generation_mw", "sum")
        )
        weighted["weighted_avg_cleared_offer_price"] = weighted["weighted_offer_num"] / weighted["weighted_offer_den"].replace(0, np.nan)
        offers = offers.merge(weighted[["weighted_avg_cleared_offer_price"]], left_on="timestamp", right_index=True, how="left")
    return offers


def _dedupe_period(df: pd.DataFrame, keys: list[str], name: str) -> pd.DataFrame:
    before = len(df)
    out = df.sort_values(keys).drop_duplicates(keys, keep="last")
    dropped = before - len(out)
    if dropped:
        LOGGER.warning("%s: dropped %s duplicate rows on %s", name, dropped, keys)
    return out.sort_values("timestamp").reset_index(drop=True)


def load_model_frame(config: ForecastConfig) -> pd.DataFrame:
    final = load_final_prices(config)
    dispatch = load_dispatch(config)
    offers = load_cleared_offers(config)
    frame = final.merge(dispatch.drop(columns=["node"], errors="ignore"), on="timestamp", how="left")
    frame = frame.merge(offers, on="timestamp", how="left")
    if config.start_date:
        frame = frame.loc[frame["timestamp"] >= pd.Timestamp(config.start_date)]
    if config.end_date:
        frame = frame.loc[frame["timestamp"] < pd.Timestamp(config.end_date) + pd.Timedelta(days=1)]
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    assumptions = {
        "config": {k: str(v) for k, v in asdict(config).items()},
        "rows": len(frame),
        "min_timestamp": str(frame["timestamp"].min()),
        "max_timestamp": str(frame["timestamp"].max()),
        "node": config.node,
        "cleared_offer_price_available": "offer_price" in offers.columns,
    }
    (config.output_dir / "data_assumptions.json").write_text(json.dumps(assumptions, indent=2), encoding="utf-8")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile Gridwise input CSV schemas.")
    parser.add_argument("--final-prices-dir", default="Data/FinalEnergyPrices")
    parser.add_argument("--dispatch-dir", default="Data/NodalPricesandVolumes")
    parser.add_argument("--cleared-offers-dir", default="Data/ClearedOffers")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--node", default="ABY0111")
    parser.add_argument("--max-horizon", type=int, default=48)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = ForecastConfig.from_args(args)
    frame = load_model_frame(config)
    print(frame.head().to_string())
    print(frame.describe(include="all").to_string())


if __name__ == "__main__":
    main()
