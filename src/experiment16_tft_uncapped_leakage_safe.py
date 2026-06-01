from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import kurtosis, skew
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.experiment13_capped_base_forecast import CAP, build_supervised as build_exp13_supervised, decision_metrics, load_required_csv
from src.experiment9 import NZ_SEASON_BY_MONTH, fixed_time_split


LOGGER = logging.getLogger(__name__)
OUTPUT_DIR = Path("Experiments/Experiment16_TFTUncappedLeakageSafe")
MODEL_DIR = OUTPUT_DIR / "models"
QUANTILES = [0.1, 0.5, 0.9]
FORBIDDEN_INPUT_PATTERNS = (
    "target_price",
    "actual_price",
    "target_price_capped_300",
    "actual_extreme",
    "probability_price_gt",
    "risk_label",
    "decision_label",
    "action_flag",
    "evt_",
    "p10_prediction",
    "p50_prediction",
    "p90_prediction",
    "p10_calibrated",
    "p90_calibrated",
)


class LeakageSafeSequenceDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, features: list[str], encoder_length: int, split: str):
        self.frame = frame
        self.features = features
        self.encoder_length = encoder_length
        self.split = split
        self.indices = frame.index[frame["split"].eq(split)].to_numpy()
        self.x = frame[features].to_numpy(dtype=np.float32)
        self.y = frame["target_price"].to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row_idx = int(self.indices[idx])
        start = row_idx - self.encoder_length + 1
        if start < 0:
            pad = np.repeat(self.x[[0]], -start, axis=0)
            seq = np.vstack([pad, self.x[0 : row_idx + 1]])
        else:
            seq = self.x[start : row_idx + 1]
        return torch.from_numpy(seq), torch.tensor(self.y[row_idx], dtype=torch.float32)


class LeakageSafeTFTStyleModel(nn.Module):
    """Small TFT-style quantile forecaster with feature gating and temporal attention.

    It deliberately accepts only engineered feature sequences, never historical target tensors.
    """

    def __init__(self, n_features: int, hidden_size: int, attention_heads: int, dropout: float):
        super().__init__()
        self.feature_gate = nn.Sequential(
            nn.Linear(n_features, n_features),
            nn.Sigmoid(),
        )
        self.input_projection = nn.Linear(n_features, hidden_size)
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=attention_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.temporal_attention = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.skip = nn.Linear(hidden_size, hidden_size)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, len(QUANTILES)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = x * self.feature_gate(x)
        z = self.input_projection(gated)
        z, _ = self.lstm(z)
        z = self.temporal_attention(z)
        last = z[:, -1, :]
        return self.head(last + self.skip(last))


def quantile_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    losses = []
    for i, q in enumerate(QUANTILES):
        err = target - pred[:, i]
        losses.append(torch.maximum((q - 1.0) * err, q * err).unsqueeze(1))
    return torch.mean(torch.cat(losses, dim=1))


def rmse(actual: pd.Series, pred: pd.Series) -> float:
    return float(np.sqrt(mean_squared_error(actual, pred)))


def pinball_loss(actual: pd.Series, pred: pd.Series, q: float) -> float:
    err = actual - pred
    return float(np.maximum(q * err, (q - 1.0) * err).mean())


def season_from_ts(ts: pd.Series) -> pd.Series:
    return ts.dt.month.map(NZ_SEASON_BY_MONTH)


def assert_no_forbidden_inputs(features: list[str], outdir: Path) -> None:
    rows = []
    failures = []
    for feature in features:
        matched = [p for p in FORBIDDEN_INPUT_PATTERNS if feature == p or feature.startswith(p)]
        rows.append({"feature": feature, "forbidden_match": ",".join(matched), "allowed": not bool(matched)})
        if matched:
            failures.append((feature, matched))
    pd.DataFrame(rows).to_csv(outdir / "encoder_variable_audit.csv", index=False)
    if failures:
        raise ValueError(f"Forbidden model input columns detected: {failures}")


def prepare_frame(supervised_by_node: dict[str, pd.DataFrame], features: list[str], outdir: Path) -> tuple[pd.DataFrame, dict]:
    assert_no_forbidden_inputs(features, outdir)
    frames = []
    sample_windows = []
    for node, supervised in supervised_by_node.items():
        h24 = supervised[supervised["horizon"].eq(24)].copy()
        train, val, test = fixed_time_split(h24)
        h24["split"] = np.select(
            [h24.index.isin(train.index), h24.index.isin(val.index), h24.index.isin(test.index)],
            ["train", "validation", "test"],
            default="other",
        )
        h24 = h24[h24["split"].isin(["train", "validation", "test"])].copy()
        h24["node"] = node
        h24 = h24.sort_values("forecast_origin").reset_index(drop=True)
        h24["time_idx"] = np.arange(len(h24), dtype=int)
        h24["target_price"] = pd.to_numeric(h24["target_price"], errors="coerce")
        for col in features:
            h24[col] = pd.to_numeric(h24[col], errors="coerce")
        frames.append(h24)
        for split in ["train", "validation", "test"]:
            part = h24[h24["split"].eq(split)]
            if part.empty:
                continue
            row = part.iloc[min(5, len(part) - 1)]
            sample_windows.append(
                {
                    "node": node,
                    "split": split,
                    "forecast_origin": str(row["forecast_origin"]),
                    "target_timestamp": str(row["target_timestamp"]),
                    "horizon": int(row["horizon"]),
                    "encoder_end_origin": str(row["forecast_origin"]),
                    "max_information_timestamp_used": str(row["forecast_origin"]),
                    "target_after_origin": bool(pd.Timestamp(row["target_timestamp"]) > pd.Timestamp(row["forecast_origin"])),
                }
            )
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["target_price"]).copy()
    for col in features:
        median = df.loc[df["split"].eq("train"), col].median()
        if pd.isna(median):
            median = 0.0
        df[col] = df[col].replace([np.inf, -np.inf], np.nan).fillna(float(median))
    rows_by_year = (
        df.assign(year=pd.to_datetime(df["forecast_origin"]).dt.year)
        .groupby(["split", "year"], dropna=False)
        .size()
        .reset_index(name="rows")
    )
    rows_by_year.to_csv(outdir / "training_rows_by_year.csv", index=False)
    pd.DataFrame(sample_windows).to_csv(outdir / "sample_encoder_windows.csv", index=False)
    train_2025 = rows_by_year[(rows_by_year["split"].eq("train")) & (rows_by_year["year"].eq(2025))]["rows"].sum()
    if train_2025:
        raise ValueError("Leakage check failed: training split contains 2025 rows")
    if not df["horizon"].eq(24).all():
        raise ValueError("Experiment 16 frame contains non-horizon-24 rows")
    audit = {
        "forbidden_input_patterns": FORBIDDEN_INPUT_PATTERNS,
        "forbidden_inputs_detected": False,
        "target_price_in_encoder_continuous_variables": False,
        "target_price_in_any_encoder_tensor_input": False,
        "model_inputs": features,
        "strict_horizon": 24,
        "train_contains_2025_rows": bool(train_2025),
        "comparison_artifacts_used_as_model_inputs": False,
        "split_rows": df.groupby("split").size().to_dict(),
    }
    return df, audit


def fit_model(df: pd.DataFrame, features: list[str], args: argparse.Namespace, outdir: Path) -> tuple[LeakageSafeTFTStyleModel, StandardScaler, dict]:
    train_df = df[df["split"].eq("train")].copy()
    val_df = df[df["split"].eq("validation")].copy()
    scaler = StandardScaler()
    scaler.fit(train_df[features])
    scaled = df.copy()
    scaled[features] = scaler.transform(df[features])
    train_ds = LeakageSafeSequenceDataset(scaled, features, args.encoder_length, "train")
    val_ds = LeakageSafeSequenceDataset(scaled, features, args.encoder_length, "validation")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    model = LeakageSafeTFTStyleModel(len(features), args.hidden_size, args.attention_heads, args.dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    best_state = None
    best_val = math.inf
    patience = 0
    history = []
    for epoch in range(args.max_epochs):
        model.train()
        train_losses = []
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = quantile_loss(pred, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            train_losses.append(float(loss.detach()))
        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, y in val_loader:
                val_losses.append(float(quantile_loss(model(x), y).detach()))
        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        LOGGER.info("Epoch %s train_loss=%.4f val_loss=%.4f", epoch, train_loss, val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= args.early_stop_patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    pd.DataFrame(history).to_csv(outdir / "training_history.csv", index=False)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "features": features, "scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_}, MODEL_DIR / "experiment16_tft_leakage_safe.pt")
    return model, scaler, {"best_val_loss": best_val, "epochs_run": len(history)}


def predict_split(model: LeakageSafeTFTStyleModel, df: pd.DataFrame, features: list[str], scaler: StandardScaler, encoder_length: int, split: str, batch_size: int) -> pd.DataFrame:
    scaled = df.copy()
    scaled[features] = scaler.transform(df[features])
    ds = LeakageSafeSequenceDataset(scaled, features, encoder_length, split)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    preds = []
    model.eval()
    with torch.no_grad():
        for x, _ in loader:
            preds.append(model(x).detach().cpu().numpy())
    arr = np.vstack(preds)
    out = df.loc[ds.indices, ["node", "split", "forecast_origin", "target_timestamp", "horizon", "target_price"]].copy()
    out["p10_tft16_prediction"] = arr[:, 0]
    out["p50_tft16_prediction"] = arr[:, 1]
    out["p90_tft16_prediction"] = arr[:, 2]
    out["p10_tft16_prediction"] = np.minimum(out["p10_tft16_prediction"], out["p50_tft16_prediction"])
    out["p90_tft16_prediction"] = np.maximum(out["p90_tft16_prediction"], out["p50_tft16_prediction"])
    out["actual_price"] = out["target_price"]
    out["actual_above_300_flag"] = (out["actual_price"] > CAP).astype(int)
    out["season"] = season_from_ts(pd.to_datetime(out["target_timestamp"]))
    out["is_autumn"] = out["season"].eq("Autumn").astype(int)
    return out


def conformal_calibrate_raw(pred: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    val = pred[pred["split"].eq("validation")].copy()
    if val.empty:
        raise ValueError("No validation rows available for Experiment 16 conformal calibration")
    interval_error = pd.concat(
        [
            val["p10_tft16_prediction"] - val["actual_price"],
            val["actual_price"] - val["p90_tft16_prediction"],
            pd.Series(0.0, index=val.index),
        ],
        axis=1,
    ).max(axis=1)
    q = float(np.quantile(interval_error, 0.80))
    out = pred.copy()
    out["p10_tft16_calibrated"] = out["p10_tft16_prediction"] - q
    out["p90_tft16_calibrated"] = out["p90_tft16_prediction"] + q
    out["tft16_interval_width"] = out["p90_tft16_calibrated"] - out["p10_tft16_calibrated"]
    out["actual_inside_tft16_interval_flag"] = ((out["actual_price"] >= out["p10_tft16_calibrated"]) & (out["actual_price"] <= out["p90_tft16_calibrated"])).astype(int)
    return out, {"strategy": "global_conformal_on_raw_target_validation_only", "target_coverage": 0.80, "q_adjustment": q, "validation_rows": int(len(val))}


def load_original_9c(path: str) -> pd.DataFrame:
    original = load_required_csv(Path(path), "Experiment 9C calibrated predictions")
    original["target_timestamp"] = pd.to_datetime(original["target_timestamp"])
    original["forecast_origin"] = pd.to_datetime(original["forecast_origin"])
    original["horizon"] = pd.to_numeric(original["horizon"], errors="raise").astype(int)
    original = original[original["horizon"].eq(24) & original["split"].eq("test")].copy()
    if original.empty:
        raise ValueError("Experiment 9C predictions contain no test horizon == 24 rows")
    return original.rename(
        columns={
            "target_price": "actual_price_original",
            "p50_prediction": "original_p50_prediction",
            "p10_prediction": "original_p10_prediction",
            "p90_prediction": "original_p90_prediction",
            "p10_calibrated": "original_p10_calibrated",
            "p90_calibrated": "original_p90_calibrated",
        }
    )[
        [
            "node",
            "forecast_origin",
            "target_timestamp",
            "horizon",
            "season",
            "actual_price_original",
            "original_p10_prediction",
            "original_p50_prediction",
            "original_p90_prediction",
            "original_p10_calibrated",
            "original_p90_calibrated",
        ]
    ].copy()


def merge_original_and_tft(test_pred: pd.DataFrame, experiment9c: str, experiment15: str | None = None, experiment14: str | None = None) -> pd.DataFrame:
    work = test_pred.copy()
    work["forecast_origin"] = pd.to_datetime(work["forecast_origin"])
    work["target_timestamp"] = pd.to_datetime(work["target_timestamp"])
    work["horizon"] = pd.to_numeric(work["horizon"], errors="raise").astype(int)
    original = load_original_9c(experiment9c)
    merged = work.merge(original, on=["node", "forecast_origin", "target_timestamp", "horizon"], how="inner")
    if merged.empty:
        raise ValueError("Could not join Experiment 16 predictions to Experiment 9C predictions")
    if experiment15 and Path(experiment15).exists():
        exp15 = pd.read_csv(experiment15)
        exp15["target_timestamp"] = pd.to_datetime(exp15["target_timestamp"])
        exp15["forecast_origin"] = pd.to_datetime(exp15["forecast_origin"])
        exp15["horizon"] = pd.to_numeric(exp15["horizon"], errors="raise").astype(int)
        exp15 = exp15[exp15["horizon"].eq(24) & exp15["split"].eq("test")]
        merged = merged.merge(
            exp15[["node", "forecast_origin", "target_timestamp", "horizon", "p50_tft_prediction", "p90_tft_calibrated"]].rename(
                columns={"p50_tft_prediction": "exp15_p50_tft_prediction", "p90_tft_calibrated": "exp15_p90_tft_calibrated"}
            ),
            on=["node", "forecast_origin", "target_timestamp", "horizon"],
            how="left",
        )
    if experiment14 and Path(experiment14).exists():
        exp14 = pd.read_csv(experiment14)
        exp14["target_timestamp"] = pd.to_datetime(exp14["target_timestamp"])
        exp14["forecast_origin"] = pd.to_datetime(exp14["forecast_origin"])
        exp14["horizon"] = pd.to_numeric(exp14["horizon"], errors="raise").astype(int)
        exp14 = exp14[exp14["horizon"].eq(24) & exp14["split"].eq("test")]
        merged = merged.merge(
            exp14[["node", "forecast_origin", "target_timestamp", "horizon", "p50_capped_prediction", "p90_capped_calibrated", "actual_price_capped_300"]],
            on=["node", "forecast_origin", "target_timestamp", "horizon"],
            how="left",
        )
    merged["actual_price"] = merged["actual_price"].fillna(merged["actual_price_original"])
    merged["actual_price_capped_300"] = merged.get("actual_price_capped_300", merged["actual_price"].clip(upper=CAP)).fillna(merged["actual_price"].clip(upper=CAP))
    merged["season"] = merged["season_x"].fillna(merged.get("season_y"))
    merged["is_autumn"] = merged["season"].eq("Autumn").astype(int)
    return merged


def comparison_rows(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    groups = [(("ALL",), df)] if not group_cols else df.groupby(group_cols, dropna=False)
    for keys, g in groups:
        if not isinstance(keys, tuple):
            keys = (keys,)
        raw = g["actual_price"]
        capped = g["actual_price_capped_300"]
        row = {
            "group_type": "overall" if not group_cols else "+".join(group_cols),
            "rows": int(len(g)),
            "MAE_raw_actual_original_p50": float(mean_absolute_error(raw, g["original_p50_prediction"])),
            "MAE_raw_actual_tft16_p50": float(mean_absolute_error(raw, g["p50_tft16_prediction"])),
            "RMSE_raw_actual_original_p50": rmse(raw, g["original_p50_prediction"]),
            "RMSE_raw_actual_tft16_p50": rmse(raw, g["p50_tft16_prediction"]),
            "bias_raw_actual_original_p50": float((raw - g["original_p50_prediction"]).mean()),
            "bias_raw_actual_tft16_p50": float((raw - g["p50_tft16_prediction"]).mean()),
            "pinball_p10_original": pinball_loss(raw, g["original_p10_prediction"], 0.1),
            "pinball_p50_original": pinball_loss(raw, g["original_p50_prediction"], 0.5),
            "pinball_p90_original": pinball_loss(raw, g["original_p90_prediction"], 0.9),
            "pinball_p10_tft16": pinball_loss(raw, g["p10_tft16_prediction"], 0.1),
            "pinball_p50_tft16": pinball_loss(raw, g["p50_tft16_prediction"], 0.5),
            "pinball_p90_tft16": pinball_loss(raw, g["p90_tft16_prediction"], 0.9),
            "coverage_original_calibrated_interval_against_raw_actual": float(((raw >= g["original_p10_calibrated"]) & (raw <= g["original_p90_calibrated"])).mean()),
            "coverage_tft16_calibrated_interval_against_raw_actual": float(g["actual_inside_tft16_interval_flag"].mean()),
            "avg_interval_width_original": float((g["original_p90_calibrated"] - g["original_p10_calibrated"]).mean()),
            "avg_interval_width_tft16": float(g["tft16_interval_width"].mean()),
            "MAE_capped_actual_original_p50": float(mean_absolute_error(capped, g["original_p50_prediction"])),
            "MAE_capped_actual_tft16_p50": float(mean_absolute_error(capped, g["p50_tft16_prediction"])),
            "MAE_raw_actual_exp15_p50": np.nan,
            "MAE_capped_actual_exp14_p50": np.nan,
            "MAE_near_boundary_250_350_original": np.nan,
            "MAE_near_boundary_250_350_tft16": np.nan,
            "pct_tft16_p90_ge_300_when_actual_gt_300": np.nan,
        }
        if "exp15_p50_tft_prediction" in g and g["exp15_p50_tft_prediction"].notna().any():
            row["MAE_raw_actual_exp15_p50"] = float(mean_absolute_error(raw, g["exp15_p50_tft_prediction"]))
        if "p50_capped_prediction" in g and g["p50_capped_prediction"].notna().any():
            row["MAE_capped_actual_exp14_p50"] = float(mean_absolute_error(capped, g["p50_capped_prediction"]))
        near = g[raw.between(250, 350)]
        if len(near):
            row["MAE_near_boundary_250_350_original"] = float(mean_absolute_error(near["actual_price"], near["original_p50_prediction"]))
            row["MAE_near_boundary_250_350_tft16"] = float(mean_absolute_error(near["actual_price"], near["p50_tft16_prediction"]))
        spike = g[raw > CAP]
        if len(spike):
            row["pct_tft16_p90_ge_300_when_actual_gt_300"] = float((spike["p90_tft16_calibrated"] >= CAP).mean())
        for col, val in zip(group_cols, keys):
            row[col] = val
        rows.append(row)
    return pd.DataFrame(rows)


def residual_analysis(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["original_residual"] = work["actual_price"] - work["original_p50_prediction"]
    work["tft16_residual"] = work["actual_price"] - work["p50_tft16_prediction"]
    rows = []
    for name, cols in [("overall", []), ("node", ["node"]), ("season", ["season"])]:
        groups = [(("ALL",), work)] if not cols else work.groupby(cols, dropna=False)
        for keys, g in groups:
            if not isinstance(keys, tuple):
                keys = (keys,)
            for residual_col in ["original_residual", "tft16_residual"]:
                s = g[residual_col].dropna()
                rows.append(
                    {
                        "group_type": name,
                        "residual_type": residual_col,
                        "rows": int(len(s)),
                        "mean_residual": float(s.mean()),
                        "std_residual": float(s.std()),
                        "p90_residual": float(s.quantile(0.90)),
                        "p95_residual": float(s.quantile(0.95)),
                        "residual_skew": float(skew(s)) if len(s) > 2 else np.nan,
                        "residual_kurtosis": float(kurtosis(s)) if len(s) > 3 else np.nan,
                        "actual_gt_300_rows": int((g["actual_price"] > CAP).sum()),
                        **{col: val for col, val in zip(cols, keys)},
                    }
                )
    return pd.DataFrame(rows)


def full_stack_comparison(merged: pd.DataFrame, experiment11c: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    d11 = load_required_csv(Path(experiment11c), "Experiment 11C dataset")
    d11["target_timestamp"] = pd.to_datetime(d11["target_timestamp"])
    d11["horizon"] = pd.to_numeric(d11["horizon"], errors="raise").astype(int)
    d11 = d11[d11["horizon"].eq(24)].copy()
    risk_cols = [
        "node",
        "target_timestamp",
        "horizon",
        "probability_price_gt_p95",
        "probability_price_gt_300",
        "decision_label_11b",
        "actual_extreme_p95_flag",
        "actual_extreme_300_flag",
        "evt_severity_band",
        "action_flag_11b",
    ]
    work = merged.merge(d11[risk_cols], on=["node", "target_timestamp", "horizon"], how="inner")
    if work.empty:
        raise ValueError("Could not join Experiment 16 predictions to Experiment 11C decision dataset")
    base = work["action_flag_11b"].eq(1)
    work["s0_original_11c_action_flag"] = (base & ~((work["probability_price_gt_p95"] < 0.55) & (work["original_p90_calibrated"] < 325))).astype(int)
    work["s1_tft16_no_decision_change_action_flag"] = work["s0_original_11c_action_flag"]
    work["s2_tft16_p90_300_action_flag"] = (base & ~((work["probability_price_gt_p95"] < 0.55) & (work["p90_tft16_calibrated"] < 300))).astype(int)
    work["s2_tft16_p90_325_action_flag"] = (base & ~((work["probability_price_gt_p95"] < 0.55) & (work["p90_tft16_calibrated"] < 325))).astype(int)
    rows = []
    stacks = {
        "S0_original_9C_9A_11C_12": "s0_original_11c_action_flag",
        "S1_tft16_no_decision_change": "s1_tft16_no_decision_change_action_flag",
        "S2_tft16_adapted_11C_p90_300": "s2_tft16_p90_300_action_flag",
        "S2_tft16_adapted_11C_p90_325": "s2_tft16_p90_325_action_flag",
    }
    for target in ["actual_extreme_300_flag", "actual_extreme_p95_flag"]:
        base_row = None
        for stack, col in stacks.items():
            row = decision_metrics(work, col, target, stack)
            if base_row is None:
                base_row = row
            row["false_action_reduction_vs_s0"] = base_row["false_actions"] - row["false_actions"]
            action = work[col].astype(bool)
            s0_action = work["s0_original_11c_action_flag"].astype(bool)
            downgraded = s0_action & ~action
            row["average_actual_price_when_downgraded"] = float(work.loc[downgraded, "actual_price"].mean()) if downgraded.any() else np.nan
            rows.append(row)
    return work, pd.DataFrame(rows)


def make_plots(outdir: Path, merged: pd.DataFrame, decision: pd.DataFrame) -> None:
    p = outdir / "diagnostic_plots"
    p.mkdir(parents=True, exist_ok=True)
    sample = merged[pd.to_datetime(merged["target_timestamp"]).dt.month.isin([1, 5, 8])].copy()
    sample = sample.groupby(pd.to_datetime(sample["target_timestamp"]).dt.date).head(48)
    plt.figure(figsize=(12, 5))
    plt.plot(pd.to_datetime(sample["target_timestamp"]), sample["actual_price"], ".", label="Actual", alpha=0.5)
    plt.plot(pd.to_datetime(sample["target_timestamp"]), sample["original_p50_prediction"], ".", label="9C P50")
    plt.plot(pd.to_datetime(sample["target_timestamp"]), sample["p50_tft16_prediction"], ".", label="TFT16 P50")
    plt.legend(); plt.tight_layout(); plt.savefig(p / "original_vs_tft16_p50_selected_periods.png", dpi=150); plt.close()
    plt.figure(figsize=(7, 4))
    plt.scatter(merged["actual_price"], merged["p50_tft16_prediction"], s=2)
    plt.xlabel("Actual raw price"); plt.ylabel("Experiment 16 P50"); plt.tight_layout(); plt.savefig(p / "actual_raw_vs_tft16_p50.png", dpi=150); plt.close()
    pd.DataFrame({"original": merged["original_p90_calibrated"] - merged["original_p10_calibrated"], "tft16": merged["tft16_interval_width"]}).plot(kind="box", figsize=(6, 4)); plt.tight_layout(); plt.savefig(p / "interval_width_comparison.png", dpi=150); plt.close()
    d300 = decision[decision["target"].eq("actual_extreme_300_flag")]
    d300.plot(x="stack", y=["recall", "precision"], kind="bar", figsize=(10, 4)); plt.tight_layout(); plt.savefig(p / "decision_precision_recall_by_stack.png", dpi=150); plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 16: leakage-safe uncapped TFT-style base forecast.")
    parser.add_argument("--final-prices-dir", default="Data/FinalEnergyPrices")
    parser.add_argument("--dispatch-dir", default="Data/NodalPricesandVolumes")
    parser.add_argument("--cleared-offers-dir", default="Data/ClearedOffers")
    parser.add_argument("--offers-dir", default="Data/Offers")
    parser.add_argument("--gxp-ranking-file", default="Data/NetworkSupplyPoints/GXPsrankedbyDemand.csv")
    parser.add_argument("--validated-signals-file", default="Experiments/Experiment 9/outputs_exp9_base_forecast/DemandGenerationValidated_2023_2025.csv")
    parser.add_argument("--feature-list-file", default="Experiments/Experiment 9/outputs_exp9_base_forecast/feature_list.csv")
    parser.add_argument("--experiment9c", default="Experiments/Experiment 9C/outputs_exp9c_autumn_calibration/calibrated_predictions_exp9c.csv")
    parser.add_argument("--experiment11c", default="Experiments/Experiment11C_FalseActionReduction/decision_layer_11c_dataset_2025_h24.csv")
    parser.add_argument("--experiment15-predictions", default="Experiments/Experiment15_TFTUncappedBaseForecast/experiment15_tft_uncapped_predictions_2025_h24.csv")
    parser.add_argument("--experiment14-predictions", default="Experiments/Experiment14_TFTBaseForecast/experiment14_tft_predictions_2025_h24.csv")
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--encoder-length", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-epochs", type=int, default=12)
    parser.add_argument("--early-stop-patience", type=int, default=3)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--reuse-predictions", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    start = time.perf_counter()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    source_paths = {
        "validated_signals": args.validated_signals_file,
        "feature_list": args.feature_list_file,
        "experiment9c_for_comparison_only": args.experiment9c,
        "experiment11c_for_comparison_only": args.experiment11c,
        "experiment15_for_comparison_only": args.experiment15_predictions,
        "experiment14_for_comparison_only": args.experiment14_predictions,
    }
    for label, path in source_paths.items():
        if "comparison_only" not in label and not Path(path).exists():
            raise FileNotFoundError(f"Required source missing for {label}: {path}")
    pred_path = outdir / "experiment16_tft_uncapped_leakage_safe_predictions_2025_h24.csv"
    if args.reuse_predictions and pred_path.exists():
        test_pred = pd.read_csv(pred_path)
        if not pd.to_numeric(test_pred["horizon"], errors="raise").eq(24).all():
            raise ValueError("Existing Experiment 16 predictions are not strictly horizon 24")
        audit = json.loads((outdir / "leakage_audit.json").read_text())
        calibration = {"strategy": "loaded_existing_predictions"}
        training_summary = {"source": "loaded_existing_predictions"}
        build_summary = {"source": "loaded_existing_predictions"}
    else:
        supervised_by_node, features, build_summary = build_exp13_supervised(args, outdir)
        pd.DataFrame({"feature": features}).to_csv(outdir / "feature_list.csv", index=False)
        frame, audit = prepare_frame(supervised_by_node, features, outdir)
        model, scaler, training_summary = fit_model(frame, features, args, outdir)
        pred_all = pd.concat(
            [
                predict_split(model, frame, features, scaler, args.encoder_length, "validation", args.batch_size),
                predict_split(model, frame, features, scaler, args.encoder_length, "test", args.batch_size),
            ],
            ignore_index=True,
        )
        pred_all, calibration = conformal_calibrate_raw(pred_all)
        test_pred = pred_all[pred_all["split"].eq("test")].copy()
        if not test_pred["horizon"].eq(24).all():
            raise ValueError("Experiment 16 output contains non-horizon-24 rows")
        test_pred.to_csv(pred_path, index=False)
        (outdir / "leakage_audit.json").write_text(json.dumps({**audit, "calibration": calibration, "training_summary": training_summary}, indent=2, default=str))

    merged = merge_original_and_tft(test_pred, args.experiment9c, args.experiment15_predictions, args.experiment14_predictions)
    merged["month"] = pd.to_datetime(merged["target_timestamp"]).dt.month
    comparison = pd.concat(
        [
            comparison_rows(merged, []),
            comparison_rows(merged, ["node"]),
            comparison_rows(merged, ["month"]),
            comparison_rows(merged, ["season"]),
            comparison_rows(merged, ["is_autumn"]),
        ],
        ignore_index=True,
    )
    comparison.to_csv(outdir / "experiment16_base_model_comparison.csv", index=False)
    residual_analysis(merged).to_csv(outdir / "experiment16_residual_analysis.csv", index=False)
    stack, decision = full_stack_comparison(merged, args.experiment11c)
    decision.to_csv(outdir / "experiment16_full_stack_decision_comparison.csv", index=False)
    make_plots(outdir, merged, decision)
    overall = comparison[comparison["group_type"].eq("overall")].iloc[0].to_dict()
    d300 = decision[decision["target"].eq("actual_extreme_300_flag")]
    s0 = d300[d300["stack"].eq("S0_original_9C_9A_11C_12")].iloc[0].to_dict()
    s2_300 = d300[d300["stack"].eq("S2_tft16_adapted_11C_p90_300")].iloc[0].to_dict()
    s2_325 = d300[d300["stack"].eq("S2_tft16_adapted_11C_p90_325")].iloc[0].to_dict()
    best_s2 = s2_300 if s2_300["recall"] >= 0.96 else s2_325
    summary = {
        "experiment": "Experiment 16",
        "objective": "Leakage-safe uncapped TFT-style sequence base forecast for horizon 24",
        "source_files": source_paths,
        "strict_horizon": 24,
        "model_type": "custom_leakage_safe_tft_style_sequence_model",
        "target": "raw target_price, uncapped",
        "splits": {"train": "2023-01-01 to 2024-06-30", "validation": "2024-07-01 to 2024-12-31", "test": "2025-01-01 to 2025-12-31"},
        "build_summary": build_summary,
        "training_summary": training_summary,
        "calibration": calibration,
        "leakage_audit": audit,
        "overall_base_comparison": overall,
        "full_stack_s0": s0,
        "full_stack_s2_tft16_p90_300": s2_300,
        "full_stack_s2_tft16_p90_325": s2_325,
        "selected_full_stack_variant": best_s2,
        "whether_tft16_improves_raw_mae": bool(overall["MAE_raw_actual_tft16_p50"] < overall["MAE_raw_actual_original_p50"]),
        "whether_tft16_improves_pinball_p50": bool(overall["pinball_p50_tft16"] < overall["pinball_p50_original"]),
        "whether_tft16_coverage_operationally_acceptable": bool(overall["coverage_tft16_calibrated_interval_against_raw_actual"] >= 0.78),
        "whether_tft16_improves_decision_precision": bool(best_s2["precision"] > s0["precision"]),
        "whether_recall_remains_ge_0.96": bool(best_s2["recall"] >= 0.96),
        "whether_tft16_improves_net_avoided_cost": bool(best_s2["total_avoided_cost_net"] > s0["total_avoided_cost_net"]),
        "should_replace_experiment9c": bool(
            not audit.get("forbidden_inputs_detected", True)
            and not audit.get("train_contains_2025_rows", True)
            and overall["MAE_raw_actual_tft16_p50"] < overall["MAE_raw_actual_original_p50"]
            and overall["pinball_p50_tft16"] < overall["pinball_p50_original"]
            and best_s2["recall"] >= 0.96
            and best_s2["precision"] > s0["precision"]
        ),
        "runtime_seconds": time.perf_counter() - start,
    }
    (outdir / "experiment16_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("\nExperiment 16 leakage audit passed:", not audit.get("forbidden_inputs_detected", True) and not audit.get("train_contains_2025_rows", True))
    print("9C raw MAE:", f"{overall['MAE_raw_actual_original_p50']:.3f}")
    print("Experiment 16 raw MAE:", f"{overall['MAE_raw_actual_tft16_p50']:.3f}")
    print("9C coverage:", f"{overall['coverage_original_calibrated_interval_against_raw_actual']:.3f}")
    print("Experiment 16 coverage:", f"{overall['coverage_tft16_calibrated_interval_against_raw_actual']:.3f}")
    print("S0 recall/precision:", f"{s0['recall']:.3f}/{s0['precision']:.3f}")
    print("Best TFT16 recall/precision:", f"{best_s2['recall']:.3f}/{best_s2['precision']:.3f}")
    print("Should Experiment 16 replace Experiment 9C?", summary["should_replace_experiment9c"])


if __name__ == "__main__":
    main()
