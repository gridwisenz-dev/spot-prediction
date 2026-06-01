# Gridwise Price Forecasting

Production-oriented starter pipeline for half-hourly New Zealand wholesale electricity price forecasting. The model predicts the next 48 trading periods for a configurable node and produces P10, P50, and P90 forecasts plus an operational risk label.

## Leakage stance

For a forecast origin `T`, features are built only from observations timestamped at or before `T`. Targets are future prices at `T + horizon`, where `horizon` is 1 through 48 half-hour periods. Future actual demand, cleared offers, final prices, dispatch outcomes, and weather observations are not used. Weather columns are placeholders only and must be populated later with true forward forecast data, not observed weather.

`src.features.leakage_checks` verifies that every target timestamp is after the forecast origin and warns if weather placeholders contain values.

## Schema detection

Before modelling, run profiling. This prints detected columns and proposed mappings/join keys for each dataset.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python3 -m src.load_data --node ABY0111
```

Observed sample mappings in this repository:

- `FinalEnergyPrices`: `TradingDate`, `TradingPeriod`, `PointOfConnection`, `DollarsPerMegawattHour`
- `DispatchNodalPricesAndVolumes`: `TradingDate`, `TradingPeriodNumber`, `PointOfConnectionCode`, `LoadMegawatts`, `InitialMegawatts`, `GenerationMegawatts`, `DollarsPerMegawattHour`
- `ClearedOffers`: `TradingDate`, `TradingPeriodNumber`, `PointOfConnectionCode`, `ClearedGenerationMegawatts`, `ClearedFIRMegawatts`, `ClearedSIRMegawatts`

The current `ClearedOffers` schema does not include an offer-price column. The code therefore creates cleared-MW features and logs that price-based offer metrics are unavailable. If future files add offer prices, the pipeline will automatically add max and weighted average accepted-price features.

## Run

## Data Storage

Raw data is intentionally not stored in git. The repository expects data to be
made available locally under `Data/`, but the source of truth should be S3.

Suggested local setup:

```bash
cp .env.example .env
# edit .env and set GRIDWISE_S3_DATA_URI and AWS_PROFILE

aws s3 sync "$GRIDWISE_S3_DATA_URI" "$GRIDWISE_LOCAL_DATA_DIR"
```

The `.gitignore` excludes `Data/`, experiment outputs, model binaries, logs,
and virtual environments so the repository remains source-code only. Developers
should receive S3/IAM access separately from git access.

Expected local folders after sync depend on the experiment, but commonly include:

- `Data/FinalEnergyPrices`
- `Data/NodalPricesandVolumes`
- `Data/ClearedOffers`
- `Data/Offers`
- `Data/NetworkSupplyPoints`

```bash
python3 -m src.train --node ABY0111
python3 -m src.evaluate --node ABY0111
python3 -m src.forecast --node ABY0111
```

Useful options:

```bash
python3 -m src.train \
  --final-prices-dir Data/FinalEnergyPrices \
  --dispatch-dir Data/NodalPricesandVolumes \
  --cleared-offers-dir Data/ClearedOffers \
  --node ABY0111 \
  --start-date 2023-01-01 \
  --end-date 2025-12-31 \
  --max-horizon 48
```

For quick smoke tests:

```bash
python3 -m src.train --node ABY0111 --max-files 20 --max-horizon 4
```

## Outputs

- `outputs/data_assumptions.json`: row counts, date range, node, and key assumptions
- `outputs/supervised_frame.parquet`: leakage-safe supervised modelling table
- `outputs/validation_metrics.csv`: rolling time validation summary by horizon
- `outputs/test_predictions.csv`: holdout predictions
- `outputs/baseline_predictions.csv`: holdout naive baseline predictions
- `outputs/model_baseline_comparison.csv`: Gridwise model vs naive baselines on MAE, RMSE, pinball loss, and spike recall
- `outputs/evaluation_metrics.json`: MAE, RMSE, sMAPE, pinball loss, coverage, spike recall
- `outputs/spike_confusion_matrix.csv`: spike risk confusion matrix
- `outputs/plots/`: diagnostics
- `outputs/latest_forecast.csv`: next 48 periods with P10/P50/P90 and risk labels
- `models/model_registry.pkl`: trained per-horizon quantile and point models

## Model design

Model A is the production baseline: separate quantile regressors for P10, P50, and P90 for each forecast horizon. LightGBM is used when installed; otherwise the code falls back to scikit-learn histogram gradient boosting quantile regression.

Model B, a sequence model, is intentionally not implemented yet. The tabular leakage-safe pipeline is the right first production baseline. A sequence model should be added only after the input data contracts and forward-looking exogenous feeds are stable.

## Risk view

`src.forecast` classifies each trading period:

- `Low`: normal P50/P90 levels
- `Medium`: elevated median or upper-tail price
- `High`: high upper-tail or materially elevated median price
- `Extreme`: P90 at or above 500 or P50 at or above 300

These thresholds are deliberately simple and should be calibrated with customer load-shifting economics.
