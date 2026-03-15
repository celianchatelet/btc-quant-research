# Data Contracts

This document defines the **data contracts** used across the BTC Quant Institutional framework.

A data contract specifies:

- the structure of datasets
- column naming conventions
- timestamp conventions
- data types
- validation requirements

All modules interacting with datasets must follow these contracts.

This ensures:

- consistency across the system
- reproducibility
- compatibility between modules
- reliable feature engineering
- safe backtesting


---

# Core Principles

All datasets in the system must follow these principles:

### 1 — Time Indexed

All datasets must be indexed by **timestamp**.

Example:


timestamp
2022-01-01 00:00:00
2022-01-01 01:00:00
2022-01-01 02:00:00


The timestamp index must be:

- strictly increasing
- unique
- timezone-aware (UTC)


---

### 2 — No Future Information

At time **t**, the dataset must only contain information available at time **t**.

Example:

Correct:


features[t] → signal[t] → trade[t+1]


Incorrect:


features[t+1] used at time t


This rule prevents **lookahead bias**.


---

### 3 — Deterministic Datasets

Dataset generation must be deterministic.

This means:

- same input data
- same configuration
- same seed

must produce **identical datasets**.


---

# Canonical Market Data Dataset

The canonical dataset for market data is **OHLCV**.

Location:


data/processed/


File format:


parquet


Index:


timestamp (UTC)


Columns:

| column | type | description |
|------|------|-------------|
| open | float | opening price |
| high | float | highest price |
| low | float | lowest price |
| close | float | closing price |
| volume | float | traded volume |

Example:


timestamp open high low close volume
2022-01-01 00:00 47000 47200 46800 47150 120.5
2022-01-01 01:00 47150 47400 47000 47350 95.2


Rules:

- prices must be positive
- high ≥ open, close, low
- low ≤ open, close, high
- volume ≥ 0


---

# Dataset Naming Convention

Datasets must follow this naming format:


{asset}{timeframe}{dataset_type}.parquet


Example:


btc_1h_ohlcv.parquet
btc_1h_features.parquet
btc_1h_labels.parquet


Supported timeframe examples:


1m
5m
15m
1h
4h
1d



---

# Feature Dataset Contract

Feature datasets are stored in:


data/features/


File format:


parquet


Index:


timestamp


Feature naming convention:


feature_family_feature_name


Examples:


returns_1h
momentum_12
momentum_24
volatility_24
volume_zscore
trend_ma_ratio


Feature rules:

- must not use future data
- must be computable from available market data
- must avoid leakage

Example dataset:


timestamp returns_1h momentum_12 volatility_24
2022-01-01 0.0021 0.034 0.015



---

# Label Dataset Contract

Labels are stored in:


data/labels/


File format:


parquet


Index:


timestamp


Example label columns:

| column | description |
|------|-------------|
| forward_return_1h | return between t and t+1 |
| forward_return_4h | return between t and t+4 |
| direction_1h | binary direction |
| triple_barrier_label | event-based label |

Example dataset:


timestamp forward_return_1h direction_1h
2022-01-01 0.0031 1
2022-01-01 -0.0024 0


Label generation must ensure:

- no future leakage into features
- correct temporal alignment


---

# Dataset Alignment Rules

All datasets must share the same timestamp index.

Example:


market data
features
labels
signals


must be aligned by timestamp.

Missing timestamps must be handled explicitly.


---

# Missing Data Rules

Missing values must be handled carefully.

Allowed strategies:

- forward fill
- interpolation
- drop rows

Each dataset pipeline must explicitly define its policy.


---

# Storage Format

The standard storage format is:


Parquet


Reasons:

- columnar format
- fast reads
- compression
- compatibility with pandas and PyArrow


---

# Dataset Validation

All datasets must pass validation checks before being used.

Validation includes:

- timestamp ordering
- duplicate timestamps
- missing values
- numeric data types
- column presence


---

# Dataset Versioning

Datasets must be versioned to ensure reproducibility.

Possible approaches:

- timestamp versioning
- hash-based versioning
- experiment-based versioning

Example:


btc_1h_features_v1.parquet
btc_1h_features_v2.parquet



---

# Future Data Types

The system is designed to support additional datasets:

Funding rates


timestamp
funding_rate


Open interest


timestamp
open_interest


Liquidations


timestamp
liquidation_volume


Order flow proxies


timestamp
buy_volume
sell_volume
imbalance


These datasets must follow the same timestamp conventions.


---

# Summary

The data contracts ensure that:

- datasets are consistent
- pipelines remain compatible
- research remains reproducible
- backtests remain reliable

Every dataset used by the framework must follow the rules defined in this document.