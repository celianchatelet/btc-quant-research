# Research Workflow

This document defines the **standard research workflow** for the BTC Quant Institutional framework.

The objective of this workflow is to ensure that quantitative research remains:

- reproducible
- statistically valid
- free of common biases
- structured and modular

Every research experiment must follow the same pipeline.


---

# Research Pipeline Overview

The full research pipeline follows this sequence:


raw data
↓
data cleaning
↓
dataset construction
↓
feature engineering
↓
label generation
↓
signal generation
↓
portfolio construction
↓
execution simulation
↓
backtesting
↓
performance analytics
↓
validation
↓
research reporting


Each stage is implemented in separate modules to maintain **clean architecture**.


---

# Step 1 — Raw Data Collection

Location:


data/raw/


Raw data may come from multiple sources:

- exchange APIs
- historical datasets
- third-party providers

Examples:

- OHLCV candles
- funding rates
- open interest
- liquidation data

Raw datasets must remain **unchanged** once stored.


---

# Step 2 — Data Cleaning

Location:


data/cleaning/


Cleaning includes:

- timestamp normalization
- duplicate removal
- missing data handling
- outlier detection

Cleaning must **never introduce forward-looking information**.


---

# Step 3 — Dataset Construction

Location:


data/processed/


The cleaned market data is transformed into a **canonical dataset**.

Example dataset:


btc_1h_ohlcv.parquet


Properties:

- UTC timestamps
- strictly increasing index
- validated schema


---

# Step 4 — Feature Engineering

Location:


data/features/


Feature engineering transforms market data into **predictive signals**.

Examples:

Momentum features


momentum_12
momentum_24


Volatility features


volatility_24
volatility_48


Trend indicators


ma_ratio
trend_strength


Rules:

- features must use only past data
- no leakage from future prices


---

# Step 5 — Label Generation

Location:


data/labels/


Labels define the prediction targets.

Examples:

Forward returns


forward_return_1h
forward_return_4h


Directional labels


direction_1h


Event-based labels


triple_barrier_label


Label generation must ensure **correct temporal alignment**.


---

# Step 6 — Signal Generation

Location:


strategies/


Strategies convert features into **trading signals**.

Examples:

Momentum strategies


ts_momentum
breakout_momentum


Mean reversion strategies


zscore_reversion
bollinger_reversion


Trend following


dual_ma_trend


Signals typically take values such as:


-1 short
0 neutral
1 long



---

# Step 7 — Portfolio Construction

Location:


portfolio/


Signals are converted into positions.

Portfolio rules may include:

- position sizing
- volatility targeting
- exposure limits
- drawdown control

The portfolio layer enforces **risk management**.


---

# Step 8 — Execution Simulation

Location:


execution/


Execution models simulate real trading conditions.

Elements include:

- commissions
- spread
- slippage
- latency

This ensures the backtest reflects realistic execution costs.


---

# Step 9 — Backtesting

Location:


backtesting/


The backtesting engine simulates trading over historical data.

Responsibilities:

- manage portfolio state
- simulate trade execution
- track equity curve
- record trades


---

# Step 10 — Performance Analytics

Location:


analytics/


Strategy performance must be evaluated with professional metrics.

Key metrics include:

Risk-adjusted performance


Sharpe ratio
Sortino ratio
Calmar ratio


Drawdown metrics


max drawdown
drawdown duration


Trade metrics


profit factor
expectancy
hit rate
average win / loss


Risk metrics


VaR
CVaR
skew
kurtosis



---

# Step 11 — Validation

Location:


validation/


Validation tests the robustness of strategies.

Methods include:

Walk-forward testing


rolling train/test windows


Temporal cross-validation


time-aware cross validation


Stress testing


slippage shocks
spread widening
execution delays


Monte Carlo simulations


trade reshuffling
bootstrap simulations



---

# Step 12 — Research Reporting

Location:


reporting/


The reporting layer generates research outputs such as:

- performance reports
- charts
- diagnostics
- strategy comparisons

Reports are stored in:


reports/research/



---

# Experiment Tracking

Each research experiment must be tracked.

Experiments must store:

- configuration
- dataset version
- model parameters
- results

Location:


experiments/

This ensures reproducibility.


---

# Reproducibility Requirements

Every research run must be reproducible.

Requirements:

- fixed random seeds
- saved experiment configuration
- versioned datasets
- stored results


---

# Common Research Pitfalls

Researchers must avoid several common mistakes.

Lookahead bias

Using future data in features.

Data leakage

Information from validation leaking into training.

Overfitting

Excessive parameter optimization.

Unrealistic execution assumptions

Ignoring spread or transaction costs.

Poor validation

Evaluating strategies only on in-sample data.


---

# Summary

The research workflow ensures that:

- research remains systematic
- strategies are validated properly
- results are reproducible
- backtests remain realistic

Every experiment must follow this workflow to maintain the integrity of the research process.