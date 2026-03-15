# Validation Framework

This document defines the **validation framework** used in the BTC Quant Institutional research system.

The goal of this framework is to ensure that trading strategies are evaluated with **robust statistical procedures** rather than relying on simple backtests.

Backtests alone are insufficient to determine whether a strategy is reliable.

Strategies must pass multiple validation layers before being considered credible.


---

# Validation Philosophy

The validation framework follows several core principles.

### Robustness over Performance

A strategy with lower returns but stable performance across regimes is preferred over a high-return strategy that only works in one specific period.

### Out-of-Sample Evaluation

Strategies must always be tested on data that was **not used during development**.

### Multiple Validation Methods

No single validation method is sufficient.

Robust validation requires multiple independent tests.

### Regime Awareness

Crypto markets change regimes frequently. Strategies must demonstrate stability across:

- bull markets
- bear markets
- sideways markets


---

# Validation Pipeline

The validation pipeline occurs **after the initial backtest**.


backtest
↓
walk-forward analysis
↓
temporal cross-validation
↓
stress testing
↓
sensitivity analysis
↓
regime stability analysis
↓
monte carlo simulation
↓
overfitting diagnostics
↓
validation report


Each step aims to detect different types of weaknesses.


---

# Walk-Forward Analysis

Walk-forward analysis evaluates strategy robustness through **rolling training and testing windows**.

Example:


Train: 2018–2020
Test: 2021

Train: 2019–2021
Test: 2022

Train: 2020–2022
Test: 2023


This approach simulates how the strategy would have evolved in real time.

The strategy must maintain acceptable performance across multiple windows.


---

# Temporal Cross-Validation

Standard machine learning cross-validation is inappropriate for time series.

Instead, **time-aware cross-validation** is used.

Example:


Fold 1: train → test
Fold 2: train → test
Fold 3: train → test


Each fold respects chronological ordering.

This helps detect strategies that are sensitive to specific periods.


---

# Stress Testing

Stress testing evaluates strategy performance under **adverse trading conditions**.

Examples:

Spread widening


2 bps → 5 bps


Slippage increase


1x → 2x slippage


Execution delay


1 candle → 2 candles


If performance collapses under mild stress, the strategy is considered fragile.


---

# Sensitivity Analysis

Sensitivity analysis evaluates how strategy performance changes when parameters are slightly modified.

Example:


lookback window = 20
lookback window = 18
lookback window = 22


Robust strategies should exhibit **stable performance across parameter ranges**.

Highly sensitive strategies are likely overfitted.


---

# Regime Stability Analysis

Strategies must be evaluated across different market regimes.

Example regimes:

Bull market


persistent upward trend


Bear market


persistent downward trend


Sideways market


low trend strength


Strategies that only work in one regime are risky.


---

# Monte Carlo Simulation

Monte Carlo methods evaluate the distribution of possible outcomes.

Examples:

Trade order reshuffling


randomized trade sequence


Bootstrap resampling


random sampling of trade results


These simulations help estimate:

- worst-case drawdowns
- probability of ruin
- distribution of returns


---

# Overfitting Diagnostics

Overfitting occurs when a strategy is excessively optimized for historical data.

Diagnostic methods include:

Parameter stability

Large performance differences between nearby parameter values indicate overfitting.

Performance decay

If performance drops sharply out-of-sample, the strategy may be overfit.

Model complexity

Strategies with too many parameters are more likely to overfit.


---

# Validation Metrics

Validation uses several performance metrics.

Risk-adjusted returns


Sharpe ratio
Sortino ratio
Calmar ratio


Risk metrics


max drawdown
tail risk
volatility


Trade statistics


profit factor
expectancy
hit rate
average win/loss


Consistency metrics


performance stability across time
performance stability across regimes


No single metric should determine strategy quality.


---

# Validation Report

After validation, the framework generates a validation report containing:

- walk-forward results
- stress test results
- sensitivity analysis
- regime analysis
- Monte Carlo statistics
- overfitting diagnostics

These reports are stored in:


reports/validation/


---

# Minimum Validation Requirements

Before a strategy can be considered viable, it must demonstrate:

- positive out-of-sample performance
- acceptable drawdown levels
- stability across regimes
- resilience to moderate execution stress
- parameter robustness


---

# Research Integrity

Researchers must avoid several common pitfalls.

Lookahead bias

Using future information in feature construction.

Data leakage

Information from validation leaking into training.

Over-optimization

Excessive parameter tuning on the same dataset.

Selection bias

Selecting strategies only because they performed well historically.


---

# Summary

The validation framework ensures that strategies are evaluated with:

- realistic assumptions
- rigorous statistical methods
- robust performance diagnostics

The objective is to reduce the probability of deploying strategies that fail in live markets.