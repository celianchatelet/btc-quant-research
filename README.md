# BTC Quant Institutional

Institutional-grade quantitative research framework for Bitcoin and crypto markets.

This project aims to reproduce the **research infrastructure used by quantitative trading desks, hedge funds, and proprietary trading firms**, adapted for systematic crypto market research.

The objective is **not to build a simple trading bot**, but to create a **robust, modular, and reproducible research environment for developing and validating trading strategies**.

---

# Project Goals

This framework focuses on building a **professional quantitative research workflow**, including:

• reliable dataset pipelines  
• modular feature engineering  
• systematic label generation  
• alpha model experimentation  
• realistic backtesting  
• execution simulation  
• robust validation methods  
• professional performance analytics  

The goal is to enable **rigorous alpha research under realistic assumptions**.

---

# Core Philosophy

This framework follows principles commonly used in institutional quantitative research.

### Robustness > Complexity

Simple models that survive validation are preferred over complex models that overfit.

### Validation > Optimization

Strategies must pass strict out-of-sample validation.

### Realism > Apparent Performance

Backtests must simulate realistic execution assumptions.

### Interpretability > Black Boxes

Understandable models are preferred unless complexity clearly improves performance.

---

# Research Universe

Initial scope:

Asset  
• Bitcoin (BTC)

Timeframe  
• 1H candles

Data  
• OHLCV market data

Future extensions may include:

• Ethereum and additional crypto assets  
• funding rates  
• open interest  
• liquidations  
• order flow proxies  
• volume profile  
• order book signals  

---

# System Architecture

The framework is organized into modular research layers.


Market Data
↓
Dataset Pipeline
↓
Feature Engineering
↓
Label Generation
↓
Alpha Models
↓
Portfolio Construction
↓
Execution Simulation
↓
Backtesting Engine
↓
Performance Analytics
↓
Validation
↓
Research Reports


Each component is separated into independent modules to ensure **modularity, reproducibility, and extensibility**.

---

# Architecture Layers

## Data Layer

Responsible for:

• data ingestion  
• data validation  
• data cleaning  
• dataset construction  

---

## Feature Engineering

Generates quantitative signals such as:

• returns  
• momentum  
• volatility  
• trend indicators  
• mean reversion signals  
• microstructure proxies  
• regime indicators  

---

## Label Generation

Defines prediction targets:

• forward returns  
• classification labels  
• triple barrier events  
• meta-labeling  

---

## Alpha Models

Research framework for multiple strategy families:

• momentum strategies  
• mean reversion strategies  
• trend following models  
• breakout models  
• factor models  
• volatility strategies  
• regime detection models  
• machine learning models  

---

## Portfolio Layer

Transforms signals into tradable positions:

• position sizing  
• volatility targeting  
• exposure control  
• drawdown limits  

---

## Execution Layer

Simulates realistic trading conditions:

• orders  
• fills  
• spread  
• slippage  
• transaction costs  
• latency assumptions  

---

## Backtesting Engine

Runs strategy simulations with:

• realistic execution assumptions  
• portfolio state management  
• trade tracking  
• performance logging  

---

## Analytics

Evaluates strategy performance using:

• Sharpe ratio  
• Sortino ratio  
• drawdown analysis  
• trade statistics  
• tail risk metrics  
• performance attribution  

---

## Validation

Ensures strategy robustness using:

• walk-forward validation  
• temporal cross-validation  
• Monte Carlo simulations  
• stress testing  
• parameter sensitivity analysis  

---

## Reporting

Generates research reports and diagnostics.

---

# Project Structure


btc_quant_institutional/

README.md
pyproject.toml
requirements.txt
.env.example

configs/
data/
experiments/
reports/
notebooks/

scripts/

src/btc_quant_institutional/

core/
data/
features/
labels/
execution/
portfolio/
backtesting/
analytics/
validation/
reporting/
live/

tests/


---

# Installation

Clone the repository:


git clone https://github.com/celianchatelet/btc-quant-research.git

cd btc_quant_institutional


Create a virtual environment:


python -m venv venv
source venv/bin/activate


Install dependencies:


pip install -r requirements.txt


Create environment configuration:


cp .env.example .env


---

# Research Workflow

The research process follows a strict pipeline to prevent biases.


raw market data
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


---

# Backtesting Principles

The framework is designed to avoid common pitfalls in quantitative research.

### Lookahead Bias

Signals cannot use future information.

### Data Leakage

Training and validation data must remain strictly separated.

### Unrealistic Execution

Backtests include:

• commissions  
• spread  
• slippage  

### Overfitting

Strategies must pass:

• out-of-sample testing  
• walk-forward validation  
• robustness checks  

---

# Performance Metrics

Strategies are evaluated using a comprehensive metric set.

Core metrics:

• total return  
• CAGR  
• volatility  
• Sharpe ratio  
• Sortino ratio  
• Calmar ratio  

Risk metrics:

• maximum drawdown  
• drawdown duration  
• Value-at-Risk (VaR)  
• Conditional VaR (CVaR)  

Trade metrics:

• hit rate  
• expectancy  
• profit factor  
• turnover  
• exposure  

Distribution metrics:

• skewness  
• kurtosis  

---

# MVP Scope

The initial MVP includes:

• BTC only  
• 1H timeframe  
• OHLCV data  
• dataset pipeline  
• feature engineering pipeline  
• basic labels  
• baseline strategies  
• realistic backtest engine  
• performance analytics  
• walk-forward validation  

Excluded from MVP:

• reinforcement learning  
• high-frequency trading  
• order book depth modeling  
• large-scale hyperparameter optimization  

---

# Development Principles

All code must be:

• modular  
• testable  
• reproducible  
• documented  

Experiments must be reproducible through:

• fixed random seeds  
• versioned datasets  
• configuration files  

---

# Future Extensions

Potential extensions include:

• machine learning alpha models  
• ensemble strategies  
• regime detection models  
• multi-strategy portfolio allocation  
• paper trading  
• live trading infrastructure  

---

# Author

**Célian Chatelet**  
Aerospace Engineering Student — IPSA  
Quantitative Research & Crypto Markets