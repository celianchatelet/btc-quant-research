
# BTC Quant Institutional

Institutional-grade quantitative research framework for Bitcoin and crypto markets.

This project is designed as a **professional research platform** similar to the internal frameworks used by quantitative trading desks, hedge funds, and prop trading firms.

The goal is **not to build a simple trading bot**, but to create a **robust and reproducible quantitative research environment**.

The framework focuses on:

- reliable datasets
- reproducible experiments
- robust alpha research
- realistic backtesting
- rigorous validation
- professional performance analytics


---

# Core Philosophy

This framework follows several core principles used in institutional quantitative research:

**Robustness > Complexity**

Simple models that survive validation are preferred over complex models that overfit.

**Validation > Optimization**

Strategies must be tested with proper out-of-sample validation.

**Realism > Apparent Performance**

Backtests must simulate realistic execution assumptions.

**Interpretability > Black Boxes**

Understandable models are preferred over opaque ones unless the gain is significant.


---

# Project Scope

Initial research universe:

- Asset: **Bitcoin (BTC)**
- Timeframe: **1H**
- Data: **OHLCV**

Future extensions may include:

- ETH and additional crypto assets
- funding rates
- open interest
- liquidations
- order flow proxies
- volume profile
- order book data


---

# System Architecture

The framework is organized into several layers:

### DATA LAYER

Responsible for:

- data ingestion
- data validation
- data cleaning
- dataset construction

### FEATURE ENGINEERING

Builds quantitative features such as:

- returns
- momentum
- volatility
- trend
- mean reversion
- microstructure proxies
- regime indicators

### LABELING

Defines prediction targets:

- forward returns
- classification labels
- triple barrier events
- meta-labeling

### ALPHA MODELS

Different strategy families:

- momentum models
- mean reversion models
- trend following
- breakout models
- factor models
- volatility models
- regime detection
- machine learning models

### PORTFOLIO LAYER

Transforms signals into positions:

- position sizing
- volatility targeting
- exposure control
- drawdown control

### EXECUTION LAYER

Simulates realistic trading:

- orders
- fills
- slippage
- spread
- transaction costs
- latency assumptions

### BACKTESTING ENGINE

Runs strategy simulations with:

- realistic execution
- portfolio state management
- result tracking

### ANALYTICS

Evaluates strategy performance:

- Sharpe ratio
- Sortino ratio
- drawdowns
- trade statistics
- tail risk
- attribution

### VALIDATION

Tests robustness with:

- walk-forward analysis
- temporal cross-validation
- Monte Carlo simulation
- stress testing
- sensitivity analysis

### REPORTING

Generates research reports and diagnostics.

### LIVE LAYER

Future paper trading and live readiness.


---

# Project Structure


btc_quant_institutional/

README.md
pyproject.toml
requirements.txt
.gitignore
.env.example

configs/

data/

reports/

experiments/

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


git clone <repo-url>
cd btc_quant_institutional


Create a virtual environment:


python -m venv venv
source venv/bin/activate


Install dependencies:


pip install -r requirements.txt


Create environment file:


cp .env.example .env



---

# Research Workflow

The research workflow follows a strict pipeline to prevent biases.


raw data
↓
cleaning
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
research report


Each stage is implemented in separate modules to ensure modularity.


---

# Backtesting Principles

The framework is designed to avoid the most common sources of bias.

### Lookahead Bias

Signals cannot use future data.

### Data Leakage

Training and validation must be properly separated.

### Unrealistic Execution

Backtests must include:

- commissions
- spread
- slippage

### Overfitting

Strategies must be validated using:

- out-of-sample testing
- walk-forward analysis
- stability checks


---

# Minimum Metrics

Strategies must be evaluated using a full set of performance metrics:

- total return
- CAGR
- volatility
- Sharpe ratio
- Sortino ratio
- Calmar ratio
- maximum drawdown
- drawdown duration
- profit factor
- expectancy
- hit rate
- turnover
- exposure
- skew
- kurtosis
- VaR
- CVaR


---

# MVP Scope

The initial MVP includes:

- BTC only
- 1H timeframe
- OHLCV data
- robust dataset pipeline
- feature pipeline
- basic labels
- 3–5 baseline strategies
- realistic backtest engine
- professional performance metrics
- walk-forward validation
- basic stress tests
- research reporting

The MVP intentionally excludes:

- reinforcement learning
- high-frequency trading
- order book depth models
- multi-asset portfolio allocation
- massive hyperparameter optimization


---

# Development Principles

Code must be:

- modular
- testable
- reproducible
- documented

All experiments must be reproducible with:

- fixed random seeds
- saved configurations
- versioned datasets


---

# Future Extensions

Possible future extensions include:

- machine learning alpha models
- ensemble strategies
- regime detection models
- portfolio allocation across strategies
- paper trading
- live trading infrastructure


---

# License

Internal research framework.

---

# Author

Célian Chatelet  
Aerospace Engineering Student — IPSA  
Quantitative Research & Crypto Markets
=======
# btc-quant-research
Modular quantitative research framework for algorithmic trading on Bitcoin markets

