# Backtesting Assumptions

This document defines the **core assumptions used in the backtesting engine** of the BTC Quant Institutional framework.

Backtesting assumptions are critical because unrealistic assumptions can produce misleading performance results.

The goal is to simulate trading conditions that are **as realistic as possible while remaining computationally efficient**.

All strategies evaluated within the framework must follow the assumptions defined in this document.


---

# Core Backtesting Principles

The backtesting engine follows several guiding principles:

### Realism

Backtests must include:

- transaction costs
- bid/ask spread
- slippage
- realistic execution timing

### Determinism

Backtests must be reproducible:

- identical inputs
- identical configuration
- identical random seed

must produce identical results.

### No Lookahead Bias

Strategies must never use future information.

Correct timeline:


features[t]
→ signal[t]
→ order generated at t
→ trade executed at t+1


The engine enforces this rule.


---

# Market Data Assumptions

Initial market data type:


OHLCV candles


Timeframe:


1H


Each candle represents aggregated market activity.

Columns:


open
high
low
close
volume


The timestamp refers to the **opening time of the candle**.


---

# Signal Timing

Signals are generated at time **t** using only information available at **t**.

Example:


features[t]
→ strategy decision
→ signal[t]


To prevent lookahead bias, trades are executed **at the next candle**.

Execution timeline:


t: signal generation
t+1: trade execution


Execution price typically uses the **open of the next candle**.


---

# Order Execution Model

Orders are assumed to be **market orders** in the baseline backtest engine.

Execution price:


next candle open


Example:


signal generated at 10:00
trade executed at 11:00 open


This assumption prevents using intra-candle information.


---

# Transaction Costs

Backtests must include trading costs.

Default cost model:


commission = 5 basis points


Example:


0.05% per trade


Costs are applied to:

- entries
- exits

Round trip cost example:


entry cost + exit cost



---

# Spread Model

The backtest includes a simulated **bid/ask spread**.

Default spread:


2 basis points


Spread is applied as a price adjustment.

Example:

Long position entry:


execution_price = market_price + spread/2


Short position entry:


execution_price = market_price - spread/2



---

# Slippage Model

Slippage models price impact during execution.

Default slippage model:


slippage = volatility × slippage_multiplier


Where:


slippage_multiplier = configurable parameter


The slippage model may depend on:

- volatility
- trade size
- liquidity conditions

In the MVP version, a simple proportional model is used.


---

# Latency Assumptions

Latency represents the delay between signal generation and execution.

Baseline assumption:


1 candle delay


This delay simulates:

- signal processing
- order routing
- exchange matching

Future versions may simulate:

- sub-candle latency
- exchange matching delays


---

# Position Management

The backtesting engine maintains a **portfolio state**.

State includes:


cash
positions
equity
exposure


Position updates occur when orders are filled.


---

# Position Sizing

Position sizing is handled by the **portfolio layer**.

Possible sizing models:

- fixed position size
- volatility targeting
- risk parity
- dynamic allocation

The backtesting engine only executes orders.


---

# Leverage Assumptions

Default leverage:


1x


This means no borrowing is assumed.

Future extensions may include:

- margin trading
- leverage constraints
- liquidation simulation


---

# Portfolio Accounting

Portfolio value is calculated as:


equity = cash + market value of positions


The engine tracks:

- equity curve
- open positions
- realized PnL
- unrealized PnL


---

# Trade Recording

Each trade is recorded with the following fields:


timestamp
asset
side
size
entry_price
exit_price
pnl
costs
holding_period


Trade logs are used for performance analytics.


---

# Performance Metrics

The backtesting engine must compute:

Return metrics


total return
CAGR


Risk metrics


volatility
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
average win
average loss


---

# Backtest Determinism

Backtests must be fully reproducible.

Required conditions:

- fixed random seed
- deterministic pipelines
- versioned datasets
- stored experiment configuration


---

# Known Limitations

The MVP backtest engine makes several simplifications:

- no order book depth simulation
- no partial fills
- no intrabar price simulation
- no market impact model

These features may be added in later versions.


---

# Future Improvements

Future backtesting improvements may include:

- order book simulation
- limit order execution
- market impact models
- liquidity constraints
- intrabar execution models


---

# Summary

The backtesting engine assumes:

- signals generated at time t
- execution at time t+1
- realistic trading costs
- deterministic results

These assumptions aim to ensure that backtests remain **credible, reproducible, and resistant to common research biases**.