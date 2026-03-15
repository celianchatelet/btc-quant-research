# Coding Conventions

This document defines the coding conventions for the BTC Quant Institutional framework.

The objective is to ensure that the codebase remains:

- consistent
- maintainable
- testable
- reproducible
- scalable

These conventions apply to all modules in the project.


---

# General Principles

The codebase must follow these principles:

### Clarity over cleverness

Code must be easy to read and understand.

Avoid unnecessarily clever or overly compact implementations.

### Robustness over speed of implementation

Do not write shortcuts that reduce code quality or reliability.

### Explicitness over ambiguity

Prefer explicit names, explicit parameters, and explicit behavior.

### Reproducibility over hidden state

Avoid hidden side effects and non-deterministic behavior.

### Modularity over monolithic design

Each module should have a single clear responsibility.


---

# Python Version

The project standard is:

```text
Python 3.11+

All code must be compatible with this version baseline.

Formatting Rules

Formatting is standardized with the following tools:

black

ruff

Rules:

line length: 100 characters

use 4 spaces for indentation

use trailing commas when appropriate

keep function signatures readable

avoid unnecessarily long lines

Naming Conventions
Files

Use lowercase snake_case.

Examples:

feature_pipeline.py
triple_barrier.py
volatility_targeting.py
Variables

Use snake_case.

Examples:

lookback_window = 24
annualized_volatility = 0.35
Functions

Use snake_case and verb-oriented names.

Examples:

load_dataset()
build_features()
compute_sharpe_ratio()
run_backtest()
Classes

Use PascalCase.

Examples:

FeaturePipeline
BacktestEngine
PortfolioState
ValidationReport
Constants

Use UPPER_SNAKE_CASE.

Examples:

DEFAULT_TIMEFRAME = "1h"
TRADING_DAYS_PER_YEAR = 365
HOURS_PER_DAY = 24
Private helpers

Prefix internal helpers with an underscore.

Examples:

def _validate_columns(...)
def _compute_trade_pnl(...)
Module Design Rules

Each module should have a single clear purpose.

Examples:

Good:

returns.py computes returns features

metrics.py computes performance metrics

slippage.py contains slippage models

Bad:

one file mixing feature engineering, backtesting, and plotting

one file handling both IO and strategy logic without separation

Avoid “god files” that centralize too many responsibilities.

Function Design Rules

Functions should be:

small enough to understand easily

deterministic when possible

explicit in inputs and outputs

free of hidden side effects unless clearly documented

Prefer:

def compute_returns(close: pd.Series, periods: int) -> pd.Series:
    ...

Over:

def do_stuff(df):
    ...

Guidelines:

use descriptive names

prefer pure functions when possible

validate important assumptions early

return predictable objects

Class Design Rules

Use classes when they add real structure.

Good use cases:

stateful components

engines

pipelines

configuration containers

domain models

Avoid creating classes when a simple function is enough.

Example good candidates:

BacktestEngine

FeaturePipeline

ExperimentRunner

Avoid unnecessary OOP layers.

Type Hints

Type hints are required for public functions and methods whenever reasonable.

Example:

def compute_cagr(equity_curve: pd.Series, periods_per_year: int) -> float:
    ...

Benefits:

better readability

better IDE support

easier refactoring

safer interfaces

Use standard typing tools where helpful:

Any

Optional

Sequence

Mapping

Iterable

Avoid overcomplicating type annotations.

Docstrings

Public functions, classes, and modules should have docstrings when the behavior is not completely obvious.

Use concise docstrings.

Example:

def compute_drawdown(equity_curve: pd.Series) -> pd.Series:
    """Compute drawdown series from an equity curve."""

For more complex functions, document:

purpose

parameters

returns

important assumptions

Do not add useless docstrings that repeat the function name without information.

Imports

Imports must be ordered in three groups:

standard library

third-party libraries

local project imports

Example:

from pathlib import Path

import numpy as np
import pandas as pd

from btc_quant_institutional.core.exceptions import ValidationError

Rules:

avoid wildcard imports

avoid deep circular imports

import only what is needed

prefer absolute imports within the project

Absolute Imports

Use absolute imports inside the project.

Preferred:

from btc_quant_institutional.core.paths import PROJECT_ROOT

Avoid:

from ..core.paths import PROJECT_ROOT

Absolute imports improve readability and reduce import fragility.

Dependency Direction

The project follows a strict architectural dependency flow.

Allowed direction:

core
↓
domain / data
↓
features / labels
↓
strategies
↓
portfolio
↓
execution
↓
backtesting
↓
analytics
↓
validation
↓
reporting
↓
live

Rules:

lower layers must not depend on higher layers

core should remain lightweight

analytics must not be imported by data

reporting must not define business logic

This is critical to avoid circular dependencies.

Error Handling

Do not silently swallow errors.

Bad:

try:
    ...
except Exception:
    pass

Preferred:

raise explicit exceptions

use project-specific exceptions when appropriate

fail early when contracts are violated

Example:

raise ValueError("Input dataframe must contain a 'close' column.")

For reusable framework logic, prefer custom exceptions from the core layer.

Validation of Inputs

Functions and classes must validate important assumptions.

Examples:

required columns exist

index is sorted

timestamps are unique

values are numeric when required

parameters are in valid ranges

Validation must happen early to avoid silent downstream corruption.

DataFrame Conventions

Pandas DataFrames are central in the project and must follow strict conventions.

Rules:

timestamps should be in the index when dealing with time series

column names should be lowercase snake_case

avoid mutating input DataFrames unless explicitly intended

copy defensively when mutation may create side effects

preserve index alignment carefully

Always be careful with:

sorting

shifting

rolling calculations

joins and merges

These operations are common sources of leakage and subtle bugs.

Time Series Safety Rules

This project is time-series sensitive.

Therefore:

never use future data in feature computation

use .shift() explicitly when needed

preserve chronological order at all times

do not shuffle time series unless explicitly part of a Monte Carlo procedure

make train/test boundaries explicit

If a function may create lookahead bias, document it clearly and guard against misuse.

Configuration Rules

Configuration must not be hardcoded across the project.

Use:

config files

environment variables

structured config objects

Avoid scattered magic numbers.

Bad:

if volatility > 0.0347:
    ...

Preferred:

if volatility > regime_threshold:
    ...

Constants should live in configuration or dedicated constants modules.

Logging Rules

Use structured logging for important events.

Log:

dataset loading

validation failures

experiment start/end

backtest start/end

important warnings

Do not use uncontrolled print statements throughout the codebase.

Use the project logging layer instead.

Testing Rules

Code should be written to be testable.

Guidelines:

prefer deterministic functions

isolate side effects

avoid unnecessary hidden state

design modules with clear interfaces

Tests should cover:

normal behavior

edge cases

invalid inputs

reproducibility-critical logic

Reproducibility Rules

Research code must be reproducible.

Requirements:

fixed seeds when randomness is used

deterministic transformations where possible

versioned datasets

saved configurations for experiments

Randomness must never be implicit.

Performance Guidelines

Performance matters, but only after correctness.

Priority order:

correctness

reproducibility

readability

performance optimization

Only optimize code after correctness is established.

Use vectorization when reasonable, but do not sacrifice clarity unnecessarily.

Numba or more advanced optimization should only be introduced where it brings clear value.

Comments

Use comments sparingly and intelligently.

Good comments explain:

why something is done

non-obvious assumptions

important edge-case handling

Bad comments explain obvious syntax.

Good:

# Shift signal by one bar to avoid executing on information from the same candle close.

Bad:

# Add 1 to i
i += 1
TODO Rules

TODOs are allowed only when they are specific and actionable.

Good:

# TODO: add partial fill simulation once broker model supports intrabar liquidity.

Bad:

# TODO: improve this

Do not leave vague placeholders.

Script Conventions

Scripts in scripts/ should:

remain thin

orchestrate modules rather than contain business logic

parse configuration

call pipelines

log outputs clearly

Business logic belongs in src/btc_quant_institutional/, not in scripts.

Notebook Conventions

Notebooks are allowed for exploration only.

Rules:

notebooks must not become the canonical implementation

production logic must live in package modules

important research findings must be migrated to scripts or reports

The framework source code remains the source of truth.

Code Review Checklist

Before considering a file complete, verify:

Is the responsibility of the file clear?

Are naming conventions respected?

Are imports clean and minimal?

Are inputs validated?

Is time-series leakage avoided?

Is the code testable?

Is the behavior reproducible?

Are dependencies architecturally valid?

Summary

These coding conventions ensure that the BTC Quant Institutional framework remains:

clean

modular

reliable

reproducible

extensible

All future modules should follow these conventions.