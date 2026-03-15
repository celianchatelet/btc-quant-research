
from __future__ import annotations

from typing import Final


# ============================================================================
# PROJECT IDENTITY
# ============================================================================

PROJECT_NAME: Final[str] = "btc_quant_institutional"
PROJECT_VERSION: Final[str] = "0.1.0"
PROJECT_DESCRIPTION: Final[str] = (
    "Institutional-grade quantitative research framework for BTC and crypto."
)

DEFAULT_RANDOM_SEED: Final[int] = 42


# ============================================================================
# ASSET UNIVERSE / MARKET SCOPE
# ============================================================================

DEFAULT_ASSET: Final[str] = "BTC"
DEFAULT_SYMBOL: Final[str] = "BTCUSDT"
DEFAULT_TIMEFRAME: Final[str] = "1H"
DEFAULT_DATA_FREQUENCY: Final[str] = "1h"
DEFAULT_QUOTE_CURRENCY: Final[str] = "USDT"
DEFAULT_EXCHANGE: Final[str] = "binance"
DEFAULT_TIMEZONE: Final[str] = "UTC"


# ============================================================================
# DATASET / STORAGE CONVENTIONS
# ============================================================================

DEFAULT_FILE_ENCODING: Final[str] = "utf-8"
DEFAULT_CSV_SEPARATOR: Final[str] = ","
DEFAULT_PARQUET_ENGINE: Final[str] = "pyarrow"

DATE_FORMAT_YYYY_MM_DD: Final[str] = "%Y-%m-%d"
TIMESTAMP_FORMAT_ISO: Final[str] = "%Y-%m-%dT%H:%M:%S"


# ============================================================================
# CANONICAL OHLCV SCHEMA
# ============================================================================

COL_TIMESTAMP: Final[str] = "timestamp"
COL_OPEN: Final[str] = "open"
COL_HIGH: Final[str] = "high"
COL_LOW: Final[str] = "low"
COL_CLOSE: Final[str] = "close"
COL_VOLUME: Final[str] = "volume"
COL_SYMBOL: Final[str] = "symbol"
COL_TIMEFRAME: Final[str] = "timeframe"
COL_EXCHANGE: Final[str] = "exchange"

OHLCV_COLUMNS: Final[tuple[str, ...]] = (
    COL_TIMESTAMP,
    COL_OPEN,
    COL_HIGH,
    COL_LOW,
    COL_CLOSE,
    COL_VOLUME,
)

OHLCV_COLUMNS_WITH_METADATA: Final[tuple[str, ...]] = (
    COL_TIMESTAMP,
    COL_OPEN,
    COL_HIGH,
    COL_LOW,
    COL_CLOSE,
    COL_VOLUME,
    COL_SYMBOL,
    COL_TIMEFRAME,
    COL_EXCHANGE,
)


# ============================================================================
# FEATURE / LABEL NAMING CONVENTIONS
# ============================================================================

FEATURE_PREFIX: Final[str] = "feat_"
LABEL_PREFIX: Final[str] = "label_"
TARGET_PREFIX: Final[str] = "target_"
PREDICTION_PREFIX: Final[str] = "pred_"
SIGNAL_PREFIX: Final[str] = "signal_"
META_PREFIX: Final[str] = "meta_"

COL_FORWARD_RETURN: Final[str] = "forward_return"
COL_RET_1: Final[str] = "ret_1"
COL_LOG_RET_1: Final[str] = "log_ret_1"
COL_SIGNAL: Final[str] = "signal"
COL_POSITION: Final[str] = "position"
COL_TARGET_POSITION: Final[str] = "target_position"
COL_WEIGHT: Final[str] = "weight"
COL_REGIME: Final[str] = "regime"


# ============================================================================
# EXECUTION / TRADING CONVENTIONS
# ============================================================================

SIDE_BUY: Final[str] = "buy"
SIDE_SELL: Final[str] = "sell"

ORDER_TYPE_MARKET: Final[str] = "market"
ORDER_TYPE_LIMIT: Final[str] = "limit"
ORDER_TYPE_STOP: Final[str] = "stop"

POSITION_LONG: Final[int] = 1
POSITION_FLAT: Final[int] = 0
POSITION_SHORT: Final[int] = -1

BPS_DENOMINATOR: Final[int] = 10_000
PERCENT_DENOMINATOR: Final[int] = 100


# ============================================================================
# BACKTESTING DEFAULTS
# ============================================================================
# These are conservative defaults for code paths that need a fallback.
# Scenario-specific values should still come from configs.

DEFAULT_INITIAL_CAPITAL: Final[float] = 100_000.0
DEFAULT_RISK_FREE_RATE: Final[float] = 0.0
DEFAULT_COMMISSION_BPS: Final[float] = 5.0
DEFAULT_SLIPPAGE_BPS: Final[float] = 2.0
DEFAULT_SPREAD_BPS: Final[float] = 1.0

# Important anti-lookahead convention:
# features at t -> signal decided at t -> execution at next bar by default
DEFAULT_SIGNAL_LAG_BARS: Final[int] = 1


# ============================================================================
# PORTFOLIO / RISK DEFAULTS
# ============================================================================

DEFAULT_MAX_GROSS_EXPOSURE: Final[float] = 1.0
DEFAULT_MAX_NET_EXPOSURE: Final[float] = 1.0
DEFAULT_TARGET_VOLATILITY: Final[float] = 0.15
DEFAULT_MAX_DRAWDOWN_LIMIT: Final[float] = 0.20


# ============================================================================
# VALIDATION DEFAULTS
# ============================================================================

DEFAULT_TRAIN_RATIO: Final[float] = 0.70
DEFAULT_VALID_RATIO: Final[float] = 0.15
DEFAULT_TEST_RATIO: Final[float] = 0.15

DEFAULT_WALK_FORWARD_TRAIN_BARS: Final[int] = 24 * 180  # ~180 days on 1H
DEFAULT_WALK_FORWARD_TEST_BARS: Final[int] = 24 * 30    # ~30 days on 1H
DEFAULT_MONTE_CARLO_RUNS: Final[int] = 1_000


# ============================================================================
# ANNUALIZATION FACTORS
# ============================================================================
# BTC/crypto trades 24/7. For 1H data:
# 24 hours * 365 days = 8760 periods/year

HOURS_PER_DAY: Final[int] = 24
DAYS_PER_YEAR: Final[int] = 365
HOURS_PER_YEAR: Final[int] = HOURS_PER_DAY * DAYS_PER_YEAR
MINUTES_PER_HOUR: Final[int] = 60
SECONDS_PER_MINUTE: Final[int] = 60

ANNUALIZATION_FACTOR_1H: Final[int] = HOURS_PER_YEAR
ANNUALIZATION_FACTOR_4H: Final[int] = DAYS_PER_YEAR * 6
ANNUALIZATION_FACTOR_1D: Final[int] = DAYS_PER_YEAR


# ============================================================================
# REPORTING / EXPERIMENT TRACKING
# ============================================================================

DEFAULT_EXPERIMENT_NAME: Final[str] = "default_experiment"
DEFAULT_RUN_NAME: Final[str] = "default_run"

REPORT_FORMAT_HTML: Final[str] = "html"
REPORT_FORMAT_CSV: Final[str] = "csv"
REPORT_FORMAT_JSON: Final[str] = "json"
REPORT_FORMAT_PARQUET: Final[str] = "parquet"

SUPPORTED_REPORT_FORMATS: Final[tuple[str, ...]] = (
    REPORT_FORMAT_HTML,
    REPORT_FORMAT_CSV,
    REPORT_FORMAT_JSON,
    REPORT_FORMAT_PARQUET,
)


# ============================================================================
# LOGGING
# ============================================================================

DEFAULT_LOGGER_NAME: Final[str] = PROJECT_NAME
DEFAULT_LOG_LEVEL: Final[str] = "INFO"
DEFAULT_LOG_FORMAT: Final[str] = (
    "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
DEFAULT_LOG_DATE_FORMAT: Final[str] = "%Y-%m-%d %H:%M:%S"


# ============================================================================
# CONFIG FILE NAMES
# ============================================================================
# Useful for config loader and tooling.

BASE_CONFIG_FILENAME: Final[str] = "base.yaml"
DATA_CONFIG_FILENAME: Final[str] = "data.yaml"
FEATURES_CONFIG_FILENAME: Final[str] = "features.yaml"
LABELS_CONFIG_FILENAME: Final[str] = "labels.yaml"
EXECUTION_CONFIG_FILENAME: Final[str] = "execution.yaml"
PORTFOLIO_CONFIG_FILENAME: Final[str] = "portfolio.yaml"
VALIDATION_CONFIG_FILENAME: Final[str] = "validation.yaml"
REPORTING_CONFIG_FILENAME: Final[str] = "reporting.yaml"

STANDARD_CONFIG_FILENAMES: Final[tuple[str, ...]] = (
    BASE_CONFIG_FILENAME,
    DATA_CONFIG_FILENAME,
    FEATURES_CONFIG_FILENAME,
    LABELS_CONFIG_FILENAME,
    EXECUTION_CONFIG_FILENAME,
    PORTFOLIO_CONFIG_FILENAME,
    VALIDATION_CONFIG_FILENAME,
    REPORTING_CONFIG_FILENAME,
)


# ============================================================================
# MISSING VALUE / DATA QUALITY CONVENTIONS
# ============================================================================

MISSING_NUMERIC_SENTINEL: Final[float] = float("nan")
MIN_REQUIRED_OHLCV_COLUMNS: Final[tuple[str, ...]] = OHLCV_COLUMNS

# Conservative threshold defaults for future validation modules
MAX_MISSING_RATIO_WARNING: Final[float] = 0.01
MAX_DUPLICATE_RATIO_WARNING: Final[float] = 0.0


# ============================================================================
# MISC
# ============================================================================

EMPTY_STRING: Final[str] = ""
UNKNOWN_VALUE: Final[str] = "unknown"