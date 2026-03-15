
from __future__ import annotations

from enum import Enum


class StrEnum(str, Enum):
    """
    Backward-compatible string enum.

    Python 3.11 introduces enum.StrEnum, but we implement a local version
    for compatibility and explicit control.
    """

    def __str__(self) -> str:
        return str(self.value)

    @classmethod
    def values(cls) -> list[str]:
        return [member.value for member in cls]

    @classmethod
    def has_value(cls, value: str) -> bool:
        return value in cls.values()


# ============================================================================
# MARKET / DATA
# ============================================================================


class Exchange(StrEnum):
    BINANCE = "binance"
    BYBIT = "bybit"
    OKX = "okx"
    COINBASE = "coinbase"
    KRAKEN = "kraken"
    UNKNOWN = "unknown"


class AssetClass(StrEnum):
    CRYPTO = "crypto"
    EQUITY = "equity"
    FUTURES = "futures"
    FOREX = "forex"
    COMMODITY = "commodity"
    INDEX = "index"
    UNKNOWN = "unknown"


class DataSourceType(StrEnum):
    CSV = "csv"
    PARQUET = "parquet"
    API = "api"
    DATABASE = "database"
    UNKNOWN = "unknown"


class DatasetSplit(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"
    FULL = "full"


class Frequency(StrEnum):
    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    M30 = "30m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"
    W1 = "1w"


class PriceField(StrEnum):
    OPEN = "open"
    HIGH = "high"
    LOW = "low"
    CLOSE = "close"
    VOLUME = "volume"
    VWAP = "vwap"
    MID = "mid"
    TYPICAL = "typical"


# ============================================================================
# FEATURES / LABELS / SIGNALS
# ============================================================================


class FeatureGroup(StrEnum):
    RETURNS = "returns"
    MOMENTUM = "momentum"
    TREND = "trend"
    MEAN_REVERSION = "mean_reversion"
    VOLATILITY = "volatility"
    VOLUME = "volume"
    MICROSTRUCTURE_PROXY = "microstructure_proxy"
    REGIME = "regime"
    NORMALIZATION = "normalization"


class LabelType(StrEnum):
    FORWARD_RETURN = "forward_return"
    CLASSIFICATION = "classification"
    TRIPLE_BARRIER = "triple_barrier"
    META_LABEL = "meta_label"


class PredictionTask(StrEnum):
    REGRESSION = "regression"
    CLASSIFICATION = "classification"
    RANKING = "ranking"


class SignalDirection(StrEnum):
    LONG = "long"
    SHORT = "short"
    FLAT = "flat"


class SignalSide(StrEnum):
    """
    Signal-side semantics and realized directional values.

    This enum intentionally mixes:
    - semantic conventions for signal encoding
    - realized directional states used inside domain objects

    This keeps the current domain layer compatible without forcing a split
    between "side convention" and "actual direction" too early.
    """

    LONG = "long"
    SHORT = "short"
    FLAT = "flat"
    LONG_SHORT = "long_short"
    LONG_FLAT = "long_flat"
    SHORT_FLAT = "short_flat"
    LONG_FLAT_SHORT = "long_flat_short"


class SignalType(StrEnum):
    """
    Logical signal families.

    Values are intentionally broad and stable so they can be reused by:
    - rules-based alphas
    - ML outputs
    - regime filters
    - downstream portfolio policies
    """

    DIRECTIONAL = "directional"
    ENTRY = "entry"
    EXIT = "exit"
    FILTER = "filter"
    SCORE = "score"
    WEIGHT = "weight"
    PROBABILITY = "probability"
    ALLOCATION = "allocation"


class RegimeType(StrEnum):
    TRENDING = "trending"
    MEAN_REVERTING = "mean_reverting"
    HIGH_VOL = "high_vol"
    LOW_VOL = "low_vol"
    CHOPPY = "choppy"
    BULL = "bull"
    BEAR = "bear"
    NEUTRAL = "neutral"
    UNKNOWN = "unknown"


class StrategyFamily(StrEnum):
    MOMENTUM = "momentum"
    MEAN_REVERSION = "mean_reversion"
    TREND = "trend"
    BREAKOUT = "breakout"
    FACTOR = "factor"
    VOLATILITY = "volatility"
    REGIME = "regime"
    MICROSTRUCTURE = "microstructure"
    ML = "ml"
    ENSEMBLE = "ensemble"


# ============================================================================
# EXECUTION / ORDERS / FILLS
# ============================================================================


class Side(StrEnum):
    BUY = "buy"
    SELL = "sell"


class OrderType(StrEnum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class OrderStatus(StrEnum):
    CREATED = "created"
    SUBMITTED = "submitted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class TimeInForce(StrEnum):
    GTC = "gtc"
    IOC = "ioc"
    FOK = "fok"
    DAY = "day"


class FillType(StrEnum):
    """
    Type of fill event in the execution layer.

    EXECUTION
        Standard trade execution fill.

    PARTIAL
        Partial fill of an order.

    FULL
        Full fill of an order.
    """

    EXECUTION = "execution"
    PARTIAL = "partial"
    FULL = "full"


class LiquiditySide(StrEnum):
    """
    Execution liquidity classification.

    MAKER / TAKER are the core realistic values for crypto venues.
    UNKNOWN is kept for offline / synthetic / incomplete fills.
    """

    MAKER = "maker"
    TAKER = "taker"
    UNKNOWN = "unknown"


class ExecutionStyle(StrEnum):
    NEXT_BAR_OPEN = "next_bar_open"
    NEXT_BAR_VWAP = "next_bar_vwap"
    SAME_BAR_CLOSE = "same_bar_close"
    MID = "mid"
    CUSTOM = "custom"


class SlippageModel(StrEnum):
    FIXED_BPS = "fixed_bps"
    PERCENT_OF_SPREAD = "percent_of_spread"
    VOLATILITY_SCALED = "volatility_scaled"
    VOLUME_SCALED = "volume_scaled"
    CUSTOM = "custom"


class CostModel(StrEnum):
    FIXED_BPS = "fixed_bps"
    FIXED_CASH = "fixed_cash"
    TIERED = "tiered"
    CUSTOM = "custom"


# ============================================================================
# PORTFOLIO / RISK
# ============================================================================


class PositionSide(StrEnum):
    LONG = "long"
    SHORT = "short"
    FLAT = "flat"


class PortfolioAction(StrEnum):
    OPEN = "open"
    CLOSE = "close"
    INCREASE = "increase"
    REDUCE = "reduce"
    HOLD = "hold"
    REVERSE = "reverse"


class SizingMethod(StrEnum):
    FIXED_NOTIONAL = "fixed_notional"
    FIXED_FRACTION = "fixed_fraction"
    VOL_TARGET = "vol_target"
    RISK_TARGET = "risk_target"
    KELLY_FRACTION = "kelly_fraction"
    EQUAL_WEIGHT = "equal_weight"


class RiskMeasure(StrEnum):
    VOLATILITY = "volatility"
    VAR = "var"
    CVAR = "cvar"
    DRAWDOWN = "drawdown"
    TURNOVER = "turnover"
    EXPOSURE = "exposure"


# ============================================================================
# RESEARCH / VALIDATION
# ============================================================================


class ResearchRunStatus(StrEnum):
    CREATED = "created"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ValidationMethod(StrEnum):
    TRAIN_TEST_SPLIT = "train_test_split"
    WALK_FORWARD = "walk_forward"
    TEMPORAL_CV = "temporal_cv"
    MONTE_CARLO = "monte_carlo"
    STRESS = "stress"
    SENSITIVITY = "sensitivity"
    STABILITY = "stability"
    REGIME_ANALYSIS = "regime_analysis"
    OVERFITTING = "overfitting"


__all__ = [
    "StrEnum",
    # Market / data
    "Exchange",
    "AssetClass",
    "DataSourceType",
    "DatasetSplit",
    "Frequency",
    "PriceField",
    # Features / labels / signals
    "FeatureGroup",
    "LabelType",
    "PredictionTask",
    "SignalDirection",
    "SignalSide",
    "SignalType",
    "RegimeType",
    "StrategyFamily",
    # Execution / orders / fills
    "Side",
    "OrderType",
    "OrderStatus",
    "TimeInForce",
    "FillType",
    "LiquiditySide",
    "ExecutionStyle",
    "SlippageModel",
    "CostModel",
    # Portfolio / risk
    "PositionSide",
    "PortfolioAction",
    "SizingMethod",
    "RiskMeasure",
    # Research / validation
    "ResearchRunStatus",
    "ValidationMethod",
]