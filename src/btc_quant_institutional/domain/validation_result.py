
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd

from btc_quant_institutional.core.constants import (
    DEFAULT_ASSET,
    DEFAULT_EXCHANGE,
    DEFAULT_QUOTE_CURRENCY,
    DEFAULT_SYMBOL,
    DEFAULT_TIMEFRAME,
    DEFAULT_TIMEZONE,
)
from btc_quant_institutional.core.enums import AssetClass, Exchange, ValidationMethod
from btc_quant_institutional.core.exceptions import ValidationError, ValidationResultError
from btc_quant_institutional.core.types import MetadataDict, TimestampLike
from btc_quant_institutional.core.utils import filter_none_values, to_timestamp

from btc_quant_institutional.domain.backtest_result import BacktestResult


@dataclass(frozen=True)
class ValidationRunMetadata:
    """
    Metadata describing a validation run.
    """

    validation_id: str
    validation_name: str
    method: ValidationMethod
    strategy_name: str
    symbol: str = DEFAULT_SYMBOL
    asset: str = DEFAULT_ASSET
    quote_currency: str = DEFAULT_QUOTE_CURRENCY
    timeframe: str = DEFAULT_TIMEFRAME.lower()
    exchange: Exchange = Exchange(DEFAULT_EXCHANGE)
    asset_class: AssetClass = AssetClass.CRYPTO
    timezone: str = DEFAULT_TIMEZONE
    dataset_name: Optional[str] = None
    config_name: Optional[str] = None
    config_version: Optional[str] = None
    validator_version: Optional[str] = None
    source: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        validation_id_value = str(self.validation_id).strip()
        if not validation_id_value:
            raise ValidationError("ValidationRunMetadata.validation_id must be non-empty.")
        object.__setattr__(self, "validation_id", validation_id_value)

        validation_name_value = str(self.validation_name).strip()
        if not validation_name_value:
            raise ValidationError("ValidationRunMetadata.validation_name must be non-empty.")
        object.__setattr__(self, "validation_name", validation_name_value)

        strategy_name_value = str(self.strategy_name).strip()
        if not strategy_name_value:
            raise ValidationError("ValidationRunMetadata.strategy_name must be non-empty.")
        object.__setattr__(self, "strategy_name", strategy_name_value)

        timeframe_value = str(self.timeframe).strip().lower()
        if not timeframe_value:
            raise ValidationError("ValidationRunMetadata.timeframe must be non-empty.")
        object.__setattr__(self, "timeframe", timeframe_value)

        if not isinstance(self.method, ValidationMethod):
            object.__setattr__(self, "method", ValidationMethod(str(self.method).lower()))

        if not self.symbol or not str(self.symbol).strip():
            raise ValidationError("ValidationRunMetadata.symbol must be non-empty.")

        if not self.asset or not str(self.asset).strip():
            raise ValidationError("ValidationRunMetadata.asset must be non-empty.")

        if not self.quote_currency or not str(self.quote_currency).strip():
            raise ValidationError("ValidationRunMetadata.quote_currency must be non-empty.")

        if not isinstance(self.exchange, Exchange):
            object.__setattr__(self, "exchange", Exchange(str(self.exchange).lower()))

        if not isinstance(self.asset_class, AssetClass):
            object.__setattr__(self, "asset_class", AssetClass(str(self.asset_class).lower()))

        if not self.timezone or not str(self.timezone).strip():
            raise ValidationError("ValidationRunMetadata.timezone must be non-empty.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "validation_id": self.validation_id,
            "validation_name": self.validation_name,
            "method": self.method.value,
            "strategy_name": self.strategy_name,
            "symbol": self.symbol,
            "asset": self.asset,
            "quote_currency": self.quote_currency,
            "timeframe": self.timeframe,
            "exchange": self.exchange.value,
            "asset_class": self.asset_class.value,
            "timezone": self.timezone,
            **filter_none_values(
                {
                    "dataset_name": self.dataset_name,
                    "config_name": self.config_name,
                    "config_version": self.config_version,
                    "validator_version": self.validator_version,
                    "source": self.source,
                }
            ),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ValidationWindow:
    """
    Explicit time boundaries for a validation slice.

    Examples
    --------
    - walk-forward train/test split
    - temporal CV fold
    - subperiod regime bucket
    """

    name: str
    train_start_timestamp: Optional[TimestampLike] = None
    train_end_timestamp: Optional[TimestampLike] = None
    test_start_timestamp: Optional[TimestampLike] = None
    test_end_timestamp: Optional[TimestampLike] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        name_value = str(self.name).strip()
        if not name_value:
            raise ValidationError("ValidationWindow.name must be non-empty.")
        object.__setattr__(self, "name", name_value)

        if self.train_start_timestamp is not None:
            object.__setattr__(
                self,
                "train_start_timestamp",
                to_timestamp(self.train_start_timestamp, utc=True),
            )
        if self.train_end_timestamp is not None:
            object.__setattr__(
                self,
                "train_end_timestamp",
                to_timestamp(self.train_end_timestamp, utc=True),
            )
        if self.test_start_timestamp is not None:
            object.__setattr__(
                self,
                "test_start_timestamp",
                to_timestamp(self.test_start_timestamp, utc=True),
            )
        if self.test_end_timestamp is not None:
            object.__setattr__(
                self,
                "test_end_timestamp",
                to_timestamp(self.test_end_timestamp, utc=True),
            )

        if (
            self.train_start_timestamp is not None
            and self.train_end_timestamp is not None
            and self.train_end_timestamp < self.train_start_timestamp
        ):
            raise ValidationResultError(
                "ValidationWindow train_end_timestamp cannot be earlier than train_start_timestamp.",
                train_start_timestamp=self.train_start_timestamp,
                train_end_timestamp=self.train_end_timestamp,
            )

        if (
            self.test_start_timestamp is not None
            and self.test_end_timestamp is not None
            and self.test_end_timestamp < self.test_start_timestamp
        ):
            raise ValidationResultError(
                "ValidationWindow test_end_timestamp cannot be earlier than test_start_timestamp.",
                test_start_timestamp=self.test_start_timestamp,
                test_end_timestamp=self.test_end_timestamp,
            )

        if (
            self.train_end_timestamp is not None
            and self.test_start_timestamp is not None
            and self.test_start_timestamp < self.train_end_timestamp
        ):
            raise ValidationResultError(
                "ValidationWindow test_start_timestamp cannot be earlier than train_end_timestamp.",
                train_end_timestamp=self.train_end_timestamp,
                test_start_timestamp=self.test_start_timestamp,
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            **filter_none_values(
                {
                    "train_start_timestamp": self.train_start_timestamp,
                    "train_end_timestamp": self.train_end_timestamp,
                    "test_start_timestamp": self.test_start_timestamp,
                    "test_end_timestamp": self.test_end_timestamp,
                }
            ),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ValidationSliceResult:
    """
    Result for one validation slice / fold / scenario.
    """

    slice_id: str
    slice_name: str
    method: ValidationMethod
    backtest_result: BacktestResult
    window: Optional[ValidationWindow] = None
    score: Optional[float] = None
    passed: Optional[bool] = None
    rank: Optional[int] = None
    warnings: tuple[str, ...] = field(default_factory=tuple)
    notes: tuple[str, ...] = field(default_factory=tuple)
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        slice_id_value = str(self.slice_id).strip()
        if not slice_id_value:
            raise ValidationError("ValidationSliceResult.slice_id must be non-empty.")
        object.__setattr__(self, "slice_id", slice_id_value)

        slice_name_value = str(self.slice_name).strip()
        if not slice_name_value:
            raise ValidationError("ValidationSliceResult.slice_name must be non-empty.")
        object.__setattr__(self, "slice_name", slice_name_value)

        if not isinstance(self.method, ValidationMethod):
            object.__setattr__(self, "method", ValidationMethod(str(self.method).lower()))

        if self.score is not None:
            score_value = float(self.score)
            if pd.isna(score_value):
                raise ValidationError("ValidationSliceResult.score must be finite when provided.")
            object.__setattr__(self, "score", score_value)

        if self.rank is not None:
            rank_value = int(self.rank)
            if rank_value < 0:
                raise ValidationError("ValidationSliceResult.rank must be non-negative.")
            object.__setattr__(self, "rank", rank_value)

        warnings_tuple = tuple(str(item).strip() for item in self.warnings if str(item).strip())
        notes_tuple = tuple(str(item).strip() for item in self.notes if str(item).strip())
        object.__setattr__(self, "warnings", warnings_tuple)
        object.__setattr__(self, "notes", notes_tuple)

        if self.method != self.backtest_result.metadata_extra.get("validation_method", self.method):
            # No hard constraint on backtest origin, but we keep metadata compatibility open.
            pass

    @property
    def run_id(self) -> str:
        return self.backtest_result.run_id

    @property
    def strategy_name(self) -> str:
        return self.backtest_result.strategy_name

    @property
    def symbol(self) -> str:
        return self.backtest_result.symbol

    @property
    def timeframe(self) -> str:
        return self.backtest_result.timeframe

    @property
    def exchange(self) -> Exchange:
        return self.backtest_result.exchange

    def to_dict(self) -> dict[str, Any]:
        return {
            "slice_id": self.slice_id,
            "slice_name": self.slice_name,
            "method": self.method.value,
            "window": None if self.window is None else self.window.to_dict(),
            "score": self.score,
            "passed": self.passed,
            "rank": self.rank,
            "warnings": list(self.warnings),
            "notes": list(self.notes),
            "metadata": dict(self.metadata),
            "backtest_result": self.backtest_result.to_dict(),
        }


@dataclass(frozen=True)
class ValidationAggregateSummary:
    """
    Aggregate robustness summary across validation slices.
    """

    slice_count: int
    passed_count: int = 0
    failed_count: int = 0
    pass_rate: Optional[float] = None
    avg_score: Optional[float] = None
    median_score: Optional[float] = None
    std_score: Optional[float] = None
    avg_total_return: Optional[float] = None
    median_total_return: Optional[float] = None
    avg_sharpe: Optional[float] = None
    median_sharpe: Optional[float] = None
    avg_max_drawdown: Optional[float] = None
    worst_max_drawdown: Optional[float] = None
    avg_turnover: Optional[float] = None
    stability_score: Optional[float] = None
    robustness_score: Optional[float] = None
    overfitting_risk_score: Optional[float] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        for field_name in ("slice_count", "passed_count", "failed_count"):
            value = int(getattr(self, field_name))
            if value < 0:
                raise ValidationError(f"ValidationAggregateSummary.{field_name} must be non-negative.")
            object.__setattr__(self, field_name, value)

        if self.passed_count + self.failed_count > self.slice_count:
            raise ValidationResultError(
                "passed_count + failed_count cannot exceed slice_count.",
                slice_count=self.slice_count,
                passed_count=self.passed_count,
                failed_count=self.failed_count,
            )

        for field_name in (
            "pass_rate",
            "avg_score",
            "median_score",
            "std_score",
            "avg_total_return",
            "median_total_return",
            "avg_sharpe",
            "median_sharpe",
            "avg_max_drawdown",
            "worst_max_drawdown",
            "avg_turnover",
            "stability_score",
            "robustness_score",
            "overfitting_risk_score",
        ):
            value = getattr(self, field_name)
            if value is not None:
                value = float(value)
                if pd.isna(value):
                    raise ValidationError(
                        f"ValidationAggregateSummary.{field_name} must be finite when provided."
                    )
                object.__setattr__(self, field_name, value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slice_count": self.slice_count,
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            **filter_none_values(
                {
                    "pass_rate": self.pass_rate,
                    "avg_score": self.avg_score,
                    "median_score": self.median_score,
                    "std_score": self.std_score,
                    "avg_total_return": self.avg_total_return,
                    "median_total_return": self.median_total_return,
                    "avg_sharpe": self.avg_sharpe,
                    "median_sharpe": self.median_sharpe,
                    "avg_max_drawdown": self.avg_max_drawdown,
                    "worst_max_drawdown": self.worst_max_drawdown,
                    "avg_turnover": self.avg_turnover,
                    "stability_score": self.stability_score,
                    "robustness_score": self.robustness_score,
                    "overfitting_risk_score": self.overfitting_risk_score,
                }
            ),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ValidationResult:
    """
    Canonical validation result object.

    This is the main domain object passed from the validation layer to
    research, diagnostics, reporting, and storage.
    """

    metadata: ValidationRunMetadata
    summary: ValidationAggregateSummary
    slices: tuple[ValidationSliceResult, ...]
    is_success: bool = True
    warnings: tuple[str, ...] = field(default_factory=tuple)
    notes: tuple[str, ...] = field(default_factory=tuple)
    metadata_extra: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        slice_tuple = tuple(self.slices)
        if not slice_tuple:
            raise ValidationError("ValidationResult.slices must not be empty.")
        object.__setattr__(self, "slices", slice_tuple)

        if self.summary.slice_count != len(slice_tuple):
            raise ValidationResultError(
                "ValidationAggregateSummary.slice_count must match the number of slices.",
                summary_slice_count=self.summary.slice_count,
                actual_slice_count=len(slice_tuple),
            )

        warnings_tuple = tuple(str(item).strip() for item in self.warnings if str(item).strip())
        notes_tuple = tuple(str(item).strip() for item in self.notes if str(item).strip())
        object.__setattr__(self, "warnings", warnings_tuple)
        object.__setattr__(self, "notes", notes_tuple)

        first_slice = slice_tuple[0]
        if self.metadata.strategy_name != first_slice.strategy_name:
            raise ValidationResultError(
                "ValidationResult metadata strategy_name differs from slices strategy_name.",
                metadata_strategy_name=self.metadata.strategy_name,
                slice_strategy_name=first_slice.strategy_name,
            )
        if self.metadata.symbol != first_slice.symbol:
            raise ValidationResultError(
                "ValidationResult metadata symbol differs from slices symbol.",
                metadata_symbol=self.metadata.symbol,
                slice_symbol=first_slice.symbol,
            )
        if self.metadata.timeframe != first_slice.timeframe:
            raise ValidationResultError(
                "ValidationResult metadata timeframe differs from slices timeframe.",
                metadata_timeframe=self.metadata.timeframe,
                slice_timeframe=first_slice.timeframe,
            )
        if self.metadata.exchange != first_slice.exchange:
            raise ValidationResultError(
                "ValidationResult metadata exchange differs from slices exchange.",
                metadata_exchange=self.metadata.exchange.value,
                slice_exchange=first_slice.exchange.value,
            )

        seen_slice_ids: set[str] = set()
        for slice_result in slice_tuple:
            if slice_result.method != self.metadata.method:
                raise ValidationResultError(
                    "All slices must use the same validation method as ValidationResult metadata.",
                    metadata_method=self.metadata.method.value,
                    slice_method=slice_result.method.value,
                    slice_id=slice_result.slice_id,
                )
            if slice_result.strategy_name != self.metadata.strategy_name:
                raise ValidationResultError(
                    "All slices must use the same strategy_name as ValidationResult metadata.",
                    metadata_strategy_name=self.metadata.strategy_name,
                    slice_strategy_name=slice_result.strategy_name,
                    slice_id=slice_result.slice_id,
                )
            if slice_result.symbol != self.metadata.symbol:
                raise ValidationResultError(
                    "All slices must use the same symbol as ValidationResult metadata.",
                    metadata_symbol=self.metadata.symbol,
                    slice_symbol=slice_result.symbol,
                    slice_id=slice_result.slice_id,
                )
            if slice_result.timeframe != self.metadata.timeframe:
                raise ValidationResultError(
                    "All slices must use the same timeframe as ValidationResult metadata.",
                    metadata_timeframe=self.metadata.timeframe,
                    slice_timeframe=slice_result.timeframe,
                    slice_id=slice_result.slice_id,
                )
            if slice_result.exchange != self.metadata.exchange:
                raise ValidationResultError(
                    "All slices must use the same exchange as ValidationResult metadata.",
                    metadata_exchange=self.metadata.exchange.value,
                    slice_exchange=slice_result.exchange.value,
                    slice_id=slice_result.slice_id,
                )
            if slice_result.slice_id in seen_slice_ids:
                raise ValidationResultError(
                    "ValidationResult contains duplicate slice_id values.",
                    duplicate_slice_id=slice_result.slice_id,
                )
            seen_slice_ids.add(slice_result.slice_id)

    @property
    def validation_id(self) -> str:
        return self.metadata.validation_id

    @property
    def validation_name(self) -> str:
        return self.metadata.validation_name

    @property
    def method(self) -> ValidationMethod:
        return self.metadata.method

    @property
    def strategy_name(self) -> str:
        return self.metadata.strategy_name

    @property
    def symbol(self) -> str:
        return self.metadata.symbol

    @property
    def timeframe(self) -> str:
        return self.metadata.timeframe

    @property
    def exchange(self) -> Exchange:
        return self.metadata.exchange

    @property
    def passed_slice_count(self) -> int:
        return int(sum(1 for slice_result in self.slices if slice_result.passed is True))

    @property
    def failed_slice_count(self) -> int:
        return int(sum(1 for slice_result in self.slices if slice_result.passed is False))

    @property
    def has_scores(self) -> bool:
        return any(slice_result.score is not None for slice_result in self.slices)

    def get_slice(self, slice_id: str) -> ValidationSliceResult:
        """
        Return a validation slice by its identifier.
        """
        slice_id_value = str(slice_id).strip()
        for slice_result in self.slices:
            if slice_result.slice_id == slice_id_value:
                return slice_result
        raise ValidationResultError("Unknown validation slice_id.", slice_id=slice_id_value)

    def get_best_slice(self) -> Optional[ValidationSliceResult]:
        """
        Return the highest-scoring slice when scores are available.
        """
        scored_slices = [slice_result for slice_result in self.slices if slice_result.score is not None]
        if not scored_slices:
            return None
        return max(scored_slices, key=lambda item: float(item.score))

    def get_worst_slice(self) -> Optional[ValidationSliceResult]:
        """
        Return the lowest-scoring slice when scores are available.
        """
        scored_slices = [slice_result for slice_result in self.slices if slice_result.score is not None]
        if not scored_slices:
            return None
        return min(scored_slices, key=lambda item: float(item.score))

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata.to_dict(),
            "summary": self.summary.to_dict(),
            "slices": [slice_result.to_dict() for slice_result in self.slices],
            "is_success": self.is_success,
            "warnings": list(self.warnings),
            "notes": list(self.notes),
            "metadata_extra": dict(self.metadata_extra),
        }