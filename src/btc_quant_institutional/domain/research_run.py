
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from btc_quant_institutional.core.constants import (
    DEFAULT_ASSET,
    DEFAULT_EXCHANGE,
    DEFAULT_QUOTE_CURRENCY,
    DEFAULT_SYMBOL,
    DEFAULT_TIMEFRAME,
    DEFAULT_TIMEZONE,
)
from btc_quant_institutional.core.enums import AssetClass, Exchange, ResearchRunStatus
from btc_quant_institutional.core.exceptions import ResearchError, ValidationError
from btc_quant_institutional.core.types import MetadataDict, TimestampLike
from btc_quant_institutional.core.utils import filter_none_values, to_timestamp

from btc_quant_institutional.domain.backtest_result import BacktestResult
from btc_quant_institutional.domain.validation_result import ValidationResult


@dataclass(frozen=True)
class ResearchRunMetadata:
    """
    Metadata describing a research run.

    Parameters
    ----------
    run_id :
        Unique research run identifier.
    experiment_name :
        Logical experiment name.
    strategy_name :
        Strategy / model name under study.
    symbol :
        Canonical traded symbol.
    asset :
        Logical asset name.
    quote_currency :
        Quote currency.
    timeframe :
        Dataset frequency.
    exchange :
        Data venue / source exchange.
    asset_class :
        Instrument asset class.
    timezone :
        Timezone used by timestamps. Canonically UTC.
    dataset_name :
        Optional logical dataset name.
    dataset_version :
        Optional dataset version tag.
    feature_set_name :
        Optional feature set identifier.
    feature_set_version :
        Optional feature set version.
    label_set_name :
        Optional label set identifier.
    label_set_version :
        Optional label set version.
    config_name :
        Optional experiment config identifier.
    config_version :
        Optional config version.
    source :
        Optional upstream source identifier.
    metadata :
        Extensible provenance metadata.
    """

    run_id: str
    experiment_name: str
    strategy_name: str
    symbol: str = DEFAULT_SYMBOL
    asset: str = DEFAULT_ASSET
    quote_currency: str = DEFAULT_QUOTE_CURRENCY
    timeframe: str = DEFAULT_TIMEFRAME.lower()
    exchange: Exchange = Exchange(DEFAULT_EXCHANGE)
    asset_class: AssetClass = AssetClass.CRYPTO
    timezone: str = DEFAULT_TIMEZONE
    dataset_name: Optional[str] = None
    dataset_version: Optional[str] = None
    feature_set_name: Optional[str] = None
    feature_set_version: Optional[str] = None
    label_set_name: Optional[str] = None
    label_set_version: Optional[str] = None
    config_name: Optional[str] = None
    config_version: Optional[str] = None
    source: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        run_id_value = str(self.run_id).strip()
        if not run_id_value:
            raise ValidationError("ResearchRunMetadata.run_id must be non-empty.")
        object.__setattr__(self, "run_id", run_id_value)

        experiment_name_value = str(self.experiment_name).strip()
        if not experiment_name_value:
            raise ValidationError("ResearchRunMetadata.experiment_name must be non-empty.")
        object.__setattr__(self, "experiment_name", experiment_name_value)

        strategy_name_value = str(self.strategy_name).strip()
        if not strategy_name_value:
            raise ValidationError("ResearchRunMetadata.strategy_name must be non-empty.")
        object.__setattr__(self, "strategy_name", strategy_name_value)

        timeframe_value = str(self.timeframe).strip().lower()
        if not timeframe_value:
            raise ValidationError("ResearchRunMetadata.timeframe must be non-empty.")
        object.__setattr__(self, "timeframe", timeframe_value)

        if not self.symbol or not str(self.symbol).strip():
            raise ValidationError("ResearchRunMetadata.symbol must be non-empty.")

        if not self.asset or not str(self.asset).strip():
            raise ValidationError("ResearchRunMetadata.asset must be non-empty.")

        if not self.quote_currency or not str(self.quote_currency).strip():
            raise ValidationError("ResearchRunMetadata.quote_currency must be non-empty.")

        if not isinstance(self.exchange, Exchange):
            object.__setattr__(self, "exchange", Exchange(str(self.exchange).lower()))

        if not isinstance(self.asset_class, AssetClass):
            object.__setattr__(self, "asset_class", AssetClass(str(self.asset_class).lower()))

        if not self.timezone or not str(self.timezone).strip():
            raise ValidationError("ResearchRunMetadata.timezone must be non-empty.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "experiment_name": self.experiment_name,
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
                    "dataset_version": self.dataset_version,
                    "feature_set_name": self.feature_set_name,
                    "feature_set_version": self.feature_set_version,
                    "label_set_name": self.label_set_name,
                    "label_set_version": self.label_set_version,
                    "config_name": self.config_name,
                    "config_version": self.config_version,
                    "source": self.source,
                }
            ),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ResearchRunLifecycle:
    """
    Lifecycle timestamps and status for a research run.
    """

    status: ResearchRunStatus = ResearchRunStatus.CREATED
    created_at: Optional[TimestampLike] = None
    started_at: Optional[TimestampLike] = None
    finished_at: Optional[TimestampLike] = None
    failed_at: Optional[TimestampLike] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.status, ResearchRunStatus):
            object.__setattr__(self, "status", ResearchRunStatus(str(self.status).lower()))

        if self.created_at is not None:
            object.__setattr__(self, "created_at", to_timestamp(self.created_at, utc=True))

        if self.started_at is not None:
            object.__setattr__(self, "started_at", to_timestamp(self.started_at, utc=True))

        if self.finished_at is not None:
            object.__setattr__(self, "finished_at", to_timestamp(self.finished_at, utc=True))

        if self.failed_at is not None:
            object.__setattr__(self, "failed_at", to_timestamp(self.failed_at, utc=True))

        if self.created_at is not None and self.started_at is not None:
            if self.started_at < self.created_at:
                raise ResearchError(
                    "ResearchRunLifecycle.started_at cannot be earlier than created_at.",
                    created_at=self.created_at,
                    started_at=self.started_at,
                )

        if self.started_at is not None and self.finished_at is not None:
            if self.finished_at < self.started_at:
                raise ResearchError(
                    "ResearchRunLifecycle.finished_at cannot be earlier than started_at.",
                    started_at=self.started_at,
                    finished_at=self.finished_at,
                )

        if self.started_at is not None and self.failed_at is not None:
            if self.failed_at < self.started_at:
                raise ResearchError(
                    "ResearchRunLifecycle.failed_at cannot be earlier than started_at.",
                    started_at=self.started_at,
                    failed_at=self.failed_at,
                )

        if self.finished_at is not None and self.failed_at is not None:
            raise ResearchError(
                "ResearchRunLifecycle cannot define both finished_at and failed_at.",
                finished_at=self.finished_at,
                failed_at=self.failed_at,
            )

        if self.status == ResearchRunStatus.CREATED:
            if self.started_at is not None or self.finished_at is not None or self.failed_at is not None:
                raise ResearchError(
                    "CREATED lifecycle cannot define started_at, finished_at, or failed_at."
                )

        if self.status == ResearchRunStatus.RUNNING:
            if self.started_at is None:
                raise ResearchError("RUNNING lifecycle requires started_at.")
            if self.finished_at is not None or self.failed_at is not None:
                raise ResearchError("RUNNING lifecycle cannot define finished_at or failed_at.")

        if self.status == ResearchRunStatus.SUCCEEDED:
            if self.started_at is None or self.finished_at is None:
                raise ResearchError("SUCCEEDED lifecycle requires started_at and finished_at.")
            if self.failed_at is not None:
                raise ResearchError("SUCCEEDED lifecycle cannot define failed_at.")

        if self.status == ResearchRunStatus.FAILED:
            if self.started_at is None or self.failed_at is None:
                raise ResearchError("FAILED lifecycle requires started_at and failed_at.")
            if self.finished_at is not None:
                raise ResearchError("FAILED lifecycle cannot define finished_at.")

    @property
    def terminal_timestamp(self) -> Optional[Any]:
        """
        Return the terminal lifecycle timestamp when available.
        """
        return self.finished_at if self.finished_at is not None else self.failed_at

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            **filter_none_values(
                {
                    "created_at": self.created_at,
                    "started_at": self.started_at,
                    "finished_at": self.finished_at,
                    "failed_at": self.failed_at,
                }
            ),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ResearchRunArtifacts:
    """
    Canonical container for the main outputs of a research run.
    """

    backtest_result: Optional[BacktestResult] = None
    validation_result: Optional[ValidationResult] = None
    artifact_refs: MetadataDict = field(default_factory=dict)
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.backtest_result is None and self.validation_result is None and not self.artifact_refs:
            raise ValidationError(
                "ResearchRunArtifacts must contain at least one output: "
                "backtest_result, validation_result, or artifact_refs."
            )

        if self.backtest_result is not None and self.validation_result is not None:
            if self.backtest_result.strategy_name != self.validation_result.strategy_name:
                raise ResearchError(
                    "ResearchRunArtifacts contains inconsistent strategy names between "
                    "backtest_result and validation_result.",
                    backtest_strategy_name=self.backtest_result.strategy_name,
                    validation_strategy_name=self.validation_result.strategy_name,
                )
            if self.backtest_result.symbol != self.validation_result.symbol:
                raise ResearchError(
                    "ResearchRunArtifacts contains inconsistent symbols between "
                    "backtest_result and validation_result.",
                    backtest_symbol=self.backtest_result.symbol,
                    validation_symbol=self.validation_result.symbol,
                )
            if self.backtest_result.timeframe != self.validation_result.timeframe:
                raise ResearchError(
                    "ResearchRunArtifacts contains inconsistent timeframes between "
                    "backtest_result and validation_result.",
                    backtest_timeframe=self.backtest_result.timeframe,
                    validation_timeframe=self.validation_result.timeframe,
                )
            if self.backtest_result.exchange != self.validation_result.exchange:
                raise ResearchError(
                    "ResearchRunArtifacts contains inconsistent exchanges between "
                    "backtest_result and validation_result.",
                    backtest_exchange=self.backtest_result.exchange.value,
                    validation_exchange=self.validation_result.exchange.value,
                )

    @property
    def strategy_name(self) -> Optional[str]:
        if self.validation_result is not None:
            return self.validation_result.strategy_name
        if self.backtest_result is not None:
            return self.backtest_result.strategy_name
        return None

    @property
    def symbol(self) -> Optional[str]:
        if self.validation_result is not None:
            return self.validation_result.symbol
        if self.backtest_result is not None:
            return self.backtest_result.symbol
        return None

    @property
    def timeframe(self) -> Optional[str]:
        if self.validation_result is not None:
            return self.validation_result.timeframe
        if self.backtest_result is not None:
            return self.backtest_result.timeframe
        return None

    @property
    def exchange(self) -> Optional[Exchange]:
        if self.validation_result is not None:
            return self.validation_result.exchange
        if self.backtest_result is not None:
            return self.backtest_result.exchange
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "backtest_result": None if self.backtest_result is None else self.backtest_result.to_dict(),
            "validation_result": (
                None if self.validation_result is None else self.validation_result.to_dict()
            ),
            "artifact_refs": dict(self.artifact_refs),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ResearchRunSummary:
    """
    Compact summary of a research run.

    This object intentionally duplicates a small amount of information to make
    registry / comparison usage easy without traversing all artifacts.
    """

    score: Optional[float] = None
    passed: Optional[bool] = None
    total_return: Optional[float] = None
    sharpe: Optional[float] = None
    max_drawdown: Optional[float] = None
    trade_count: Optional[int] = None
    order_count: Optional[int] = None
    fill_count: Optional[int] = None
    position_count: Optional[int] = None
    slice_count: Optional[int] = None
    pass_rate: Optional[float] = None
    robustness_score: Optional[float] = None
    overfitting_risk_score: Optional[float] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        for field_name in (
            "score",
            "total_return",
            "sharpe",
            "max_drawdown",
            "pass_rate",
            "robustness_score",
            "overfitting_risk_score",
        ):
            value = getattr(self, field_name)
            if value is not None:
                value = float(value)
                if value != value:  # NaN check without pandas dependency
                    raise ValidationError(f"ResearchRunSummary.{field_name} must be finite when provided.")
                object.__setattr__(self, field_name, value)

        for field_name in ("trade_count", "order_count", "fill_count", "position_count", "slice_count"):
            value = getattr(self, field_name)
            if value is not None:
                int_value = int(value)
                if int_value < 0:
                    raise ValidationError(f"ResearchRunSummary.{field_name} must be non-negative.")
                object.__setattr__(self, field_name, int_value)

    def to_dict(self) -> dict[str, Any]:
        return {
            **filter_none_values(
                {
                    "score": self.score,
                    "passed": self.passed,
                    "total_return": self.total_return,
                    "sharpe": self.sharpe,
                    "max_drawdown": self.max_drawdown,
                    "trade_count": self.trade_count,
                    "order_count": self.order_count,
                    "fill_count": self.fill_count,
                    "position_count": self.position_count,
                    "slice_count": self.slice_count,
                    "pass_rate": self.pass_rate,
                    "robustness_score": self.robustness_score,
                    "overfitting_risk_score": self.overfitting_risk_score,
                }
            ),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ResearchRun:
    """
    Canonical research run object.

    This is the main domain object passed from research orchestration to
    storage, comparison, diagnostics, and reporting.
    """

    metadata: ResearchRunMetadata
    lifecycle: ResearchRunLifecycle
    artifacts: ResearchRunArtifacts
    summary: Optional[ResearchRunSummary] = None
    is_success: bool = True
    warnings: tuple[str, ...] = field(default_factory=tuple)
    notes: tuple[str, ...] = field(default_factory=tuple)
    metadata_extra: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        warnings_tuple = tuple(str(item).strip() for item in self.warnings if str(item).strip())
        notes_tuple = tuple(str(item).strip() for item in self.notes if str(item).strip())
        object.__setattr__(self, "warnings", warnings_tuple)
        object.__setattr__(self, "notes", notes_tuple)

        artifact_strategy_name = self.artifacts.strategy_name
        artifact_symbol = self.artifacts.symbol
        artifact_timeframe = self.artifacts.timeframe
        artifact_exchange = self.artifacts.exchange

        if artifact_strategy_name is not None and self.metadata.strategy_name != artifact_strategy_name:
            raise ResearchError(
                "ResearchRun metadata strategy_name differs from artifacts strategy_name.",
                metadata_strategy_name=self.metadata.strategy_name,
                artifacts_strategy_name=artifact_strategy_name,
            )

        if artifact_symbol is not None and self.metadata.symbol != artifact_symbol:
            raise ResearchError(
                "ResearchRun metadata symbol differs from artifacts symbol.",
                metadata_symbol=self.metadata.symbol,
                artifacts_symbol=artifact_symbol,
            )

        if artifact_timeframe is not None and self.metadata.timeframe != artifact_timeframe:
            raise ResearchError(
                "ResearchRun metadata timeframe differs from artifacts timeframe.",
                metadata_timeframe=self.metadata.timeframe,
                artifacts_timeframe=artifact_timeframe,
            )

        if artifact_exchange is not None and self.metadata.exchange != artifact_exchange:
            raise ResearchError(
                "ResearchRun metadata exchange differs from artifacts exchange.",
                metadata_exchange=self.metadata.exchange.value,
                artifacts_exchange=artifact_exchange.value,
            )

        if self.lifecycle.status == ResearchRunStatus.SUCCEEDED and not self.is_success:
            raise ResearchError(
                "ResearchRun marked as SUCCEEDED in lifecycle but is_success is False."
            )

        if self.lifecycle.status == ResearchRunStatus.FAILED and self.is_success:
            raise ResearchError(
                "ResearchRun marked as FAILED in lifecycle but is_success is True."
            )

        if self.lifecycle.status == ResearchRunStatus.SUCCEEDED:
            if self.artifacts.backtest_result is None and self.artifacts.validation_result is None:
                raise ResearchError(
                    "A SUCCEEDED research run should contain at least one concrete result artifact."
                )

    @property
    def run_id(self) -> str:
        return self.metadata.run_id

    @property
    def experiment_name(self) -> str:
        return self.metadata.experiment_name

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
    def status(self) -> ResearchRunStatus:
        return self.lifecycle.status

    @property
    def has_backtest_result(self) -> bool:
        return self.artifacts.backtest_result is not None

    @property
    def has_validation_result(self) -> bool:
        return self.artifacts.validation_result is not None

    @property
    def latest_equity(self) -> Optional[float]:
        if self.artifacts.backtest_result is None:
            return None
        return self.artifacts.backtest_result.latest_equity

    @property
    def latest_total_pnl(self) -> Optional[float]:
        if self.artifacts.backtest_result is None:
            return None
        return self.artifacts.backtest_result.latest_total_pnl

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata.to_dict(),
            "lifecycle": self.lifecycle.to_dict(),
            "artifacts": self.artifacts.to_dict(),
            "summary": None if self.summary is None else self.summary.to_dict(),
            "is_success": self.is_success,
            "warnings": list(self.warnings),
            "notes": list(self.notes),
            "metadata_extra": dict(self.metadata_extra),
        }