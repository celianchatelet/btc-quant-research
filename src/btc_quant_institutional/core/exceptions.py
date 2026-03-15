
from __future__ import annotations
from typing import Any


# ============================================================
# ROOT EXCEPTION
# ============================================================

class BtcQuantInstitutionalError(Exception):
    """
    Root exception for the entire project.
    """

    def __init__(self, message: str, **context: Any) -> None:
        super().__init__(message)
        self.message = str(message)
        self.context: dict[str, Any] = dict(context)

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "context": dict(self.context),
        }

    def __str__(self) -> str:
        if not self.context:
            return self.message

        ctx = ", ".join(f"{k}={v!r}" for k, v in sorted(self.context.items()))
        return f"{self.message} | context: {ctx}"


# ============================================================
# GENERIC ERRORS
# ============================================================

class ValidationError(BtcQuantInstitutionalError):
    """Raised when validation fails."""


class StateError(BtcQuantInstitutionalError):
    """Raised when an object is used in an invalid state."""


class DependencyError(BtcQuantInstitutionalError):
    """Raised when a required dependency is missing."""


class SerializationError(BtcQuantInstitutionalError):
    """Raised when serialization fails."""


# ============================================================
# CONFIG / LOGGING
# ============================================================

class ConfigurationError(BtcQuantInstitutionalError):
    """Configuration inconsistency."""


class ConfigError(ConfigurationError):
    """Backward-compatible alias."""


class LoggingError(BtcQuantInstitutionalError):
    """Logger initialization or configuration failure."""


# ============================================================
# SCHEMA / REGISTRY / LOADERS
# ============================================================

class SchemaError(BtcQuantInstitutionalError):
    """Schema validation failure."""


class RegistryError(BtcQuantInstitutionalError):
    """Registry lookup or registration failure."""


class LoaderError(BtcQuantInstitutionalError):
    """Dataset loader failure."""


# ============================================================
# DATA LAYER
# ============================================================

class DataError(BtcQuantInstitutionalError):
    """Base class for data layer errors."""


class DataLoadError(DataError):
    """Failure while loading data."""


class DataSchemaError(DataError):
    """Dataset does not match expected schema."""


class DataValidationError(DataError):
    """Dataset content invalid."""


class DataSourceError(DataError):
    """External data source failure."""


class DatasetRegistryError(DataError):
    """Dataset registry failure."""


class StorageError(DataError):
    """Storage layer failure."""


# ============================================================
# DATA CLEANING
# ============================================================

class DataCleaningError(DataError):
    """Base class for cleaning errors."""


class DuplicateDataError(DataCleaningError):
    """Duplicate rows detected."""


class MissingDataError(DataCleaningError):
    """Missing values violate cleaning rules."""


class TimestampError(DataCleaningError):
    """Timestamp normalization failure."""


# ============================================================
# FEATURES
# ============================================================

class FeatureError(BtcQuantInstitutionalError):
    """Base class for feature engineering errors."""


class FeatureDependencyError(FeatureError):
    """Missing required input columns."""


class FeatureComputationError(FeatureError):
    """Feature computation failure."""


class FeatureSpecificationError(FeatureError):
    """Feature definition invalid."""


class FeatureNormalizationError(FeatureError):
    """Normalization failure."""


class FeatureLeakageError(FeatureError):
    """Temporal leakage detected in features."""


# ============================================================
# LABELS
# ============================================================

class LabelError(BtcQuantInstitutionalError):
    """Base label error."""


class LabelComputationError(LabelError):
    """Label computation failure."""


class LabelLeakageError(LabelError):
    """Temporal leakage in label construction."""


# ============================================================
# PIPELINES
# ============================================================

class PipelineError(BtcQuantInstitutionalError):
    """Pipeline orchestration failure."""


class PipelineConfigurationError(PipelineError):
    """Invalid pipeline configuration."""


class PipelineExecutionError(PipelineError):
    """Pipeline runtime failure."""


# ============================================================
# PORTFOLIO / EXECUTION / BACKTEST
# ============================================================

class PortfolioError(BtcQuantInstitutionalError):
    """Portfolio logic failure."""


class PositionError(PortfolioError):
    """Invalid position state."""


class ExecutionError(BtcQuantInstitutionalError):
    """Execution engine failure."""


class OrderError(ExecutionError):
    """Invalid order."""


class FillError(ExecutionError):
    """Fill simulation failure."""


class CostModelError(ExecutionError):
    """Transaction cost model failure."""


class BacktestError(BtcQuantInstitutionalError):
    """Backtest engine failure."""


class BrokerError(BacktestError):
    """Broker simulator failure."""


class PortfolioStateError(BacktestError):
    """Invalid portfolio state transition."""


# ============================================================
# RESEARCH / VALIDATION / REPORTING
# ============================================================

class ResearchError(BtcQuantInstitutionalError):
    """Research orchestration failure."""


class ExperimentError(ResearchError):
    """Experiment run failure."""


class ValidationFrameworkError(BtcQuantInstitutionalError):
    """Validation layer failure."""


class ValidationResultError(ValidationFrameworkError):
    """Invalid validation result."""


class AnalyticsError(BtcQuantInstitutionalError):
    """Metrics computation failure."""


class ReportingError(BtcQuantInstitutionalError):
    """Reporting / export failure."""


# ============================================================
# EXPORTS
# ============================================================

__all__ = [
    "AnalyticsError",
    "BacktestError",
    "BrokerError",
    "BtcQuantInstitutionalError",
    "ConfigError",
    "ConfigurationError",
    "CostModelError",
    "DataCleaningError",
    "DataError",
    "DataLoadError",
    "DataSchemaError",
    "DataSourceError",
    "DataValidationError",
    "DatasetRegistryError",
    "DependencyError",
    "DuplicateDataError",
    "ExecutionError",
    "ExperimentError",
    "FeatureComputationError",
    "FeatureDependencyError",
    "FeatureError",
    "FeatureLeakageError",
    "FeatureNormalizationError",
    "FeatureSpecificationError",
    "FillError",
    "LabelComputationError",
    "LabelError",
    "LabelLeakageError",
    "LoaderError",
    "LoggingError",
    "MissingDataError",
    "OrderError",
    "PipelineConfigurationError",
    "PipelineError",
    "PipelineExecutionError",
    "PortfolioError",
    "PortfolioStateError",
    "PositionError",
    "RegistryError",
    "ReportingError",
    "ResearchError",
    "SchemaError",
    "SerializationError",
    "StateError",
    "StorageError",
    "TimestampError",
    "ValidationError",
    "ValidationFrameworkError",
    "ValidationResultError",
]