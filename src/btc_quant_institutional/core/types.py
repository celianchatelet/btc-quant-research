
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Mapping, MutableMapping, Optional, Protocol, TypeAlias, Union

import pandas as pd


# ============================================================================
# GENERIC / SCALAR TYPES
# ============================================================================

Scalar: TypeAlias = Union[int, float, bool, str]
Numeric: TypeAlias = Union[int, float]
TimestampLike: TypeAlias = Union[str, date, datetime, pd.Timestamp]
PathLike: TypeAlias = Union[str, Path]


# ============================================================================
# CONFIG / METADATA TYPES
# ============================================================================

ConfigDict: TypeAlias = dict[str, Any]
ReadonlyConfigMapping: TypeAlias = Mapping[str, Any]
MetadataDict: TypeAlias = dict[str, Any]
TagsDict: TypeAlias = dict[str, str]
ParamsDict: TypeAlias = dict[str, Scalar]
StateDict: TypeAlias = MutableMapping[str, Any]
ContextDict: TypeAlias = dict[str, Any]


# ============================================================================
# TABULAR DATA TYPES
# ============================================================================

SeriesLike: TypeAlias = pd.Series
DataFrameLike: TypeAlias = pd.DataFrame

IndexLabel: TypeAlias = Union[str, int]
ColumnName: TypeAlias = str
ColumnList: TypeAlias = list[str]
ColumnSet: TypeAlias = set[str]


# ============================================================================
# MARKET / RESEARCH DATA TYPES
# ============================================================================

OHLCVRecord: TypeAlias = dict[str, Scalar]
FeatureName: TypeAlias = str
LabelName: TypeAlias = str
SignalName: TypeAlias = str
MetricName: TypeAlias = str
ArtifactName: TypeAlias = str
RunId: TypeAlias = str
ExperimentName: TypeAlias = str
DatasetName: TypeAlias = str
DatasetVersion: TypeAlias = str
Symbol: TypeAlias = str
AssetName: TypeAlias = str
Timeframe: TypeAlias = str
TimezoneName: TypeAlias = str


# ============================================================================
# PORTFOLIO / EXECUTION / MARKET VALUE TYPES
# ============================================================================
#
# Important note:
# These are semantic aliases over float, not new runtime classes. The goal is
# to preserve ergonomic math operations while making domain signatures more
# explicit and self-documenting.
# ============================================================================

PositionValue: TypeAlias = float
WeightValue: TypeAlias = float
ReturnValue: TypeAlias = float

PriceValue: TypeAlias = float
QuantityValue: TypeAlias = float
NotionalValue: TypeAlias = float

FeeValue: TypeAlias = float
CommissionValue: TypeAlias = float
SlippageValue: TypeAlias = float
SpreadValue: TypeAlias = float
BpsValue: TypeAlias = float

ProbabilityValue: TypeAlias = float
ScoreValue: TypeAlias = float
PnlValue: TypeAlias = float
ExposureValue: TypeAlias = float
DrawdownValue: TypeAlias = float


# ============================================================================
# COLLECTION / JSON TYPES
# ============================================================================

ArrayLike1D: TypeAlias = list[Numeric]
NestedDict: TypeAlias = dict[str, Any]

JsonPrimitive: TypeAlias = Union[str, int, float, bool, None]
JsonValue: TypeAlias = Union[JsonPrimitive, list["JsonValue"], dict[str, "JsonValue"]]
JsonDict: TypeAlias = dict[str, JsonValue]


# ============================================================================
# FUNCTION SIGNATURE TYPES
# ============================================================================

TransformFn: TypeAlias = Callable[[pd.DataFrame], pd.DataFrame]
SeriesTransformFn: TypeAlias = Callable[[pd.Series], pd.Series]
MetricFn: TypeAlias = Callable[[pd.Series], float]
PredicateFn: TypeAlias = Callable[[Any], bool]


# ============================================================================
# PROTOCOLS
# ============================================================================


class SupportsToDict(Protocol):
    """
    Protocol for lightweight objects that can be converted to dictionaries.
    """

    def to_dict(self) -> dict[str, Any]:
        ...


class SupportsValidate(Protocol):
    """
    Protocol for objects exposing a validate method.
    """

    def validate(self) -> None:
        ...


class SupportsFit(Protocol):
    """
    Protocol for fit-style estimators/transformers.
    """

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "SupportsFit":
        ...


class SupportsTransform(Protocol):
    """
    Protocol for transform-style estimators/transformers.
    """

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        ...


class SupportsFitTransform(SupportsFit, SupportsTransform, Protocol):
    """
    Protocol for fit/transform components.
    """

    def fit_transform(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        ...


# ============================================================================
# LIGHTWEIGHT SHARED CONTAINERS
# ============================================================================


@dataclass(frozen=True)
class TimeRange:
    """
    Immutable time range container.

    Useful for dataset slicing, validation windows, walk-forward segments,
    reporting intervals, etc.
    """

    start: TimestampLike
    end: TimestampLike

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "end": self.end,
        }


@dataclass(frozen=True)
class DataSlice:
    """
    Small container describing a logical subset of data.
    """

    name: str
    start: TimestampLike
    end: TimestampLike
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "start": self.start,
            "end": self.end,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class MetricValue:
    """
    Standardized metric container.

    Useful for reporting layers where a metric may carry both a value and
    optional descriptive metadata.
    """

    name: str
    value: float
    higher_is_better: Optional[bool] = None
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "higher_is_better": self.higher_is_better,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ArtifactReference:
    """
    Lightweight pointer to a saved artifact.
    """

    name: str
    path: PathLike
    artifact_type: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": str(self.path),
            "artifact_type": self.artifact_type,
            "metadata": dict(self.metadata),
        }


__all__ = [
    # Generic
    "Scalar",
    "Numeric",
    "TimestampLike",
    "PathLike",
    # Config / metadata
    "ConfigDict",
    "ReadonlyConfigMapping",
    "MetadataDict",
    "TagsDict",
    "ParamsDict",
    "StateDict",
    "ContextDict",
    # Tabular
    "SeriesLike",
    "DataFrameLike",
    "IndexLabel",
    "ColumnName",
    "ColumnList",
    "ColumnSet",
    # Market / research
    "OHLCVRecord",
    "FeatureName",
    "LabelName",
    "SignalName",
    "MetricName",
    "ArtifactName",
    "RunId",
    "ExperimentName",
    "DatasetName",
    "DatasetVersion",
    "Symbol",
    "AssetName",
    "Timeframe",
    "TimezoneName",
    # Portfolio / execution / values
    "PositionValue",
    "WeightValue",
    "ReturnValue",
    "PriceValue",
    "QuantityValue",
    "NotionalValue",
    "FeeValue",
    "CommissionValue",
    "SlippageValue",
    "SpreadValue",
    "BpsValue",
    "ProbabilityValue",
    "ScoreValue",
    "PnlValue",
    "ExposureValue",
    "DrawdownValue",
    # Collections / JSON
    "ArrayLike1D",
    "NestedDict",
    "JsonPrimitive",
    "JsonValue",
    "JsonDict",
    # Function signatures
    "TransformFn",
    "SeriesTransformFn",
    "MetricFn",
    "PredicateFn",
    # Protocols
    "SupportsToDict",
    "SupportsValidate",
    "SupportsFit",
    "SupportsTransform",
    "SupportsFitTransform",
    # Containers
    "TimeRange",
    "DataSlice",
    "MetricValue",
    "ArtifactReference",
]