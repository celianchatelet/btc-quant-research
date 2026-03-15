
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Iterable, Mapping, Sequence

import pandas as pd

from btc_quant_institutional.core.exceptions import (
    FeatureComputationError,
    FeatureDependencyError,
    FeatureLeakageError,
    ValidationError,
)
from btc_quant_institutional.core.types import ColumnList, ConfigDict, DataFrameLike, MetadataDict


CANONICAL_OHLCV_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class FeatureSpec:
    """
    Declarative specification for a feature component.

    Parameters
    ----------
    name:
        Stable feature builder name, used in logs / registry / metadata.
    description:
        Optional human-readable description.
    input_columns:
        Required raw columns or upstream feature columns.
    output_columns:
        Columns expected to be produced by the feature builder. Can be empty
        when outputs are dynamic, though static output names are preferred.
    parameters:
        Frozen parameter snapshot for reproducibility.
    requires_fit:
        Whether the component should be fit before transform.
    group:
        Optional logical family, e.g. "momentum", "volatility", "returns".
    tags:
        Additional labels for diagnostics or filtering.
    metadata:
        Additional structured metadata.
    """

    name: str
    description: str = ""
    input_columns: tuple[str, ...] = field(default_factory=tuple)
    output_columns: tuple[str, ...] = field(default_factory=tuple)
    parameters: Mapping[str, Any] = field(default_factory=dict)
    requires_fit: bool = False
    group: str | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_columns": list(self.input_columns),
            "output_columns": list(self.output_columns),
            "parameters": dict(self.parameters),
            "requires_fit": self.requires_fit,
            "group": self.group,
            "tags": list(self.tags),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class FeatureComputationResult:
    """
    Result container for a feature computation.

    Parameters
    ----------
    frame:
        DataFrame containing only the produced feature columns, indexed exactly
        like the validated input frame unless explicitly documented otherwise.
    spec:
        Feature specification associated with the computation.
    metadata:
        Runtime metadata such as warmup length, warnings, train window info, etc.
    """

    frame: pd.DataFrame
    spec: FeatureSpec
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec": self.spec.to_dict(),
            "columns": list(self.frame.columns),
            "n_rows": int(len(self.frame)),
            "metadata": dict(self.metadata),
        }


class BaseFeature(ABC):
    """
    Abstract base class for all feature builders.

    Subclasses should usually implement:
    - `_compute(df)` for stateless rolling / lagged features
    or
    - `fit(df)` + `_compute(df)` for stateful features such as normalizers

    Contract
    --------
    - input index must be preserved
    - output must be a DataFrame
    - output column names must be unique
    - outputs should be numeric unless explicitly justified
    - no future information must be used

    Recommended subclass conventions
    --------------------------------
    - define `name`
    - define `required_columns`
    - define `group`
    - expose constructor parameters via `_parameter_snapshot`
    """

    name: ClassVar[str] = "base_feature"
    group: ClassVar[str | None] = None
    description: ClassVar[str] = ""
    required_columns: ClassVar[tuple[str, ...]] = tuple()
    output_columns: ClassVar[tuple[str, ...]] = tuple()
    requires_fit: ClassVar[bool] = False

    def __init__(self, validate_dependencies: bool = True) -> None:
        self.validate_dependencies = validate_dependencies
        self._is_fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def fit(self, df: DataFrameLike) -> "BaseFeature":
        """
        Fit the feature component on a training dataset.

        Stateless features normally do not need fitting and will simply validate
        the input then mark themselves as fitted.

        Stateful subclasses can override this method, but should generally call
        `_validate_input_frame(df)` first.
        """
        validated = self._validate_input_frame(df)
        self._fit(validated)
        self._is_fitted = True
        return self

    def _fit(self, df: DataFrameLike) -> None:
        """
        Internal fit hook for subclasses.

        Default implementation is a no-op.
        """
        _ = df

    def transform(self, df: DataFrameLike) -> pd.DataFrame:
        """
        Compute features on an input frame.

        For stateful features, `fit()` must be called beforehand.
        """
        if self.requires_fit and not self.is_fitted:
            raise FeatureComputationError(
                f"Feature '{self.name}' requires fit() before transform()."
            )

        validated = self._validate_input_frame(df)
        result = self._compute(validated)

        if not isinstance(result, pd.DataFrame):
            raise FeatureComputationError(
                f"Feature '{self.name}' must return a pandas DataFrame."
            )

        self._validate_output_frame(input_df=validated, output_df=result)
        return result

    def fit_transform(self, df: DataFrameLike) -> pd.DataFrame:
        """
        Fit the component then transform the same frame.

        Safe for stateless features. For stateful features, this should only be
        used on training data, not across train/test boundaries.
        """
        self.fit(df)
        return self.transform(df)

    def compute(self, df: DataFrameLike) -> FeatureComputationResult:
        """
        Convenience wrapper returning both computed frame and feature spec.
        """
        output = self.transform(df)
        return FeatureComputationResult(
            frame=output,
            spec=self.get_spec(),
            metadata=self.runtime_metadata(df=df, output=output),
        )

    @abstractmethod
    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        """
        Core feature computation logic.

        Subclasses must implement this method.
        """
        raise NotImplementedError

    def get_spec(self) -> FeatureSpec:
        """
        Return the declarative spec for this feature component.
        """
        return FeatureSpec(
            name=self.name,
            description=self.description,
            input_columns=tuple(self.required_columns),
            output_columns=tuple(self.output_columns),
            parameters=self.parameter_snapshot(),
            requires_fit=self.requires_fit,
            group=self.group,
            tags=self.tags(),
            metadata=self.static_metadata(),
        )

    def parameter_snapshot(self) -> ConfigDict:
        """
        Snapshot constructor / runtime parameters for reproducibility.

        Subclasses should override when they expose configurable parameters.
        """
        return {}

    def tags(self) -> tuple[str, ...]:
        """
        Optional classification tags.
        """
        return tuple()

    def static_metadata(self) -> MetadataDict:
        """
        Static metadata independent of a specific input frame.
        """
        return {}

    def runtime_metadata(
        self,
        df: DataFrameLike,
        output: DataFrameLike,
    ) -> MetadataDict:
        """
        Runtime metadata generated after computation.
        """
        return {
            "input_rows": int(len(df)),
            "output_rows": int(len(output)),
            "output_columns": list(output.columns),
            "requires_fit": self.requires_fit,
            "is_fitted": self.is_fitted,
        }

    def warmup_period(self) -> int:
        """
        Approximate warmup period, in rows.

        Subclasses can override to describe rolling-window burn-in.
        """
        return 0

    def expected_input_columns(self) -> ColumnList:
        """
        Return the required input columns as a mutable list.
        """
        return list(self.required_columns)

    def _validate_input_frame(self, df: DataFrameLike) -> pd.DataFrame:
        """
        Validate input dataframe before fitting or transforming.
        """
        if not isinstance(df, pd.DataFrame):
            raise ValidationError(
                f"Feature '{self.name}' expected a pandas DataFrame, got {type(df)!r}."
            )

        if df.empty:
            raise ValidationError(f"Feature '{self.name}' received an empty DataFrame.")

        if not df.columns.is_unique:
            duplicated = df.columns[df.columns.duplicated()].tolist()
            raise ValidationError(
                f"Feature '{self.name}' received duplicate input columns: {duplicated!r}."
            )

        if self.validate_dependencies:
            missing = [col for col in self.required_columns if col not in df.columns]
            if missing:
                raise FeatureDependencyError(
                    f"Feature '{self.name}' is missing required input columns: {missing!r}."
                )

        if not df.index.is_monotonic_increasing:
            raise ValidationError(
                f"Feature '{self.name}' requires a monotonic increasing index."
            )

        if df.index.has_duplicates:
            raise ValidationError(
                f"Feature '{self.name}' requires a duplicate-free index."
            )

        return df

    def _validate_output_frame(
        self,
        input_df: DataFrameLike,
        output_df: DataFrameLike,
    ) -> None:
        """
        Validate output dataframe after computation.
        """
        if output_df.empty and len(input_df) > 0:
            raise FeatureComputationError(
                f"Feature '{self.name}' returned an empty DataFrame."
            )

        if not output_df.columns.is_unique:
            duplicated = output_df.columns[output_df.columns.duplicated()].tolist()
            raise FeatureComputationError(
                f"Feature '{self.name}' returned duplicate output columns: {duplicated!r}."
            )

        if not output_df.index.equals(input_df.index):
            raise FeatureComputationError(
                f"Feature '{self.name}' must preserve the exact input index."
            )

        undeclared = set(self.output_columns) - set(output_df.columns)
        if self.output_columns and undeclared:
            raise FeatureComputationError(
                f"Feature '{self.name}' did not produce declared columns: {sorted(undeclared)!r}."
            )

        if output_df.columns.duplicated().any():
            raise FeatureComputationError(
                f"Feature '{self.name}' returned duplicated output column names."
            )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, requires_fit={self.requires_fit})"


class StatelessFeature(BaseFeature):
    """
    Base class for purely deterministic stateless features.

    Suitable for rolling returns, lagged momentum, ATR-like measures, etc.
    """

    requires_fit: ClassVar[bool] = False


class StatefulFeature(BaseFeature):
    """
    Base class for features that learn parameters from data.

    Suitable for scalers, train-only normalization, learned encoders, etc.
    """

    requires_fit: ClassVar[bool] = True


class OHLCVFeatureMixin:
    """
    Mixin for features that require canonical OHLCV columns.
    """

    required_columns: ClassVar[tuple[str, ...]] = CANONICAL_OHLCV_COLUMNS

    @staticmethod
    def ensure_ohlcv_columns(df: pd.DataFrame) -> None:
        missing = [col for col in CANONICAL_OHLCV_COLUMNS if col not in df.columns]
        if missing:
            raise FeatureDependencyError(
                f"OHLCV feature is missing canonical columns: {missing!r}."
            )


class RollingWindowFeature(StatelessFeature):
    """
    Convenience base class for rolling-window features.

    Parameters
    ----------
    window:
        Positive rolling lookback window.
    min_periods:
        Minimum observations required. Defaults to `window`.
    validate_dependencies:
        Whether to enforce required input columns on validation.
    """

    def __init__(
        self,
        window: int,
        min_periods: int | None = None,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)

        if window <= 0:
            raise ValidationError("Rolling window must be strictly positive.")

        if min_periods is not None and min_periods <= 0:
            raise ValidationError("min_periods must be strictly positive when provided.")

        if min_periods is not None and min_periods > window:
            raise ValidationError("min_periods cannot be greater than window.")

        self.window = int(window)
        self.min_periods = int(min_periods) if min_periods is not None else int(window)

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "window": self.window,
            "min_periods": self.min_periods,
        }

    def warmup_period(self) -> int:
        return max(self.min_periods - 1, 0)


class PriceOnlyFeatureMixin:
    """
    Mixin for features that only require the close column.
    """

    required_columns: ClassVar[tuple[str, ...]] = ("close",)


class VolumeAwareFeatureMixin:
    """
    Mixin for features requiring close and volume.
    """

    required_columns: ClassVar[tuple[str, ...]] = ("close", "volume")


class FeatureCollection:
    """
    Ordered collection of feature builders.

    This class provides a lightweight composition utility before the higher-level
    feature pipeline orchestration layer is invoked.

    Important design note
    ---------------------
    Feature builder names are allowed to repeat.

    This is intentional because in a quantitative research system it is common to
    instantiate the same logical builder multiple times with different parameter
    values, for example:

    - MultiHorizonReturnFeature(return_type="simple")
    - MultiHorizonReturnFeature(return_type="log")
    - RollingVolatilityFeature(window=12)
    - RollingVolatilityFeature(window=24)

    The real ambiguity risk is not duplicate builder names, but duplicate
    `output_columns`. Therefore, this collection validates output-column
    uniqueness rather than feature-name uniqueness.
    """

    def __init__(self, features: Sequence[BaseFeature]) -> None:
        self.features = list(features)
        self._validate_feature_outputs()

    def names(self) -> list[str]:
        return [feature.name for feature in self.features]

    def specs(self) -> list[FeatureSpec]:
        return [feature.get_spec() for feature in self.features]

    def fit(self, df: DataFrameLike) -> "FeatureCollection":
        for feature in self.features:
            if feature.requires_fit:
                feature.fit(df)
        return self

    def transform(self, df: DataFrameLike) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []

        for feature in self.features:
            frames.append(feature.transform(df))

        if not frames:
            return pd.DataFrame(index=df.index.copy())

        merged = pd.concat(frames, axis=1)

        if not merged.columns.is_unique:
            duplicated = merged.columns[merged.columns.duplicated()].tolist()
            raise FeatureComputationError(
                f"FeatureCollection produced duplicate columns: {duplicated!r}."
            )

        if not merged.index.equals(df.index):
            raise FeatureComputationError(
                "FeatureCollection must preserve the exact input index."
            )

        return merged

    def fit_transform(self, df: DataFrameLike) -> pd.DataFrame:
        self.fit(df)
        return self.transform(df)

    def compute(self, df: DataFrameLike) -> FeatureComputationResult:
        frame = self.transform(df)
        return FeatureComputationResult(
            frame=frame,
            spec=FeatureSpec(
                name="feature_collection",
                description="Ordered composition of multiple feature builders.",
                input_columns=tuple(self._all_required_columns()),
                output_columns=tuple(frame.columns),
                parameters={"feature_names": self.names()},
                requires_fit=any(feature.requires_fit for feature in self.features),
                group="feature_collection",
                tags=("composite",),
                metadata={"n_features": len(self.features)},
            ),
            metadata={
                "feature_names": self.names(),
                "n_rows": int(len(frame)),
                "n_columns": int(frame.shape[1]),
            },
        )

    def _validate_feature_outputs(self) -> None:
        """
        Validate the collection at the output-column level.

        Rules
        -----
        - every feature must declare output_columns
        - output column names must be globally unique across the collection

        Builder names are intentionally allowed to repeat.
        """
        all_output_columns: list[str] = []
        features_without_outputs: list[str] = []

        for feature in self.features:
            spec = feature.get_spec()
            output_columns = list(spec.output_columns)

            if not output_columns:
                features_without_outputs.append(feature.name)
                continue

            all_output_columns.extend(output_columns)

        if features_without_outputs:
            raise ValidationError(
                "FeatureCollection requires every feature to declare output_columns.",
                features_without_outputs=features_without_outputs,
            )

        duplicated = sorted(
            {col for col in all_output_columns if all_output_columns.count(col) > 1}
        )
        if duplicated:
            raise ValidationError(
                "FeatureCollection requires unique output columns across all features.",
                duplicate_output_columns=duplicated,
            )

    def _all_required_columns(self) -> list[str]:
        cols: list[str] = []
        for feature in self.features:
            cols.extend(feature.required_columns)
        return sorted(set(cols))

    def __iter__(self) -> Iterable[BaseFeature]:
        return iter(self.features)

    def __len__(self) -> int:
        return len(self.features)

    def __repr__(self) -> str:
        return f"FeatureCollection(features={self.names()!r})"


def ensure_no_lookahead_shift(
    periods: int,
    *,
    feature_name: str,
) -> None:
    """
    Guardrail helper for shift-based feature implementations.

    Parameters
    ----------
    periods:
        Shift applied inside a feature implementation.
    feature_name:
        Name of the feature for error reporting.

    Raises
    ------
    FeatureLeakageError
        If a negative shift is used, which would introduce future information.
    """
    if periods < 0:
        raise FeatureLeakageError(
            f"Feature '{feature_name}' uses shift({periods}), which implies future leakage."
        )


def ensure_positive_window(
    window: int,
    *,
    feature_name: str,
) -> None:
    """
    Guardrail helper for rolling-window parameters.
    """
    if window <= 0:
        raise ValidationError(
            f"Feature '{feature_name}' requires a strictly positive window."
        )


def ensure_columns_exist(
    df: pd.DataFrame,
    columns: Sequence[str],
    *,
    feature_name: str,
) -> None:
    """
    Small reusable helper for explicit dependency checks inside subclasses.
    """
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise FeatureDependencyError(
            f"Feature '{feature_name}' is missing required columns: {missing!r}."
        )


__all__ = [
    "CANONICAL_OHLCV_COLUMNS",
    "FeatureSpec",
    "FeatureComputationResult",
    "BaseFeature",
    "StatelessFeature",
    "StatefulFeature",
    "OHLCVFeatureMixin",
    "RollingWindowFeature",
    "PriceOnlyFeatureMixin",
    "VolumeAwareFeatureMixin",
    "FeatureCollection",
    "ensure_no_lookahead_shift",
    "ensure_positive_window",
    "ensure_columns_exist",
]