
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from btc_quant_institutional.core.constants import COL_CLOSE
from btc_quant_institutional.core.exceptions import ValidationError
from btc_quant_institutional.core.types import ConfigDict, DataFrameLike
from btc_quant_institutional.data.labels.classification import (
    ClassificationNaming,
    ReturnClassificationLabelBuilder,
)
from btc_quant_institutional.domain.features import FeatureFrame
from btc_quant_institutional.domain.labels import LabelFrame, LabelSpec
from btc_quant_institutional.domain.market_data import MarketDataFrame


# ============================================================================
# TARGET SPEC
# ============================================================================


@dataclass(frozen=True)
class DirectionTargetSpec:
    """
    Research-facing specification for a single directional classification target.

    Parameters
    ----------
    horizon :
        Forecast horizon in bars.
    scheme :
        Classification scheme:
        - "binary"  -> 0 / 1
        - "ternary" -> -1 / 0 / +1
    threshold :
        Threshold expressed in forward-return space.
    return_type :
        "simple" or "log".
    price_column :
        Source price column used for target construction.
    prediction_timestamp_lag :
        Structural metadata about downstream timing assumptions.
    name :
        Optional research-level name for this target specification.
        This is metadata only and does not rename the actual output column.
    """

    horizon: int
    scheme: str = "ternary"
    threshold: float = 0.0
    return_type: str = "simple"
    price_column: str = COL_CLOSE
    prediction_timestamp_lag: int = 0
    name: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.horizon, int):
            raise ValidationError(
                "DirectionTargetSpec.horizon must be an integer.",
                received_type=type(self.horizon).__name__,
                horizon=self.horizon,
            )
        if self.horizon <= 0:
            raise ValidationError(
                "DirectionTargetSpec.horizon must be strictly positive.",
                horizon=self.horizon,
            )

        normalized_scheme = str(self.scheme).strip().lower()
        if normalized_scheme not in {"binary", "ternary"}:
            raise ValidationError(
                "DirectionTargetSpec.scheme must be either 'binary' or 'ternary'.",
                scheme=self.scheme,
            )
        object.__setattr__(self, "scheme", normalized_scheme)

        if not isinstance(self.threshold, (int, float)):
            raise ValidationError(
                "DirectionTargetSpec.threshold must be numeric.",
                received_type=type(self.threshold).__name__,
                threshold=self.threshold,
            )
        object.__setattr__(self, "threshold", float(self.threshold))

        normalized_return_type = str(self.return_type).strip().lower()
        if normalized_return_type not in {"simple", "log"}:
            raise ValidationError(
                "DirectionTargetSpec.return_type must be either 'simple' or 'log'.",
                return_type=self.return_type,
            )
        object.__setattr__(self, "return_type", normalized_return_type)

        normalized_price_column = str(self.price_column).strip()
        if not normalized_price_column:
            raise ValidationError("DirectionTargetSpec.price_column must be non-empty.")
        object.__setattr__(self, "price_column", normalized_price_column)

        if not isinstance(self.prediction_timestamp_lag, int):
            raise ValidationError(
                "DirectionTargetSpec.prediction_timestamp_lag must be an integer.",
                received_type=type(self.prediction_timestamp_lag).__name__,
            )
        if self.prediction_timestamp_lag < 0:
            raise ValidationError(
                "DirectionTargetSpec.prediction_timestamp_lag must be >= 0.",
                prediction_timestamp_lag=self.prediction_timestamp_lag,
            )

        if self.name is not None:
            normalized_name = str(self.name).strip()
            object.__setattr__(self, "name", normalized_name or None)

    @property
    def label_column(self) -> str:
        """
        Canonical output column name produced by the underlying label builder.
        """
        if self.scheme == "binary":
            return ClassificationNaming.binary(self.horizon)
        return ClassificationNaming.ternary(self.horizon)

    @property
    def target_name(self) -> str:
        """
        Research-facing target identifier.
        """
        return self.name or self.label_column

    def to_builder(self) -> ReturnClassificationLabelBuilder:
        """
        Convert this target specification into the underlying label builder.
        """
        return ReturnClassificationLabelBuilder(
            horizons=(self.horizon,),
            scheme=self.scheme,
            threshold=self.threshold,
            return_type=self.return_type,
            price_column=self.price_column,
            prediction_timestamp_lag=self.prediction_timestamp_lag,
        )

    def to_label_spec(self) -> LabelSpec:
        """
        Return the underlying canonical LabelSpec.
        """
        return self.to_builder().label_specs()[0]

    def to_dict(self) -> dict[str, Any]:
        """
        JSON-serializable specification payload.
        """
        return {
            "target_name": self.target_name,
            "label_column": self.label_column,
            "horizon": self.horizon,
            "scheme": self.scheme,
            "threshold": self.threshold,
            "return_type": self.return_type,
            "price_column": self.price_column,
            "prediction_timestamp_lag": self.prediction_timestamp_lag,
        }


# ============================================================================
# TARGET BUILDER
# ============================================================================


@dataclass
class DirectionTargetBuilder:
    """
    Builder that packages a single directional classification target for
    research workflows.

    Compared with the lower-level ReturnClassificationLabelBuilder, this class
    is intentionally narrow:
    - one horizon
    - one target column
    - explicit research target metadata

    Parameters
    ----------
    spec :
        Single-target specification.
    rename_output_to_target_name :
        If True, rename the produced label column to `spec.target_name`.
        Default is False to preserve canonical label naming and compatibility
        with the data label layer.
    """

    spec: DirectionTargetSpec
    rename_output_to_target_name: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.spec, DirectionTargetSpec):
            raise ValidationError(
                "DirectionTargetBuilder.spec must be a DirectionTargetSpec instance.",
                received_type=type(self.spec).__name__,
            )
        if not isinstance(self.rename_output_to_target_name, bool):
            raise ValidationError(
                "rename_output_to_target_name must be a boolean.",
                received_type=type(self.rename_output_to_target_name).__name__,
            )

    @property
    def source_label_column(self) -> str:
        return self.spec.label_column

    @property
    def output_target_column(self) -> str:
        if self.rename_output_to_target_name:
            return self.spec.target_name
        return self.source_label_column

    def parameter_snapshot(self) -> ConfigDict:
        """
        Lightweight config payload for experiment tracking.
        """
        return {
            "target": self.spec.to_dict(),
            "rename_output_to_target_name": self.rename_output_to_target_name,
        }

    def transform(self, data: DataFrameLike) -> pd.DataFrame:
        """
        Build the target as a plain pandas DataFrame.

        Output
        ------
        A dataframe containing:
        - timestamp
        - exactly one target column
        - passthrough metadata columns when available
        """
        builder = self.spec.to_builder()
        labels_df = builder.transform(data)

        if self.rename_output_to_target_name and self.spec.target_name != self.source_label_column:
            labels_df = labels_df.rename(
                columns={self.source_label_column: self.spec.target_name}
            )

        return labels_df

    def fit(self, data: DataFrameLike) -> "DirectionTargetBuilder":
        """
        Stateless compatibility method for pipeline-style APIs.
        """
        self.spec.to_builder().fit(data)
        return self

    def fit_transform(self, data: DataFrameLike) -> pd.DataFrame:
        """
        Stateless fit-transform convenience method.
        """
        self.fit(data)
        return self.transform(data)

    def to_label_spec(self) -> LabelSpec:
        """
        Return the LabelSpec describing the produced target column.

        If the output column is renamed for research ergonomics, the returned
        LabelSpec is updated accordingly while preserving all temporal metadata.
        """
        spec = self.spec.to_label_spec()

        if not self.rename_output_to_target_name or self.output_target_column == spec.name:
            return spec

        return LabelSpec(
            name=self.output_target_column,
            label_type=spec.label_type,
            description=spec.description,
            horizon_bars=spec.horizon_bars,
            prediction_timestamp_lag=spec.prediction_timestamp_lag,
            nullable=spec.nullable,
            dtype=spec.dtype,
            classes=spec.classes,
            barrier_config=spec.barrier_config,
            metadata={
                **dict(spec.metadata),
                "source_label_column": self.source_label_column,
                "target_name": self.spec.target_name,
            },
        )

    def to_label_frame_from_market_data(
        self,
        market_data: MarketDataFrame,
        *,
        generated_by: str | None = None,
        label_set_version: str | None = None,
        metadata: dict[str, object] | None = None,
        validate_strict: bool = True,
    ) -> LabelFrame:
        """
        Build a validated LabelFrame from MarketDataFrame.
        """
        target_df = self.transform(market_data.data)

        metadata_payload = {
            "label_family": "direction_target",
            "target_spec": self.spec.to_dict(),
            "rename_output_to_target_name": self.rename_output_to_target_name,
        }
        if metadata:
            metadata_payload.update(metadata)

        return LabelFrame.from_market_data(
            market_data=market_data,
            data=target_df,
            label_specs=(self.to_label_spec(),),
            generated_by=generated_by or self.__class__.__name__,
            label_set_version=label_set_version,
            metadata=metadata_payload,
            validate_strict=validate_strict,
            require_exact_timestamp_match=True,
        )

    def to_label_frame_from_feature_frame(
        self,
        feature_frame: FeatureFrame,
        *,
        generated_by: str | None = None,
        label_set_version: str | None = None,
        metadata: dict[str, object] | None = None,
        validate_strict: bool = True,
    ) -> LabelFrame:
        """
        Build a validated LabelFrame from FeatureFrame.

        This requires that the selected price column is present in the feature
        frame data.
        """
        target_df = self.transform(feature_frame.data)

        metadata_payload = {
            "label_family": "direction_target",
            "target_spec": self.spec.to_dict(),
            "rename_output_to_target_name": self.rename_output_to_target_name,
        }
        if metadata:
            metadata_payload.update(metadata)

        return LabelFrame.from_feature_frame(
            feature_frame=feature_frame,
            data=target_df,
            label_specs=(self.to_label_spec(),),
            generated_by=generated_by or self.__class__.__name__,
            label_set_version=label_set_version,
            metadata=metadata_payload,
            validate_strict=validate_strict,
            require_exact_timestamp_match=True,
        )


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================


def build_direction_target(
    data: DataFrameLike,
    *,
    horizon: int = 1,
    scheme: str = "ternary",
    threshold: float = 0.0,
    return_type: str = "simple",
    price_column: str = COL_CLOSE,
    prediction_timestamp_lag: int = 0,
    name: str | None = None,
    rename_output_to_target_name: bool = False,
) -> pd.DataFrame:
    """
    Convenience function returning a plain single-target dataframe.
    """
    spec = DirectionTargetSpec(
        horizon=horizon,
        scheme=scheme,
        threshold=threshold,
        return_type=return_type,
        price_column=price_column,
        prediction_timestamp_lag=prediction_timestamp_lag,
        name=name,
    )
    builder = DirectionTargetBuilder(
        spec=spec,
        rename_output_to_target_name=rename_output_to_target_name,
    )
    return builder.transform(data)


def build_direction_target_frame(
    market_data: MarketDataFrame,
    *,
    horizon: int = 1,
    scheme: str = "ternary",
    threshold: float = 0.0,
    return_type: str = "simple",
    price_column: str = COL_CLOSE,
    prediction_timestamp_lag: int = 0,
    name: str | None = None,
    rename_output_to_target_name: bool = False,
    generated_by: str | None = None,
    label_set_version: str | None = None,
    metadata: dict[str, object] | None = None,
    validate_strict: bool = True,
) -> LabelFrame:
    """
    Convenience function returning a validated single-target LabelFrame.
    """
    spec = DirectionTargetSpec(
        horizon=horizon,
        scheme=scheme,
        threshold=threshold,
        return_type=return_type,
        price_column=price_column,
        prediction_timestamp_lag=prediction_timestamp_lag,
        name=name,
    )
    builder = DirectionTargetBuilder(
        spec=spec,
        rename_output_to_target_name=rename_output_to_target_name,
    )
    return builder.to_label_frame_from_market_data(
        market_data=market_data,
        generated_by=generated_by,
        label_set_version=label_set_version,
        metadata=metadata,
        validate_strict=validate_strict,
    )


__all__ = [
    "DirectionTargetSpec",
    "DirectionTargetBuilder",
    "build_direction_target",
    "build_direction_target_frame",
]