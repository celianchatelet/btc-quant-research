
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from btc_quant_institutional.core.constants import COL_CLOSE
from btc_quant_institutional.core.exceptions import ValidationError
from btc_quant_institutional.core.types import ConfigDict, DataFrameLike
from btc_quant_institutional.data.labels.triple_barrier import (
    TripleBarrierLabelBuilder,
    TripleBarrierNaming,
)
from btc_quant_institutional.domain.features import FeatureFrame
from btc_quant_institutional.domain.labels import LabelFrame, LabelSpec
from btc_quant_institutional.domain.market_data import MarketDataFrame


# ============================================================================
# TARGET SPEC
# ============================================================================


@dataclass(frozen=True)
class BarrierTargetSpec:
    """
    Research-facing specification for a single triple-barrier target.

    Parameters
    ----------
    horizon :
        Forecast horizon in bars.
    upper_barrier :
        Positive return barrier.
    lower_barrier :
        Absolute size of the negative return barrier.
    scheme :
        Classification scheme:
        - "binary"  -> 0 / 1
        - "ternary" -> -1 / 0 / +1
    return_type :
        "simple" or "log".
    price_column :
        Source reference price column used for target construction.
    barrier_observation_mode :
        - "close": use close-to-close path inspection
        - "intrabar": use high/low path inspection when available
    prediction_timestamp_lag :
        Structural metadata about downstream timing assumptions.
    name :
        Optional research-level name for this target specification.
        This is metadata only and does not rename the actual output column.
    """

    horizon: int
    upper_barrier: float
    lower_barrier: float
    scheme: str = "ternary"
    return_type: str = "simple"
    price_column: str = COL_CLOSE
    barrier_observation_mode: str = "intrabar"
    prediction_timestamp_lag: int = 0
    name: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.horizon, int):
            raise ValidationError(
                "BarrierTargetSpec.horizon must be an integer.",
                received_type=type(self.horizon).__name__,
                horizon=self.horizon,
            )
        if self.horizon <= 0:
            raise ValidationError(
                "BarrierTargetSpec.horizon must be strictly positive.",
                horizon=self.horizon,
            )

        for attr_name in ("upper_barrier", "lower_barrier"):
            value = getattr(self, attr_name)
            if not isinstance(value, (int, float)):
                raise ValidationError(
                    f"BarrierTargetSpec.{attr_name} must be numeric.",
                    received_type=type(value).__name__,
                    value=value,
                )
            value = float(value)
            if value <= 0.0:
                raise ValidationError(
                    f"BarrierTargetSpec.{attr_name} must be strictly positive.",
                    value=value,
                )
            object.__setattr__(self, attr_name, value)

        normalized_scheme = str(self.scheme).strip().lower()
        if normalized_scheme not in {"binary", "ternary"}:
            raise ValidationError(
                "BarrierTargetSpec.scheme must be either 'binary' or 'ternary'.",
                scheme=self.scheme,
            )
        object.__setattr__(self, "scheme", normalized_scheme)

        normalized_return_type = str(self.return_type).strip().lower()
        if normalized_return_type not in {"simple", "log"}:
            raise ValidationError(
                "BarrierTargetSpec.return_type must be either 'simple' or 'log'.",
                return_type=self.return_type,
            )
        object.__setattr__(self, "return_type", normalized_return_type)

        normalized_price_column = str(self.price_column).strip()
        if not normalized_price_column:
            raise ValidationError("BarrierTargetSpec.price_column must be non-empty.")
        object.__setattr__(self, "price_column", normalized_price_column)

        normalized_mode = str(self.barrier_observation_mode).strip().lower()
        if normalized_mode not in {"close", "intrabar"}:
            raise ValidationError(
                "BarrierTargetSpec.barrier_observation_mode must be either "
                "'close' or 'intrabar'.",
                barrier_observation_mode=self.barrier_observation_mode,
            )
        object.__setattr__(self, "barrier_observation_mode", normalized_mode)

        if not isinstance(self.prediction_timestamp_lag, int):
            raise ValidationError(
                "BarrierTargetSpec.prediction_timestamp_lag must be an integer.",
                received_type=type(self.prediction_timestamp_lag).__name__,
            )
        if self.prediction_timestamp_lag < 0:
            raise ValidationError(
                "BarrierTargetSpec.prediction_timestamp_lag must be >= 0.",
                prediction_timestamp_lag=self.prediction_timestamp_lag,
            )

        if self.name is not None:
            normalized_name = str(self.name).strip()
            object.__setattr__(self, "name", normalized_name or None)

    @property
    def label_column(self) -> str:
        """
        Canonical main target column name produced by the underlying label builder.
        """
        return TripleBarrierNaming.label(self.horizon, self.scheme)

    @property
    def event_return_column(self) -> str:
        """
        Canonical auxiliary event return column name.
        """
        return TripleBarrierNaming.event_return(self.horizon)

    @property
    def event_step_column(self) -> str:
        """
        Canonical auxiliary event step column name.
        """
        return TripleBarrierNaming.event_step(self.horizon)

    @property
    def hit_type_column(self) -> str:
        """
        Canonical auxiliary hit-type column name.
        """
        return TripleBarrierNaming.hit_type(self.horizon)

    @property
    def target_name(self) -> str:
        """
        Research-facing target identifier.
        """
        return self.name or self.label_column

    def to_builder(
        self,
        *,
        include_event_return: bool = False,
        include_event_step: bool = False,
        include_hit_type: bool = False,
    ) -> TripleBarrierLabelBuilder:
        """
        Convert this target specification into the underlying label builder.
        """
        return TripleBarrierLabelBuilder(
            horizons=(self.horizon,),
            upper_barrier=self.upper_barrier,
            lower_barrier=self.lower_barrier,
            scheme=self.scheme,
            return_type=self.return_type,
            price_column=self.price_column,
            barrier_observation_mode=self.barrier_observation_mode,
            include_event_return=include_event_return,
            include_event_step=include_event_step,
            include_hit_type=include_hit_type,
            prediction_timestamp_lag=self.prediction_timestamp_lag,
        )

    def to_label_spec(self) -> LabelSpec:
        """
        Return the canonical LabelSpec for the main triple-barrier target column.
        """
        return self.to_builder(
            include_event_return=False,
            include_event_step=False,
            include_hit_type=False,
        ).label_specs()[0]

    def to_dict(self) -> dict[str, Any]:
        """
        JSON-serializable specification payload.
        """
        return {
            "target_name": self.target_name,
            "label_column": self.label_column,
            "horizon": self.horizon,
            "upper_barrier": self.upper_barrier,
            "lower_barrier": self.lower_barrier,
            "scheme": self.scheme,
            "return_type": self.return_type,
            "price_column": self.price_column,
            "barrier_observation_mode": self.barrier_observation_mode,
            "prediction_timestamp_lag": self.prediction_timestamp_lag,
        }


# ============================================================================
# TARGET BUILDER
# ============================================================================


@dataclass
class BarrierTargetBuilder:
    """
    Builder that packages a single triple-barrier target for research workflows.

    Compared with the lower-level TripleBarrierLabelBuilder, this class is
    intentionally narrow:
    - one horizon
    - one main target column
    - optional auxiliary columns
    - explicit research target metadata

    Parameters
    ----------
    spec :
        Single-target specification.
    rename_output_to_target_name :
        If True, rename the produced main label column to `spec.target_name`.
        Default is False to preserve canonical label naming and compatibility
        with the data label layer.
    include_event_return :
        Whether to include the auxiliary realized event return column.
    include_event_step :
        Whether to include the auxiliary number-of-bars-to-event column.
    include_hit_type :
        Whether to include the auxiliary hit-type column.
    """

    spec: BarrierTargetSpec
    rename_output_to_target_name: bool = False
    include_event_return: bool = False
    include_event_step: bool = False
    include_hit_type: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.spec, BarrierTargetSpec):
            raise ValidationError(
                "BarrierTargetBuilder.spec must be a BarrierTargetSpec instance.",
                received_type=type(self.spec).__name__,
            )

        for attr_name in (
            "rename_output_to_target_name",
            "include_event_return",
            "include_event_step",
            "include_hit_type",
        ):
            attr_value = getattr(self, attr_name)
            if not isinstance(attr_value, bool):
                raise ValidationError(
                    f"{attr_name} must be a boolean.",
                    received_type=type(attr_value).__name__,
                )

    @property
    def source_label_column(self) -> str:
        return self.spec.label_column

    @property
    def output_target_column(self) -> str:
        if self.rename_output_to_target_name:
            return self.spec.target_name
        return self.source_label_column

    @property
    def output_columns(self) -> tuple[str, ...]:
        columns = [self.output_target_column]
        if self.include_event_return:
            columns.append(self.spec.event_return_column)
        if self.include_event_step:
            columns.append(self.spec.event_step_column)
        if self.include_hit_type:
            columns.append(self.spec.hit_type_column)
        return tuple(columns)

    def parameter_snapshot(self) -> ConfigDict:
        """
        Lightweight config payload for experiment tracking.
        """
        return {
            "target": self.spec.to_dict(),
            "rename_output_to_target_name": self.rename_output_to_target_name,
            "include_event_return": self.include_event_return,
            "include_event_step": self.include_event_step,
            "include_hit_type": self.include_hit_type,
        }

    def transform(self, data: DataFrameLike) -> pd.DataFrame:
        """
        Build the target as a plain pandas DataFrame.

        Output
        ------
        A dataframe containing:
        - timestamp
        - one main target column
        - optional auxiliary columns
        - passthrough metadata columns when available
        """
        builder = self.spec.to_builder(
            include_event_return=self.include_event_return,
            include_event_step=self.include_event_step,
            include_hit_type=self.include_hit_type,
        )
        labels_df = builder.transform(data)

        if self.rename_output_to_target_name and self.spec.target_name != self.source_label_column:
            labels_df = labels_df.rename(
                columns={self.source_label_column: self.spec.target_name}
            )

        return labels_df

    def fit(self, data: DataFrameLike) -> "BarrierTargetBuilder":
        """
        Stateless compatibility method for pipeline-style APIs.
        """
        self.spec.to_builder(
            include_event_return=self.include_event_return,
            include_event_step=self.include_event_step,
            include_hit_type=self.include_hit_type,
        ).fit(data)
        return self

    def fit_transform(self, data: DataFrameLike) -> pd.DataFrame:
        """
        Stateless fit-transform convenience method.
        """
        self.fit(data)
        return self.transform(data)

    def to_label_specs(self) -> tuple[LabelSpec, ...]:
        """
        Return the LabelSpec objects describing the produced output columns.
        """
        builder_specs = list(
            self.spec.to_builder(
                include_event_return=self.include_event_return,
                include_event_step=self.include_event_step,
                include_hit_type=self.include_hit_type,
            ).label_specs()
        )

        if self.rename_output_to_target_name and self.output_target_column != self.source_label_column:
            first_spec = builder_specs[0]
            builder_specs[0] = LabelSpec(
                name=self.output_target_column,
                label_type=first_spec.label_type,
                description=first_spec.description,
                horizon_bars=first_spec.horizon_bars,
                prediction_timestamp_lag=first_spec.prediction_timestamp_lag,
                nullable=first_spec.nullable,
                dtype=first_spec.dtype,
                classes=first_spec.classes,
                barrier_config=getattr(first_spec, "barrier_config", None),
                metadata={
                    **dict(first_spec.metadata),
                    "source_label_column": self.source_label_column,
                    "target_name": self.spec.target_name,
                },
            )

        return tuple(builder_specs)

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
            "label_family": "barrier_target",
            "target_spec": self.spec.to_dict(),
            "rename_output_to_target_name": self.rename_output_to_target_name,
            "include_event_return": self.include_event_return,
            "include_event_step": self.include_event_step,
            "include_hit_type": self.include_hit_type,
        }
        if metadata:
            metadata_payload.update(metadata)

        return LabelFrame.from_market_data(
            market_data=market_data,
            data=target_df,
            label_specs=self.to_label_specs(),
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

        This requires that the feature frame still contains the necessary price
        columns (`close`, and `high`/`low` in intrabar mode).
        """
        target_df = self.transform(feature_frame.data)

        metadata_payload = {
            "label_family": "barrier_target",
            "target_spec": self.spec.to_dict(),
            "rename_output_to_target_name": self.rename_output_to_target_name,
            "include_event_return": self.include_event_return,
            "include_event_step": self.include_event_step,
            "include_hit_type": self.include_hit_type,
        }
        if metadata:
            metadata_payload.update(metadata)

        return LabelFrame.from_feature_frame(
            feature_frame=feature_frame,
            data=target_df,
            label_specs=self.to_label_specs(),
            generated_by=generated_by or self.__class__.__name__,
            label_set_version=label_set_version,
            metadata=metadata_payload,
            validate_strict=validate_strict,
            require_exact_timestamp_match=True,
        )


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================


def build_barrier_target(
    data: DataFrameLike,
    *,
    horizon: int = 24,
    upper_barrier: float = 0.01,
    lower_barrier: float = 0.01,
    scheme: str = "ternary",
    return_type: str = "simple",
    price_column: str = COL_CLOSE,
    barrier_observation_mode: str = "intrabar",
    prediction_timestamp_lag: int = 0,
    name: str | None = None,
    rename_output_to_target_name: bool = False,
    include_event_return: bool = False,
    include_event_step: bool = False,
    include_hit_type: bool = False,
) -> pd.DataFrame:
    """
    Convenience function returning a plain single-target triple-barrier dataframe.
    """
    spec = BarrierTargetSpec(
        horizon=horizon,
        upper_barrier=upper_barrier,
        lower_barrier=lower_barrier,
        scheme=scheme,
        return_type=return_type,
        price_column=price_column,
        barrier_observation_mode=barrier_observation_mode,
        prediction_timestamp_lag=prediction_timestamp_lag,
        name=name,
    )
    builder = BarrierTargetBuilder(
        spec=spec,
        rename_output_to_target_name=rename_output_to_target_name,
        include_event_return=include_event_return,
        include_event_step=include_event_step,
        include_hit_type=include_hit_type,
    )
    return builder.transform(data)


def build_barrier_target_frame(
    market_data: MarketDataFrame,
    *,
    horizon: int = 24,
    upper_barrier: float = 0.01,
    lower_barrier: float = 0.01,
    scheme: str = "ternary",
    return_type: str = "simple",
    price_column: str = COL_CLOSE,
    barrier_observation_mode: str = "intrabar",
    prediction_timestamp_lag: int = 0,
    name: str | None = None,
    rename_output_to_target_name: bool = False,
    include_event_return: bool = False,
    include_event_step: bool = False,
    include_hit_type: bool = False,
    generated_by: str | None = None,
    label_set_version: str | None = None,
    metadata: dict[str, object] | None = None,
    validate_strict: bool = True,
) -> LabelFrame:
    """
    Convenience function returning a validated single-target LabelFrame.
    """
    spec = BarrierTargetSpec(
        horizon=horizon,
        upper_barrier=upper_barrier,
        lower_barrier=lower_barrier,
        scheme=scheme,
        return_type=return_type,
        price_column=price_column,
        barrier_observation_mode=barrier_observation_mode,
        prediction_timestamp_lag=prediction_timestamp_lag,
        name=name,
    )
    builder = BarrierTargetBuilder(
        spec=spec,
        rename_output_to_target_name=rename_output_to_target_name,
        include_event_return=include_event_return,
        include_event_step=include_event_step,
        include_hit_type=include_hit_type,
    )
    return builder.to_label_frame_from_market_data(
        market_data=market_data,
        generated_by=generated_by,
        label_set_version=label_set_version,
        metadata=metadata,
        validate_strict=validate_strict,
    )


__all__ = [
    "BarrierTargetSpec",
    "BarrierTargetBuilder",
    "build_barrier_target",
    "build_barrier_target_frame",
]