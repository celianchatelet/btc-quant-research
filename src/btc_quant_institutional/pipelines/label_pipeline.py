
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import pandas as pd

from btc_quant_institutional.core.constants import (
    COL_EXCHANGE,
    COL_SYMBOL,
    COL_TIMEFRAME,
    COL_TIMESTAMP,
)
from btc_quant_institutional.core.exceptions import PipelineError, ValidationError
from btc_quant_institutional.core.types import ConfigDict, DataFrameLike
from btc_quant_institutional.core.utils import ensure_columns, safe_copy_df
from btc_quant_institutional.data.labels.classification import (
    ReturnClassificationLabelBuilder,
)
from btc_quant_institutional.data.labels.forward_returns import (
    ForwardReturnLabelBuilder,
)
from btc_quant_institutional.data.labels.meta_labels import (
    MetaLabelBuilder,
)
from btc_quant_institutional.data.labels.triple_barrier import (
    TripleBarrierLabelBuilder,
)
from btc_quant_institutional.domain.features import FeatureFrame
from btc_quant_institutional.domain.labels import LabelFrame
from btc_quant_institutional.domain.market_data import MarketDataFrame
from btc_quant_institutional.strategies.targets.barrier_target import (
    BarrierTargetBuilder,
    BarrierTargetSpec,
)
from btc_quant_institutional.strategies.targets.direction_target import (
    DirectionTargetBuilder,
    DirectionTargetSpec,
)
from btc_quant_institutional.strategies.targets.returns_target import (
    ReturnsTargetBuilder,
    ReturnsTargetSpec,
)


# ============================================================================
# CONSTANTS
# ============================================================================

LABEL_PIPELINE_TASKS = {
    "forward_returns",
    "classification",
    "triple_barrier",
    "meta_labels",
    "returns_target",
    "direction_target",
    "barrier_target",
}


# ============================================================================
# HELPERS
# ============================================================================


def _normalize_task(task: str) -> str:
    normalized = str(task).strip().lower()
    if normalized not in LABEL_PIPELINE_TASKS:
        raise ValidationError(
            "Unsupported label pipeline task.",
            task=task,
            supported_tasks=sorted(LABEL_PIPELINE_TASKS),
        )
    return normalized


def _normalize_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise ValidationError(
            "metadata must be a mapping when provided.",
            received_type=type(metadata).__name__,
        )
    return dict(metadata)


def _extract_frame_data(
    data: MarketDataFrame | FeatureFrame | DataFrameLike,
) -> tuple[pd.DataFrame, str]:
    """
    Extract a pandas dataframe and a lightweight source type identifier.
    """
    if isinstance(data, MarketDataFrame):
        return safe_copy_df(data.data), "market_data_frame"
    if isinstance(data, FeatureFrame):
        return safe_copy_df(data.data), "feature_frame"
    if isinstance(data, pd.DataFrame):
        return safe_copy_df(data), "dataframe"

    raise ValidationError(
        "Label pipeline input must be a MarketDataFrame, FeatureFrame, or pandas DataFrame.",
        received_type=type(data).__name__,
    )


def _validate_timestamped_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Defensive normalization of a generic input dataframe.
    """
    if df is None or df.empty:
        raise ValidationError("Label pipeline input dataframe must not be empty.")

    if COL_TIMESTAMP not in df.columns and df.index.name == COL_TIMESTAMP:
        df = df.reset_index()

    ensure_columns(df, (COL_TIMESTAMP,))

    df = df.copy()
    df[COL_TIMESTAMP] = pd.to_datetime(df[COL_TIMESTAMP], utc=True, errors="coerce")

    if df[COL_TIMESTAMP].isna().any():
        invalid_count = int(df[COL_TIMESTAMP].isna().sum())
        raise ValidationError(
            "Label pipeline received invalid timestamps.",
            invalid_timestamp_count=invalid_count,
        )

    df = df.sort_values(COL_TIMESTAMP, kind="mergesort").reset_index(drop=True)

    if df[COL_TIMESTAMP].duplicated().any():
        duplicate_count = int(df[COL_TIMESTAMP].duplicated().sum())
        raise ValidationError(
            "Label pipeline requires unique timestamps.",
            duplicate_timestamp_count=duplicate_count,
        )

    return df


def _infer_passthrough_metadata(df: pd.DataFrame) -> dict[str, Any]:
    """
    Infer basic dataset metadata from canonical passthrough columns when present.
    """
    metadata: dict[str, Any] = {}

    for column in (COL_SYMBOL, COL_TIMEFRAME, COL_EXCHANGE):
        if column in df.columns:
            unique_values = df[column].dropna().unique().tolist()
            if len(unique_values) == 1:
                metadata[column] = unique_values[0]
            elif len(unique_values) > 1:
                metadata[column] = unique_values

    if COL_TIMESTAMP in df.columns and not df.empty:
        metadata["start_timestamp"] = df[COL_TIMESTAMP].iloc[0]
        metadata["end_timestamp"] = df[COL_TIMESTAMP].iloc[-1]
        metadata["row_count"] = int(len(df))

    return metadata


# ============================================================================
# CONFIG
# ============================================================================


@dataclass(frozen=True)
class LabelPipelineConfig:
    """
    Configuration for label / target generation.

    Parameters
    ----------
    task :
        One of:
        - forward_returns
        - classification
        - triple_barrier
        - meta_labels
        - returns_target
        - direction_target
        - barrier_target
    parameters :
        Task-specific parameters passed to the underlying builder/spec.
    validate_strict :
        Whether LabelFrame construction should run in strict validation mode.
    prefer_frame_output :
        If True, `run(...)` returns a LabelFrame when the input is a
        MarketDataFrame or FeatureFrame. Otherwise it returns a plain dataframe.
    generated_by :
        Optional metadata tag written into the resulting LabelFrame.
    label_set_version :
        Optional explicit label set version metadata.
    metadata :
        Extra metadata payload merged into pipeline metadata.
    """

    task: str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    validate_strict: bool = True
    prefer_frame_output: bool = True
    generated_by: str | None = None
    label_set_version: str | None = None
    metadata: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "task", _normalize_task(self.task))

        if not isinstance(self.parameters, Mapping):
            raise ValidationError(
                "LabelPipelineConfig.parameters must be a mapping.",
                received_type=type(self.parameters).__name__,
            )
        object.__setattr__(self, "parameters", dict(self.parameters))

        if not isinstance(self.validate_strict, bool):
            raise ValidationError(
                "validate_strict must be a boolean.",
                received_type=type(self.validate_strict).__name__,
            )

        if not isinstance(self.prefer_frame_output, bool):
            raise ValidationError(
                "prefer_frame_output must be a boolean.",
                received_type=type(self.prefer_frame_output).__name__,
            )

        generated_by = None if self.generated_by is None else str(self.generated_by).strip()
        label_set_version = (
            None if self.label_set_version is None else str(self.label_set_version).strip()
        )

        object.__setattr__(self, "generated_by", generated_by or None)
        object.__setattr__(self, "label_set_version", label_set_version or None)
        object.__setattr__(self, "metadata", _normalize_metadata(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "parameters": dict(self.parameters),
            "validate_strict": self.validate_strict,
            "prefer_frame_output": self.prefer_frame_output,
            "generated_by": self.generated_by,
            "label_set_version": self.label_set_version,
            "metadata": dict(self.metadata or {}),
        }


# ============================================================================
# RESULT
# ============================================================================


@dataclass(frozen=True)
class LabelPipelineResult:
    """
    Immutable container for label pipeline outputs and run metadata.
    """

    task: str
    data: pd.DataFrame
    label_frame: LabelFrame | None
    output_columns: tuple[str, ...]
    metadata: dict[str, Any]
    config: LabelPipelineConfig

    @property
    def is_frame_output(self) -> bool:
        return self.label_frame is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "output_columns": list(self.output_columns),
            "is_frame_output": self.is_frame_output,
            "metadata": dict(self.metadata),
            "config": self.config.to_dict(),
        }


# ============================================================================
# PIPELINE
# ============================================================================


@dataclass
class LabelPipeline:
    """
    Orchestrates generation of supervised labels / targets.

    Usage
    -----
    1. Instantiate with LabelPipelineConfig
    2. Call `run(...)`
    3. Consume either:
       - result.data       (plain DataFrame)
       - result.label_frame (validated LabelFrame when available)
    """

    config: LabelPipelineConfig

    def __post_init__(self) -> None:
        if not isinstance(self.config, LabelPipelineConfig):
            raise ValidationError(
                "LabelPipeline.config must be a LabelPipelineConfig instance.",
                received_type=type(self.config).__name__,
            )

    # ---------------------------------------------------------------------
    # Builder factories
    # ---------------------------------------------------------------------

    def _build_forward_returns(
        self,
    ) -> ForwardReturnLabelBuilder:
        return ForwardReturnLabelBuilder(**dict(self.config.parameters))

    def _build_classification(
        self,
    ) -> ReturnClassificationLabelBuilder:
        return ReturnClassificationLabelBuilder(**dict(self.config.parameters))

    def _build_triple_barrier(
        self,
    ) -> TripleBarrierLabelBuilder:
        return TripleBarrierLabelBuilder(**dict(self.config.parameters))

    def _build_meta_labels(
        self,
    ) -> MetaLabelBuilder:
        return MetaLabelBuilder(**dict(self.config.parameters))

    def _build_returns_target(
        self,
    ) -> ReturnsTargetBuilder:
        params = dict(self.config.parameters)
        rename_output = bool(params.pop("rename_output_to_target_name", False))
        spec = ReturnsTargetSpec(**params)
        return ReturnsTargetBuilder(
            spec=spec,
            rename_output_to_target_name=rename_output,
        )

    def _build_direction_target(
        self,
    ) -> DirectionTargetBuilder:
        params = dict(self.config.parameters)
        rename_output = bool(params.pop("rename_output_to_target_name", False))
        spec = DirectionTargetSpec(**params)
        return DirectionTargetBuilder(
            spec=spec,
            rename_output_to_target_name=rename_output,
        )

    def _build_barrier_target(
        self,
    ) -> BarrierTargetBuilder:
        params = dict(self.config.parameters)
        rename_output = bool(params.pop("rename_output_to_target_name", False))
        include_event_return = bool(params.pop("include_event_return", False))
        include_event_step = bool(params.pop("include_event_step", False))
        include_hit_type = bool(params.pop("include_hit_type", False))

        spec = BarrierTargetSpec(**params)
        return BarrierTargetBuilder(
            spec=spec,
            rename_output_to_target_name=rename_output,
            include_event_return=include_event_return,
            include_event_step=include_event_step,
            include_hit_type=include_hit_type,
        )

    def _get_builder(self) -> Any:
        task = self.config.task

        if task == "forward_returns":
            return self._build_forward_returns()
        if task == "classification":
            return self._build_classification()
        if task == "triple_barrier":
            return self._build_triple_barrier()
        if task == "meta_labels":
            return self._build_meta_labels()
        if task == "returns_target":
            return self._build_returns_target()
        if task == "direction_target":
            return self._build_direction_target()
        if task == "barrier_target":
            return self._build_barrier_target()

        raise PipelineError(
            "Unsupported label pipeline task reached internal dispatch.",
            task=task,
        )

    # ---------------------------------------------------------------------
    # Metadata
    # ---------------------------------------------------------------------

    def _build_result_metadata(
        self,
        *,
        source_type: str,
        source_df: pd.DataFrame,
        output_df: pd.DataFrame,
        builder: Any,
    ) -> dict[str, Any]:
        builder_params = {}
        if hasattr(builder, "parameter_snapshot") and callable(builder.parameter_snapshot):
            builder_params = dict(builder.parameter_snapshot())

        metadata = {
            "pipeline": "label_pipeline",
            "task": self.config.task,
            "source_type": source_type,
            "input": _infer_passthrough_metadata(source_df),
            "output": {
                "row_count": int(len(output_df)),
                "column_count": int(len(output_df.columns)),
                "output_columns": list(output_df.columns),
            },
            "builder_parameters": builder_params,
            "config": self.config.to_dict(),
        }

        extra_metadata = dict(self.config.metadata or {})
        if extra_metadata:
            metadata["user_metadata"] = extra_metadata

        return metadata

    # ---------------------------------------------------------------------
    # Frame conversion
    # ---------------------------------------------------------------------

    def _maybe_build_label_frame(
        self,
        *,
        original_input: MarketDataFrame | FeatureFrame | pd.DataFrame,
        output_df: pd.DataFrame,
        builder: Any,
        result_metadata: dict[str, Any],
    ) -> LabelFrame | None:
        if not self.config.prefer_frame_output:
            return None

        if isinstance(original_input, MarketDataFrame):
            if hasattr(builder, "label_specs") and callable(builder.label_specs):
                return LabelFrame.from_market_data(
                    market_data=original_input,
                    data=output_df,
                    label_specs=builder.label_specs()
                    if not hasattr(builder, "to_label_spec")
                    else (
                        (builder.to_label_spec(),)
                        if not hasattr(builder, "to_label_specs")
                        else builder.to_label_specs()
                    ),
                    generated_by=self.config.generated_by or self.__class__.__name__,
                    label_set_version=self.config.label_set_version,
                    metadata=result_metadata,
                    validate_strict=self.config.validate_strict,
                    require_exact_timestamp_match=True,
                )
            return None

        if isinstance(original_input, FeatureFrame):
            if hasattr(builder, "label_specs") and callable(builder.label_specs):
                return LabelFrame.from_feature_frame(
                    feature_frame=original_input,
                    data=output_df,
                    label_specs=builder.label_specs()
                    if not hasattr(builder, "to_label_spec")
                    else (
                        (builder.to_label_spec(),)
                        if not hasattr(builder, "to_label_specs")
                        else builder.to_label_specs()
                    ),
                    generated_by=self.config.generated_by or self.__class__.__name__,
                    label_set_version=self.config.label_set_version,
                    metadata=result_metadata,
                    validate_strict=self.config.validate_strict,
                    require_exact_timestamp_match=True,
                )
            return None

        return None

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------

    def run(
        self,
        data: MarketDataFrame | FeatureFrame | DataFrameLike,
    ) -> LabelPipelineResult:
        """
        Execute the label pipeline.

        Parameters
        ----------
        data :
            Source dataset as:
            - MarketDataFrame
            - FeatureFrame
            - plain pandas DataFrame

        Returns
        -------
        LabelPipelineResult
        """
        source_df, source_type = _extract_frame_data(data)
        source_df = _validate_timestamped_dataframe(source_df)

        builder = self._get_builder()

        try:
            output_df = builder.transform(source_df)
        except Exception as exc:
            if isinstance(exc, (ValidationError, PipelineError)):
                raise
            raise PipelineError(
                "Label pipeline failed during label generation.",
                task=self.config.task,
                builder=builder.__class__.__name__,
            ) from exc

        output_df = _validate_timestamped_dataframe(output_df)

        if len(output_df) != len(source_df):
            raise PipelineError(
                "Label pipeline output row count does not match input row count.",
                input_rows=len(source_df),
                output_rows=len(output_df),
                task=self.config.task,
            )

        if not output_df[COL_TIMESTAMP].equals(source_df[COL_TIMESTAMP]):
            raise PipelineError(
                "Label pipeline output timestamps are not perfectly aligned with input timestamps.",
                task=self.config.task,
            )

        result_metadata = self._build_result_metadata(
            source_type=source_type,
            source_df=source_df,
            output_df=output_df,
            builder=builder,
        )

        label_frame = self._maybe_build_label_frame(
            original_input=data,
            output_df=output_df,
            builder=builder,
            result_metadata=result_metadata,
        )

        output_columns = tuple(c for c in output_df.columns if c != COL_TIMESTAMP)

        return LabelPipelineResult(
            task=self.config.task,
            data=output_df,
            label_frame=label_frame,
            output_columns=output_columns,
            metadata=result_metadata,
            config=self.config,
        )


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================


def run_label_pipeline(
    data: MarketDataFrame | FeatureFrame | DataFrameLike,
    *,
    task: str,
    parameters: Mapping[str, Any] | None = None,
    validate_strict: bool = True,
    prefer_frame_output: bool = True,
    generated_by: str | None = None,
    label_set_version: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> LabelPipelineResult:
    """
    Convenience function for one-shot label pipeline execution.
    """
    config = LabelPipelineConfig(
        task=task,
        parameters=dict(parameters or {}),
        validate_strict=validate_strict,
        prefer_frame_output=prefer_frame_output,
        generated_by=generated_by,
        label_set_version=label_set_version,
        metadata=metadata,
    )
    pipeline = LabelPipeline(config=config)
    return pipeline.run(data)


__all__ = [
    "LABEL_PIPELINE_TASKS",
    "LabelPipelineConfig",
    "LabelPipelineResult",
    "LabelPipeline",
    "run_label_pipeline",
]