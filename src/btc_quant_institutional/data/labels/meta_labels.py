
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from btc_quant_institutional.core.constants import (
    COL_EXCHANGE,
    COL_SYMBOL,
    COL_TIMEFRAME,
    COL_TIMESTAMP,
)
from btc_quant_institutional.core.enums import LabelType
from btc_quant_institutional.core.exceptions import LabelComputationError, ValidationError
from btc_quant_institutional.core.types import ConfigDict, DataFrameLike
from btc_quant_institutional.core.utils import ensure_columns, safe_copy_df
from btc_quant_institutional.domain.features import FeatureFrame
from btc_quant_institutional.domain.labels import LabelFrame, LabelSpec
from btc_quant_institutional.domain.market_data import MarketDataFrame


# ============================================================================
# VALIDATION / NORMALIZATION HELPERS
# ============================================================================


def _normalize_meta_label_mode(mode: str) -> str:
    """
    Normalize meta-label construction mode.

    Supported modes
    ---------------
    side_return :
        Use aligned realized return:
            aligned_return = primary_side * realized_return

        Then:
            meta = 1 if aligned_return > threshold else 0

        This supports both long and short primary signals.

    long_only_return :
        Use realized return directly, but only for positive primary entries.
        Useful when the primary layer is long/flat only.

    event_label :
        Use an existing discrete outcome column instead of a return column.
        Typical example:
        - triple-barrier ternary label in {-1, 0, +1}
        - primary signal in {-1, 0, +1}

        Then:
            meta = 1 if event outcome agrees with the active primary side
            meta = 0 otherwise
    """
    normalized = str(mode).strip().lower()
    if normalized not in {"side_return", "long_only_return", "event_label"}:
        raise ValidationError(
            "mode must be one of {'side_return', 'long_only_return', 'event_label'}.",
            mode=mode,
        )
    return normalized


def _normalize_inactive_policy(policy: str) -> str:
    """
    Normalize handling of rows where the primary signal is inactive / flat.
    """
    normalized = str(policy).strip().lower()
    if normalized not in {"nan", "zero"}:
        raise ValidationError(
            "inactive_policy must be either 'nan' or 'zero'.",
            inactive_policy=policy,
        )
    return normalized


def _validate_threshold(value: float) -> float:
    """
    Validate meta-label threshold.

    For return-based modes, this is expressed in realized return space.
    """
    if not isinstance(value, (int, float)):
        raise ValidationError(
            "threshold must be numeric.",
            received_type=type(value).__name__,
            threshold=value,
        )
    return float(value)


def _prepare_input_dataframe(
    data: pd.DataFrame,
    *,
    primary_signal_column: str,
    outcome_column: str,
) -> pd.DataFrame:
    """
    Defensive normalization for meta-label construction.
    """
    if not isinstance(data, pd.DataFrame):
        raise ValidationError(
            "Meta-labels require a pandas DataFrame as input.",
            received_type=type(data).__name__,
        )

    df = safe_copy_df(data)
    if df is None or df.empty:
        raise ValidationError("Meta-label input DataFrame must not be empty.")

    if COL_TIMESTAMP not in df.columns and df.index.name == COL_TIMESTAMP:
        df = df.reset_index()

    ensure_columns(df, (COL_TIMESTAMP, primary_signal_column, outcome_column))

    df = df.copy()
    df[COL_TIMESTAMP] = pd.to_datetime(df[COL_TIMESTAMP], utc=True, errors="coerce")
    if df[COL_TIMESTAMP].isna().any():
        invalid_count = int(df[COL_TIMESTAMP].isna().sum())
        raise ValidationError(
            "Meta-labels received invalid timestamps.",
            invalid_timestamp_count=invalid_count,
        )

    df = df.sort_values(COL_TIMESTAMP, kind="mergesort").reset_index(drop=True)

    if df[COL_TIMESTAMP].duplicated().any():
        duplicate_count = int(df[COL_TIMESTAMP].duplicated().sum())
        raise ValidationError(
            "Meta-labels require unique timestamps.",
            duplicate_timestamp_count=duplicate_count,
        )

    original_primary = df[primary_signal_column].copy()
    converted_primary = pd.to_numeric(original_primary, errors="coerce")

    invalid_mask = original_primary.notna() & converted_primary.isna()
    if invalid_mask.any():
        invalid_count = int(invalid_mask.sum())
        raise ValidationError(
            "Meta-labels received non-numeric primary signal values.",
            primary_signal_column=primary_signal_column,
            invalid_primary_signal_count=invalid_count,
        )

    df[primary_signal_column] = converted_primary
    df[outcome_column] = pd.to_numeric(df[outcome_column], errors="coerce")

    # outcome_column is allowed to contain NaN structurally (tail / event gaps),
    # so only check that conversion succeeded for non-null original values.
    return df


def _validate_primary_signal_values(signal: pd.Series) -> None:
    """
    Validate that primary signal values contain at least one usable observation.
    """
    finite = signal.dropna()
    if finite.empty:
        raise ValidationError("Primary signal column contains no valid values.")


# ============================================================================
# META-LABEL LOGIC
# ============================================================================


def _inactive_fill_value(inactive_policy: str) -> float:
    if inactive_policy == "zero":
        return 0.0
    return np.nan


def _build_side_return_meta_label(
    primary_signal: pd.Series,
    realized_return: pd.Series,
    *,
    threshold: float,
    inactive_policy: str,
) -> tuple[pd.Series, pd.Series]:
    """
    Build side-aware meta labels.

    Rules
    -----
    - inactive signal (sign == 0):
        -> NaN or 0 depending on inactive_policy
    - active signal with known realized return:
        -> 1 if side-adjusted return > threshold else 0
    - active signal with unknown realized return:
        -> NaN

    This distinction is important to avoid treating unavailable future outcomes
    as losing trades.
    """
    signal = pd.to_numeric(primary_signal, errors="coerce").astype(float)
    realized = pd.to_numeric(realized_return, errors="coerce").astype(float)

    sign = np.sign(signal)
    inactive_mask = sign == 0.0
    active_mask = ~inactive_mask

    aligned_return = sign * realized

    meta = pd.Series(np.nan, index=primary_signal.index, dtype="float64")

    if inactive_policy == "zero":
        meta.loc[inactive_mask] = 0.0
    elif inactive_policy == "nan":
        meta.loc[inactive_mask] = np.nan
    else:
        raise ValidationError(
            "Unsupported inactive policy for meta labels.",
            inactive_policy=inactive_policy,
        )

    evaluable_active_mask = active_mask & aligned_return.notna()
    meta.loc[evaluable_active_mask] = (
        aligned_return.loc[evaluable_active_mask] > threshold
    ).astype(float)

    return meta.astype(float), aligned_return.astype(float)


def _build_long_only_return_meta_label(
    primary_signal: pd.Series,
    realized_return: pd.Series,
    *,
    threshold: float,
    inactive_policy: str,
) -> tuple[pd.Series, pd.Series]:
    """
    Build meta labels for long-only primary entries.

    Active rows are rows where primary_signal > 0.
    Meta label:
        1 if realized_return > threshold else 0
    """
    active = primary_signal.astype(float) > 0.0
    aligned_return = realized_return.astype(float)

    meta = pd.Series(
        _inactive_fill_value(inactive_policy),
        index=primary_signal.index,
        dtype="float64",
    )

    valid_active = active & aligned_return.notna()
    meta.loc[valid_active] = (aligned_return.loc[valid_active] > threshold).astype(float)

    return meta, aligned_return.astype(float)


def _build_event_label_meta_label(
    primary_signal: pd.Series,
    event_label: pd.Series,
    *,
    inactive_policy: str,
) -> tuple[pd.Series, pd.Series]:
    """
    Build meta labels from a discrete event outcome column.

    Expected semantics
    ------------------
    primary_signal :
        numeric directional signal, where sign(primary_signal) gives desired side
    event_label :
        discrete future outcome, typically in {-1, 0, +1}

    Active rows:
        meta = 1 if sign(primary_signal) agrees with event_label
        meta = 0 otherwise

    Neutral future outcome (event_label == 0):
        treated as negative for the meta model, i.e. meta = 0
    """
    sign = np.sign(primary_signal.astype(float))
    active = sign != 0.0
    event = event_label.astype(float)

    aligned_score = sign * event

    meta = pd.Series(
        _inactive_fill_value(inactive_policy),
        index=primary_signal.index,
        dtype="float64",
    )

    valid_active = active & event.notna()
    meta.loc[valid_active] = (aligned_score.loc[valid_active] > 0.0).astype(float)

    return meta, aligned_score.astype(float)


# ============================================================================
# NAMING
# ============================================================================


@dataclass(frozen=True)
class MetaLabelNaming:
    """
    Canonical naming helpers for meta-label outputs.
    """

    @staticmethod
    def label(suffix: str | None = None) -> str:
        base = "label_meta"
        if suffix:
            return f"{base}_{suffix}"
        return base

    @staticmethod
    def aligned_outcome(suffix: str | None = None) -> str:
        base = "label_meta_aligned_outcome"
        if suffix:
            return f"{base}_{suffix}"
        return base

    @staticmethod
    def active(suffix: str | None = None) -> str:
        base = "label_meta_active"
        if suffix:
            return f"{base}_{suffix}"
        return base


# ============================================================================
# MAIN BUILDER
# ============================================================================


@dataclass
class MetaLabelBuilder:
    """
    Build binary meta labels from a primary signal and a future outcome.

    Parameters
    ----------
    primary_signal_column :
        Column available at timestamp t representing the primary model intent.
        Numeric values are interpreted by sign:
        - positive -> long intent
        - negative -> short intent
        - zero     -> inactive / flat
    outcome_column :
        Future outcome column used to evaluate whether the primary trade would
        have been worth taking.
        Depending on `mode`, this can be:
        - realized future return / event return
        - existing discrete event label
    mode :
        Meta-labeling construction mode:
        - "side_return"
        - "long_only_return"
        - "event_label"
    threshold :
        For return-based modes, profitability threshold.
    inactive_policy :
        Handling of rows with no active primary trade:
        - "nan": recommended default
        - "zero": encode inactive rows as negative meta labels
    output_suffix :
        Optional suffix added to generated output column names.
    include_aligned_outcome :
        Whether to output the aligned outcome helper column.
    include_active_mask :
        Whether to output an activity indicator column.
    prediction_timestamp_lag :
        Metadata only. Makes downstream timing assumptions explicit.
    """

    primary_signal_column: str
    outcome_column: str
    mode: str = "side_return"
    threshold: float = 0.0
    inactive_policy: str = "nan"
    output_suffix: str | None = None
    include_aligned_outcome: bool = True
    include_active_mask: bool = True
    prediction_timestamp_lag: int = 0

    def __post_init__(self) -> None:
        self.primary_signal_column = str(self.primary_signal_column).strip()
        self.outcome_column = str(self.outcome_column).strip()

        if not self.primary_signal_column:
            raise ValidationError("primary_signal_column must be a non-empty string.")
        if not self.outcome_column:
            raise ValidationError("outcome_column must be a non-empty string.")

        self.mode = _normalize_meta_label_mode(self.mode)
        self.threshold = _validate_threshold(self.threshold)
        self.inactive_policy = _normalize_inactive_policy(self.inactive_policy)

        if self.output_suffix is not None:
            suffix = str(self.output_suffix).strip()
            self.output_suffix = suffix or None

        for attr_name in ("include_aligned_outcome", "include_active_mask"):
            attr_value = getattr(self, attr_name)
            if not isinstance(attr_value, bool):
                raise ValidationError(
                    f"{attr_name} must be a boolean.",
                    attribute=attr_name,
                    received_type=type(attr_value).__name__,
                )

        if not isinstance(self.prediction_timestamp_lag, int):
            raise ValidationError(
                "prediction_timestamp_lag must be an integer.",
                received_type=type(self.prediction_timestamp_lag).__name__,
            )

        if self.prediction_timestamp_lag < 0:
            raise ValidationError(
                "prediction_timestamp_lag must be >= 0.",
                prediction_timestamp_lag=self.prediction_timestamp_lag,
            )

    @property
    def label_column(self) -> str:
        return MetaLabelNaming.label(self.output_suffix)

    @property
    def aligned_outcome_column(self) -> str:
        return MetaLabelNaming.aligned_outcome(self.output_suffix)

    @property
    def active_column(self) -> str:
        return MetaLabelNaming.active(self.output_suffix)

    @property
    def output_columns(self) -> tuple[str, ...]:
        columns = [self.label_column]
        if self.include_aligned_outcome:
            columns.append(self.aligned_outcome_column)
        if self.include_active_mask:
            columns.append(self.active_column)
        return tuple(columns)

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "primary_signal_column": self.primary_signal_column,
            "outcome_column": self.outcome_column,
            "mode": self.mode,
            "threshold": self.threshold,
            "inactive_policy": self.inactive_policy,
            "output_suffix": self.output_suffix,
            "include_aligned_outcome": self.include_aligned_outcome,
            "include_active_mask": self.include_active_mask,
            "prediction_timestamp_lag": self.prediction_timestamp_lag,
        }

    def label_specs(self) -> tuple[LabelSpec, ...]:
        specs: list[LabelSpec] = [
            LabelSpec(
                name=self.label_column,
                label_type=LabelType.META_LABEL,
                description=(
                    f"Binary meta label built from primary signal "
                    f"'{self.primary_signal_column}' and future outcome "
                    f"'{self.outcome_column}' using mode='{self.mode}'."
                ),
                horizon_bars=1,
                prediction_timestamp_lag=self.prediction_timestamp_lag,
                nullable=self.inactive_policy == "nan",
                dtype="float64",
                classes=(0, 1),
                metadata={
                    "builder": self.__class__.__name__,
                    "mode": self.mode,
                    "threshold": self.threshold,
                    "inactive_policy": self.inactive_policy,
                    "primary_signal_column": self.primary_signal_column,
                    "outcome_column": self.outcome_column,
                },
            )
        ]

        if self.include_aligned_outcome:
            specs.append(
                LabelSpec(
                    name=self.aligned_outcome_column,
                    label_type=LabelType.META_LABEL,
                    description="Auxiliary aligned outcome used to construct the meta label.",
                    horizon_bars=1,
                    prediction_timestamp_lag=self.prediction_timestamp_lag,
                    nullable=True,
                    dtype="float64",
                    metadata={"auxiliary": True, "role": "aligned_outcome"},
                )
            )

        if self.include_active_mask:
            specs.append(
                LabelSpec(
                    name=self.active_column,
                    label_type=LabelType.META_LABEL,
                    description="Auxiliary indicator of whether the primary trade was active.",
                    horizon_bars=1,
                    prediction_timestamp_lag=self.prediction_timestamp_lag,
                    nullable=False,
                    dtype="float64",
                    classes=(0, 1),
                    metadata={"auxiliary": True, "role": "active_mask"},
                )
            )

        return tuple(specs)

    def transform(self, data: DataFrameLike) -> pd.DataFrame:
        """
        Compute meta labels as a plain pandas DataFrame.

        Output columns
        --------------
        - timestamp
        - meta label column
        - optional aligned outcome helper column
        - optional active mask column
        - optional passthrough metadata columns when available:
          symbol, timeframe, exchange
        """
        df = _prepare_input_dataframe(
            data,
            primary_signal_column=self.primary_signal_column,
            outcome_column=self.outcome_column,
        )

        primary_signal = df[self.primary_signal_column].astype(float)
        outcome = df[self.outcome_column].astype(float)

        _validate_primary_signal_values(primary_signal)

        out = pd.DataFrame({COL_TIMESTAMP: df[COL_TIMESTAMP]})

        try:
            if self.mode == "side_return":
                meta, aligned_outcome = _build_side_return_meta_label(
                    primary_signal,
                    outcome,
                    threshold=self.threshold,
                    inactive_policy=self.inactive_policy,
                )
            elif self.mode == "long_only_return":
                meta, aligned_outcome = _build_long_only_return_meta_label(
                    primary_signal,
                    outcome,
                    threshold=self.threshold,
                    inactive_policy=self.inactive_policy,
                )
            else:
                meta, aligned_outcome = _build_event_label_meta_label(
                    primary_signal,
                    outcome,
                    inactive_policy=self.inactive_policy,
                )

            active_mask = (np.sign(primary_signal) != 0.0).astype(float)

            out[self.label_column] = meta.astype(float)

            if self.include_aligned_outcome:
                out[self.aligned_outcome_column] = aligned_outcome.astype(float)

            if self.include_active_mask:
                out[self.active_column] = active_mask.astype(float)

        except Exception as exc:
            raise LabelComputationError(
                "Failed to compute meta labels.",
                builder=self.__class__.__name__,
                parameters=self.parameter_snapshot(),
            ) from exc

        for column in (COL_SYMBOL, COL_TIMEFRAME, COL_EXCHANGE):
            if column in df.columns:
                out[column] = df[column]

        ordered_columns = [
            COL_TIMESTAMP,
            *self.output_columns,
            *[c for c in (COL_SYMBOL, COL_TIMEFRAME, COL_EXCHANGE) if c in out.columns],
        ]
        return out[ordered_columns]

    def fit(self, data: DataFrameLike) -> "MetaLabelBuilder":
        """
        Stateless compatibility method for pipeline-style APIs.
        """
        _prepare_input_dataframe(
            data,
            primary_signal_column=self.primary_signal_column,
            outcome_column=self.outcome_column,
        )
        return self

    def fit_transform(self, data: DataFrameLike) -> pd.DataFrame:
        self.fit(data)
        return self.transform(data)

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
        Compute meta labels from a MarketDataFrame and wrap them into LabelFrame.
        """
        labels_df = self.transform(market_data.data)

        metadata_payload = {
            "label_family": "meta_labels",
            "parameters": self.parameter_snapshot(),
        }
        if metadata:
            metadata_payload.update(metadata)

        return LabelFrame.from_market_data(
            market_data=market_data,
            data=labels_df,
            label_specs=self.label_specs(),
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
        Compute meta labels from a FeatureFrame and wrap them into LabelFrame.
        """
        labels_df = self.transform(feature_frame.data)

        metadata_payload = {
            "label_family": "meta_labels",
            "parameters": self.parameter_snapshot(),
        }
        if metadata:
            metadata_payload.update(metadata)

        return LabelFrame.from_feature_frame(
            feature_frame=feature_frame,
            data=labels_df,
            label_specs=self.label_specs(),
            generated_by=generated_by or self.__class__.__name__,
            label_set_version=label_set_version,
            metadata=metadata_payload,
            validate_strict=validate_strict,
            require_exact_timestamp_match=True,
        )


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================


def build_meta_labels(
    data: DataFrameLike,
    *,
    primary_signal_column: str,
    outcome_column: str,
    mode: str = "side_return",
    threshold: float = 0.0,
    inactive_policy: str = "nan",
    output_suffix: str | None = None,
    include_aligned_outcome: bool = True,
    include_active_mask: bool = True,
    prediction_timestamp_lag: int = 0,
) -> pd.DataFrame:
    """
    Convenience function returning a plain meta-label DataFrame.
    """
    builder = MetaLabelBuilder(
        primary_signal_column=primary_signal_column,
        outcome_column=outcome_column,
        mode=mode,
        threshold=threshold,
        inactive_policy=inactive_policy,
        output_suffix=output_suffix,
        include_aligned_outcome=include_aligned_outcome,
        include_active_mask=include_active_mask,
        prediction_timestamp_lag=prediction_timestamp_lag,
    )
    return builder.transform(data)


def build_meta_label_frame(
    market_data: MarketDataFrame,
    *,
    primary_signal_column: str,
    outcome_column: str,
    mode: str = "side_return",
    threshold: float = 0.0,
    inactive_policy: str = "nan",
    output_suffix: str | None = None,
    include_aligned_outcome: bool = True,
    include_active_mask: bool = True,
    prediction_timestamp_lag: int = 0,
    generated_by: str | None = None,
    label_set_version: str | None = None,
    metadata: dict[str, object] | None = None,
    validate_strict: bool = True,
) -> LabelFrame:
    """
    Convenience function returning a validated LabelFrame from MarketDataFrame.
    """
    builder = MetaLabelBuilder(
        primary_signal_column=primary_signal_column,
        outcome_column=outcome_column,
        mode=mode,
        threshold=threshold,
        inactive_policy=inactive_policy,
        output_suffix=output_suffix,
        include_aligned_outcome=include_aligned_outcome,
        include_active_mask=include_active_mask,
        prediction_timestamp_lag=prediction_timestamp_lag,
    )
    return builder.to_label_frame_from_market_data(
        market_data=market_data,
        generated_by=generated_by,
        label_set_version=label_set_version,
        metadata=metadata,
        validate_strict=validate_strict,
    )


__all__ = [
    "MetaLabelNaming",
    "MetaLabelBuilder",
    "build_meta_labels",
    "build_meta_label_frame",
]