
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from btc_quant_institutional.core.constants import (
    COL_CLOSE,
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
# INTERNAL VALIDATION HELPERS
# ============================================================================


def _validate_horizon(horizon: int) -> int:
    """
    Validate a single strictly positive horizon.
    """
    if not isinstance(horizon, int):
        raise ValidationError(
            "Classification horizon must be an integer.",
            received_type=type(horizon).__name__,
            received_value=horizon,
        )

    if horizon <= 0:
        raise ValidationError(
            "Classification horizon must be strictly positive.",
            horizon=horizon,
        )

    return int(horizon)


def _validate_horizons(horizons: Sequence[int]) -> list[int]:
    """
    Validate and normalize a sequence of unique horizons.
    """
    if not horizons:
        raise ValidationError("At least one classification horizon must be provided.")

    cleaned = [_validate_horizon(h) for h in horizons]

    if len(set(cleaned)) != len(cleaned):
        duplicates = sorted({h for h in cleaned if cleaned.count(h) > 1})
        raise ValidationError(
            "Classification horizons must be unique.",
            duplicate_horizons=duplicates,
        )

    return list(cleaned)


def _normalize_return_type(return_type: str) -> str:
    """
    Normalize and validate return type.
    """
    normalized = str(return_type).strip().lower()
    if normalized not in {"simple", "log"}:
        raise ValidationError(
            "return_type must be either 'simple' or 'log'.",
            return_type=return_type,
        )
    return normalized


def _normalize_scheme(scheme: str) -> str:
    """
    Normalize and validate classification scheme.
    """
    normalized = str(scheme).strip().lower()
    if normalized not in {"binary", "ternary"}:
        raise ValidationError(
            "scheme must be either 'binary' or 'ternary'.",
            scheme=scheme,
        )
    return normalized


def _validate_threshold(threshold: float) -> float:
    """
    Validate classification threshold.

    Threshold is expressed in return space, for example:
    - 0.0 for sign-based classification
    - 0.002 for ~20 bps threshold
    """
    if not isinstance(threshold, (int, float)):
        raise ValidationError(
            "threshold must be numeric.",
            received_type=type(threshold).__name__,
            threshold=threshold,
        )

    threshold = float(threshold)
    if threshold < 0.0:
        raise ValidationError(
            "threshold must be >= 0.",
            threshold=threshold,
        )

    return threshold


def _prepare_input_dataframe(
    data: pd.DataFrame,
    *,
    price_column: str,
) -> pd.DataFrame:
    """
    Defensive input normalization for classification label generation.
    """
    if not isinstance(data, pd.DataFrame):
        raise ValidationError(
            "Classification labels require a pandas DataFrame as input.",
            received_type=type(data).__name__,
        )

    df = safe_copy_df(data)
    if df is None or df.empty:
        raise ValidationError("Classification label input DataFrame must not be empty.")

    if COL_TIMESTAMP not in df.columns and df.index.name == COL_TIMESTAMP:
        df = df.reset_index()

    ensure_columns(df, (COL_TIMESTAMP, price_column))

    df = df.copy()
    df[COL_TIMESTAMP] = pd.to_datetime(df[COL_TIMESTAMP], utc=True, errors="coerce")
    if df[COL_TIMESTAMP].isna().any():
        invalid_count = int(df[COL_TIMESTAMP].isna().sum())
        raise ValidationError(
            "Classification labels received invalid timestamps.",
            invalid_timestamp_count=invalid_count,
        )

    df = df.sort_values(COL_TIMESTAMP, kind="mergesort").reset_index(drop=True)

    if df[COL_TIMESTAMP].duplicated().any():
        duplicate_count = int(df[COL_TIMESTAMP].duplicated().sum())
        raise ValidationError(
            "Classification labels require unique timestamps.",
            duplicate_timestamp_count=duplicate_count,
        )

    df[price_column] = pd.to_numeric(df[price_column], errors="coerce")
    if df[price_column].isna().any():
        invalid_count = int(df[price_column].isna().sum())
        raise ValidationError(
            "Classification labels received non-numeric price values.",
            price_column=price_column,
            invalid_price_count=invalid_count,
        )

    if (df[price_column] <= 0).any():
        invalid_count = int((df[price_column] <= 0).sum())
        raise ValidationError(
            "Classification labels require strictly positive prices.",
            price_column=price_column,
            invalid_non_positive_count=invalid_count,
        )

    return df


# ============================================================================
# RETURN COMPUTATION
# ============================================================================


def _compute_simple_forward_return(price: pd.Series, horizon: int) -> pd.Series:
    """
    Arithmetic forward return:
        close[t+h] / close[t] - 1
    """
    future_price = price.shift(-horizon)
    return (future_price / price) - 1.0


def _compute_log_forward_return(price: pd.Series, horizon: int) -> pd.Series:
    """
    Log forward return:
        log(close[t+h] / close[t])
    """
    future_price = price.shift(-horizon)
    return np.log(future_price) - np.log(price)


def _compute_forward_return(
    price: pd.Series,
    *,
    horizon: int,
    return_type: str,
) -> pd.Series:
    """
    Dispatch return computation.
    """
    if return_type == "simple":
        return _compute_simple_forward_return(price, horizon)
    return _compute_log_forward_return(price, horizon)


# ============================================================================
# CLASSIFICATION
# ============================================================================


def _classify_binary(forward_return: pd.Series, threshold: float) -> pd.Series:
    """
    Binary positive-event classification.

    Semantics
    ---------
    1 if forward_return > threshold
    0 otherwise

    This is intentionally asymmetric and is suitable for:
    - "will the future return be positive enough?" tasks
    - event filtering
    - meta-label style precursor tasks

    Tail rows where forward return is unavailable remain NaN.
    """
    result = pd.Series(np.nan, index=forward_return.index, dtype="float64")
    valid = forward_return.notna()
    result.loc[valid] = (forward_return.loc[valid] > threshold).astype(float)
    return result


def _classify_ternary(forward_return: pd.Series, threshold: float) -> pd.Series:
    """
    Ternary directional classification.

    Semantics
    ---------
    +1 if forward_return >  threshold
     0 if abs(forward_return) <= threshold
    -1 if forward_return < -threshold

    Tail rows where forward return is unavailable remain NaN.
    """
    result = pd.Series(np.nan, index=forward_return.index, dtype="float64")
    valid = forward_return.notna()

    result.loc[valid & (forward_return > threshold)] = 1.0
    result.loc[valid & (forward_return < -threshold)] = -1.0
    result.loc[valid & (forward_return >= -threshold) & (forward_return <= threshold)] = 0.0
    return result


# ============================================================================
# NAMING
# ============================================================================


@dataclass(frozen=True)
class ClassificationNaming:
    """
    Canonical column naming helpers for classification labels.
    """

    @staticmethod
    def binary(horizon: int) -> str:
        return f"label_cls_up_{int(horizon)}"

    @staticmethod
    def ternary(horizon: int) -> str:
        return f"label_cls_dir_{int(horizon)}"


# ============================================================================
# MAIN BUILDER
# ============================================================================


@dataclass
class ReturnClassificationLabelBuilder:
    """
    Build classification labels from forward returns.

    Parameters
    ----------
    horizons :
        Forecast horizons in bars.
    scheme :
        Either:
        - "binary": 0 / 1
        - "ternary": -1 / 0 / +1
    threshold :
        Threshold in return space.
        Examples:
        - 0.0   -> pure sign labeling
        - 0.002 -> require roughly +20 bps / -20 bps move
    return_type :
        "simple" or "log" forward returns.
    price_column :
        Source price column.
    prediction_timestamp_lag :
        Structural lag metadata between label timestamp and first tradable
        prediction point. This does not shift timestamps here; it documents
        downstream timing assumptions.
    """

    horizons: Sequence[int]
    scheme: str = "ternary"
    threshold: float = 0.0
    return_type: str = "simple"
    price_column: str = COL_CLOSE
    prediction_timestamp_lag: int = 0

    def __post_init__(self) -> None:
        self.horizons = tuple(_validate_horizons(self.horizons))
        self.scheme = _normalize_scheme(self.scheme)
        self.threshold = _validate_threshold(self.threshold)
        self.return_type = _normalize_return_type(self.return_type)

        self.price_column = str(self.price_column).strip()
        if not self.price_column:
            raise ValidationError("price_column must be a non-empty string.")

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
    def output_columns(self) -> tuple[str, ...]:
        """
        Return canonical output column names in horizon order.
        """
        if self.scheme == "binary":
            return tuple(ClassificationNaming.binary(h) for h in self.horizons)
        return tuple(ClassificationNaming.ternary(h) for h in self.horizons)

    def parameter_snapshot(self) -> ConfigDict:
        """
        Lightweight config snapshot for experiment metadata.
        """
        return {
            "horizons": list(self.horizons),
            "scheme": self.scheme,
            "threshold": self.threshold,
            "return_type": self.return_type,
            "price_column": self.price_column,
            "prediction_timestamp_lag": self.prediction_timestamp_lag,
        }

    def label_specs(self) -> tuple[LabelSpec, ...]:
        """
        Build LabelSpec objects for all generated label columns.
        """
        specs: list[LabelSpec] = []

        for horizon in self.horizons:
            if self.scheme == "binary":
                name = ClassificationNaming.binary(horizon)
                classes = (0, 1)
                description = (
                    f"Binary classification over {horizon} bar(s): "
                    f"1 if {self.return_type} forward return from '{self.price_column}' "
                    f"is > {self.threshold}, else 0."
                )
            else:
                name = ClassificationNaming.ternary(horizon)
                classes = (-1, 0, 1)
                description = (
                    f"Ternary directional classification over {horizon} bar(s): "
                    f"-1 / 0 / +1 based on {self.return_type} forward return from "
                    f"'{self.price_column}' with threshold {self.threshold}."
                )

            specs.append(
                LabelSpec(
                    name=name,
                    label_type=LabelType.CLASSIFICATION,
                    description=description,
                    horizon_bars=horizon,
                    prediction_timestamp_lag=self.prediction_timestamp_lag,
                    nullable=True,
                    dtype="float64",
                    classes=classes,
                    metadata={
                        "builder": self.__class__.__name__,
                        "scheme": self.scheme,
                        "threshold": self.threshold,
                        "return_type": self.return_type,
                        "price_column": self.price_column,
                    },
                )
            )

        return tuple(specs)

    def transform(self, data: DataFrameLike) -> pd.DataFrame:
        """
        Compute classification labels as a plain pandas DataFrame.

        Output structure
        ----------------
        - timestamp
        - one classification column per horizon
        - optional passthrough metadata columns when available:
          symbol, timeframe, exchange
        """
        df = _prepare_input_dataframe(data, price_column=self.price_column)
        price = df[self.price_column].astype(float)

        out = pd.DataFrame({COL_TIMESTAMP: df[COL_TIMESTAMP]})

        try:
            for horizon in self.horizons:
                forward_return = _compute_forward_return(
                    price,
                    horizon=horizon,
                    return_type=self.return_type,
                )

                if self.scheme == "binary":
                    col_name = ClassificationNaming.binary(horizon)
                    classified = _classify_binary(forward_return, self.threshold)
                else:
                    col_name = ClassificationNaming.ternary(horizon)
                    classified = _classify_ternary(forward_return, self.threshold)

                out[col_name] = classified.astype(float)

        except Exception as exc:
            raise LabelComputationError(
                "Failed to compute classification labels.",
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

    def fit(self, data: DataFrameLike) -> "ReturnClassificationLabelBuilder":
        """
        Stateless compatibility method for pipeline-style APIs.
        """
        _prepare_input_dataframe(data, price_column=self.price_column)
        return self

    def fit_transform(self, data: DataFrameLike) -> pd.DataFrame:
        """
        Stateless fit-transform convenience method.
        """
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
        Compute labels from a MarketDataFrame and wrap them into LabelFrame.
        """
        labels_df = self.transform(market_data.data)

        metadata_payload = {
            "label_family": "classification",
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
        price_column: str | None = None,
        generated_by: str | None = None,
        label_set_version: str | None = None,
        metadata: dict[str, object] | None = None,
        validate_strict: bool = True,
    ) -> LabelFrame:
        """
        Compute labels from a FeatureFrame.

        This requires that the selected price column is present inside the
        feature frame data. For most MVP workflows, MarketDataFrame remains the
        clearest source of truth for target generation.
        """
        selected_price_column = price_column or self.price_column
        if selected_price_column != self.price_column:
            builder = ReturnClassificationLabelBuilder(
                horizons=self.horizons,
                scheme=self.scheme,
                threshold=self.threshold,
                return_type=self.return_type,
                price_column=selected_price_column,
                prediction_timestamp_lag=self.prediction_timestamp_lag,
            )
        else:
            builder = self

        labels_df = builder.transform(feature_frame.data)

        metadata_payload = {
            "label_family": "classification",
            "parameters": builder.parameter_snapshot(),
        }
        if metadata:
            metadata_payload.update(metadata)

        return LabelFrame.from_feature_frame(
            feature_frame=feature_frame,
            data=labels_df,
            label_specs=builder.label_specs(),
            generated_by=generated_by or builder.__class__.__name__,
            label_set_version=label_set_version,
            metadata=metadata_payload,
            validate_strict=validate_strict,
            require_exact_timestamp_match=True,
        )


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================


def build_classification_labels(
    data: DataFrameLike,
    *,
    horizons: Sequence[int] | int = (1,),
    scheme: str = "ternary",
    threshold: float = 0.0,
    return_type: str = "simple",
    price_column: str = COL_CLOSE,
    prediction_timestamp_lag: int = 0,
) -> pd.DataFrame:
    """
    Convenience function returning a plain classification label DataFrame.
    """
    normalized_horizons: Iterable[int]
    if isinstance(horizons, int):
        normalized_horizons = (horizons,)
    else:
        normalized_horizons = tuple(horizons)

    builder = ReturnClassificationLabelBuilder(
        horizons=tuple(normalized_horizons),
        scheme=scheme,
        threshold=threshold,
        return_type=return_type,
        price_column=price_column,
        prediction_timestamp_lag=prediction_timestamp_lag,
    )
    return builder.transform(data)


def build_classification_label_frame(
    market_data: MarketDataFrame,
    *,
    horizons: Sequence[int] | int = (1,),
    scheme: str = "ternary",
    threshold: float = 0.0,
    return_type: str = "simple",
    price_column: str = COL_CLOSE,
    prediction_timestamp_lag: int = 0,
    generated_by: str | None = None,
    label_set_version: str | None = None,
    metadata: dict[str, object] | None = None,
    validate_strict: bool = True,
) -> LabelFrame:
    """
    Convenience function returning a validated LabelFrame from MarketDataFrame.
    """
    normalized_horizons: Iterable[int]
    if isinstance(horizons, int):
        normalized_horizons = (horizons,)
    else:
        normalized_horizons = tuple(horizons)

    builder = ReturnClassificationLabelBuilder(
        horizons=tuple(normalized_horizons),
        scheme=scheme,
        threshold=threshold,
        return_type=return_type,
        price_column=price_column,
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
    "ClassificationNaming",
    "ReturnClassificationLabelBuilder",
    "build_classification_labels",
    "build_classification_label_frame",
]