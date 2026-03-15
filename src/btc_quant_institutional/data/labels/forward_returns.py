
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
# INTERNAL HELPERS
# ============================================================================


def _validate_horizon(horizon: int) -> int:
    """
    Validate that a forecast horizon is a strictly positive integer.
    """
    if not isinstance(horizon, int):
        raise ValidationError(
            "Forward-return horizon must be an integer.",
            received_type=type(horizon).__name__,
            received_value=horizon,
        )

    if horizon <= 0:
        raise ValidationError(
            "Forward-return horizon must be strictly positive.",
            horizon=horizon,
        )

    return int(horizon)


def _validate_horizons(horizons: Sequence[int]) -> list[int]:
    """
    Validate and normalize a sequence of horizons.
    """
    if not horizons:
        raise ValidationError("At least one forward-return horizon must be provided.")

    cleaned = [_validate_horizon(h) for h in horizons]

    if len(set(cleaned)) != len(cleaned):
        duplicates = sorted({h for h in cleaned if cleaned.count(h) > 1})
        raise ValidationError(
            "Forward-return horizons must be unique.",
            duplicate_horizons=duplicates,
        )

    return list(cleaned)


def _normalize_return_type(return_type: str) -> str:
    """
    Normalize and validate the forward return type.
    """
    normalized = str(return_type).strip().lower()
    if normalized not in {"simple", "log"}:
        raise ValidationError(
            "return_type must be either 'simple' or 'log'.",
            return_type=return_type,
        )
    return normalized


def _prepare_input_dataframe(
    data: pd.DataFrame,
    *,
    price_column: str,
) -> pd.DataFrame:
    """
    Defensive normalization of the input dataframe.

    Requirements
    ------------
    - pandas DataFrame
    - non-empty
    - must contain timestamp + selected price column
    - timestamps are sorted chronologically
    """
    if not isinstance(data, pd.DataFrame):
        raise ValidationError(
            "Forward-return labels require a pandas DataFrame as input.",
            received_type=type(data).__name__,
        )

    df = safe_copy_df(data)
    if df is None or df.empty:
        raise ValidationError("Forward-return label input DataFrame must not be empty.")

    if COL_TIMESTAMP not in df.columns and df.index.name == COL_TIMESTAMP:
        df = df.reset_index()

    ensure_columns(df, (COL_TIMESTAMP, price_column))

    df = df.copy()
    df[COL_TIMESTAMP] = pd.to_datetime(df[COL_TIMESTAMP], utc=True, errors="coerce")
    if df[COL_TIMESTAMP].isna().any():
        invalid_count = int(df[COL_TIMESTAMP].isna().sum())
        raise ValidationError(
            "Forward-return labels received invalid timestamps.",
            invalid_timestamp_count=invalid_count,
        )

    df = df.sort_values(COL_TIMESTAMP, kind="mergesort").reset_index(drop=True)

    if df[COL_TIMESTAMP].duplicated().any():
        duplicate_count = int(df[COL_TIMESTAMP].duplicated().sum())
        raise ValidationError(
            "Forward-return labels require unique timestamps.",
            duplicate_timestamp_count=duplicate_count,
        )

    df[price_column] = pd.to_numeric(df[price_column], errors="coerce")
    if df[price_column].isna().any():
        invalid_count = int(df[price_column].isna().sum())
        raise ValidationError(
            "Forward-return labels received non-numeric price values.",
            price_column=price_column,
            invalid_price_count=invalid_count,
        )

    if (df[price_column] <= 0).any():
        invalid_count = int((df[price_column] <= 0).sum())
        raise ValidationError(
            "Forward-return labels require strictly positive prices.",
            price_column=price_column,
            invalid_non_positive_count=invalid_count,
        )

    return df


def _compute_simple_forward_return(price: pd.Series, horizon: int) -> pd.Series:
    """
    Compute arithmetic forward return over `horizon` bars.

    For timestamp t:
        close[t+h] / close[t] - 1
    """
    future_price = price.shift(-horizon)
    return (future_price / price) - 1.0


def _compute_log_forward_return(price: pd.Series, horizon: int) -> pd.Series:
    """
    Compute log forward return over `horizon` bars.

    For timestamp t:
        log(close[t+h] / close[t])
    """
    future_price = price.shift(-horizon)
    return np.log(future_price) - np.log(price)


# ============================================================================
# NAMING
# ============================================================================


@dataclass(frozen=True)
class ForwardReturnNaming:
    """
    Canonical naming helpers for forward-return labels.
    """

    @staticmethod
    def simple(horizon: int) -> str:
        return f"label_fwd_ret_{int(horizon)}"

    @staticmethod
    def log(horizon: int) -> str:
        return f"label_fwd_log_ret_{int(horizon)}"


# ============================================================================
# MAIN BUILDER
# ============================================================================


@dataclass
class ForwardReturnLabelBuilder:
    """
    Builder for forward-return regression labels.

    Parameters
    ----------
    horizons :
        Forecast horizons in bars.
    return_type :
        "simple" or "log".
    price_column :
        Source price column, usually "close".
    prediction_timestamp_lag :
        Structural lag metadata between the timestamp of the label and the first
        tradable decision point. For most next-step research pipelines this
        should remain 0 at the label-construction layer and be handled later in
        the strategy/backtest pipeline.
    clip :
        Optional symmetric clipping threshold applied to the label values after
        computation. Useful only as a defensive research option, not as a
        default institutional assumption.
    """

    horizons: Sequence[int]
    return_type: str = "simple"
    price_column: str = COL_CLOSE
    prediction_timestamp_lag: int = 0
    clip: float | None = None

    def __post_init__(self) -> None:
        self.horizons = tuple(_validate_horizons(self.horizons))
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

        if self.clip is not None:
            if not isinstance(self.clip, (int, float)):
                raise ValidationError(
                    "clip must be numeric when provided.",
                    received_type=type(self.clip).__name__,
                )
            if float(self.clip) <= 0.0:
                raise ValidationError(
                    "clip must be strictly positive when provided.",
                    clip=self.clip,
                )
            self.clip = float(self.clip)

    @property
    def output_columns(self) -> tuple[str, ...]:
        """
        Output label column names in horizon order.
        """
        if self.return_type == "simple":
            return tuple(ForwardReturnNaming.simple(h) for h in self.horizons)
        return tuple(ForwardReturnNaming.log(h) for h in self.horizons)

    def parameter_snapshot(self) -> ConfigDict:
        """
        Return a lightweight configuration snapshot for experiment metadata.
        """
        return {
            "horizons": list(self.horizons),
            "return_type": self.return_type,
            "price_column": self.price_column,
            "prediction_timestamp_lag": self.prediction_timestamp_lag,
            "clip": self.clip,
        }

    def label_specs(self) -> tuple[LabelSpec, ...]:
        """
        Build canonical LabelSpec objects for the generated labels.
        """
        specs: list[LabelSpec] = []

        for horizon in self.horizons:
            name = (
                ForwardReturnNaming.simple(horizon)
                if self.return_type == "simple"
                else ForwardReturnNaming.log(horizon)
            )

            description = (
                f"{self.return_type.capitalize()} forward return over {horizon} bar(s) "
                f"computed from '{self.price_column}'."
            )

            specs.append(
                LabelSpec(
                    name=name,
                    label_type=LabelType.FORWARD_RETURN,
                    description=description,
                    horizon_bars=horizon,
                    prediction_timestamp_lag=self.prediction_timestamp_lag,
                    nullable=True,
                    dtype="float64",
                    metadata={
                        "builder": self.__class__.__name__,
                        "return_type": self.return_type,
                        "price_column": self.price_column,
                        "clip": self.clip,
                    },
                )
            )

        return tuple(specs)

    def transform(self, data: DataFrameLike) -> pd.DataFrame:
        """
        Compute forward-return label columns as a pandas DataFrame.

        The returned dataframe contains:
        - timestamp
        - one label column per horizon
        - optional metadata columns copied through when available:
          symbol, timeframe, exchange
        """
        df = _prepare_input_dataframe(data, price_column=self.price_column)
        price = df[self.price_column].astype(float)

        out = pd.DataFrame({COL_TIMESTAMP: df[COL_TIMESTAMP]})

        try:
            for horizon in self.horizons:
                col_name = (
                    ForwardReturnNaming.simple(horizon)
                    if self.return_type == "simple"
                    else ForwardReturnNaming.log(horizon)
                )

                if self.return_type == "simple":
                    values = _compute_simple_forward_return(price, horizon)
                else:
                    values = _compute_log_forward_return(price, horizon)

                if self.clip is not None:
                    values = values.clip(lower=-self.clip, upper=self.clip)

                out[col_name] = values.astype(float)

        except Exception as exc:
            raise LabelComputationError(
                "Failed to compute forward-return labels.",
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

    def fit(self, data: DataFrameLike) -> "ForwardReturnLabelBuilder":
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
        Compute forward-return labels from a MarketDataFrame and wrap them into
        a validated LabelFrame.
        """
        labels_df = self.transform(market_data.data)

        metadata_payload = {
            "label_family": "forward_returns",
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
        Compute forward-return labels from a FeatureFrame.

        Notes
        -----
        This only works if the selected price column is present in the feature
        frame data. For the MVP, using MarketDataFrame is usually safer and
        clearer.
        """
        selected_price_column = price_column or self.price_column
        if selected_price_column != self.price_column:
            builder = ForwardReturnLabelBuilder(
                horizons=self.horizons,
                return_type=self.return_type,
                price_column=selected_price_column,
                prediction_timestamp_lag=self.prediction_timestamp_lag,
                clip=self.clip,
            )
        else:
            builder = self

        labels_df = builder.transform(feature_frame.data)

        metadata_payload = {
            "label_family": "forward_returns",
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


def build_forward_return_labels(
    data: DataFrameLike,
    *,
    horizons: Sequence[int] | int = (1,),
    return_type: str = "simple",
    price_column: str = COL_CLOSE,
    prediction_timestamp_lag: int = 0,
    clip: float | None = None,
) -> pd.DataFrame:
    """
    Convenience function returning a plain label dataframe.

    Parameters
    ----------
    data :
        Input dataframe containing at least timestamp and a price column.
    horizons :
        One or more forecast horizons in bars.
    return_type :
        "simple" or "log".
    price_column :
        Price source column, usually "close".
    prediction_timestamp_lag :
        Stored in the builder for metadata consistency.
    clip :
        Optional symmetric clipping threshold for label values.
    """
    normalized_horizons: Iterable[int]
    if isinstance(horizons, int):
        normalized_horizons = (horizons,)
    else:
        normalized_horizons = tuple(horizons)

    builder = ForwardReturnLabelBuilder(
        horizons=tuple(normalized_horizons),
        return_type=return_type,
        price_column=price_column,
        prediction_timestamp_lag=prediction_timestamp_lag,
        clip=clip,
    )
    return builder.transform(data)


def build_forward_return_label_frame(
    market_data: MarketDataFrame,
    *,
    horizons: Sequence[int] | int = (1,),
    return_type: str = "simple",
    price_column: str = COL_CLOSE,
    prediction_timestamp_lag: int = 0,
    clip: float | None = None,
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

    builder = ForwardReturnLabelBuilder(
        horizons=tuple(normalized_horizons),
        return_type=return_type,
        price_column=price_column,
        prediction_timestamp_lag=prediction_timestamp_lag,
        clip=clip,
    )
    return builder.to_label_frame_from_market_data(
        market_data=market_data,
        generated_by=generated_by,
        label_set_version=label_set_version,
        metadata=metadata,
        validate_strict=validate_strict,
    )


__all__ = [
    "ForwardReturnNaming",
    "ForwardReturnLabelBuilder",
    "build_forward_return_labels",
    "build_forward_return_label_frame",
]