
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from btc_quant_institutional.core.constants import (
    COL_CLOSE,
    COL_EXCHANGE,
    COL_HIGH,
    COL_LOW,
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
# VALIDATION HELPERS
# ============================================================================


def _validate_horizon(horizon: int) -> int:
    if not isinstance(horizon, int):
        raise ValidationError(
            "Triple-barrier horizon must be an integer.",
            received_type=type(horizon).__name__,
            received_value=horizon,
        )
    if horizon <= 0:
        raise ValidationError(
            "Triple-barrier horizon must be strictly positive.",
            horizon=horizon,
        )
    return int(horizon)


def _validate_horizons(horizons: Sequence[int]) -> list[int]:
    if not horizons:
        raise ValidationError("At least one triple-barrier horizon must be provided.")

    cleaned = [_validate_horizon(h) for h in horizons]
    if len(set(cleaned)) != len(cleaned):
        duplicates = sorted({h for h in cleaned if cleaned.count(h) > 1})
        raise ValidationError(
            "Triple-barrier horizons must be unique.",
            duplicate_horizons=duplicates,
        )
    return list(cleaned)


def _validate_barrier(value: float, *, name: str) -> float:
    if not isinstance(value, (int, float)):
        raise ValidationError(
            f"{name} must be numeric.",
            received_type=type(value).__name__,
            value=value,
        )

    value = float(value)
    if value <= 0.0:
        raise ValidationError(
            f"{name} must be strictly positive.",
            value=value,
        )
    return value


def _normalize_scheme(scheme: str) -> str:
    normalized = str(scheme).strip().lower()
    if normalized not in {"binary", "ternary"}:
        raise ValidationError(
            "scheme must be either 'binary' or 'ternary'.",
            scheme=scheme,
        )
    return normalized


def _normalize_return_type(return_type: str) -> str:
    normalized = str(return_type).strip().lower()
    if normalized not in {"simple", "log"}:
        raise ValidationError(
            "return_type must be either 'simple' or 'log'.",
            return_type=return_type,
        )
    return normalized


def _normalize_barrier_observation_mode(mode: str) -> str:
    normalized = str(mode).strip().lower()
    if normalized not in {"close", "intrabar"}:
        raise ValidationError(
            "barrier_observation_mode must be either 'close' or 'intrabar'.",
            barrier_observation_mode=mode,
        )
    return normalized


def _prepare_input_dataframe(
    data: pd.DataFrame,
    *,
    price_column: str,
    barrier_observation_mode: str,
) -> pd.DataFrame:
    """
    Defensive normalization of the input dataframe.
    """
    if not isinstance(data, pd.DataFrame):
        raise ValidationError(
            "Triple-barrier labels require a pandas DataFrame as input.",
            received_type=type(data).__name__,
        )

    df = safe_copy_df(data)
    if df is None or df.empty:
        raise ValidationError("Triple-barrier label input DataFrame must not be empty.")

    if COL_TIMESTAMP not in df.columns and df.index.name == COL_TIMESTAMP:
        df = df.reset_index()

    required_columns = [COL_TIMESTAMP, price_column]
    if barrier_observation_mode == "intrabar":
        required_columns.extend([COL_HIGH, COL_LOW])

    ensure_columns(df, required_columns)

    df = df.copy()
    df[COL_TIMESTAMP] = pd.to_datetime(df[COL_TIMESTAMP], utc=True, errors="coerce")
    if df[COL_TIMESTAMP].isna().any():
        invalid_count = int(df[COL_TIMESTAMP].isna().sum())
        raise ValidationError(
            "Triple-barrier labels received invalid timestamps.",
            invalid_timestamp_count=invalid_count,
        )

    df = df.sort_values(COL_TIMESTAMP, kind="mergesort").reset_index(drop=True)

    if df[COL_TIMESTAMP].duplicated().any():
        duplicate_count = int(df[COL_TIMESTAMP].duplicated().sum())
        raise ValidationError(
            "Triple-barrier labels require unique timestamps.",
            duplicate_timestamp_count=duplicate_count,
        )

    numeric_columns = [price_column]
    if barrier_observation_mode == "intrabar":
        numeric_columns.extend([COL_HIGH, COL_LOW])

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        if df[column].isna().any():
            invalid_count = int(df[column].isna().sum())
            raise ValidationError(
                "Triple-barrier labels received non-numeric values.",
                column=column,
                invalid_count=invalid_count,
            )
        if (df[column] <= 0).any():
            invalid_count = int((df[column] <= 0).sum())
            raise ValidationError(
                "Triple-barrier labels require strictly positive prices.",
                column=column,
                invalid_non_positive_count=invalid_count,
            )

    if barrier_observation_mode == "intrabar":
        invalid_range = (df[COL_LOW] > df[COL_HIGH]).sum()
        if invalid_range > 0:
            raise ValidationError(
                "Found rows with low > high in intrabar mode.",
                invalid_range_count=int(invalid_range),
            )

    return df


# ============================================================================
# CORE COMPUTATION
# ============================================================================


def _simple_return(future_price: float, reference_price: float) -> float:
    return (future_price / reference_price) - 1.0


def _log_return(future_price: float, reference_price: float) -> float:
    return float(np.log(future_price) - np.log(reference_price))


def _compute_return(
    future_price: float,
    reference_price: float,
    *,
    return_type: str,
) -> float:
    if return_type == "simple":
        return _simple_return(future_price, reference_price)
    return _log_return(future_price, reference_price)


@dataclass(frozen=True)
class TripleBarrierEvent:
    """
    Internal representation of a single triple-barrier event outcome.
    """

    class_label: float
    hit_type: str
    event_return: float
    event_step: int


def _evaluate_single_event(
    *,
    reference_price: float,
    horizon: int,
    upper_barrier: float,
    lower_barrier: float,
    scheme: str,
    return_type: str,
    close_path: np.ndarray,
    high_path: np.ndarray | None,
    low_path: np.ndarray | None,
    barrier_observation_mode: str,
) -> TripleBarrierEvent:
    """
    Evaluate one timestamp event over its future window.

    Returns
    -------
    TripleBarrierEvent with:
    - class_label: binary or ternary class
    - hit_type: upper / lower / vertical
    - event_return: return at event time
    - event_step: number of bars ahead where event occurred
    """
    upper_hit_return = upper_barrier
    lower_hit_return = -lower_barrier

    for step in range(1, horizon + 1):
        close_price = float(close_path[step - 1])

        if barrier_observation_mode == "intrabar":
            high_price = float(high_path[step - 1]) if high_path is not None else close_price
            low_price = float(low_path[step - 1]) if low_path is not None else close_price

            high_ret = _compute_return(
                high_price,
                reference_price,
                return_type=return_type,
            )
            low_ret = _compute_return(
                low_price,
                reference_price,
                return_type=return_type,
            )

            upper_hit = high_ret >= upper_hit_return
            lower_hit = low_ret <= lower_hit_return

            if upper_hit and lower_hit:
                # Conservative tie-breaking:
                # if both barriers are touched in the same bar and we do not have
                # the true intrabar path ordering, classify as neutral/vertical
                # under ternary, or as positive event under binary only if the
                # terminal close exceeds the positive threshold.
                close_ret = _compute_return(
                    close_price,
                    reference_price,
                    return_type=return_type,
                )
                if scheme == "binary":
                    class_label = 1.0 if close_ret > upper_hit_return else 0.0
                else:
                    class_label = 0.0
                return TripleBarrierEvent(
                    class_label=class_label,
                    hit_type="ambiguous",
                    event_return=close_ret,
                    event_step=step,
                )

            if upper_hit:
                class_label = 1.0
                return TripleBarrierEvent(
                    class_label=class_label,
                    hit_type="upper",
                    event_return=high_ret,
                    event_step=step,
                )

            if lower_hit:
                class_label = 0.0 if scheme == "binary" else -1.0
                return TripleBarrierEvent(
                    class_label=class_label,
                    hit_type="lower",
                    event_return=low_ret,
                    event_step=step,
                )

        else:
            close_ret = _compute_return(
                close_price,
                reference_price,
                return_type=return_type,
            )

            if close_ret >= upper_hit_return:
                return TripleBarrierEvent(
                    class_label=1.0,
                    hit_type="upper",
                    event_return=close_ret,
                    event_step=step,
                )

            if close_ret <= lower_hit_return:
                class_label = 0.0 if scheme == "binary" else -1.0
                return TripleBarrierEvent(
                    class_label=class_label,
                    hit_type="lower",
                    event_return=close_ret,
                    event_step=step,
                )

    final_close = float(close_path[horizon - 1])
    final_return = _compute_return(
        final_close,
        reference_price,
        return_type=return_type,
    )

    if scheme == "binary":
        class_label = 1.0 if final_return > upper_hit_return else 0.0
    else:
        if final_return > upper_hit_return:
            class_label = 1.0
        elif final_return < lower_hit_return:
            class_label = -1.0
        else:
            class_label = 0.0

    return TripleBarrierEvent(
        class_label=class_label,
        hit_type="vertical",
        event_return=final_return,
        event_step=horizon,
    )


# ============================================================================
# NAMING
# ============================================================================


@dataclass(frozen=True)
class TripleBarrierNaming:
    """
    Canonical naming helpers for triple-barrier outputs.
    """

    @staticmethod
    def label(horizon: int, scheme: str) -> str:
        if scheme == "binary":
            return f"label_tb_bin_{int(horizon)}"
        return f"label_tb_ter_{int(horizon)}"

    @staticmethod
    def event_return(horizon: int) -> str:
        return f"label_tb_event_ret_{int(horizon)}"

    @staticmethod
    def event_step(horizon: int) -> str:
        return f"label_tb_event_step_{int(horizon)}"

    @staticmethod
    def hit_type(horizon: int) -> str:
        return f"label_tb_hit_type_{int(horizon)}"


# ============================================================================
# MAIN BUILDER
# ============================================================================


@dataclass
class TripleBarrierLabelBuilder:
    """
    Build triple-barrier event labels.

    Parameters
    ----------
    horizons :
        Forecast horizons in bars.
    upper_barrier :
        Positive return barrier.
    lower_barrier :
        Absolute size of the negative return barrier.
    scheme :
        "binary" or "ternary".
    return_type :
        "simple" or "log".
    price_column :
        Reference price column, usually "close".
    barrier_observation_mode :
        - "close": only close-to-close path inspection
        - "intrabar": use high/low columns when available
    include_event_return :
        Whether to output realized event return columns.
    include_event_step :
        Whether to output the number of bars until the event.
    include_hit_type :
        Whether to output a string column describing upper/lower/vertical hit.
    prediction_timestamp_lag :
        Metadata only. Does not shift timestamps here.
    """

    horizons: Sequence[int]
    upper_barrier: float
    lower_barrier: float
    scheme: str = "ternary"
    return_type: str = "simple"
    price_column: str = COL_CLOSE
    barrier_observation_mode: str = "intrabar"
    include_event_return: bool = True
    include_event_step: bool = True
    include_hit_type: bool = False
    prediction_timestamp_lag: int = 0

    def __post_init__(self) -> None:
        self.horizons = tuple(_validate_horizons(self.horizons))
        self.upper_barrier = _validate_barrier(self.upper_barrier, name="upper_barrier")
        self.lower_barrier = _validate_barrier(self.lower_barrier, name="lower_barrier")
        self.scheme = _normalize_scheme(self.scheme)
        self.return_type = _normalize_return_type(self.return_type)

        self.price_column = str(self.price_column).strip()
        if not self.price_column:
            raise ValidationError("price_column must be a non-empty string.")

        self.barrier_observation_mode = _normalize_barrier_observation_mode(
            self.barrier_observation_mode
        )

        for attr_name in ("include_event_return", "include_event_step", "include_hit_type"):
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
    def output_columns(self) -> tuple[str, ...]:
        columns: list[str] = []
        for horizon in self.horizons:
            columns.append(TripleBarrierNaming.label(horizon, self.scheme))
            if self.include_event_return:
                columns.append(TripleBarrierNaming.event_return(horizon))
            if self.include_event_step:
                columns.append(TripleBarrierNaming.event_step(horizon))
            if self.include_hit_type:
                columns.append(TripleBarrierNaming.hit_type(horizon))
        return tuple(columns)

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "horizons": list(self.horizons),
            "upper_barrier": self.upper_barrier,
            "lower_barrier": self.lower_barrier,
            "scheme": self.scheme,
            "return_type": self.return_type,
            "price_column": self.price_column,
            "barrier_observation_mode": self.barrier_observation_mode,
            "include_event_return": self.include_event_return,
            "include_event_step": self.include_event_step,
            "include_hit_type": self.include_hit_type,
            "prediction_timestamp_lag": self.prediction_timestamp_lag,
        }

    def label_specs(self) -> tuple[LabelSpec, ...]:
        specs: list[LabelSpec] = []

        for horizon in self.horizons:
            label_name = TripleBarrierNaming.label(horizon, self.scheme)
            label_classes = (0, 1) if self.scheme == "binary" else (-1, 0, 1)

            specs.append(
                LabelSpec(
                    name=label_name,
                    label_type=LabelType.TRIPLE_BARRIER,
                    description=(
                        f"Triple-barrier {self.scheme} label over {horizon} bar(s) "
                        f"with upper_barrier={self.upper_barrier}, "
                        f"lower_barrier={self.lower_barrier}, "
                        f"observation_mode={self.barrier_observation_mode}."
                    ),
                    horizon_bars=horizon,
                    prediction_timestamp_lag=self.prediction_timestamp_lag,
                    nullable=True,
                    dtype="float64",
                    classes=label_classes,
                    metadata={
                        "builder": self.__class__.__name__,
                        "scheme": self.scheme,
                        "upper_barrier": self.upper_barrier,
                        "lower_barrier": self.lower_barrier,
                        "return_type": self.return_type,
                        "price_column": self.price_column,
                        "barrier_observation_mode": self.barrier_observation_mode,
                    },
                )
            )

            if self.include_event_return:
                specs.append(
                    LabelSpec(
                        name=TripleBarrierNaming.event_return(horizon),
                        label_type=LabelType.TRIPLE_BARRIER,
                        description=f"Realized event return for triple-barrier horizon {horizon}.",
                        horizon_bars=horizon,
                        prediction_timestamp_lag=self.prediction_timestamp_lag,
                        nullable=True,
                        dtype="float64",
                        metadata={"auxiliary": True, "role": "event_return"},
                    )
                )

            if self.include_event_step:
                specs.append(
                    LabelSpec(
                        name=TripleBarrierNaming.event_step(horizon),
                        label_type=LabelType.TRIPLE_BARRIER,
                        description=f"Bars until event resolution for triple-barrier horizon {horizon}.",
                        horizon_bars=horizon,
                        prediction_timestamp_lag=self.prediction_timestamp_lag,
                        nullable=True,
                        dtype="float64",
                        metadata={"auxiliary": True, "role": "event_step"},
                    )
                )

            if self.include_hit_type:
                specs.append(
                    LabelSpec(
                        name=TripleBarrierNaming.hit_type(horizon),
                        label_type=LabelType.TRIPLE_BARRIER,
                        description=f"Event hit type for triple-barrier horizon {horizon}.",
                        horizon_bars=horizon,
                        prediction_timestamp_lag=self.prediction_timestamp_lag,
                        nullable=True,
                        dtype="object",
                        metadata={"auxiliary": True, "role": "hit_type"},
                    )
                )

        return tuple(specs)

    def transform(self, data: DataFrameLike) -> pd.DataFrame:
        """
        Compute triple-barrier labels as a plain pandas DataFrame.
        """
        df = _prepare_input_dataframe(
            data,
            price_column=self.price_column,
            barrier_observation_mode=self.barrier_observation_mode,
        )

        n_rows = len(df)
        reference_prices = df[self.price_column].astype(float).to_numpy()
        close_values = df[COL_CLOSE].astype(float).to_numpy()

        high_values = None
        low_values = None
        if self.barrier_observation_mode == "intrabar":
            high_values = df[COL_HIGH].astype(float).to_numpy()
            low_values = df[COL_LOW].astype(float).to_numpy()

        out = pd.DataFrame({COL_TIMESTAMP: df[COL_TIMESTAMP]})

        try:
            for horizon in self.horizons:
                label_col = TripleBarrierNaming.label(horizon, self.scheme)
                event_ret_col = TripleBarrierNaming.event_return(horizon)
                event_step_col = TripleBarrierNaming.event_step(horizon)
                hit_type_col = TripleBarrierNaming.hit_type(horizon)

                labels = np.full(n_rows, np.nan, dtype=float)
                event_returns = np.full(n_rows, np.nan, dtype=float)
                event_steps = np.full(n_rows, np.nan, dtype=float)
                hit_types = np.full(n_rows, None, dtype=object)

                last_valid_start = n_rows - horizon - 1
                if last_valid_start >= 0:
                    for idx in range(0, last_valid_start + 1):
                        reference_price = float(reference_prices[idx])

                        close_path = close_values[idx + 1 : idx + horizon + 1]
                        high_path = None
                        low_path = None

                        if self.barrier_observation_mode == "intrabar":
                            high_path = high_values[idx + 1 : idx + horizon + 1]
                            low_path = low_values[idx + 1 : idx + horizon + 1]

                        event = _evaluate_single_event(
                            reference_price=reference_price,
                            horizon=horizon,
                            upper_barrier=self.upper_barrier,
                            lower_barrier=self.lower_barrier,
                            scheme=self.scheme,
                            return_type=self.return_type,
                            close_path=close_path,
                            high_path=high_path,
                            low_path=low_path,
                            barrier_observation_mode=self.barrier_observation_mode,
                        )

                        labels[idx] = event.class_label
                        event_returns[idx] = event.event_return
                        event_steps[idx] = float(event.event_step)
                        hit_types[idx] = event.hit_type

                out[label_col] = labels

                if self.include_event_return:
                    out[event_ret_col] = event_returns

                if self.include_event_step:
                    out[event_step_col] = event_steps

                if self.include_hit_type:
                    out[hit_type_col] = hit_types

        except Exception as exc:
            raise LabelComputationError(
                "Failed to compute triple-barrier labels.",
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

    def fit(self, data: DataFrameLike) -> "TripleBarrierLabelBuilder":
        """
        Stateless compatibility method for pipeline-style APIs.
        """
        _prepare_input_dataframe(
            data,
            price_column=self.price_column,
            barrier_observation_mode=self.barrier_observation_mode,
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
        Compute labels from a MarketDataFrame and wrap them into LabelFrame.
        """
        labels_df = self.transform(market_data.data)

        metadata_payload = {
            "label_family": "triple_barrier",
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
        Compute labels from a FeatureFrame.

        This requires that the feature frame still contains the necessary price
        columns (`close`, and `high`/`low` in intrabar mode).
        """
        labels_df = self.transform(feature_frame.data)

        metadata_payload = {
            "label_family": "triple_barrier",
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


def build_triple_barrier_labels(
    data: DataFrameLike,
    *,
    horizons: Sequence[int] | int = (24,),
    upper_barrier: float = 0.01,
    lower_barrier: float = 0.01,
    scheme: str = "ternary",
    return_type: str = "simple",
    price_column: str = COL_CLOSE,
    barrier_observation_mode: str = "intrabar",
    include_event_return: bool = True,
    include_event_step: bool = True,
    include_hit_type: bool = False,
    prediction_timestamp_lag: int = 0,
) -> pd.DataFrame:
    """
    Convenience function returning a plain triple-barrier label DataFrame.
    """
    normalized_horizons: Iterable[int]
    if isinstance(horizons, int):
        normalized_horizons = (horizons,)
    else:
        normalized_horizons = tuple(horizons)

    builder = TripleBarrierLabelBuilder(
        horizons=tuple(normalized_horizons),
        upper_barrier=upper_barrier,
        lower_barrier=lower_barrier,
        scheme=scheme,
        return_type=return_type,
        price_column=price_column,
        barrier_observation_mode=barrier_observation_mode,
        include_event_return=include_event_return,
        include_event_step=include_event_step,
        include_hit_type=include_hit_type,
        prediction_timestamp_lag=prediction_timestamp_lag,
    )
    return builder.transform(data)


def build_triple_barrier_label_frame(
    market_data: MarketDataFrame,
    *,
    horizons: Sequence[int] | int = (24,),
    upper_barrier: float = 0.01,
    lower_barrier: float = 0.01,
    scheme: str = "ternary",
    return_type: str = "simple",
    price_column: str = COL_CLOSE,
    barrier_observation_mode: str = "intrabar",
    include_event_return: bool = True,
    include_event_step: bool = True,
    include_hit_type: bool = False,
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

    builder = TripleBarrierLabelBuilder(
        horizons=tuple(normalized_horizons),
        upper_barrier=upper_barrier,
        lower_barrier=lower_barrier,
        scheme=scheme,
        return_type=return_type,
        price_column=price_column,
        barrier_observation_mode=barrier_observation_mode,
        include_event_return=include_event_return,
        include_event_step=include_event_step,
        include_hit_type=include_hit_type,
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
    "TripleBarrierEvent",
    "TripleBarrierNaming",
    "TripleBarrierLabelBuilder",
    "build_triple_barrier_labels",
    "build_triple_barrier_label_frame",
]