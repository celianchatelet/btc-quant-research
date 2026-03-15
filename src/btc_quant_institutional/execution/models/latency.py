
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from btc_quant_institutional.core.exceptions import ValidationError
from btc_quant_institutional.core.types import MetadataDict, TimestampLike
from btc_quant_institutional.core.utils import to_timestamp


# ============================================================================
# LOW-LEVEL VALIDATION HELPERS
# ============================================================================


def _validate_non_negative_ms(value: float, *, field_name: str) -> float:
    latency_ms = float(value)
    if pd.isna(latency_ms) or latency_ms < 0.0:
        raise ValidationError(
            f"{field_name} must be non-negative.",
            **{field_name: value},
        )
    return latency_ms


def _validate_positive_ms(value: float, *, field_name: str) -> float:
    latency_ms = float(value)
    if pd.isna(latency_ms) or latency_ms <= 0.0:
        raise ValidationError(
            f"{field_name} must be strictly positive.",
            **{field_name: value},
        )
    return latency_ms


def _validate_non_negative_float(value: float, *, field_name: str) -> float:
    result = float(value)
    if pd.isna(result) or result < 0.0:
        raise ValidationError(
            f"{field_name} must be non-negative.",
            **{field_name: value},
        )
    return result


def _validate_probability_like(value: float, *, field_name: str) -> float:
    result = float(value)
    if pd.isna(result) or result < 0.0:
        raise ValidationError(
            f"{field_name} must be non-negative.",
            **{field_name: value},
        )
    return result


# ============================================================================
# PURE HELPER FUNCTIONS
# ============================================================================


def latency_ms_to_timedelta(latency_ms: float) -> pd.Timedelta:
    """
    Convert latency in milliseconds into a pandas Timedelta.
    """
    validated_latency = _validate_non_negative_ms(latency_ms, field_name="latency_ms")
    return pd.to_timedelta(validated_latency, unit="ms")


def timedelta_to_latency_ms(delta: pd.Timedelta) -> float:
    """
    Convert a pandas Timedelta into latency in milliseconds.
    """
    if not isinstance(delta, pd.Timedelta):
        raise ValidationError(
            "delta must be a pandas Timedelta.",
            received_type=type(delta).__name__,
        )

    latency_ms = float(delta.total_seconds() * 1000.0)
    if latency_ms < 0.0:
        raise ValidationError(
            "delta must be non-negative.",
            delta=delta,
        )
    return latency_ms


def apply_latency_to_timestamp(
    timestamp: TimestampLike,
    latency_ms: float,
) -> pd.Timestamp:
    """
    Return the timestamp shifted forward by the given latency.
    """
    ts = to_timestamp(timestamp, utc=True)
    return ts + latency_ms_to_timedelta(latency_ms)


def elapsed_latency_ms(
    submitted_at: TimestampLike,
    effective_at: TimestampLike,
) -> float:
    """
    Return elapsed latency between two timestamps in milliseconds.
    """
    submitted_ts = to_timestamp(submitted_at, utc=True)
    effective_ts = to_timestamp(effective_at, utc=True)

    if effective_ts < submitted_ts:
        raise ValidationError(
            "effective_at must be >= submitted_at.",
            submitted_at=submitted_ts,
            effective_at=effective_ts,
        )

    return timedelta_to_latency_ms(effective_ts - submitted_ts)


# ============================================================================
# LATENCY CONTEXT
# ============================================================================


@dataclass(frozen=True)
class LatencyContext:
    """
    Optional context passed to latency models.

    Parameters
    ----------
    volatility :
        Optional non-negative volatility proxy in decimal terms.
    participation_rate :
        Optional non-negative participation estimate.
    congestion_level :
        Optional non-negative congestion proxy.
    queue_depth :
        Optional non-negative queue depth proxy.
    bar_volume :
        Optional non-negative bar volume proxy.
    metadata :
        Optional contextual metadata.
    """

    volatility: Optional[float] = None
    participation_rate: Optional[float] = None
    congestion_level: Optional[float] = None
    queue_depth: Optional[float] = None
    bar_volume: Optional[float] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.volatility is not None:
            object.__setattr__(
                self,
                "volatility",
                _validate_non_negative_float(self.volatility, field_name="volatility"),
            )

        if self.participation_rate is not None:
            object.__setattr__(
                self,
                "participation_rate",
                _validate_probability_like(
                    self.participation_rate,
                    field_name="participation_rate",
                ),
            )

        if self.congestion_level is not None:
            object.__setattr__(
                self,
                "congestion_level",
                _validate_non_negative_float(
                    self.congestion_level,
                    field_name="congestion_level",
                ),
            )

        if self.queue_depth is not None:
            object.__setattr__(
                self,
                "queue_depth",
                _validate_non_negative_float(self.queue_depth, field_name="queue_depth"),
            )

        if self.bar_volume is not None:
            object.__setattr__(
                self,
                "bar_volume",
                _validate_non_negative_float(self.bar_volume, field_name="bar_volume"),
            )


# ============================================================================
# LATENCY ESTIMATE OBJECT
# ============================================================================


@dataclass(frozen=True)
class LatencyEstimate:
    """
    Canonical latency estimate.

    Parameters
    ----------
    latency_ms :
        Effective latency in milliseconds.
    source :
        Optional source/model identifier.
    components :
        Optional decomposition of the latency estimate.
    metadata :
        Extensible metadata.
    """

    latency_ms: float
    source: Optional[str] = None
    components: MetadataDict = field(default_factory=dict)
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "latency_ms",
            _validate_non_negative_ms(self.latency_ms, field_name="latency_ms"),
        )

        if self.source is not None:
            source_value = str(self.source).strip()
            if not source_value:
                raise ValidationError("LatencyEstimate.source cannot be blank when provided.")
            object.__setattr__(self, "source", source_value)

    @property
    def timedelta(self) -> pd.Timedelta:
        return latency_ms_to_timedelta(self.latency_ms)

    def effective_timestamp(self, submitted_at: TimestampLike) -> pd.Timestamp:
        return apply_latency_to_timestamp(submitted_at, self.latency_ms)

    def to_dict(self) -> dict[str, object]:
        return {
            "latency_ms": self.latency_ms,
            "source": self.source,
            "components": dict(self.components),
            "metadata": dict(self.metadata),
        }


# ============================================================================
# MODEL INTERFACE
# ============================================================================


class BaseLatencyModel(ABC):
    """
    Abstract interface for latency models.
    """

    @abstractmethod
    def estimate(
        self,
        *,
        submitted_at: Optional[TimestampLike] = None,
        context: Optional[LatencyContext] = None,
    ) -> LatencyEstimate:
        """
        Return a canonical latency estimate.
        """

    def latency_ms(
        self,
        *,
        submitted_at: Optional[TimestampLike] = None,
        context: Optional[LatencyContext] = None,
    ) -> float:
        """
        Return effective latency in milliseconds.
        """
        return self.estimate(submitted_at=submitted_at, context=context).latency_ms

    def effective_timestamp(
        self,
        submitted_at: TimestampLike,
        *,
        context: Optional[LatencyContext] = None,
    ) -> pd.Timestamp:
        """
        Return the timestamp at which execution becomes eligible.
        """
        return self.estimate(submitted_at=submitted_at, context=context).effective_timestamp(
            submitted_at
        )


# ============================================================================
# MVP LATENCY MODELS
# ============================================================================


@dataclass(frozen=True)
class ZeroLatencyModel(BaseLatencyModel):
    """
    Zero-latency model, useful for diagnostics and controlled comparisons.
    """

    def estimate(
        self,
        *,
        submitted_at: Optional[TimestampLike] = None,
        context: Optional[LatencyContext] = None,
    ) -> LatencyEstimate:
        del submitted_at, context
        return LatencyEstimate(latency_ms=0.0, source="zero_latency")


@dataclass(frozen=True)
class FixedLatencyModel(BaseLatencyModel):
    """
    Constant latency model expressed in milliseconds.
    """

    latency_ms_value: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "latency_ms_value",
            _validate_non_negative_ms(self.latency_ms_value, field_name="latency_ms_value"),
        )

    def estimate(
        self,
        *,
        submitted_at: Optional[TimestampLike] = None,
        context: Optional[LatencyContext] = None,
    ) -> LatencyEstimate:
        del submitted_at, context
        return LatencyEstimate(
            latency_ms=self.latency_ms_value,
            source="fixed_latency",
            components={"base_latency_ms": self.latency_ms_value},
        )


@dataclass(frozen=True)
class MinMaxLatencyModel(BaseLatencyModel):
    """
    Latency model that clips a raw latency estimate between bounds.
    """

    raw_latency_ms: float
    min_latency_ms: float = 0.0
    max_latency_ms: float = 60_000.0

    def __post_init__(self) -> None:
        raw_value = _validate_non_negative_ms(self.raw_latency_ms, field_name="raw_latency_ms")
        min_value = _validate_non_negative_ms(self.min_latency_ms, field_name="min_latency_ms")
        max_value = _validate_non_negative_ms(self.max_latency_ms, field_name="max_latency_ms")

        if min_value > max_value:
            raise ValidationError(
                "MinMaxLatencyModel requires min_latency_ms <= max_latency_ms.",
                min_latency_ms=min_value,
                max_latency_ms=max_value,
            )

        object.__setattr__(self, "raw_latency_ms", raw_value)
        object.__setattr__(self, "min_latency_ms", min_value)
        object.__setattr__(self, "max_latency_ms", max_value)

    @property
    def clipped_latency_ms(self) -> float:
        return min(max(self.raw_latency_ms, self.min_latency_ms), self.max_latency_ms)

    def estimate(
        self,
        *,
        submitted_at: Optional[TimestampLike] = None,
        context: Optional[LatencyContext] = None,
    ) -> LatencyEstimate:
        del submitted_at, context
        return LatencyEstimate(
            latency_ms=self.clipped_latency_ms,
            source="min_max_latency",
            components={
                "raw_latency_ms": self.raw_latency_ms,
                "min_latency_ms": self.min_latency_ms,
                "max_latency_ms": self.max_latency_ms,
            },
        )


@dataclass(frozen=True)
class VolatilityScaledLatencyModel(BaseLatencyModel):
    """
    Latency model increasing with market volatility.

    Parameters
    ----------
    base_latency_ms :
        Baseline latency.
    volatility_multiplier_ms :
        Additional latency per unit volatility.
    min_latency_ms :
        Lower bound.
    max_latency_ms :
        Upper bound.
    """

    base_latency_ms: float = 0.0
    volatility_multiplier_ms: float = 1_000.0
    min_latency_ms: float = 0.0
    max_latency_ms: float = 60_000.0

    def __post_init__(self) -> None:
        base_value = _validate_non_negative_ms(self.base_latency_ms, field_name="base_latency_ms")
        multiplier_value = _validate_non_negative_float(
            self.volatility_multiplier_ms,
            field_name="volatility_multiplier_ms",
        )
        min_value = _validate_non_negative_ms(self.min_latency_ms, field_name="min_latency_ms")
        max_value = _validate_non_negative_ms(self.max_latency_ms, field_name="max_latency_ms")

        if min_value > max_value:
            raise ValidationError(
                "VolatilityScaledLatencyModel requires min_latency_ms <= max_latency_ms.",
                min_latency_ms=min_value,
                max_latency_ms=max_value,
            )

        object.__setattr__(self, "base_latency_ms", base_value)
        object.__setattr__(self, "volatility_multiplier_ms", multiplier_value)
        object.__setattr__(self, "min_latency_ms", min_value)
        object.__setattr__(self, "max_latency_ms", max_value)

    def estimate(
        self,
        *,
        submitted_at: Optional[TimestampLike] = None,
        context: Optional[LatencyContext] = None,
    ) -> LatencyEstimate:
        del submitted_at

        if context is None or context.volatility is None:
            raise ValidationError(
                "VolatilityScaledLatencyModel requires context.volatility."
            )

        volatility_component_ms = context.volatility * self.volatility_multiplier_ms
        raw_latency_ms = self.base_latency_ms + volatility_component_ms
        latency_ms = min(max(raw_latency_ms, self.min_latency_ms), self.max_latency_ms)

        return LatencyEstimate(
            latency_ms=latency_ms,
            source="volatility_scaled_latency",
            components={
                "base_latency_ms": self.base_latency_ms,
                "volatility_component_ms": volatility_component_ms,
                "raw_latency_ms": raw_latency_ms,
                "min_latency_ms": self.min_latency_ms,
                "max_latency_ms": self.max_latency_ms,
            },
            metadata={"volatility": context.volatility},
        )


@dataclass(frozen=True)
class CongestionScaledLatencyModel(BaseLatencyModel):
    """
    Latency model increasing with an explicit congestion proxy.

    Parameters
    ----------
    base_latency_ms :
        Baseline latency.
    congestion_multiplier_ms :
        Additional latency per unit congestion.
    min_latency_ms :
        Lower bound.
    max_latency_ms :
        Upper bound.
    """

    base_latency_ms: float = 0.0
    congestion_multiplier_ms: float = 100.0
    min_latency_ms: float = 0.0
    max_latency_ms: float = 60_000.0

    def __post_init__(self) -> None:
        base_value = _validate_non_negative_ms(self.base_latency_ms, field_name="base_latency_ms")
        multiplier_value = _validate_non_negative_float(
            self.congestion_multiplier_ms,
            field_name="congestion_multiplier_ms",
        )
        min_value = _validate_non_negative_ms(self.min_latency_ms, field_name="min_latency_ms")
        max_value = _validate_non_negative_ms(self.max_latency_ms, field_name="max_latency_ms")

        if min_value > max_value:
            raise ValidationError(
                "CongestionScaledLatencyModel requires min_latency_ms <= max_latency_ms.",
                min_latency_ms=min_value,
                max_latency_ms=max_value,
            )

        object.__setattr__(self, "base_latency_ms", base_value)
        object.__setattr__(self, "congestion_multiplier_ms", multiplier_value)
        object.__setattr__(self, "min_latency_ms", min_value)
        object.__setattr__(self, "max_latency_ms", max_value)

    def estimate(
        self,
        *,
        submitted_at: Optional[TimestampLike] = None,
        context: Optional[LatencyContext] = None,
    ) -> LatencyEstimate:
        del submitted_at

        if context is None or context.congestion_level is None:
            raise ValidationError(
                "CongestionScaledLatencyModel requires context.congestion_level."
            )

        congestion_component_ms = context.congestion_level * self.congestion_multiplier_ms
        raw_latency_ms = self.base_latency_ms + congestion_component_ms
        latency_ms = min(max(raw_latency_ms, self.min_latency_ms), self.max_latency_ms)

        return LatencyEstimate(
            latency_ms=latency_ms,
            source="congestion_scaled_latency",
            components={
                "base_latency_ms": self.base_latency_ms,
                "congestion_component_ms": congestion_component_ms,
                "raw_latency_ms": raw_latency_ms,
                "min_latency_ms": self.min_latency_ms,
                "max_latency_ms": self.max_latency_ms,
            },
            metadata={"congestion_level": context.congestion_level},
        )


@dataclass(frozen=True)
class UniformJitterLatencyModel(BaseLatencyModel):
    """
    Uniform-jitter latency model with explicit seed for reproducibility.

    Parameters
    ----------
    min_latency_ms :
        Lower bound of the draw interval.
    max_latency_ms :
        Upper bound of the draw interval.
    seed :
        RNG seed for deterministic simulation.
    """

    min_latency_ms: float = 0.0
    max_latency_ms: float = 100.0
    seed: int = 42

    def __post_init__(self) -> None:
        min_value = _validate_non_negative_ms(self.min_latency_ms, field_name="min_latency_ms")
        max_value = _validate_non_negative_ms(self.max_latency_ms, field_name="max_latency_ms")

        if min_value > max_value:
            raise ValidationError(
                "UniformJitterLatencyModel requires min_latency_ms <= max_latency_ms.",
                min_latency_ms=min_value,
                max_latency_ms=max_value,
            )

        if not isinstance(self.seed, int):
            raise ValidationError(
                "UniformJitterLatencyModel.seed must be an integer.",
                seed=self.seed,
                received_type=type(self.seed).__name__,
            )

        object.__setattr__(self, "min_latency_ms", min_value)
        object.__setattr__(self, "max_latency_ms", max_value)

    def estimate(
        self,
        *,
        submitted_at: Optional[TimestampLike] = None,
        context: Optional[LatencyContext] = None,
    ) -> LatencyEstimate:
        del submitted_at, context

        rng = np.random.default_rng(self.seed)
        latency_ms = float(rng.uniform(self.min_latency_ms, self.max_latency_ms))

        return LatencyEstimate(
            latency_ms=latency_ms,
            source="uniform_jitter_latency",
            components={
                "min_latency_ms": self.min_latency_ms,
                "max_latency_ms": self.max_latency_ms,
            },
            metadata={"seed": self.seed},
        )


@dataclass(frozen=True)
class NormalLatencyModel(BaseLatencyModel):
    """
    Gaussian latency model with optional clipping and explicit seed.

    Parameters
    ----------
    mean_latency_ms :
        Mean latency.
    std_latency_ms :
        Standard deviation.
    min_latency_ms :
        Lower clip bound.
    max_latency_ms :
        Optional upper clip bound.
    seed :
        RNG seed for deterministic simulation.
    """

    mean_latency_ms: float
    std_latency_ms: float
    min_latency_ms: float = 0.0
    max_latency_ms: Optional[float] = None
    seed: int = 42

    def __post_init__(self) -> None:
        mean_value = _validate_non_negative_ms(self.mean_latency_ms, field_name="mean_latency_ms")
        std_value = _validate_non_negative_float(self.std_latency_ms, field_name="std_latency_ms")
        min_value = _validate_non_negative_ms(self.min_latency_ms, field_name="min_latency_ms")

        if self.max_latency_ms is not None:
            max_value = _validate_non_negative_ms(self.max_latency_ms, field_name="max_latency_ms")
            if min_value > max_value:
                raise ValidationError(
                    "NormalLatencyModel requires min_latency_ms <= max_latency_ms.",
                    min_latency_ms=min_value,
                    max_latency_ms=max_value,
                )
            object.__setattr__(self, "max_latency_ms", max_value)

        if not isinstance(self.seed, int):
            raise ValidationError(
                "NormalLatencyModel.seed must be an integer.",
                seed=self.seed,
                received_type=type(self.seed).__name__,
            )

        object.__setattr__(self, "mean_latency_ms", mean_value)
        object.__setattr__(self, "std_latency_ms", std_value)
        object.__setattr__(self, "min_latency_ms", min_value)

    def estimate(
        self,
        *,
        submitted_at: Optional[TimestampLike] = None,
        context: Optional[LatencyContext] = None,
    ) -> LatencyEstimate:
        del submitted_at, context

        rng = np.random.default_rng(self.seed)
        raw_latency_ms = float(rng.normal(self.mean_latency_ms, self.std_latency_ms))
        latency_ms = max(raw_latency_ms, self.min_latency_ms)

        if self.max_latency_ms is not None:
            latency_ms = min(latency_ms, self.max_latency_ms)

        return LatencyEstimate(
            latency_ms=latency_ms,
            source="normal_latency",
            components={
                "mean_latency_ms": self.mean_latency_ms,
                "std_latency_ms": self.std_latency_ms,
                "raw_latency_ms": raw_latency_ms,
                "min_latency_ms": self.min_latency_ms,
                "max_latency_ms": self.max_latency_ms,
            },
            metadata={"seed": self.seed},
        )


@dataclass(frozen=True)
class CompositeLatencyModel(BaseLatencyModel):
    """
    Composite latency model summing several latency components.

    Useful for separating:
    - baseline system latency
    - exchange/network latency
    - volatility-related latency
    - congestion-related latency
    """

    models: tuple[BaseLatencyModel, ...]
    min_latency_ms: float = 0.0
    max_latency_ms: Optional[float] = None

    def __post_init__(self) -> None:
        if not self.models:
            raise ValidationError("CompositeLatencyModel requires at least one model.")

        for index, model in enumerate(self.models):
            if not isinstance(model, BaseLatencyModel):
                raise ValidationError(
                    "CompositeLatencyModel.models must only contain BaseLatencyModel instances.",
                    index=index,
                    received_type=type(model).__name__,
                )

        min_value = _validate_non_negative_ms(self.min_latency_ms, field_name="min_latency_ms")
        object.__setattr__(self, "min_latency_ms", min_value)

        if self.max_latency_ms is not None:
            max_value = _validate_non_negative_ms(self.max_latency_ms, field_name="max_latency_ms")
            if min_value > max_value:
                raise ValidationError(
                    "CompositeLatencyModel requires min_latency_ms <= max_latency_ms.",
                    min_latency_ms=min_value,
                    max_latency_ms=max_value,
                )
            object.__setattr__(self, "max_latency_ms", max_value)

    def estimate(
        self,
        *,
        submitted_at: Optional[TimestampLike] = None,
        context: Optional[LatencyContext] = None,
    ) -> LatencyEstimate:
        estimates = [
            model.estimate(submitted_at=submitted_at, context=context)
            for model in self.models
        ]

        raw_latency_ms = float(sum(estimate.latency_ms for estimate in estimates))
        latency_ms = max(raw_latency_ms, self.min_latency_ms)
        if self.max_latency_ms is not None:
            latency_ms = min(latency_ms, self.max_latency_ms)

        components: MetadataDict = {}
        for idx, estimate in enumerate(estimates):
            key = estimate.source or f"component_{idx}"
            components[key] = estimate.latency_ms

        metadata: MetadataDict = {
            "raw_latency_ms": raw_latency_ms,
            "component_count": len(estimates),
        }

        return LatencyEstimate(
            latency_ms=latency_ms,
            source="composite_latency",
            components=components,
            metadata=metadata,
        )


__all__ = [
    "LatencyContext",
    "LatencyEstimate",
    "BaseLatencyModel",
    "ZeroLatencyModel",
    "FixedLatencyModel",
    "MinMaxLatencyModel",
    "VolatilityScaledLatencyModel",
    "CongestionScaledLatencyModel",
    "UniformJitterLatencyModel",
    "NormalLatencyModel",
    "CompositeLatencyModel",
    "latency_ms_to_timedelta",
    "timedelta_to_latency_ms",
    "apply_latency_to_timestamp",
    "elapsed_latency_ms",
]