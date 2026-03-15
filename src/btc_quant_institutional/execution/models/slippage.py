
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from btc_quant_institutional.core.constants import BPS_DENOMINATOR
from btc_quant_institutional.core.enums import Side
from btc_quant_institutional.core.exceptions import ValidationError
from btc_quant_institutional.core.types import BpsValue, PriceValue, QuantityValue


# ============================================================================
# LOW-LEVEL VALIDATION HELPERS
# ============================================================================


def _validate_positive_price(value: PriceValue, *, field_name: str) -> float:
    price = float(value)
    if pd.isna(price) or price <= 0.0:
        raise ValidationError(
            f"{field_name} must be strictly positive.",
            **{field_name: value},
        )
    return price


def _validate_positive_quantity(value: QuantityValue, *, field_name: str) -> float:
    quantity = float(value)
    if pd.isna(quantity) or quantity <= 0.0:
        raise ValidationError(
            f"{field_name} must be strictly positive.",
            **{field_name: value},
        )
    return quantity


def _validate_non_negative_bps(value: BpsValue, *, field_name: str) -> float:
    bps = float(value)
    if pd.isna(bps) or bps < 0.0:
        raise ValidationError(
            f"{field_name} must be non-negative.",
            **{field_name: value},
        )
    return bps


def _validate_non_negative_float(value: float, *, field_name: str) -> float:
    result = float(value)
    if pd.isna(result) or result < 0.0:
        raise ValidationError(
            f"{field_name} must be non-negative.",
            **{field_name: value},
        )
    return result


def _normalize_side(side: Side | str) -> Side:
    if isinstance(side, Side):
        return side
    return Side(str(side).lower())


# ============================================================================
# PURE HELPER FUNCTIONS
# ============================================================================


def slippage_fraction_from_bps(slippage_bps: BpsValue) -> float:
    """
    Convert slippage in basis points into a decimal fraction.
    """
    bps = _validate_non_negative_bps(slippage_bps, field_name="slippage_bps")
    return bps / BPS_DENOMINATOR


def slippage_bps_from_fraction(slippage_fraction: float) -> float:
    """
    Convert a decimal slippage fraction into basis points.
    """
    fraction = _validate_non_negative_float(
        slippage_fraction,
        field_name="slippage_fraction",
    )
    return fraction * BPS_DENOMINATOR


def slippage_amount_from_price(
    reference_price: PriceValue,
    slippage_bps: BpsValue,
) -> float:
    """
    Convert slippage in basis points into an absolute price adjustment.
    """
    price = _validate_positive_price(reference_price, field_name="reference_price")
    fraction = slippage_fraction_from_bps(slippage_bps)
    return price * fraction


def apply_slippage_to_price(
    reference_price: PriceValue,
    *,
    side: Side | str,
    slippage_bps: BpsValue,
) -> float:
    """
    Apply adverse slippage to a reference execution price.

    Convention
    ----------
    Positive slippage always worsens execution:
    - buy  -> price increases
    - sell -> price decreases
    """
    price = _validate_positive_price(reference_price, field_name="reference_price")
    normalized_side = _normalize_side(side)
    adjustment_fraction = slippage_fraction_from_bps(slippage_bps)

    if normalized_side == Side.BUY:
        return price * (1.0 + adjustment_fraction)
    return price * (1.0 - adjustment_fraction)


def signed_price_impact(
    reference_price: PriceValue,
    realized_price: PriceValue,
    *,
    side: Side | str,
) -> float:
    """
    Compute signed adverse execution impact in basis points.

    Returns
    -------
    float
        Positive means the realized execution is worse than reference.
    """
    reference = _validate_positive_price(reference_price, field_name="reference_price")
    realized = _validate_positive_price(realized_price, field_name="realized_price")
    normalized_side = _normalize_side(side)

    if normalized_side == Side.BUY:
        return ((realized / reference) - 1.0) * BPS_DENOMINATOR
    return ((reference / realized) - 1.0) * BPS_DENOMINATOR


# ============================================================================
# MODEL INPUT CONTEXT
# ============================================================================


@dataclass(frozen=True)
class SlippageContext:
    """
    Optional context passed to slippage models.

    Parameters
    ----------
    quantity :
        Order quantity.
    volatility :
        Optional non-negative volatility estimate in decimal terms.
        Example: 0.02 means 2%.
    participation_rate :
        Optional non-negative order participation estimate.
        Example: 0.05 means 5% of bar/interval volume.
    bar_volume :
        Optional strictly positive bar volume.
    adv :
        Optional strictly positive average daily/bar volume proxy.
    latency_ms :
        Optional non-negative latency estimate.
    metadata :
        Optional user-defined contextual values.
    """

    quantity: Optional[QuantityValue] = None
    volatility: Optional[float] = None
    participation_rate: Optional[float] = None
    bar_volume: Optional[float] = None
    adv: Optional[float] = None
    latency_ms: Optional[float] = None
    metadata: Optional[dict[str, object]] = None

    def __post_init__(self) -> None:
        if self.quantity is not None:
            object.__setattr__(
                self,
                "quantity",
                _validate_positive_quantity(self.quantity, field_name="quantity"),
            )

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
                _validate_non_negative_float(
                    self.participation_rate,
                    field_name="participation_rate",
                ),
            )

        if self.bar_volume is not None:
            object.__setattr__(
                self,
                "bar_volume",
                _validate_positive_quantity(self.bar_volume, field_name="bar_volume"),
            )

        if self.adv is not None:
            object.__setattr__(
                self,
                "adv",
                _validate_positive_quantity(self.adv, field_name="adv"),
            )

        if self.latency_ms is not None:
            object.__setattr__(
                self,
                "latency_ms",
                _validate_non_negative_float(self.latency_ms, field_name="latency_ms"),
            )


# ============================================================================
# MODEL INTERFACE
# ============================================================================


class BaseSlippageModel(ABC):
    """
    Abstract interface for slippage models.

    Implementations estimate adverse slippage relative to a reference
    executable price.
    """

    @abstractmethod
    def slippage_bps(
        self,
        reference_price: PriceValue,
        *,
        side: Side | str,
        context: Optional[SlippageContext] = None,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> float:
        """
        Return adverse slippage in basis points.
        """

    def slippage_amount(
        self,
        reference_price: PriceValue,
        *,
        side: Side | str,
        context: Optional[SlippageContext] = None,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> float:
        """
        Return absolute price slippage amount.
        """
        del side
        return slippage_amount_from_price(
            reference_price,
            self.slippage_bps(
                reference_price,
                side=Side.BUY,
                context=context,
                timestamp=timestamp,
            ),
        )

    def execution_price(
        self,
        reference_price: PriceValue,
        *,
        side: Side | str,
        context: Optional[SlippageContext] = None,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> float:
        """
        Return the realized execution price after adverse slippage.
        """
        return apply_slippage_to_price(
            reference_price,
            side=side,
            slippage_bps=self.slippage_bps(
                reference_price,
                side=side,
                context=context,
                timestamp=timestamp,
            ),
        )


# ============================================================================
# MVP MODELS
# ============================================================================


@dataclass(frozen=True)
class FixedSlippageModel(BaseSlippageModel):
    """
    Constant slippage model expressed in basis points.
    """

    slippage_bps_value: BpsValue

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "slippage_bps_value",
            _validate_non_negative_bps(
                self.slippage_bps_value,
                field_name="slippage_bps_value",
            ),
        )

    def slippage_bps(
        self,
        reference_price: PriceValue,
        *,
        side: Side | str,
        context: Optional[SlippageContext] = None,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> float:
        del reference_price, side, context, timestamp
        return self.slippage_bps_value


@dataclass(frozen=True)
class PercentageOfSpreadSlippageModel(BaseSlippageModel):
    """
    Slippage as a fraction of an externally estimated spread.

    Parameters
    ----------
    spread_bps :
        Full spread estimate in basis points.
    fraction_of_spread :
        Non-negative proportion of the full spread to convert into slippage.
        Example:
        - spread_bps = 10
        - fraction_of_spread = 0.25
        -> slippage = 2.5 bps
    """

    spread_bps: BpsValue
    fraction_of_spread: float = 0.5

    def __post_init__(self) -> None:
        spread_bps = _validate_non_negative_bps(self.spread_bps, field_name="spread_bps")
        fraction = _validate_non_negative_float(
            self.fraction_of_spread,
            field_name="fraction_of_spread",
        )
        object.__setattr__(self, "spread_bps", spread_bps)
        object.__setattr__(self, "fraction_of_spread", fraction)

    def slippage_bps(
        self,
        reference_price: PriceValue,
        *,
        side: Side | str,
        context: Optional[SlippageContext] = None,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> float:
        del reference_price, side, context, timestamp
        return self.spread_bps * self.fraction_of_spread


@dataclass(frozen=True)
class VolatilityScaledSlippageModel(BaseSlippageModel):
    """
    Slippage proportional to a volatility estimate.

    Parameters
    ----------
    volatility_multiplier :
        Multiplier applied to volatility (decimal form).
        Result is then converted to basis points.
    min_slippage_bps :
        Lower bound.
    max_slippage_bps :
        Upper bound.

    Example
    -------
    If volatility = 0.002 and multiplier = 0.5,
    raw slippage fraction = 0.001 = 10 bps.
    """

    volatility_multiplier: float = 0.5
    min_slippage_bps: BpsValue = 0.0
    max_slippage_bps: BpsValue = 1_000.0

    def __post_init__(self) -> None:
        multiplier = _validate_non_negative_float(
            self.volatility_multiplier,
            field_name="volatility_multiplier",
        )
        min_bps = _validate_non_negative_bps(
            self.min_slippage_bps,
            field_name="min_slippage_bps",
        )
        max_bps = _validate_non_negative_bps(
            self.max_slippage_bps,
            field_name="max_slippage_bps",
        )

        if min_bps > max_bps:
            raise ValidationError(
                "VolatilityScaledSlippageModel requires min_slippage_bps <= max_slippage_bps.",
                min_slippage_bps=min_bps,
                max_slippage_bps=max_bps,
            )

        object.__setattr__(self, "volatility_multiplier", multiplier)
        object.__setattr__(self, "min_slippage_bps", min_bps)
        object.__setattr__(self, "max_slippage_bps", max_bps)

    def slippage_bps(
        self,
        reference_price: PriceValue,
        *,
        side: Side | str,
        context: Optional[SlippageContext] = None,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> float:
        del reference_price, side, timestamp

        if context is None or context.volatility is None:
            raise ValidationError(
                "VolatilityScaledSlippageModel requires context.volatility."
            )

        raw_bps = slippage_bps_from_fraction(context.volatility * self.volatility_multiplier)
        return min(max(raw_bps, self.min_slippage_bps), self.max_slippage_bps)


@dataclass(frozen=True)
class ParticipationSlippageModel(BaseSlippageModel):
    """
    Slippage based on participation rate.

    Parameters
    ----------
    participation_multiplier_bps :
        Bps penalty per unit participation.
        Example:
        participation_rate = 0.10 and multiplier = 50
        -> slippage = 5 bps
    min_slippage_bps :
        Lower bound.
    max_slippage_bps :
        Upper bound.
    """

    participation_multiplier_bps: float = 50.0
    min_slippage_bps: BpsValue = 0.0
    max_slippage_bps: BpsValue = 1_000.0

    def __post_init__(self) -> None:
        multiplier = _validate_non_negative_float(
            self.participation_multiplier_bps,
            field_name="participation_multiplier_bps",
        )
        min_bps = _validate_non_negative_bps(
            self.min_slippage_bps,
            field_name="min_slippage_bps",
        )
        max_bps = _validate_non_negative_bps(
            self.max_slippage_bps,
            field_name="max_slippage_bps",
        )

        if min_bps > max_bps:
            raise ValidationError(
                "ParticipationSlippageModel requires min_slippage_bps <= max_slippage_bps.",
                min_slippage_bps=min_bps,
                max_slippage_bps=max_bps,
            )

        object.__setattr__(self, "participation_multiplier_bps", multiplier)
        object.__setattr__(self, "min_slippage_bps", min_bps)
        object.__setattr__(self, "max_slippage_bps", max_bps)

    def slippage_bps(
        self,
        reference_price: PriceValue,
        *,
        side: Side | str,
        context: Optional[SlippageContext] = None,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> float:
        del reference_price, side, timestamp

        if context is None or context.participation_rate is None:
            raise ValidationError(
                "ParticipationSlippageModel requires context.participation_rate."
            )

        raw_bps = context.participation_rate * self.participation_multiplier_bps
        return min(max(raw_bps, self.min_slippage_bps), self.max_slippage_bps)


@dataclass(frozen=True)
class SquareRootImpactSlippageModel(BaseSlippageModel):
    """
    Square-root market-impact style slippage model.

    This is a simplified institutional-style proxy:
    slippage_bps = impact_coefficient_bps * sqrt(participation_rate)

    Parameters
    ----------
    impact_coefficient_bps :
        Scaling coefficient in basis points.
    min_slippage_bps :
        Lower bound.
    max_slippage_bps :
        Upper bound.
    """

    impact_coefficient_bps: float = 25.0
    min_slippage_bps: BpsValue = 0.0
    max_slippage_bps: BpsValue = 1_000.0

    def __post_init__(self) -> None:
        coeff = _validate_non_negative_float(
            self.impact_coefficient_bps,
            field_name="impact_coefficient_bps",
        )
        min_bps = _validate_non_negative_bps(
            self.min_slippage_bps,
            field_name="min_slippage_bps",
        )
        max_bps = _validate_non_negative_bps(
            self.max_slippage_bps,
            field_name="max_slippage_bps",
        )

        if min_bps > max_bps:
            raise ValidationError(
                "SquareRootImpactSlippageModel requires min_slippage_bps <= max_slippage_bps.",
                min_slippage_bps=min_bps,
                max_slippage_bps=max_bps,
            )

        object.__setattr__(self, "impact_coefficient_bps", coeff)
        object.__setattr__(self, "min_slippage_bps", min_bps)
        object.__setattr__(self, "max_slippage_bps", max_bps)

    def slippage_bps(
        self,
        reference_price: PriceValue,
        *,
        side: Side | str,
        context: Optional[SlippageContext] = None,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> float:
        del reference_price, side, timestamp

        if context is None or context.participation_rate is None:
            raise ValidationError(
                "SquareRootImpactSlippageModel requires context.participation_rate."
            )

        raw_bps = self.impact_coefficient_bps * (context.participation_rate ** 0.5)
        return min(max(raw_bps, self.min_slippage_bps), self.max_slippage_bps)


@dataclass(frozen=True)
class CompositeSlippageModel(BaseSlippageModel):
    """
    Composite slippage model that sums several sub-components.

    Useful for separating:
    - baseline execution friction
    - spread-linked friction
    - participation friction
    - volatility friction
    """

    models: tuple[BaseSlippageModel, ...]
    min_slippage_bps: BpsValue = 0.0
    max_slippage_bps: Optional[BpsValue] = None

    def __post_init__(self) -> None:
        if not self.models:
            raise ValidationError("CompositeSlippageModel requires at least one model.")

        for index, model in enumerate(self.models):
            if not isinstance(model, BaseSlippageModel):
                raise ValidationError(
                    "CompositeSlippageModel.models must only contain BaseSlippageModel instances.",
                    index=index,
                    received_type=type(model).__name__,
                )

        min_bps = _validate_non_negative_bps(
            self.min_slippage_bps,
            field_name="min_slippage_bps",
        )
        object.__setattr__(self, "min_slippage_bps", min_bps)

        if self.max_slippage_bps is not None:
            max_bps = _validate_non_negative_bps(
                self.max_slippage_bps,
                field_name="max_slippage_bps",
            )
            if min_bps > max_bps:
                raise ValidationError(
                    "CompositeSlippageModel requires min_slippage_bps <= max_slippage_bps.",
                    min_slippage_bps=min_bps,
                    max_slippage_bps=max_bps,
                )
            object.__setattr__(self, "max_slippage_bps", max_bps)

    def slippage_bps(
        self,
        reference_price: PriceValue,
        *,
        side: Side | str,
        context: Optional[SlippageContext] = None,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> float:
        total_bps = sum(
            model.slippage_bps(
                reference_price,
                side=side,
                context=context,
                timestamp=timestamp,
            )
            for model in self.models
        )

        total_bps = max(total_bps, self.min_slippage_bps)
        if self.max_slippage_bps is not None:
            total_bps = min(total_bps, self.max_slippage_bps)
        return total_bps


__all__ = [
    "SlippageContext",
    "BaseSlippageModel",
    "FixedSlippageModel",
    "PercentageOfSpreadSlippageModel",
    "VolatilityScaledSlippageModel",
    "ParticipationSlippageModel",
    "SquareRootImpactSlippageModel",
    "CompositeSlippageModel",
    "slippage_fraction_from_bps",
    "slippage_bps_from_fraction",
    "slippage_amount_from_price",
    "apply_slippage_to_price",
    "signed_price_impact",
]