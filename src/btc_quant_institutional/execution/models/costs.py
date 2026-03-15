
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Sequence

import pandas as pd

from btc_quant_institutional.core.constants import BPS_DENOMINATOR, DEFAULT_QUOTE_CURRENCY
from btc_quant_institutional.core.enums import LiquiditySide, Side
from btc_quant_institutional.core.exceptions import ValidationError
from btc_quant_institutional.core.types import BpsValue, FeeValue, MetadataDict, PriceValue, QuantityValue


# ============================================================================
# LOW-LEVEL VALIDATION HELPERS
# ============================================================================


def _validate_positive_price(value: PriceValue, *, field_name: str) -> float:
    result = float(value)
    if pd.isna(result) or result <= 0.0:
        raise ValidationError(
            f"{field_name} must be strictly positive.",
            **{field_name: value},
        )
    return result


def _validate_positive_quantity(value: QuantityValue, *, field_name: str) -> float:
    result = float(value)
    if pd.isna(result) or result <= 0.0:
        raise ValidationError(
            f"{field_name} must be strictly positive.",
            **{field_name: value},
        )
    return result


def _validate_non_negative_bps(value: BpsValue, *, field_name: str) -> float:
    result = float(value)
    if pd.isna(result) or result < 0.0:
        raise ValidationError(
            f"{field_name} must be non-negative.",
            **{field_name: value},
        )
    return result


def _validate_non_negative_fee(value: FeeValue, *, field_name: str) -> float:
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


def _normalize_liquidity_side(
    liquidity_side: LiquiditySide | str | None,
) -> LiquiditySide | None:
    if liquidity_side is None:
        return None
    if isinstance(liquidity_side, LiquiditySide):
        return liquidity_side
    return LiquiditySide(str(liquidity_side).lower())


# ============================================================================
# PURE HELPER FUNCTIONS
# ============================================================================


def compute_notional(price: PriceValue, quantity: QuantityValue) -> float:
    """
    Compute traded notional as price * quantity.
    """
    price_value = _validate_positive_price(price, field_name="price")
    quantity_value = _validate_positive_quantity(quantity, field_name="quantity")
    return price_value * quantity_value


def bps_to_fraction(value_bps: BpsValue) -> float:
    """
    Convert basis points to decimal fraction.
    """
    bps = _validate_non_negative_bps(value_bps, field_name="value_bps")
    return bps / BPS_DENOMINATOR


def fraction_to_bps(value_fraction: float) -> float:
    """
    Convert a decimal fraction to basis points.
    """
    fraction = float(value_fraction)
    if pd.isna(fraction) or fraction < 0.0:
        raise ValidationError(
            "value_fraction must be non-negative.",
            value_fraction=value_fraction,
        )
    return fraction * BPS_DENOMINATOR


def cost_from_bps(
    notional: float,
    cost_bps: BpsValue,
) -> float:
    """
    Convert a notional-based cost in basis points into a cash amount.
    """
    notional_value = float(notional)
    if pd.isna(notional_value) or notional_value < 0.0:
        raise ValidationError(
            "notional must be non-negative.",
            notional=notional,
        )

    bps = _validate_non_negative_bps(cost_bps, field_name="cost_bps")
    return notional_value * (bps / BPS_DENOMINATOR)


def cost_bps_from_amount(
    notional: float,
    cost_amount: FeeValue,
) -> float:
    """
    Convert a cash cost amount into basis points on notional.
    """
    notional_value = float(notional)
    if pd.isna(notional_value) or notional_value <= 0.0:
        raise ValidationError(
            "notional must be strictly positive.",
            notional=notional,
        )

    amount = _validate_non_negative_fee(cost_amount, field_name="cost_amount")
    return (amount / notional_value) * BPS_DENOMINATOR


# ============================================================================
# COST BREAKDOWN OBJECTS
# ============================================================================


@dataclass(frozen=True)
class CostBreakdown:
    """
    Canonical cost breakdown for one execution event.

    Parameters
    ----------
    notional :
        Traded notional.
    commission :
        Commission or exchange fee component.
    exchange_fee :
        Additional exchange-specific fee component.
    clearing_fee :
        Optional clearing / settlement fee component.
    regulatory_fee :
        Optional regulatory fee component.
    flat_fee :
        Optional flat ticket fee.
    borrow_fee :
        Optional borrow / financing-related fee charged on the event.
    currency :
        Currency in which costs are expressed.
    metadata :
        Extensible contextual metadata.
    """

    notional: float
    commission: float = 0.0
    exchange_fee: float = 0.0
    clearing_fee: float = 0.0
    regulatory_fee: float = 0.0
    flat_fee: float = 0.0
    borrow_fee: float = 0.0
    currency: str = DEFAULT_QUOTE_CURRENCY
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        notional = float(self.notional)
        if pd.isna(notional) or notional < 0.0:
            raise ValidationError(
                "CostBreakdown.notional must be non-negative.",
                notional=self.notional,
            )
        object.__setattr__(self, "notional", notional)

        for field_name in (
            "commission",
            "exchange_fee",
            "clearing_fee",
            "regulatory_fee",
            "flat_fee",
            "borrow_fee",
        ):
            value = _validate_non_negative_fee(getattr(self, field_name), field_name=field_name)
            object.__setattr__(self, field_name, value)

        currency_value = str(self.currency).strip()
        if not currency_value:
            raise ValidationError("CostBreakdown.currency must be non-empty.")
        object.__setattr__(self, "currency", currency_value)

    @property
    def total_cost(self) -> float:
        return (
            self.commission
            + self.exchange_fee
            + self.clearing_fee
            + self.regulatory_fee
            + self.flat_fee
            + self.borrow_fee
        )

    @property
    def total_cost_bps(self) -> float:
        if self.notional == 0.0:
            return 0.0
        return (self.total_cost / self.notional) * BPS_DENOMINATOR

    def add(self, other: "CostBreakdown") -> "CostBreakdown":
        """
        Add two cost breakdowns with the same currency.
        """
        if self.currency != other.currency:
            raise ValidationError(
                "Cannot add CostBreakdown objects with different currencies.",
                left_currency=self.currency,
                right_currency=other.currency,
            )

        merged_metadata = dict(self.metadata)
        merged_metadata.update(other.metadata)

        return CostBreakdown(
            notional=self.notional + other.notional,
            commission=self.commission + other.commission,
            exchange_fee=self.exchange_fee + other.exchange_fee,
            clearing_fee=self.clearing_fee + other.clearing_fee,
            regulatory_fee=self.regulatory_fee + other.regulatory_fee,
            flat_fee=self.flat_fee + other.flat_fee,
            borrow_fee=self.borrow_fee + other.borrow_fee,
            currency=self.currency,
            metadata=merged_metadata,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "notional": self.notional,
            "commission": self.commission,
            "exchange_fee": self.exchange_fee,
            "clearing_fee": self.clearing_fee,
            "regulatory_fee": self.regulatory_fee,
            "flat_fee": self.flat_fee,
            "borrow_fee": self.borrow_fee,
            "total_cost": self.total_cost,
            "total_cost_bps": self.total_cost_bps,
            "currency": self.currency,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class CostContext:
    """
    Optional context passed to cost models.

    Parameters
    ----------
    side :
        Buy or sell side.
    liquidity_side :
        Maker / taker / unknown classification.
    is_maker :
        Optional convenience flag if upstream logic does not use enum directly.
    holding_period_days :
        Optional holding period for financing / borrow approximations.
    metadata :
        Optional contextual metadata.
    """

    side: Optional[Side | str] = None
    liquidity_side: Optional[LiquiditySide | str] = None
    is_maker: Optional[bool] = None
    holding_period_days: Optional[float] = None
    metadata: Optional[dict[str, object]] = None

    def __post_init__(self) -> None:
        if self.side is not None:
            object.__setattr__(self, "side", _normalize_side(self.side))

        if self.liquidity_side is not None:
            object.__setattr__(
                self,
                "liquidity_side",
                _normalize_liquidity_side(self.liquidity_side),
            )

        if self.holding_period_days is not None:
            value = float(self.holding_period_days)
            if pd.isna(value) or value < 0.0:
                raise ValidationError(
                    "holding_period_days must be non-negative when provided.",
                    holding_period_days=self.holding_period_days,
                )
            object.__setattr__(self, "holding_period_days", value)


# ============================================================================
# MODEL INTERFACE
# ============================================================================


class BaseCostModel(ABC):
    """
    Abstract interface for transaction cost models.
    """

    @abstractmethod
    def breakdown(
        self,
        *,
        price: PriceValue,
        quantity: QuantityValue,
        context: Optional[CostContext] = None,
    ) -> CostBreakdown:
        """
        Return a canonical cost breakdown for one execution event.
        """

    def total_cost(
        self,
        *,
        price: PriceValue,
        quantity: QuantityValue,
        context: Optional[CostContext] = None,
    ) -> float:
        """
        Return the total transaction cost as a cash amount.
        """
        return self.breakdown(price=price, quantity=quantity, context=context).total_cost

    def total_cost_bps(
        self,
        *,
        price: PriceValue,
        quantity: QuantityValue,
        context: Optional[CostContext] = None,
    ) -> float:
        """
        Return the total transaction cost in basis points on traded notional.
        """
        return self.breakdown(price=price, quantity=quantity, context=context).total_cost_bps


# ============================================================================
# MVP COST MODELS
# ============================================================================


@dataclass(frozen=True)
class ZeroCostModel(BaseCostModel):
    """
    Zero transaction cost model, useful for diagnostics and baseline comparisons.
    """

    currency: str = DEFAULT_QUOTE_CURRENCY

    def breakdown(
        self,
        *,
        price: PriceValue,
        quantity: QuantityValue,
        context: Optional[CostContext] = None,
    ) -> CostBreakdown:
        del context
        return CostBreakdown(
            notional=compute_notional(price, quantity),
            currency=self.currency,
        )


@dataclass(frozen=True)
class FixedBpsCostModel(BaseCostModel):
    """
    Simple proportional cost model.

    Parameters
    ----------
    cost_bps :
        Total transaction cost in basis points on notional.
    currency :
        Currency in which the cost is expressed.
    """

    cost_bps: BpsValue
    currency: str = DEFAULT_QUOTE_CURRENCY

    def __post_init__(self) -> None:
        object.__setattr__(self, "cost_bps", _validate_non_negative_bps(self.cost_bps, field_name="cost_bps"))

        currency_value = str(self.currency).strip()
        if not currency_value:
            raise ValidationError("FixedBpsCostModel.currency must be non-empty.")
        object.__setattr__(self, "currency", currency_value)

    def breakdown(
        self,
        *,
        price: PriceValue,
        quantity: QuantityValue,
        context: Optional[CostContext] = None,
    ) -> CostBreakdown:
        del context
        notional = compute_notional(price, quantity)
        commission = cost_from_bps(notional, self.cost_bps)
        return CostBreakdown(
            notional=notional,
            commission=commission,
            currency=self.currency,
        )


@dataclass(frozen=True)
class FlatFeeCostModel(BaseCostModel):
    """
    Flat ticket-fee model independent of trade notional.
    """

    flat_fee: FeeValue
    currency: str = DEFAULT_QUOTE_CURRENCY

    def __post_init__(self) -> None:
        object.__setattr__(self, "flat_fee", _validate_non_negative_fee(self.flat_fee, field_name="flat_fee"))

        currency_value = str(self.currency).strip()
        if not currency_value:
            raise ValidationError("FlatFeeCostModel.currency must be non-empty.")
        object.__setattr__(self, "currency", currency_value)

    def breakdown(
        self,
        *,
        price: PriceValue,
        quantity: QuantityValue,
        context: Optional[CostContext] = None,
    ) -> CostBreakdown:
        del context
        return CostBreakdown(
            notional=compute_notional(price, quantity),
            flat_fee=self.flat_fee,
            currency=self.currency,
        )


@dataclass(frozen=True)
class MakerTakerCostModel(BaseCostModel):
    """
    Maker / taker fee model.

    Parameters
    ----------
    maker_bps :
        Fee in bps when liquidity is provided.
    taker_bps :
        Fee in bps when liquidity is taken.
    unknown_side_bps :
        Optional fallback fee when liquidity side is unknown.
        If omitted, taker_bps is used conservatively.
    currency :
        Cost currency.
    """

    maker_bps: BpsValue
    taker_bps: BpsValue
    unknown_side_bps: Optional[BpsValue] = None
    currency: str = DEFAULT_QUOTE_CURRENCY

    def __post_init__(self) -> None:
        maker = _validate_non_negative_bps(self.maker_bps, field_name="maker_bps")
        taker = _validate_non_negative_bps(self.taker_bps, field_name="taker_bps")
        object.__setattr__(self, "maker_bps", maker)
        object.__setattr__(self, "taker_bps", taker)

        if self.unknown_side_bps is not None:
            unknown = _validate_non_negative_bps(
                self.unknown_side_bps,
                field_name="unknown_side_bps",
            )
            object.__setattr__(self, "unknown_side_bps", unknown)

        currency_value = str(self.currency).strip()
        if not currency_value:
            raise ValidationError("MakerTakerCostModel.currency must be non-empty.")
        object.__setattr__(self, "currency", currency_value)

    def _select_bps(self, context: Optional[CostContext]) -> float:
        if context is not None:
            liquidity_side = context.liquidity_side

            if liquidity_side == LiquiditySide.MAKER:
                return self.maker_bps
            if liquidity_side == LiquiditySide.TAKER:
                return self.taker_bps

            if context.is_maker is True:
                return self.maker_bps
            if context.is_maker is False:
                return self.taker_bps

        if self.unknown_side_bps is not None:
            return self.unknown_side_bps
        return self.taker_bps

    def breakdown(
        self,
        *,
        price: PriceValue,
        quantity: QuantityValue,
        context: Optional[CostContext] = None,
    ) -> CostBreakdown:
        notional = compute_notional(price, quantity)
        selected_bps = self._select_bps(context)
        exchange_fee = cost_from_bps(notional, selected_bps)

        metadata: MetadataDict = {"selected_fee_bps": selected_bps}
        if context is not None and context.liquidity_side is not None:
            metadata["liquidity_side"] = context.liquidity_side.value

        return CostBreakdown(
            notional=notional,
            exchange_fee=exchange_fee,
            currency=self.currency,
            metadata=metadata,
        )


@dataclass(frozen=True)
class BorrowFundingCostModel(BaseCostModel):
    """
    Simple borrow / financing event-cost approximation.

    Parameters
    ----------
    annualized_bps :
        Annualized financing / borrow rate in basis points.
    charge_long :
        Whether to charge longs.
    charge_short :
        Whether to charge shorts.
    currency :
        Cost currency.

    Notes
    -----
    This is intentionally simple for the MVP and should be treated as an
    approximation. It computes:

    borrow_fee = notional * (annualized_bps / 10_000) * (holding_period_days / 365)
    """

    annualized_bps: BpsValue
    charge_long: bool = False
    charge_short: bool = True
    currency: str = DEFAULT_QUOTE_CURRENCY

    def __post_init__(self) -> None:
        annualized = _validate_non_negative_bps(self.annualized_bps, field_name="annualized_bps")
        object.__setattr__(self, "annualized_bps", annualized)

        currency_value = str(self.currency).strip()
        if not currency_value:
            raise ValidationError("BorrowFundingCostModel.currency must be non-empty.")
        object.__setattr__(self, "currency", currency_value)

    def breakdown(
        self,
        *,
        price: PriceValue,
        quantity: QuantityValue,
        context: Optional[CostContext] = None,
    ) -> CostBreakdown:
        notional = compute_notional(price, quantity)

        if context is None or context.side is None or context.holding_period_days is None:
            raise ValidationError(
                "BorrowFundingCostModel requires context.side and context.holding_period_days."
            )

        side = context.side
        should_charge = (
            (side == Side.BUY and self.charge_long)
            or (side == Side.SELL and self.charge_short)
        )

        borrow_fee = 0.0
        if should_charge and context.holding_period_days > 0.0:
            annual_fraction = self.annualized_bps / BPS_DENOMINATOR
            borrow_fee = notional * annual_fraction * (context.holding_period_days / 365.0)

        metadata: MetadataDict = {
            "annualized_bps": self.annualized_bps,
            "holding_period_days": context.holding_period_days,
            "charged": should_charge,
        }

        return CostBreakdown(
            notional=notional,
            borrow_fee=borrow_fee,
            currency=self.currency,
            metadata=metadata,
        )


@dataclass(frozen=True)
class CompositeCostModel(BaseCostModel):
    """
    Composite transaction-cost model that sums several sub-models.

    All sub-models must emit costs in the same currency.
    """

    models: tuple[BaseCostModel, ...]

    def __post_init__(self) -> None:
        if not self.models:
            raise ValidationError("CompositeCostModel requires at least one model.")

        for index, model in enumerate(self.models):
            if not isinstance(model, BaseCostModel):
                raise ValidationError(
                    "CompositeCostModel.models must only contain BaseCostModel instances.",
                    index=index,
                    received_type=type(model).__name__,
                )

    def breakdown(
        self,
        *,
        price: PriceValue,
        quantity: QuantityValue,
        context: Optional[CostContext] = None,
    ) -> CostBreakdown:
        breakdowns = [
            model.breakdown(price=price, quantity=quantity, context=context)
            for model in self.models
        ]

        total = breakdowns[0]
        for breakdown in breakdowns[1:]:
            total = total.add(breakdown)

        return total


# ============================================================================
# AGGREGATION HELPERS
# ============================================================================


def aggregate_cost_breakdowns(
    breakdowns: Sequence[CostBreakdown],
) -> CostBreakdown:
    """
    Aggregate multiple cost breakdowns into one.
    """
    if not breakdowns:
        raise ValidationError("aggregate_cost_breakdowns requires at least one breakdown.")

    total = breakdowns[0]
    for breakdown in breakdowns[1:]:
        total = total.add(breakdown)
    return total


__all__ = [
    "CostBreakdown",
    "CostContext",
    "BaseCostModel",
    "ZeroCostModel",
    "FixedBpsCostModel",
    "FlatFeeCostModel",
    "MakerTakerCostModel",
    "BorrowFundingCostModel",
    "CompositeCostModel",
    "compute_notional",
    "bps_to_fraction",
    "fraction_to_bps",
    "cost_from_bps",
    "cost_bps_from_amount",
    "aggregate_cost_breakdowns",
]