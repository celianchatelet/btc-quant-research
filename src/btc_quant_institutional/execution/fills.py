
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import pandas as pd

from btc_quant_institutional.core.constants import (
    BPS_DENOMINATOR,
    DEFAULT_QUOTE_CURRENCY,
    DEFAULT_TIMEZONE,
)
from btc_quant_institutional.core.enums import FillType, LiquiditySide, OrderStatus, Side
from btc_quant_institutional.core.exceptions import FillError, OrderError, ValidationError
from btc_quant_institutional.core.types import (
    FeeValue,
    MetadataDict,
    NotionalValue,
    PriceValue,
    QuantityValue,
    TimestampLike,
)
from btc_quant_institutional.core.utils import to_timestamp
from btc_quant_institutional.domain.fills import Fill, FillFrame
from btc_quant_institutional.domain.orders import Order, OrderFrame


# ============================================================================
# REQUEST / SPEC OBJECTS
# ============================================================================


@dataclass(frozen=True)
class ExecutionFillRequest:
    """
    Execution-facing fill request.

    This request captures the point-in-time execution outcome that should be
    turned into a canonical immutable ``Fill``.

    Parameters
    ----------
    timestamp :
        Fill timestamp.
    price :
        Executed price.
    quantity :
        Executed quantity. Must be strictly positive.
    fee :
        Optional fee amount. Must be non-negative when provided.
    fee_currency :
        Required when ``fee`` is provided.
    fill_type :
        Optional fill type override. If omitted, inferred from the order state
        and executed quantity.
    liquidity_side :
        Optional maker/taker/unknown classification.
    reference_price :
        Optional reference price used to compute slippage if
        ``slippage_bps`` is not explicitly provided.
    slippage_bps :
        Optional signed slippage in basis points. If omitted and
        ``reference_price`` is available, it is derived automatically.
    spread_bps :
        Optional non-negative spread in basis points.
    latency_ms :
        Optional non-negative latency estimate.
    reason :
        Optional human-readable fill reason.
    metadata :
        Extensible contextual metadata.
    """

    timestamp: TimestampLike
    price: PriceValue
    quantity: QuantityValue
    fee: Optional[FeeValue] = None
    fee_currency: Optional[str] = None
    fill_type: Optional[FillType | str] = None
    liquidity_side: Optional[LiquiditySide | str] = None
    reference_price: Optional[PriceValue] = None
    slippage_bps: Optional[float] = None
    spread_bps: Optional[float] = None
    latency_ms: Optional[float] = None
    reason: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", to_timestamp(self.timestamp, utc=True))

        price_value = float(self.price)
        if pd.isna(price_value) or price_value <= 0:
            raise ValidationError(
                "ExecutionFillRequest.price must be strictly positive.",
                price=self.price,
            )
        object.__setattr__(self, "price", price_value)

        quantity_value = float(self.quantity)
        if pd.isna(quantity_value) or quantity_value <= 0:
            raise ValidationError(
                "ExecutionFillRequest.quantity must be strictly positive.",
                quantity=self.quantity,
            )
        object.__setattr__(self, "quantity", quantity_value)

        if self.fee is not None:
            fee_value = float(self.fee)
            if pd.isna(fee_value) or fee_value < 0:
                raise ValidationError(
                    "ExecutionFillRequest.fee must be non-negative when provided.",
                    fee=self.fee,
                )
            object.__setattr__(self, "fee", fee_value)

        if self.fee is not None:
            fee_currency_value = None if self.fee_currency is None else str(self.fee_currency).strip()
            if not fee_currency_value:
                raise ValidationError(
                    "ExecutionFillRequest.fee_currency is required when fee is provided."
                )
            object.__setattr__(self, "fee_currency", fee_currency_value)
        elif self.fee_currency is not None:
            fee_currency_value = str(self.fee_currency).strip()
            if not fee_currency_value:
                raise ValidationError(
                    "ExecutionFillRequest.fee_currency cannot be blank when provided."
                )
            object.__setattr__(self, "fee_currency", fee_currency_value)

        if self.fill_type is not None and not isinstance(self.fill_type, FillType):
            object.__setattr__(self, "fill_type", FillType(str(self.fill_type).lower()))

        if self.liquidity_side is not None and not isinstance(self.liquidity_side, LiquiditySide):
            object.__setattr__(
                self,
                "liquidity_side",
                LiquiditySide(str(self.liquidity_side).lower()),
            )

        if self.reference_price is not None:
            reference_price_value = float(self.reference_price)
            if pd.isna(reference_price_value) or reference_price_value <= 0:
                raise ValidationError(
                    "ExecutionFillRequest.reference_price must be strictly positive when provided.",
                    reference_price=self.reference_price,
                )
            object.__setattr__(self, "reference_price", reference_price_value)

        if self.slippage_bps is not None:
            slippage_value = float(self.slippage_bps)
            if pd.isna(slippage_value):
                raise ValidationError(
                    "ExecutionFillRequest.slippage_bps must be finite when provided."
                )
            object.__setattr__(self, "slippage_bps", slippage_value)

        if self.spread_bps is not None:
            spread_value = float(self.spread_bps)
            if pd.isna(spread_value) or spread_value < 0:
                raise ValidationError(
                    "ExecutionFillRequest.spread_bps must be non-negative when provided.",
                    spread_bps=self.spread_bps,
                )
            object.__setattr__(self, "spread_bps", spread_value)

        if self.latency_ms is not None:
            latency_value = float(self.latency_ms)
            if pd.isna(latency_value) or latency_value < 0:
                raise ValidationError(
                    "ExecutionFillRequest.latency_ms must be non-negative when provided.",
                    latency_ms=self.latency_ms,
                )
            object.__setattr__(self, "latency_ms", latency_value)

    @property
    def notional(self) -> float:
        """Return gross fill notional as price * quantity."""
        return float(self.price) * float(self.quantity)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON/logging-friendly representation."""
        return {
            "timestamp": self.timestamp,
            "price": self.price,
            "quantity": self.quantity,
            "fee": self.fee,
            "fee_currency": self.fee_currency,
            "fill_type": None if self.fill_type is None else self.fill_type.value,
            "liquidity_side": (
                None if self.liquidity_side is None else self.liquidity_side.value
            ),
            "reference_price": self.reference_price,
            "slippage_bps": self.slippage_bps,
            "spread_bps": self.spread_bps,
            "latency_ms": self.latency_ms,
            "reason": self.reason,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class FillBuildConfig:
    """
    Configuration controlling how execution outcomes become canonical fills.

    Parameters
    ----------
    fee_currency :
        Default fee currency when a fee is provided and request-level currency
        is omitted.
    default_liquidity_side :
        Optional default liquidity classification.
    default_reason :
        Optional default reason.
    fill_id_prefix :
        Prefix used by the deterministic id generator.
    metadata :
        Metadata merged into all generated fills.
    """

    fee_currency: str = DEFAULT_QUOTE_CURRENCY
    default_liquidity_side: Optional[LiquiditySide | str] = None
    default_reason: Optional[str] = None
    fill_id_prefix: str = "fill"
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        fee_currency_value = str(self.fee_currency).strip()
        if not fee_currency_value:
            raise ValidationError("FillBuildConfig.fee_currency must be non-empty.")
        object.__setattr__(self, "fee_currency", fee_currency_value)

        if self.default_liquidity_side is not None and not isinstance(
            self.default_liquidity_side, LiquiditySide
        ):
            object.__setattr__(
                self,
                "default_liquidity_side",
                LiquiditySide(str(self.default_liquidity_side).lower()),
            )

        prefix_value = str(self.fill_id_prefix).strip()
        if not prefix_value:
            raise ValidationError("FillBuildConfig.fill_id_prefix must be non-empty.")
        object.__setattr__(self, "fill_id_prefix", prefix_value)


# ============================================================================
# DETERMINISTIC ID GENERATION
# ============================================================================


class FillIdGenerator:
    """
    Deterministic in-memory fill id generator.

    The ids are intentionally simple and reproducible within a run:
    ``<prefix>-000001``, ``<prefix>-000002``, ...
    """

    def __init__(self, prefix: str = "fill", start: int = 1) -> None:
        prefix_value = str(prefix).strip()
        if not prefix_value:
            raise ValidationError("FillIdGenerator.prefix must be non-empty.")
        if start <= 0:
            raise ValidationError("FillIdGenerator.start must be strictly positive.", start=start)

        self._prefix = prefix_value
        self._next_value = int(start)

    @property
    def prefix(self) -> str:
        return self._prefix

    def next(self) -> str:
        fill_id = f"{self._prefix}-{self._next_value:06d}"
        self._next_value += 1
        return fill_id

    def peek(self) -> str:
        return f"{self._prefix}-{self._next_value:06d}"


# ============================================================================
# NUMERICAL HELPERS
# ============================================================================


def compute_fill_notional(price: PriceValue, quantity: QuantityValue) -> float:
    """Return gross fill notional as ``price * quantity``."""
    price_value = float(price)
    quantity_value = float(quantity)

    if pd.isna(price_value) or price_value <= 0:
        raise ValidationError("price must be strictly positive.", price=price)
    if pd.isna(quantity_value) or quantity_value <= 0:
        raise ValidationError("quantity must be strictly positive.", quantity=quantity)

    return price_value * quantity_value


def compute_remaining_quantity(order_quantity: QuantityValue, cumulative_filled_quantity: QuantityValue) -> float:
    """
    Return remaining quantity after cumulative fills.

    The value is floored at zero to absorb tiny floating-point noise.
    """
    order_qty = float(order_quantity)
    cumulative_qty = float(cumulative_filled_quantity)

    if pd.isna(order_qty) or order_qty <= 0:
        raise ValidationError("order_quantity must be strictly positive.", order_quantity=order_quantity)
    if pd.isna(cumulative_qty) or cumulative_qty < 0:
        raise ValidationError(
            "cumulative_filled_quantity must be non-negative.",
            cumulative_filled_quantity=cumulative_filled_quantity,
        )
    if cumulative_qty - order_qty > 1e-12:
        raise FillError(
            "Cumulative filled quantity cannot exceed order quantity.",
            cumulative_filled_quantity=cumulative_qty,
            order_quantity=order_qty,
        )

    remaining = order_qty - cumulative_qty
    return 0.0 if abs(remaining) <= 1e-12 else remaining


def infer_fill_type(*, order_quantity: float, cumulative_filled_quantity: float) -> FillType:
    """
    Infer canonical fill type from cumulative progress on the order.
    """
    remaining = compute_remaining_quantity(order_quantity, cumulative_filled_quantity)
    if remaining == 0.0:
        return FillType.FULL
    return FillType.PARTIAL


def compute_slippage_bps(
    *,
    side: Side | str,
    executed_price: PriceValue,
    reference_price: PriceValue,
) -> float:
    """
    Compute signed slippage in basis points from a reference price.

    Convention
    ----------
    Positive slippage means execution was worse than the reference:
    - buy  -> executed above reference => positive
    - sell -> executed below reference => positive
    """
    side_value = side if isinstance(side, Side) else Side(str(side).lower())
    executed = float(executed_price)
    reference = float(reference_price)

    if pd.isna(executed) or executed <= 0:
        raise ValidationError(
            "executed_price must be strictly positive.",
            executed_price=executed_price,
        )
    if pd.isna(reference) or reference <= 0:
        raise ValidationError(
            "reference_price must be strictly positive.",
            reference_price=reference_price,
        )

    if side_value == Side.BUY:
        raw_return = (executed / reference) - 1.0
    else:
        raw_return = (reference / executed) - 1.0

    return float(raw_return * BPS_DENOMINATOR)


def aggregate_filled_quantity(fills: Sequence[Fill] | Iterable[Fill], *, order_id: Optional[str] = None) -> float:
    """
    Return the cumulative filled quantity for a set of fills.

    If ``order_id`` is provided, all fills are validated to match it.
    """
    fills_list = list(fills)
    if not fills_list:
        return 0.0

    if order_id is not None:
        mismatched = [fill.order_id for fill in fills_list if fill.order_id != order_id]
        if mismatched:
            raise FillError(
                "aggregate_filled_quantity received fills linked to a different order_id.",
                expected_order_id=order_id,
                found_order_ids=sorted(set(mismatched)),
            )

    return float(sum(float(fill.quantity) for fill in fills_list))


# ============================================================================
# CORE CONSTRUCTION HELPERS
# ============================================================================


def fill_from_order(
    order: Order,
    *,
    fill_id: str,
    timestamp: TimestampLike,
    executed_price: PriceValue,
    executed_quantity: QuantityValue,
    cumulative_filled_quantity: Optional[QuantityValue] = None,
    fee: Optional[FeeValue] = None,
    fee_currency: Optional[str] = None,
    fill_type: Optional[FillType | str] = None,
    liquidity_side: Optional[LiquiditySide | str] = None,
    reference_price: Optional[PriceValue] = None,
    slippage_bps: Optional[float] = None,
    spread_bps: Optional[float] = None,
    latency_ms: Optional[float] = None,
    reason: Optional[str] = None,
    metadata: Optional[MetadataDict] = None,
) -> Fill:
    """
    Build a canonical ``Fill`` directly from an ``Order``.

    Parameters
    ----------
    cumulative_filled_quantity :
        Cumulative filled quantity on the order *including this fill*.
        If omitted, it is assumed this fill is the first and only fill observed
        so far for the order.
    """
    executed_qty = float(executed_quantity)
    if pd.isna(executed_qty) or executed_qty <= 0:
        raise FillError(
            "executed_quantity must be strictly positive.",
            executed_quantity=executed_quantity,
        )
    if executed_qty - float(order.quantity) > 1e-12:
        raise FillError(
            "A single fill cannot exceed the parent order quantity.",
            order_id=order.order_id,
            executed_quantity=executed_qty,
            order_quantity=order.quantity,
        )

    cumulative_qty = executed_qty if cumulative_filled_quantity is None else float(cumulative_filled_quantity)
    remaining_quantity = compute_remaining_quantity(order.quantity, cumulative_qty)

    if fill_type is None:
        fill_type_value = infer_fill_type(
            order_quantity=float(order.quantity),
            cumulative_filled_quantity=cumulative_qty,
        )
    else:
        fill_type_value = fill_type if isinstance(fill_type, FillType) else FillType(str(fill_type).lower())

    if slippage_bps is None and reference_price is not None:
        slippage_value: Optional[float] = compute_slippage_bps(
            side=order.side,
            executed_price=executed_price,
            reference_price=reference_price,
        )
    else:
        slippage_value = None if slippage_bps is None else float(slippage_bps)

    merged_metadata = dict(order.metadata)
    if metadata:
        merged_metadata.update(metadata)

    is_partial = remaining_quantity > 0.0
    return Fill(
        timestamp=timestamp,
        fill_id=fill_id,
        order_id=order.order_id,
        side=order.side,
        fill_type=fill_type_value,
        price=executed_price,
        quantity=executed_qty,
        symbol=order.symbol,
        timeframe=order.timeframe,
        exchange=order.exchange,
        notional=compute_fill_notional(executed_price, executed_qty),
        fee=fee,
        fee_currency=fee_currency,
        slippage_bps=slippage_value,
        spread_bps=spread_bps,
        latency_ms=latency_ms,
        liquidity_side=liquidity_side,
        remaining_quantity=remaining_quantity,
        is_partial=is_partial,
        reference_price=reference_price,
        reason=reason,
        metadata=merged_metadata,
    )


def fill_from_request(
    order: Order,
    request: ExecutionFillRequest,
    *,
    fill_id: str,
    cumulative_filled_quantity: Optional[QuantityValue] = None,
    default_fee_currency: Optional[str] = None,
    default_liquidity_side: Optional[LiquiditySide | str] = None,
    default_reason: Optional[str] = None,
    metadata: Optional[MetadataDict] = None,
) -> Fill:
    """
    Translate an execution fill request into a canonical immutable ``Fill``.
    """
    fee_currency = request.fee_currency
    if fee_currency is None and request.fee is not None:
        fee_currency = default_fee_currency

    liquidity_side = request.liquidity_side
    if liquidity_side is None:
        liquidity_side = default_liquidity_side

    merged_metadata = dict(request.metadata)
    if metadata:
        merged_metadata.update(metadata)

    return fill_from_order(
        order,
        fill_id=fill_id,
        timestamp=request.timestamp,
        executed_price=request.price,
        executed_quantity=request.quantity,
        cumulative_filled_quantity=cumulative_filled_quantity,
        fee=request.fee,
        fee_currency=fee_currency,
        fill_type=request.fill_type,
        liquidity_side=liquidity_side,
        reference_price=request.reference_price,
        slippage_bps=request.slippage_bps,
        spread_bps=request.spread_bps,
        latency_ms=request.latency_ms,
        reason=request.reason if request.reason is not None else default_reason,
        metadata=merged_metadata,
    )


def fills_from_order_requests(
    order: Order,
    requests: Sequence[ExecutionFillRequest] | Iterable[ExecutionFillRequest],
    *,
    fill_id_prefix: str = "fill",
    start_sequence: int = 1,
    default_fee_currency: str = DEFAULT_QUOTE_CURRENCY,
    default_liquidity_side: Optional[LiquiditySide | str] = None,
    default_reason: Optional[str] = None,
    metadata: Optional[MetadataDict] = None,
) -> list[Fill]:
    """
    Build a sequence of canonical fills for one order.

    Requests are interpreted in their provided order as the execution sequence.
    The cumulative filled quantity is tracked incrementally and validated
    against the parent order quantity.
    """
    generator = FillIdGenerator(prefix=fill_id_prefix, start=start_sequence)
    fills: list[Fill] = []
    cumulative_quantity = 0.0

    for request in requests:
        cumulative_quantity += float(request.quantity)
        fill = fill_from_request(
            order,
            request,
            fill_id=generator.next(),
            cumulative_filled_quantity=cumulative_quantity,
            default_fee_currency=default_fee_currency,
            default_liquidity_side=default_liquidity_side,
            default_reason=default_reason,
            metadata=metadata,
        )
        fills.append(fill)

    return fills


def fill_frame_from_fills(
    fills: Sequence[Fill] | Iterable[Fill],
    *,
    asset: Optional[str] = None,
    quote_currency: str = DEFAULT_QUOTE_CURRENCY,
    timezone: str = DEFAULT_TIMEZONE,
    dataset_name: Optional[str] = None,
    source: Optional[str] = None,
    generated_by: Optional[str] = None,
    fill_set_version: Optional[str] = None,
    metadata: Optional[MetadataDict] = None,
    validate_strict: bool = True,
) -> FillFrame:
    """
    Build a validated ``FillFrame`` from an iterable of fills.
    """
    fills_list = list(fills)
    if not fills_list:
        raise FillError("Cannot build FillFrame from an empty fill collection.")

    inferred_asset = asset if asset is not None else fills_list[0].symbol
    return FillFrame.from_fills(
        fills_list,
        asset=inferred_asset,
        quote_currency=quote_currency,
        timezone=timezone,
        dataset_name=dataset_name,
        source=source,
        generated_by=generated_by,
        fill_set_version=fill_set_version,
        metadata=metadata,
        validate_strict=validate_strict,
    )


def fill_frame_from_order_frame(
    order_frame: OrderFrame,
    fills: Sequence[Fill] | Iterable[Fill],
    *,
    generated_by: Optional[str] = None,
    fill_set_version: Optional[str] = None,
    metadata: Optional[MetadataDict] = None,
    validate_strict: bool = True,
    require_order_ids_subset: bool = True,
) -> FillFrame:
    """
    Build a validated ``FillFrame`` aligned to an existing ``OrderFrame``.
    """
    fills_list = list(fills)
    if not fills_list:
        raise FillError("Cannot build FillFrame from an empty fill collection.")

    data = pd.DataFrame([fill.to_dict() for fill in fills_list])
    return FillFrame.from_order_frame(
        order_frame,
        data,
        generated_by=generated_by,
        fill_set_version=fill_set_version,
        metadata=metadata,
        validate_strict=validate_strict,
        require_order_ids_subset=require_order_ids_subset,
    )


# ============================================================================
# ORDER LIFECYCLE HELPERS
# ============================================================================


def derive_order_status_from_fills(
    order: Order,
    fills: Sequence[Fill] | Iterable[Fill],
) -> OrderStatus:
    """
    Derive the next order lifecycle status from realized fills.
    """
    fills_list = list(fills)
    if not fills_list:
        return order.status

    cumulative_quantity = aggregate_filled_quantity(fills_list, order_id=order.order_id)
    remaining_quantity = compute_remaining_quantity(order.quantity, cumulative_quantity)

    if remaining_quantity == float(order.quantity):
        return order.status
    if remaining_quantity == 0.0:
        return OrderStatus.FILLED
    return OrderStatus.PARTIALLY_FILLED


def update_order_from_fills(
    order: Order,
    fills: Sequence[Fill] | Iterable[Fill],
    *,
    submitted_at: Optional[TimestampLike] = None,
    metadata_update: Optional[MetadataDict] = None,
) -> Order:
    """
    Return an immutable copy of the order with lifecycle state updated from fills.
    """
    fills_list = list(fills)
    if not fills_list:
        return order

    for fill in fills_list:
        if fill.order_id != order.order_id:
            raise OrderError(
                "Cannot update order from fills belonging to a different order_id.",
                order_id=order.order_id,
                fill_order_id=fill.order_id,
                fill_id=fill.fill_id,
            )

    next_status = derive_order_status_from_fills(order, fills_list)

    merged_metadata = dict(metadata_update or {})
    merged_metadata["filled_quantity"] = aggregate_filled_quantity(fills_list, order_id=order.order_id)
    merged_metadata["last_fill_timestamp"] = max(fill.timestamp for fill in fills_list)

    resolved_submitted_at = submitted_at
    if resolved_submitted_at is None:
        resolved_submitted_at = order.submitted_at or min(fill.timestamp for fill in fills_list)

    return order.with_status(
        next_status,
        submitted_at=resolved_submitted_at,
        metadata_update=merged_metadata,
    )


# ============================================================================
# STATEFUL BUILDER
# ============================================================================


class OrderFillBuilder:
    """
    Stateful fill builder for one or more orders.

    This class is useful in simulators where deterministic fill id continuity
    matters across many fill events.
    """

    def __init__(self, config: FillBuildConfig) -> None:
        self.config = config
        self._id_generator = FillIdGenerator(prefix=config.fill_id_prefix)

    def next_fill_id(self) -> str:
        return self._id_generator.next()

    def build_fill(
        self,
        order: Order,
        request: ExecutionFillRequest,
        *,
        cumulative_filled_quantity: Optional[QuantityValue] = None,
        metadata: Optional[MetadataDict] = None,
    ) -> Fill:
        merged_metadata = dict(self.config.metadata)
        if metadata:
            merged_metadata.update(metadata)

        return fill_from_request(
            order,
            request,
            fill_id=self._id_generator.next(),
            cumulative_filled_quantity=cumulative_filled_quantity,
            default_fee_currency=self.config.fee_currency,
            default_liquidity_side=self.config.default_liquidity_side,
            default_reason=self.config.default_reason,
            metadata=merged_metadata,
        )

    def build_fills(
        self,
        order: Order,
        requests: Sequence[ExecutionFillRequest] | Iterable[ExecutionFillRequest],
        *,
        metadata: Optional[MetadataDict] = None,
    ) -> list[Fill]:
        fills: list[Fill] = []
        cumulative_quantity = 0.0

        for request in requests:
            cumulative_quantity += float(request.quantity)
            fills.append(
                self.build_fill(
                    order,
                    request,
                    cumulative_filled_quantity=cumulative_quantity,
                    metadata=metadata,
                )
            )

        return fills

    def build_fill_frame(
        self,
        order_frame: OrderFrame,
        order_to_requests: dict[str, Sequence[ExecutionFillRequest] | Iterable[ExecutionFillRequest]],
        *,
        generated_by: Optional[str] = None,
        fill_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
        require_order_ids_subset: bool = True,
    ) -> FillFrame:
        """
        Build a validated ``FillFrame`` from a mapping ``order_id -> fill requests``.
        """
        orders_by_id = {order.order_id: order for order in order_frame.to_orders()}
        fills: list[Fill] = []

        for order_id, requests in order_to_requests.items():
            if order_id not in orders_by_id:
                raise FillError(
                    "Unknown order_id passed to OrderFillBuilder.build_fill_frame.",
                    order_id=order_id,
                )
            fills.extend(self.build_fills(orders_by_id[order_id], requests, metadata=metadata))

        return fill_frame_from_order_frame(
            order_frame,
            fills,
            generated_by=generated_by,
            fill_set_version=fill_set_version,
            metadata=metadata,
            validate_strict=validate_strict,
            require_order_ids_subset=require_order_ids_subset,
        )


__all__ = [
    "ExecutionFillRequest",
    "FillBuildConfig",
    "FillIdGenerator",
    "OrderFillBuilder",
    "compute_fill_notional",
    "compute_remaining_quantity",
    "infer_fill_type",
    "compute_slippage_bps",
    "aggregate_filled_quantity",
    "fill_from_order",
    "fill_from_request",
    "fills_from_order_requests",
    "fill_frame_from_fills",
    "fill_frame_from_order_frame",
    "derive_order_status_from_fills",
    "update_order_from_fills",
]