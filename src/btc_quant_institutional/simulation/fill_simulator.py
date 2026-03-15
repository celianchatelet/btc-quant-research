
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import pandas as pd

from btc_quant_institutional.core.constants import (
    COL_CLOSE,
    COL_HIGH,
    COL_LOW,
    COL_OPEN,
    COL_TIMESTAMP,
    COL_VOLUME,
    DEFAULT_QUOTE_CURRENCY,
)
from btc_quant_institutional.core.enums import (
    ExecutionStyle,
    FillType,
    LiquiditySide,
    OrderStatus,
    OrderType,
    Side,
    TimeInForce,
)
from btc_quant_institutional.core.exceptions import FillError, ValidationError
from btc_quant_institutional.core.types import MetadataDict, TimestampLike
from btc_quant_institutional.core.utils import to_timestamp
from btc_quant_institutional.domain.fills import Fill, FillFrame
from btc_quant_institutional.domain.market_data import MarketDataFrame
from btc_quant_institutional.domain.orders import Order, OrderFrame
from btc_quant_institutional.execution.fills import (
    FillIdGenerator,
    fill_frame_from_order_frame,
    fill_from_order,
    update_order_from_fills,
)
from btc_quant_institutional.execution.models.costs import (
    BaseCostModel,
    CostContext,
    ZeroCostModel,
)
from btc_quant_institutional.execution.models.latency import (
    BaseLatencyModel,
    LatencyContext,
    ZeroLatencyModel,
)
from btc_quant_institutional.execution.models.slippage import (
    BaseSlippageModel,
    FixedSlippageModel,
    SlippageContext,
)
from btc_quant_institutional.execution.models.spread import (
    BaseSpreadModel,
    FixedSpreadBpsModel,
)


# ============================================================================
# CONFIG / RESULT OBJECTS
# ============================================================================


@dataclass(frozen=True)
class FillSimulationConfig:
    """
    Fill simulation configuration.

    Parameters
    ----------
    execution_style :
        Default execution style for market-like orders.
    spread_model :
        Full-spread model. Default is zero spread.
    slippage_model :
        Slippage model. Default is zero slippage.
    cost_model :
        Cost model. Default is zero costs.
    latency_model :
        Latency model. Default is zero latency.
    max_bar_participation :
        Optional cap on executed quantity as a fraction of bar volume.
        Example: 0.10 means at most 10% of the bar volume can be filled.
    allow_partial_fills :
        Whether orders may be partially filled.
    apply_spread_to_limit_orders :
        Whether passive limit-style orders should still pay spread.
        Default False for a conservative-but-practical MVP.
    apply_slippage_to_limit_orders :
        Whether passive limit-style orders should still pay slippage.
        Default False.
    default_fee_currency :
        Fee currency passed into canonical fills.
    fill_id_prefix :
        Deterministic fill id prefix.
    generated_by :
        Optional provenance tag.
    metadata :
        Extensible simulator metadata.
    """

    execution_style: ExecutionStyle | str = ExecutionStyle.NEXT_BAR_OPEN
    spread_model: BaseSpreadModel = field(default_factory=lambda: FixedSpreadBpsModel(0.0))
    slippage_model: BaseSlippageModel = field(default_factory=lambda: FixedSlippageModel(0.0))
    cost_model: BaseCostModel = field(default_factory=ZeroCostModel)
    latency_model: BaseLatencyModel = field(default_factory=ZeroLatencyModel)
    max_bar_participation: Optional[float] = None
    allow_partial_fills: bool = True
    apply_spread_to_limit_orders: bool = False
    apply_slippage_to_limit_orders: bool = False
    default_fee_currency: str = DEFAULT_QUOTE_CURRENCY
    fill_id_prefix: str = "fill"
    generated_by: Optional[str] = "simulation.fill_simulator"
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.execution_style, ExecutionStyle):
            object.__setattr__(
                self,
                "execution_style",
                ExecutionStyle(str(self.execution_style).lower()),
            )

        if not isinstance(self.spread_model, BaseSpreadModel):
            raise ValidationError(
                "FillSimulationConfig.spread_model must be a BaseSpreadModel.",
                received_type=type(self.spread_model).__name__,
            )

        if not isinstance(self.slippage_model, BaseSlippageModel):
            raise ValidationError(
                "FillSimulationConfig.slippage_model must be a BaseSlippageModel.",
                received_type=type(self.slippage_model).__name__,
            )

        if not isinstance(self.cost_model, BaseCostModel):
            raise ValidationError(
                "FillSimulationConfig.cost_model must be a BaseCostModel.",
                received_type=type(self.cost_model).__name__,
            )

        if not isinstance(self.latency_model, BaseLatencyModel):
            raise ValidationError(
                "FillSimulationConfig.latency_model must be a BaseLatencyModel.",
                received_type=type(self.latency_model).__name__,
            )

        if self.max_bar_participation is not None:
            participation = float(self.max_bar_participation)
            if pd.isna(participation) or participation <= 0.0:
                raise ValidationError(
                    "FillSimulationConfig.max_bar_participation must be strictly positive when provided.",
                    max_bar_participation=self.max_bar_participation,
                )
            object.__setattr__(self, "max_bar_participation", participation)

        fee_currency = str(self.default_fee_currency).strip()
        if not fee_currency:
            raise ValidationError("FillSimulationConfig.default_fee_currency must be non-empty.")
        object.__setattr__(self, "default_fee_currency", fee_currency)

        prefix = str(self.fill_id_prefix).strip()
        if not prefix:
            raise ValidationError("FillSimulationConfig.fill_id_prefix must be non-empty.")
        object.__setattr__(self, "fill_id_prefix", prefix)


@dataclass(frozen=True)
class FillSimulationResult:
    """
    Result of simulating a single order against market data.
    """

    original_order: Order
    updated_order: Order
    fills: tuple[Fill, ...]
    eligible_timestamp: pd.Timestamp
    latency_ms: float
    terminal_reason: Optional[str] = None
    checked_bar_count: int = 0
    metadata: MetadataDict = field(default_factory=dict)

    @property
    def has_fills(self) -> bool:
        return len(self.fills) > 0

    @property
    def filled_quantity(self) -> float:
        return float(sum(fill.quantity for fill in self.fills))

    @property
    def remaining_quantity(self) -> float:
        return max(float(self.original_order.quantity) - self.filled_quantity, 0.0)

    @property
    def is_fully_filled(self) -> bool:
        return self.remaining_quantity == 0.0

    @property
    def last_fill_timestamp(self) -> Optional[pd.Timestamp]:
        if not self.fills:
            return None
        return max(fill.timestamp for fill in self.fills)

    def to_dict(self) -> dict[str, object]:
        return {
            "order_id": self.original_order.order_id,
            "fill_count": len(self.fills),
            "filled_quantity": self.filled_quantity,
            "remaining_quantity": self.remaining_quantity,
            "eligible_timestamp": self.eligible_timestamp,
            "latency_ms": self.latency_ms,
            "terminal_reason": self.terminal_reason,
            "checked_bar_count": self.checked_bar_count,
            "metadata": dict(self.metadata),
        }


# ============================================================================
# LOW-LEVEL HELPERS
# ============================================================================


def _bar_timestamp(row: pd.Series) -> pd.Timestamp:
    return to_timestamp(row[COL_TIMESTAMP], utc=True)


def _normalize_execution_style(style: ExecutionStyle | str) -> ExecutionStyle:
    if isinstance(style, ExecutionStyle):
        return style
    return ExecutionStyle(str(style).lower())


def _volatility_proxy_from_bar(bar: pd.Series) -> float:
    open_price = float(bar[COL_OPEN])
    high_price = float(bar[COL_HIGH])
    low_price = float(bar[COL_LOW])
    if open_price <= 0:
        return 0.0
    return max((high_price - low_price) / open_price, 0.0)


def _base_reference_price_from_bar(
    bar: pd.Series,
    *,
    execution_style: ExecutionStyle,
) -> float:
    open_price = float(bar[COL_OPEN])
    high_price = float(bar[COL_HIGH])
    low_price = float(bar[COL_LOW])
    close_price = float(bar[COL_CLOSE])

    if execution_style == ExecutionStyle.NEXT_BAR_OPEN:
        return open_price
    if execution_style == ExecutionStyle.SAME_BAR_CLOSE:
        return close_price
    if execution_style == ExecutionStyle.NEXT_BAR_VWAP:
        # OHLCV-only proxy for VWAP.
        return (open_price + high_price + low_price + close_price) / 4.0
    if execution_style == ExecutionStyle.MID:
        return 0.5 * (high_price + low_price)

    # CUSTOM falls back to close unless an upstream component injects its own logic.
    return close_price


def _limit_fill_price(
    order: Order,
    bar: pd.Series,
) -> float:
    """
    Conservative OHLC-based limit fill proxy.

    Buy limit:
    - if bar opens below the limit, assume execution at the better open price
    - otherwise execution at limit once touched

    Sell limit:
    - if bar opens above the limit, assume execution at the better open price
    - otherwise execution at limit once touched
    """
    if order.limit_price is None:
        raise FillError("Limit-style order requires limit_price.", order_id=order.order_id)

    open_price = float(bar[COL_OPEN])

    if order.side == Side.BUY:
        return min(open_price, float(order.limit_price))
    return max(open_price, float(order.limit_price))


def _stop_fill_price(
    order: Order,
    bar: pd.Series,
) -> float:
    """
    Conservative OHLC-based stop-market execution proxy.

    Buy stop:
    - if bar opens above the stop, assume execution at open (gap-through)
    - otherwise at stop

    Sell stop:
    - if bar opens below the stop, assume execution at open (gap-through)
    - otherwise at stop
    """
    if order.stop_price is None:
        raise FillError("Stop-style order requires stop_price.", order_id=order.order_id)

    open_price = float(bar[COL_OPEN])

    if order.side == Side.BUY:
        return max(open_price, float(order.stop_price))
    return min(open_price, float(order.stop_price))


def _order_triggers_on_bar(
    order: Order,
    bar: pd.Series,
    *,
    stop_limit_triggered: bool,
) -> tuple[bool, bool]:
    """
    Return ``(can_execute_on_bar, next_stop_limit_triggered)``.
    """
    high_price = float(bar[COL_HIGH])
    low_price = float(bar[COL_LOW])

    if order.order_type == OrderType.MARKET:
        return True, stop_limit_triggered

    if order.order_type == OrderType.LIMIT:
        if order.side == Side.BUY:
            return low_price <= float(order.limit_price), stop_limit_triggered
        return high_price >= float(order.limit_price), stop_limit_triggered

    if order.order_type == OrderType.STOP:
        if order.side == Side.BUY:
            return high_price >= float(order.stop_price), stop_limit_triggered
        return low_price <= float(order.stop_price), stop_limit_triggered

    if order.order_type == OrderType.STOP_LIMIT:
        triggered = stop_limit_triggered
        if not triggered:
            if order.side == Side.BUY:
                triggered = high_price >= float(order.stop_price)
            else:
                triggered = low_price <= float(order.stop_price)

        if not triggered:
            return False, False

        if order.side == Side.BUY:
            return low_price <= float(order.limit_price), True
        return high_price >= float(order.limit_price), True

    raise FillError(
        "Unsupported order type in fill simulator.",
        order_type=order.order_type.value,
        order_id=order.order_id,
    )


def _available_bar_quantity(
    bar: pd.Series,
    *,
    max_bar_participation: Optional[float],
) -> float:
    bar_volume = float(bar[COL_VOLUME])

    if max_bar_participation is None:
        return float("inf")

    if bar_volume <= 0.0:
        return 0.0

    return max(bar_volume * max_bar_participation, 0.0)


def _candidate_rows_for_order(
    order: Order,
    market_data: MarketDataFrame,
    *,
    eligible_timestamp: pd.Timestamp,
) -> pd.DataFrame:
    df = market_data.data
    rows = df[df[COL_TIMESTAMP] >= eligible_timestamp].copy()

    if order.expires_at is not None:
        expires_at = to_timestamp(order.expires_at, utc=True)
        rows = rows[rows[COL_TIMESTAMP] <= expires_at]

    if order.time_in_force == TimeInForce.IOC or order.time_in_force == TimeInForce.FOK:
        return rows.head(1).reset_index(drop=True)

    if order.time_in_force == TimeInForce.DAY:
        eligible_day = eligible_timestamp.normalize()
        day_end = eligible_day + pd.Timedelta(days=1)
        rows = rows[(rows[COL_TIMESTAMP] >= eligible_day) & (rows[COL_TIMESTAMP] < day_end)]

    return rows.reset_index(drop=True)


def _infer_liquidity_side(order: Order) -> LiquiditySide:
    if order.order_type == OrderType.MARKET or order.order_type == OrderType.STOP:
        return LiquiditySide.TAKER
    if order.order_type == OrderType.LIMIT:
        return LiquiditySide.MAKER
    return LiquiditySide.UNKNOWN


def _reference_price_for_order(
    order: Order,
    bar: pd.Series,
    *,
    execution_style: ExecutionStyle,
) -> float:
    if order.order_type == OrderType.MARKET:
        return _base_reference_price_from_bar(bar, execution_style=execution_style)

    if order.order_type == OrderType.LIMIT:
        return _limit_fill_price(order, bar)

    if order.order_type == OrderType.STOP:
        return _stop_fill_price(order, bar)

    if order.order_type == OrderType.STOP_LIMIT:
        return _limit_fill_price(order, bar)

    raise FillError(
        "Unsupported order type while computing reference price.",
        order_type=order.order_type.value,
        order_id=order.order_id,
    )


# ============================================================================
# CORE SIMULATION
# ============================================================================


def simulate_order_fills(
    order: Order,
    market_data: MarketDataFrame,
    *,
    config: Optional[FillSimulationConfig] = None,
    fill_id_generator: Optional[FillIdGenerator] = None,
    execution_style: Optional[ExecutionStyle | str] = None,
) -> FillSimulationResult:
    """
    Simulate canonical fills for a single order against OHLCV market data.

    Notes
    -----
    This function is intentionally conservative and bar-based:
    - market orders execute on the first eligible bar
    - limit / stop-style orders scan forward bar by bar until triggered
    - partial fills can be enforced through a volume participation cap
    """
    config = config or FillSimulationConfig()

    if market_data.symbol != order.symbol:
        raise FillError(
            "Order symbol differs from MarketDataFrame symbol.",
            order_symbol=order.symbol,
            market_symbol=market_data.symbol,
        )

    if market_data.timeframe != order.timeframe:
        raise FillError(
            "Order timeframe differs from MarketDataFrame timeframe.",
            order_timeframe=order.timeframe,
            market_timeframe=market_data.timeframe,
        )

    if market_data.exchange != order.exchange:
        raise FillError(
            "Order exchange differs from MarketDataFrame exchange.",
            order_exchange=order.exchange.value,
            market_exchange=market_data.exchange.value,
        )

    if not order.is_active and order.status != OrderStatus.SUBMITTED:
        raise FillError(
            "simulate_order_fills expects an active/submitted order.",
            order_id=order.order_id,
            order_status=order.status.value,
        )

    generator = fill_id_generator or FillIdGenerator(prefix=config.fill_id_prefix)
    resolved_execution_style = (
        _normalize_execution_style(execution_style)
        if execution_style is not None
        else config.execution_style
    )

    submitted_at = order.submitted_at if order.submitted_at is not None else order.timestamp

    latency_estimate = config.latency_model.estimate(
        submitted_at=submitted_at,
        context=LatencyContext(metadata=dict(config.metadata)),
    )
    eligible_timestamp = latency_estimate.effective_timestamp(submitted_at)

    rows = _candidate_rows_for_order(
        order,
        market_data,
        eligible_timestamp=eligible_timestamp,
    )

    fills: list[Fill] = []
    remaining_quantity = float(order.quantity)
    checked_bar_count = 0
    stop_limit_triggered = False
    terminal_reason: Optional[str] = None

    for _, bar in rows.iterrows():
        checked_bar_count += 1

        can_execute, stop_limit_triggered = _order_triggers_on_bar(
            order,
            bar,
            stop_limit_triggered=stop_limit_triggered,
        )
        if not can_execute:
            continue

        available_quantity = _available_bar_quantity(
            bar,
            max_bar_participation=config.max_bar_participation,
        )

        if available_quantity <= 0.0:
            if order.time_in_force in {TimeInForce.IOC, TimeInForce.FOK}:
                terminal_reason = "no_available_bar_liquidity"
                break
            continue

        if order.time_in_force == TimeInForce.FOK and available_quantity + 1e-12 < remaining_quantity:
            terminal_reason = "fok_cannot_complete"
            break

        executed_quantity = min(remaining_quantity, available_quantity)
        if executed_quantity <= 0.0:
            if order.time_in_force in {TimeInForce.IOC, TimeInForce.FOK}:
                terminal_reason = "no_executable_quantity"
                break
            continue

        if not config.allow_partial_fills and executed_quantity + 1e-12 < remaining_quantity:
            if order.time_in_force in {TimeInForce.IOC, TimeInForce.FOK}:
                terminal_reason = "partial_fills_disabled"
                break
            continue

        reference_price = _reference_price_for_order(
            order,
            bar,
            execution_style=resolved_execution_style,
        )

        liquidity_side = _infer_liquidity_side(order)

        apply_spread = (
            order.order_type in {OrderType.MARKET, OrderType.STOP}
            or config.apply_spread_to_limit_orders
        )
        apply_slippage = (
            order.order_type in {OrderType.MARKET, OrderType.STOP}
            or config.apply_slippage_to_limit_orders
        )

        spread_bps = (
            config.spread_model.spread_bps(reference_price, timestamp=_bar_timestamp(bar))
            if apply_spread
            else 0.0
        )

        participation_rate = None
        bar_volume = float(bar[COL_VOLUME])
        if bar_volume > 0:
            participation_rate = executed_quantity / bar_volume

        slippage_context = SlippageContext(
            quantity=executed_quantity,
            volatility=_volatility_proxy_from_bar(bar),
            participation_rate=participation_rate,
            bar_volume=bar_volume if bar_volume > 0 else None,
            latency_ms=latency_estimate.latency_ms,
            metadata={"order_id": order.order_id},
        )

        execution_price = reference_price
        if apply_spread:
            execution_price = config.spread_model.execution_price(
                execution_price,
                side=order.side,
                timestamp=_bar_timestamp(bar),
            )
        if apply_slippage:
            execution_price = config.slippage_model.execution_price(
                execution_price,
                side=order.side,
                context=slippage_context,
                timestamp=_bar_timestamp(bar),
            )

        used_slippage_bps = (
            config.slippage_model.slippage_bps(
                reference_price if not apply_spread else config.spread_model.execution_price(
                    reference_price,
                    side=order.side,
                    timestamp=_bar_timestamp(bar),
                ),
                side=order.side,
                context=slippage_context,
                timestamp=_bar_timestamp(bar),
            )
            if apply_slippage
            else 0.0
        )

        cost_breakdown = config.cost_model.breakdown(
            price=execution_price,
            quantity=executed_quantity,
            context=CostContext(
                side=order.side,
                liquidity_side=liquidity_side,
                metadata={"order_id": order.order_id},
            ),
        )

        cumulative_filled_quantity = float(sum(fill.quantity for fill in fills) + executed_quantity)

        fill_reason = f"simulated_{order.order_type.value}"
        fill = fill_from_order(
            order,
            fill_id=generator.next(),
            timestamp=_bar_timestamp(bar),
            executed_price=execution_price,
            executed_quantity=executed_quantity,
            cumulative_filled_quantity=cumulative_filled_quantity,
            fee=cost_breakdown.total_cost,
            fee_currency=config.default_fee_currency if cost_breakdown.total_cost > 0 else None,
            fill_type=(
                FillType.FULL
                if abs(cumulative_filled_quantity - float(order.quantity)) <= 1e-12
                else FillType.PARTIAL
            ),
            liquidity_side=liquidity_side,
            reference_price=reference_price,
            slippage_bps=used_slippage_bps,
            spread_bps=spread_bps,
            latency_ms=latency_estimate.latency_ms,
            reason=fill_reason,
            metadata={
                **dict(config.metadata),
                "generated_by": config.generated_by,
                "execution_style": resolved_execution_style.value,
                "cost_breakdown": cost_breakdown.to_dict(),
            },
        )
        fills.append(fill)

        remaining_quantity = max(remaining_quantity - executed_quantity, 0.0)

        if remaining_quantity == 0.0:
            terminal_reason = "fully_filled"
            break

        if order.time_in_force == TimeInForce.IOC:
            terminal_reason = "ioc_remainder_cancelled"
            break

    if fills:
        updated_order = update_order_from_fills(order, fills, submitted_at=submitted_at)
        if remaining_quantity > 0.0:
            if order.time_in_force == TimeInForce.DAY and len(rows) > 0 and checked_bar_count >= len(rows):
                updated_order = updated_order.with_status(
                    OrderStatus.EXPIRED,
                    metadata_update={"terminal_reason": "day_order_expired_partially_filled"},
                )
                terminal_reason = terminal_reason or "day_order_expired_partially_filled"
            elif order.time_in_force == TimeInForce.FOK:
                # Defensive fallback. Normally FOK would not partially fill here.
                updated_order = updated_order.with_status(
                    OrderStatus.CANCELLED,
                    metadata_update={"terminal_reason": "fok_not_completed"},
                )
                terminal_reason = terminal_reason or "fok_not_completed"
        else:
            updated_order = updated_order.with_status(
                OrderStatus.FILLED,
                submitted_at=submitted_at,
                metadata_update={"terminal_reason": terminal_reason or "fully_filled"},
            )
    else:
        if order.time_in_force in {TimeInForce.IOC, TimeInForce.FOK} and checked_bar_count > 0:
            updated_order = order.with_status(
                OrderStatus.CANCELLED,
                submitted_at=submitted_at,
                metadata_update={"terminal_reason": terminal_reason or "cancelled_unfilled"},
            )
            terminal_reason = terminal_reason or "cancelled_unfilled"
        elif order.time_in_force == TimeInForce.DAY and len(rows) > 0 and checked_bar_count >= len(rows):
            updated_order = order.with_status(
                OrderStatus.EXPIRED,
                submitted_at=submitted_at,
                metadata_update={"terminal_reason": "day_order_expired_unfilled"},
            )
            terminal_reason = "day_order_expired_unfilled"
        else:
            updated_order = order.with_status(
                order.status if order.status != OrderStatus.CREATED else OrderStatus.SUBMITTED,
                submitted_at=submitted_at,
                metadata_update={"terminal_reason": terminal_reason},
            )

    return FillSimulationResult(
        original_order=order,
        updated_order=updated_order,
        fills=tuple(fills),
        eligible_timestamp=eligible_timestamp,
        latency_ms=latency_estimate.latency_ms,
        terminal_reason=terminal_reason,
        checked_bar_count=checked_bar_count,
        metadata={
            "generated_by": config.generated_by,
            "execution_style": resolved_execution_style.value,
        },
    )


# ============================================================================
# BATCH HELPERS
# ============================================================================


def simulate_order_frame_fills(
    order_frame: OrderFrame,
    market_data: MarketDataFrame,
    *,
    config: Optional[FillSimulationConfig] = None,
    execution_style: Optional[ExecutionStyle | str] = None,
    generated_by: Optional[str] = None,
    fill_set_version: Optional[str] = None,
    metadata: Optional[MetadataDict] = None,
    validate_strict: bool = True,
    require_order_ids_subset: bool = True,
) -> tuple[list[FillSimulationResult], Optional[FillFrame]]:
    """
    Simulate fills for a full OrderFrame.

    Returns
    -------
    tuple[list[FillSimulationResult], Optional[FillFrame]]
        The per-order simulation results and, if at least one fill exists,
        a validated canonical FillFrame.
    """
    config = config or FillSimulationConfig()
    generator = FillIdGenerator(prefix=config.fill_id_prefix)

    results: list[FillSimulationResult] = []
    all_fills: list[Fill] = []

    for order in order_frame.to_orders():
        result = simulate_order_fills(
            order,
            market_data,
            config=config,
            fill_id_generator=generator,
            execution_style=execution_style,
        )
        results.append(result)
        all_fills.extend(result.fills)

    if not all_fills:
        return results, None

    fill_frame = fill_frame_from_order_frame(
        order_frame,
        all_fills,
        generated_by=generated_by or config.generated_by,
        fill_set_version=fill_set_version,
        metadata=metadata,
        validate_strict=validate_strict,
        require_order_ids_subset=require_order_ids_subset,
    )
    return results, fill_frame


__all__ = [
    "FillSimulationConfig",
    "FillSimulationResult",
    "simulate_order_fills",
    "simulate_order_frame_fills",
]