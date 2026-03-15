
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import pandas as pd

from btc_quant_institutional.core.enums import OrderStatus
from btc_quant_institutional.core.exceptions import FillError, OrderError, StateError, ValidationError
from btc_quant_institutional.core.types import MetadataDict, TimestampLike
from btc_quant_institutional.core.utils import to_timestamp
from btc_quant_institutional.domain.fills import Fill, FillFrame
from btc_quant_institutional.domain.market_data import MarketDataFrame
from btc_quant_institutional.domain.orders import Order, OrderFrame
from btc_quant_institutional.execution.fills import FillIdGenerator, fill_frame_from_order_frame
from btc_quant_institutional.simulation.fill_simulator import (
    FillSimulationConfig,
    FillSimulationResult,
    simulate_order_fills,
)


# ============================================================================
# CONFIG / SNAPSHOT OBJECTS
# ============================================================================


@dataclass(frozen=True)
class BrokerSimulatorConfig:
    """
    Broker simulator configuration.

    Parameters
    ----------
    fill_simulation_config :
        Configuration passed to the underlying fill simulator.
    auto_submit_on_accept :
        If True, created orders are automatically moved to SUBMITTED state
        when accepted by the broker.
    reject_duplicate_order_ids :
        If True, accepting an already-known order_id raises an error.
        Otherwise, the existing order is replaced.
    generated_by :
        Optional provenance tag for produced artifacts.
    metadata :
        Extensible simulator metadata.
    """

    fill_simulation_config: FillSimulationConfig = field(default_factory=FillSimulationConfig)
    auto_submit_on_accept: bool = True
    reject_duplicate_order_ids: bool = True
    generated_by: Optional[str] = "simulation.broker_simulator"
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.fill_simulation_config, FillSimulationConfig):
            raise ValidationError(
                "BrokerSimulatorConfig.fill_simulation_config must be a FillSimulationConfig.",
                received_type=type(self.fill_simulation_config).__name__,
            )


@dataclass(frozen=True)
class BrokerOrderState:
    """
    Canonical broker-side state for one order.
    """

    order: Order
    fills: tuple[Fill, ...] = ()
    accepted_at: Optional[pd.Timestamp] = None
    last_updated_at: Optional[pd.Timestamp] = None
    terminal_reason: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    @property
    def order_id(self) -> str:
        return self.order.order_id

    @property
    def status(self) -> OrderStatus:
        return self.order.status

    @property
    def is_active(self) -> bool:
        return self.order.status in {
            OrderStatus.CREATED,
            OrderStatus.SUBMITTED,
            OrderStatus.PARTIALLY_FILLED,
        }

    @property
    def is_terminal(self) -> bool:
        return self.order.status in {
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
            OrderStatus.EXPIRED,
        }

    @property
    def filled_quantity(self) -> float:
        return float(sum(fill.quantity for fill in self.fills))

    @property
    def remaining_quantity(self) -> float:
        return max(float(self.order.quantity) - self.filled_quantity, 0.0)

    @property
    def fill_count(self) -> int:
        return len(self.fills)

    def to_dict(self) -> dict[str, object]:
        return {
            "order_id": self.order.order_id,
            "status": self.order.status.value,
            "accepted_at": self.accepted_at,
            "last_updated_at": self.last_updated_at,
            "fill_count": self.fill_count,
            "filled_quantity": self.filled_quantity,
            "remaining_quantity": self.remaining_quantity,
            "terminal_reason": self.terminal_reason,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class BrokerSimulationStep:
    """
    Result of simulating the broker against one market-data slice.
    """

    timestamp_min: pd.Timestamp
    timestamp_max: pd.Timestamp
    processed_order_count: int
    fill_count: int
    updated_order_count: int
    results: tuple[FillSimulationResult, ...]
    metadata: MetadataDict = field(default_factory=dict)

    @property
    def has_fills(self) -> bool:
        return self.fill_count > 0

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp_min": self.timestamp_min,
            "timestamp_max": self.timestamp_max,
            "processed_order_count": self.processed_order_count,
            "fill_count": self.fill_count,
            "updated_order_count": self.updated_order_count,
            "result_count": len(self.results),
            "metadata": dict(self.metadata),
        }


# ============================================================================
# CORE BROKER SIMULATOR
# ============================================================================


class BrokerSimulator:
    """
    Deterministic broker simulator managing order state and fills over time.

    Typical usage
    -------------
    1. accept orders
    2. optionally submit / cancel some of them
    3. process market data
    4. inspect updated orders and generated fills
    """

    def __init__(self, config: Optional[BrokerSimulatorConfig] = None) -> None:
        self.config = config or BrokerSimulatorConfig()
        self._states: dict[str, BrokerOrderState] = {}
        self._fill_id_generator = FillIdGenerator(
            prefix=self.config.fill_simulation_config.fill_id_prefix
        )

    # ---------------------------------------------------------------------
    # Internal helpers
    # ---------------------------------------------------------------------

    def _now(self, timestamp: Optional[TimestampLike]) -> pd.Timestamp:
        return to_timestamp(
            pd.Timestamp.utcnow() if timestamp is None else timestamp,
            utc=True,
        )

    def _get_state(self, order_id: str) -> BrokerOrderState:
        if order_id not in self._states:
            raise OrderError("Unknown order_id in broker simulator.", order_id=order_id)
        return self._states[order_id]

    def _set_state(self, state: BrokerOrderState) -> None:
        self._states[state.order_id] = state

    def _rebuild_state(
        self,
        state: BrokerOrderState,
        *,
        order: Optional[Order] = None,
        fills: Optional[Sequence[Fill]] = None,
        accepted_at: Optional[pd.Timestamp] = None,
        last_updated_at: Optional[pd.Timestamp] = None,
        terminal_reason: Optional[str] = None,
        metadata_update: Optional[MetadataDict] = None,
    ) -> BrokerOrderState:
        merged_metadata = dict(state.metadata)
        if metadata_update:
            merged_metadata.update(metadata_update)

        return BrokerOrderState(
            order=order if order is not None else state.order,
            fills=tuple(fills) if fills is not None else state.fills,
            accepted_at=accepted_at if accepted_at is not None else state.accepted_at,
            last_updated_at=last_updated_at if last_updated_at is not None else state.last_updated_at,
            terminal_reason=terminal_reason if terminal_reason is not None else state.terminal_reason,
            metadata=merged_metadata,
        )

    # ---------------------------------------------------------------------
    # Public state inspection
    # ---------------------------------------------------------------------

    @property
    def n_orders(self) -> int:
        return len(self._states)

    @property
    def order_ids(self) -> list[str]:
        return sorted(self._states.keys())

    def has_order(self, order_id: str) -> bool:
        return order_id in self._states

    def get_order(self, order_id: str) -> Order:
        return self._get_state(order_id).order

    def get_state(self, order_id: str) -> BrokerOrderState:
        return self._get_state(order_id)

    def get_fills(self, order_id: str) -> tuple[Fill, ...]:
        return self._get_state(order_id).fills

    def list_states(self) -> list[BrokerOrderState]:
        return [self._states[order_id] for order_id in self.order_ids]

    def active_states(self) -> list[BrokerOrderState]:
        return [state for state in self.list_states() if state.is_active]

    def terminal_states(self) -> list[BrokerOrderState]:
        return [state for state in self.list_states() if state.is_terminal]

    def status_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for state in self._states.values():
            key = state.order.status.value
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items()))

    # ---------------------------------------------------------------------
    # Order lifecycle management
    # ---------------------------------------------------------------------

    def accept_order(
        self,
        order: Order,
        *,
        accepted_at: Optional[TimestampLike] = None,
        metadata: Optional[MetadataDict] = None,
    ) -> BrokerOrderState:
        """
        Accept an order into the broker-managed book.
        """
        accepted_ts = self._now(accepted_at)

        if self.has_order(order.order_id):
            if self.config.reject_duplicate_order_ids:
                raise OrderError(
                    "BrokerSimulator received duplicate order_id.",
                    order_id=order.order_id,
                )

        broker_order = order
        if self.config.auto_submit_on_accept and order.status == OrderStatus.CREATED:
            broker_order = order.with_status(
                OrderStatus.SUBMITTED,
                submitted_at=accepted_ts,
                metadata_update={"accepted_by_broker": True},
            )

        state = BrokerOrderState(
            order=broker_order,
            fills=(),
            accepted_at=accepted_ts,
            last_updated_at=accepted_ts,
            terminal_reason=None,
            metadata={
                **dict(self.config.metadata),
                **(metadata or {}),
            },
        )
        self._set_state(state)
        return state

    def accept_orders(
        self,
        orders: Sequence[Order] | Iterable[Order],
        *,
        accepted_at: Optional[TimestampLike] = None,
        metadata: Optional[MetadataDict] = None,
    ) -> list[BrokerOrderState]:
        """
        Accept a batch of orders into the broker-managed book.
        """
        return [
            self.accept_order(order, accepted_at=accepted_at, metadata=metadata)
            for order in orders
        ]

    def accept_order_frame(
        self,
        order_frame: OrderFrame,
        *,
        accepted_at: Optional[TimestampLike] = None,
        metadata: Optional[MetadataDict] = None,
    ) -> list[BrokerOrderState]:
        """
        Accept all orders from a canonical OrderFrame.
        """
        return self.accept_orders(
            order_frame.to_orders(),
            accepted_at=accepted_at,
            metadata=metadata,
        )

    def submit_order(
        self,
        order_id: str,
        *,
        submitted_at: Optional[TimestampLike] = None,
        metadata_update: Optional[MetadataDict] = None,
    ) -> BrokerOrderState:
        """
        Move a created order to SUBMITTED state.
        """
        state = self._get_state(order_id)
        if state.order.status not in {OrderStatus.CREATED, OrderStatus.SUBMITTED}:
            raise StateError(
                "Only CREATED or SUBMITTED orders can be submitted.",
                order_id=order_id,
                current_status=state.order.status.value,
            )

        submitted_ts = self._now(submitted_at)
        updated_order = state.order.with_status(
            OrderStatus.SUBMITTED,
            submitted_at=submitted_ts,
            metadata_update=metadata_update,
        )
        new_state = self._rebuild_state(
            state,
            order=updated_order,
            last_updated_at=submitted_ts,
        )
        self._set_state(new_state)
        return new_state

    def cancel_order(
        self,
        order_id: str,
        *,
        cancelled_at: Optional[TimestampLike] = None,
        reason: Optional[str] = None,
        metadata_update: Optional[MetadataDict] = None,
    ) -> BrokerOrderState:
        """
        Cancel a broker-held order.
        """
        state = self._get_state(order_id)

        if state.is_terminal:
            raise StateError(
                "Cannot cancel a terminal order.",
                order_id=order_id,
                current_status=state.order.status.value,
            )

        cancelled_ts = self._now(cancelled_at)
        merged_update = dict(metadata_update or {})
        if reason is not None:
            merged_update["cancel_reason"] = reason

        updated_order = state.order.with_status(
            OrderStatus.CANCELLED,
            submitted_at=state.order.submitted_at if state.order.submitted_at is not None else cancelled_ts,
            metadata_update=merged_update,
        )
        new_state = self._rebuild_state(
            state,
            order=updated_order,
            last_updated_at=cancelled_ts,
            terminal_reason=reason or "cancelled",
        )
        self._set_state(new_state)
        return new_state

    def expire_order(
        self,
        order_id: str,
        *,
        expired_at: Optional[TimestampLike] = None,
        reason: Optional[str] = None,
        metadata_update: Optional[MetadataDict] = None,
    ) -> BrokerOrderState:
        """
        Expire a broker-held order.
        """
        state = self._get_state(order_id)

        if state.is_terminal:
            raise StateError(
                "Cannot expire a terminal order.",
                order_id=order_id,
                current_status=state.order.status.value,
            )

        expired_ts = self._now(expired_at)
        merged_update = dict(metadata_update or {})
        if reason is not None:
            merged_update["expiry_reason"] = reason

        updated_order = state.order.with_status(
            OrderStatus.EXPIRED,
            submitted_at=state.order.submitted_at if state.order.submitted_at is not None else expired_ts,
            metadata_update=merged_update,
        )
        new_state = self._rebuild_state(
            state,
            order=updated_order,
            last_updated_at=expired_ts,
            terminal_reason=reason or "expired",
        )
        self._set_state(new_state)
        return new_state

    def reset(self) -> None:
        """
        Remove all broker-held state.
        """
        self._states.clear()
        self._fill_id_generator = FillIdGenerator(
            prefix=self.config.fill_simulation_config.fill_id_prefix
        )

    # ---------------------------------------------------------------------
    # Market-data processing
    # ---------------------------------------------------------------------

    def process_market_data(
        self,
        market_data: MarketDataFrame,
        *,
        order_ids: Optional[Sequence[str]] = None,
        execution_style=None,
    ) -> BrokerSimulationStep:
        """
        Process market data against active broker-held orders.

        Only orders in CREATED / SUBMITTED / PARTIALLY_FILLED states are
        processed. Terminal orders are ignored.
        """
        if market_data.n_rows == 0:
            raise FillError("BrokerSimulator.process_market_data received empty market data.")

        target_states: list[BrokerOrderState]
        if order_ids is None:
            target_states = self.active_states()
        else:
            target_states = []
            for order_id in order_ids:
                state = self._get_state(order_id)
                if state.is_active:
                    target_states.append(state)

        results: list[FillSimulationResult] = []
        updated_order_count = 0
        fill_count = 0

        for state in target_states:
            order = state.order

            if order.status == OrderStatus.CREATED:
                # conservative fallback if auto_submit_on_accept=False
                submit_ts = state.accepted_at or market_data.start_timestamp
                submitted_state = self.submit_order(
                    order.order_id,
                    submitted_at=submit_ts,
                    metadata_update={"auto_submitted_during_processing": True},
                )
                state = submitted_state
                order = submitted_state.order

            result = simulate_order_fills(
                order,
                market_data,
                config=self.config.fill_simulation_config,
                fill_id_generator=self._fill_id_generator,
                execution_style=execution_style,
            )

            if result.updated_order != state.order or result.fills:
                updated_order_count += 1

            if result.fills:
                fill_count += len(result.fills)

            combined_fills = tuple(state.fills) + tuple(result.fills)
            rebuilt_state = self._rebuild_state(
                state,
                order=result.updated_order,
                fills=combined_fills,
                last_updated_at=(
                    result.last_fill_timestamp
                    if result.last_fill_timestamp is not None
                    else market_data.end_timestamp
                ),
                terminal_reason=result.terminal_reason,
                metadata_update={
                    "last_processed_market_start": market_data.start_timestamp,
                    "last_processed_market_end": market_data.end_timestamp,
                    "last_checked_bar_count": result.checked_bar_count,
                    "eligible_timestamp": result.eligible_timestamp,
                    "latency_ms": result.latency_ms,
                },
            )
            self._set_state(rebuilt_state)
            results.append(result)

        return BrokerSimulationStep(
            timestamp_min=market_data.start_timestamp,
            timestamp_max=market_data.end_timestamp,
            processed_order_count=len(target_states),
            fill_count=fill_count,
            updated_order_count=updated_order_count,
            results=tuple(results),
            metadata={
                "generated_by": self.config.generated_by,
                "active_order_count_after_processing": len(self.active_states()),
                "terminal_order_count_after_processing": len(self.terminal_states()),
            },
        )

    # ---------------------------------------------------------------------
    # Canonical export helpers
    # ---------------------------------------------------------------------

    def orders(self) -> list[Order]:
        """
        Return current canonical order snapshots.
        """
        return [state.order for state in self.list_states()]

    def fills(self) -> list[Fill]:
        """
        Return all canonical fills held by the broker.
        """
        all_fills: list[Fill] = []
        for state in self.list_states():
            all_fills.extend(state.fills)
        return all_fills

    def to_order_frame(
        self,
        *,
        asset: Optional[str] = None,
        quote_currency: Optional[str] = None,
        timezone: Optional[str] = None,
        dataset_name: Optional[str] = None,
        source: Optional[str] = None,
        generated_by: Optional[str] = None,
        order_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
    ) -> OrderFrame:
        """
        Export current broker-held orders as a canonical OrderFrame.

        All orders must share symbol / timeframe / exchange.
        """
        orders = self.orders()
        if not orders:
            raise OrderError("Cannot build OrderFrame from empty broker state.")

        return OrderFrame.from_orders(
            orders,
            asset=asset or orders[0].symbol,
            quote_currency=quote_currency or self.config.fill_simulation_config.default_fee_currency,
            timezone=timezone or "UTC",
            dataset_name=dataset_name,
            source=source,
            generated_by=generated_by or self.config.generated_by,
            order_set_version=order_set_version,
            metadata=metadata,
            validate_strict=validate_strict,
        )

    def to_fill_frame(
        self,
        *,
        order_frame: Optional[OrderFrame] = None,
        generated_by: Optional[str] = None,
        fill_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
        require_order_ids_subset: bool = True,
    ) -> FillFrame:
        """
        Export broker-held fills as a canonical FillFrame.

        If ``order_frame`` is not provided, it is rebuilt from the current
        broker-held orders.
        """
        fills = self.fills()
        if not fills:
            raise FillError("Cannot build FillFrame from empty broker fill state.")

        resolved_order_frame = order_frame or self.to_order_frame(
            generated_by=generated_by or self.config.generated_by,
            metadata={"rebuilt_from_broker": True},
            validate_strict=validate_strict,
        )

        return fill_frame_from_order_frame(
            resolved_order_frame,
            fills,
            generated_by=generated_by or self.config.generated_by,
            fill_set_version=fill_set_version,
            metadata=metadata,
            validate_strict=validate_strict,
            require_order_ids_subset=require_order_ids_subset,
        )


# ============================================================================
# ONE-SHOT HELPERS
# ============================================================================


def simulate_broker_on_order_frame(
    order_frame: OrderFrame,
    market_data: MarketDataFrame,
    *,
    config: Optional[BrokerSimulatorConfig] = None,
    execution_style=None,
    fill_set_version: Optional[str] = None,
    metadata: Optional[MetadataDict] = None,
    validate_strict: bool = True,
    require_order_ids_subset: bool = True,
) -> tuple[BrokerSimulator, BrokerSimulationStep, Optional[FillFrame]]:
    """
    Convenience helper for a one-shot broker simulation run.
    """
    broker = BrokerSimulator(config=config)
    broker.accept_order_frame(order_frame, accepted_at=market_data.start_timestamp)
    step = broker.process_market_data(
        market_data,
        execution_style=execution_style,
    )

    fill_frame: Optional[FillFrame]
    if broker.fills():
        fill_frame = broker.to_fill_frame(
            order_frame=order_frame,
            generated_by=broker.config.generated_by,
            fill_set_version=fill_set_version,
            metadata=metadata,
            validate_strict=validate_strict,
            require_order_ids_subset=require_order_ids_subset,
        )
    else:
        fill_frame = None

    return broker, step, fill_frame


__all__ = [
    "BrokerSimulatorConfig",
    "BrokerOrderState",
    "BrokerSimulationStep",
    "BrokerSimulator",
    "simulate_broker_on_order_frame",
]