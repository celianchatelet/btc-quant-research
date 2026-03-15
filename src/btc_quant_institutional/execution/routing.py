
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import pandas as pd

from btc_quant_institutional.core.enums import Exchange, ExecutionStyle, OrderStatus
from btc_quant_institutional.core.exceptions import OrderError, ValidationError
from btc_quant_institutional.core.types import MetadataDict, Symbol, Timeframe, TimestampLike
from btc_quant_institutional.core.utils import to_timestamp
from btc_quant_institutional.domain.orders import Order, OrderFrame


# ============================================================================
# LOW-LEVEL HELPERS
# ============================================================================


def _normalize_exchange(exchange: Exchange | str) -> Exchange:
    if isinstance(exchange, Exchange):
        return exchange
    return Exchange(str(exchange).lower())


def _normalize_execution_style(style: ExecutionStyle | str) -> ExecutionStyle:
    if isinstance(style, ExecutionStyle):
        return style
    return ExecutionStyle(str(style).lower())


def _validate_non_empty_string(value: str, *, field_name: str) -> str:
    normalized = str(value).strip()
    if not normalized:
        raise ValidationError(f"{field_name} must be non-empty.", **{field_name: value})
    return normalized


def _validate_score(value: float, *, field_name: str = "score") -> float:
    score = float(value)
    if pd.isna(score):
        raise ValidationError(f"{field_name} must be finite.", **{field_name: value})
    return score


# ============================================================================
# REQUEST / DECISION OBJECTS
# ============================================================================


@dataclass(frozen=True)
class RoutingRequest:
    """
    Execution routing request.

    Parameters
    ----------
    timestamp :
        Routing decision timestamp.
    order_id :
        Canonical order identifier.
    symbol :
        Instrument symbol.
    timeframe :
        Data / decision timeframe.
    exchange :
        Current or default exchange attached to the order.
    execution_style :
        Preferred execution style.
    allow_exchange_override :
        Whether the routing policy is allowed to change the order exchange.
    metadata :
        Extensible routing context.
    """

    timestamp: TimestampLike
    order_id: str
    symbol: Symbol
    timeframe: Timeframe
    exchange: Exchange | str
    execution_style: ExecutionStyle | str = ExecutionStyle.NEXT_BAR_OPEN
    allow_exchange_override: bool = True
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", to_timestamp(self.timestamp, utc=True))
        object.__setattr__(self, "order_id", _validate_non_empty_string(self.order_id, field_name="order_id"))
        object.__setattr__(self, "symbol", _validate_non_empty_string(self.symbol, field_name="symbol"))
        object.__setattr__(self, "timeframe", _validate_non_empty_string(self.timeframe, field_name="timeframe"))
        object.__setattr__(self, "exchange", _normalize_exchange(self.exchange))
        object.__setattr__(self, "execution_style", _normalize_execution_style(self.execution_style))

    @classmethod
    def from_order(
        cls,
        order: Order,
        *,
        execution_style: ExecutionStyle | str = ExecutionStyle.NEXT_BAR_OPEN,
        allow_exchange_override: bool = True,
        metadata: Optional[MetadataDict] = None,
    ) -> "RoutingRequest":
        merged_metadata = dict(order.metadata)
        if metadata:
            merged_metadata.update(metadata)

        return cls(
            timestamp=order.submitted_at if order.submitted_at is not None else order.timestamp,
            order_id=order.order_id,
            symbol=order.symbol,
            timeframe=order.timeframe,
            exchange=order.exchange,
            execution_style=execution_style,
            allow_exchange_override=allow_exchange_override,
            metadata=merged_metadata,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp": self.timestamp,
            "order_id": self.order_id,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "exchange": self.exchange.value,
            "execution_style": self.execution_style.value,
            "allow_exchange_override": self.allow_exchange_override,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class RouteCandidate:
    """
    Candidate route scored by a routing policy.

    Parameters
    ----------
    exchange :
        Venue candidate.
    execution_style :
        Proposed execution style.
    score :
        Higher is better.
    reason :
        Optional human-readable explanation.
    metadata :
        Extensible metadata.
    """

    exchange: Exchange | str
    execution_style: ExecutionStyle | str = ExecutionStyle.NEXT_BAR_OPEN
    score: float = 0.0
    reason: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "exchange", _normalize_exchange(self.exchange))
        object.__setattr__(self, "execution_style", _normalize_execution_style(self.execution_style))
        object.__setattr__(self, "score", _validate_score(self.score))

    def to_dict(self) -> dict[str, object]:
        return {
            "exchange": self.exchange.value,
            "execution_style": self.execution_style.value,
            "score": self.score,
            "reason": self.reason,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class RoutingDecision:
    """
    Canonical routing decision.

    Parameters
    ----------
    timestamp :
        Decision timestamp.
    order_id :
        Order identifier.
    selected_exchange :
        Chosen execution venue.
    execution_style :
        Chosen execution style.
    policy_name :
        Policy that produced the decision.
    score :
        Optional score of the selected route.
    ranked_candidates :
        Optional ranked route candidates.
    reason :
        Optional explanation.
    metadata :
        Extensible metadata.
    """

    timestamp: TimestampLike
    order_id: str
    selected_exchange: Exchange | str
    execution_style: ExecutionStyle | str
    policy_name: str
    score: Optional[float] = None
    ranked_candidates: tuple[RouteCandidate, ...] = ()
    reason: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", to_timestamp(self.timestamp, utc=True))
        object.__setattr__(self, "order_id", _validate_non_empty_string(self.order_id, field_name="order_id"))
        object.__setattr__(self, "selected_exchange", _normalize_exchange(self.selected_exchange))
        object.__setattr__(self, "execution_style", _normalize_execution_style(self.execution_style))
        object.__setattr__(self, "policy_name", _validate_non_empty_string(self.policy_name, field_name="policy_name"))

        if self.score is not None:
            object.__setattr__(self, "score", _validate_score(self.score))

        normalized_candidates: list[RouteCandidate] = []
        for candidate in self.ranked_candidates:
            if not isinstance(candidate, RouteCandidate):
                raise ValidationError(
                    "ranked_candidates must only contain RouteCandidate instances.",
                    received_type=type(candidate).__name__,
                )
            normalized_candidates.append(candidate)
        object.__setattr__(self, "ranked_candidates", tuple(normalized_candidates))

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp": self.timestamp,
            "order_id": self.order_id,
            "selected_exchange": self.selected_exchange.value,
            "execution_style": self.execution_style.value,
            "policy_name": self.policy_name,
            "score": self.score,
            "ranked_candidates": [candidate.to_dict() for candidate in self.ranked_candidates],
            "reason": self.reason,
            "metadata": dict(self.metadata),
        }


# ============================================================================
# POLICY INTERFACE
# ============================================================================


class BaseRoutingPolicy(ABC):
    """
    Abstract base class for routing policies.
    """

    @property
    def policy_name(self) -> str:
        return self.__class__.__name__

    @abstractmethod
    def route(self, request: RoutingRequest) -> RoutingDecision:
        """
        Produce a routing decision for a single order request.
        """

    def route_order(
        self,
        order: Order,
        *,
        execution_style: ExecutionStyle | str = ExecutionStyle.NEXT_BAR_OPEN,
        allow_exchange_override: bool = True,
        metadata: Optional[MetadataDict] = None,
    ) -> RoutingDecision:
        request = RoutingRequest.from_order(
            order,
            execution_style=execution_style,
            allow_exchange_override=allow_exchange_override,
            metadata=metadata,
        )
        return self.route(request)


# ============================================================================
# MVP ROUTING POLICIES
# ============================================================================


@dataclass
class StaticExchangeRoutingPolicy(BaseRoutingPolicy):
    """
    Always route to the same exchange.

    If exchange override is not allowed, the original order exchange is kept.
    """

    exchange: Exchange | str
    execution_style: ExecutionStyle | str = ExecutionStyle.NEXT_BAR_OPEN
    reason: Optional[str] = "static_exchange_route"

    def __post_init__(self) -> None:
        self.exchange = _normalize_exchange(self.exchange)
        self.execution_style = _normalize_execution_style(self.execution_style)

    def route(self, request: RoutingRequest) -> RoutingDecision:
        selected_exchange = request.exchange
        if request.allow_exchange_override:
            selected_exchange = self.exchange

        return RoutingDecision(
            timestamp=request.timestamp,
            order_id=request.order_id,
            selected_exchange=selected_exchange,
            execution_style=self.execution_style,
            policy_name=self.policy_name,
            score=1.0,
            ranked_candidates=(
                RouteCandidate(
                    exchange=selected_exchange,
                    execution_style=self.execution_style,
                    score=1.0,
                    reason=self.reason,
                ),
            ),
            reason=self.reason,
            metadata={"requested_exchange": request.exchange.value},
        )


@dataclass
class SymbolMapRoutingPolicy(BaseRoutingPolicy):
    """
    Route according to a symbol -> exchange mapping.

    If a symbol is not present in the mapping, the request exchange is kept.
    """

    symbol_to_exchange: dict[str, Exchange | str]
    execution_style: ExecutionStyle | str = ExecutionStyle.NEXT_BAR_OPEN
    default_reason: str = "symbol_map_route"

    def __post_init__(self) -> None:
        normalized: dict[str, Exchange] = {}
        for symbol, exchange in self.symbol_to_exchange.items():
            normalized[_validate_non_empty_string(symbol, field_name="symbol")] = _normalize_exchange(exchange)
        self.symbol_to_exchange = normalized
        self.execution_style = _normalize_execution_style(self.execution_style)

    def route(self, request: RoutingRequest) -> RoutingDecision:
        mapped_exchange = self.symbol_to_exchange.get(request.symbol, request.exchange)
        selected_exchange = mapped_exchange if request.allow_exchange_override else request.exchange

        return RoutingDecision(
            timestamp=request.timestamp,
            order_id=request.order_id,
            selected_exchange=selected_exchange,
            execution_style=self.execution_style,
            policy_name=self.policy_name,
            score=1.0,
            ranked_candidates=(
                RouteCandidate(
                    exchange=selected_exchange,
                    execution_style=self.execution_style,
                    score=1.0,
                    reason=self.default_reason,
                ),
            ),
            reason=self.default_reason,
            metadata={"symbol": request.symbol, "mapped": request.symbol in self.symbol_to_exchange},
        )


@dataclass
class RoundRobinRoutingPolicy(BaseRoutingPolicy):
    """
    Deterministic round-robin routing across a fixed set of exchanges.
    """

    exchanges: Sequence[Exchange | str]
    execution_style: ExecutionStyle | str = ExecutionStyle.NEXT_BAR_OPEN
    reason: str = "round_robin_route"

    def __post_init__(self) -> None:
        if not self.exchanges:
            raise ValidationError("RoundRobinRoutingPolicy.exchanges must not be empty.")
        self.exchanges = tuple(_normalize_exchange(exchange) for exchange in self.exchanges)
        self.execution_style = _normalize_execution_style(self.execution_style)
        self._cursor = 0

    def route(self, request: RoutingRequest) -> RoutingDecision:
        if not request.allow_exchange_override:
            selected_exchange = request.exchange
        else:
            selected_exchange = self.exchanges[self._cursor % len(self.exchanges)]
            self._cursor += 1

        return RoutingDecision(
            timestamp=request.timestamp,
            order_id=request.order_id,
            selected_exchange=selected_exchange,
            execution_style=self.execution_style,
            policy_name=self.policy_name,
            score=1.0,
            ranked_candidates=(
                RouteCandidate(
                    exchange=selected_exchange,
                    execution_style=self.execution_style,
                    score=1.0,
                    reason=self.reason,
                ),
            ),
            reason=self.reason,
            metadata={"round_robin_cursor": self._cursor},
        )


@dataclass(frozen=True)
class ScoreBasedRoutingPolicy(BaseRoutingPolicy):
    """
    Select the best route from explicit scored candidates.

    Parameters
    ----------
    exchange_scores :
        Mapping from exchange to score. Higher is better.
    execution_style :
        Execution style used for the selected route.
    tie_breaker :
        Deterministic tie-break rule:
        - 'input_order' : keep insertion order after score sort
        - 'exchange_name': alphabetical enum value
    """

    exchange_scores: dict[Exchange | str, float]
    execution_style: ExecutionStyle | str = ExecutionStyle.NEXT_BAR_OPEN
    tie_breaker: str = "exchange_name"
    reason: str = "score_based_route"

    def __post_init__(self) -> None:
        if not self.exchange_scores:
            raise ValidationError("ScoreBasedRoutingPolicy.exchange_scores must not be empty.")

        normalized: dict[Exchange, float] = {}
        for exchange, score in self.exchange_scores.items():
            normalized[_normalize_exchange(exchange)] = _validate_score(score)
        object.__setattr__(self, "exchange_scores", normalized)

        object.__setattr__(self, "execution_style", _normalize_execution_style(self.execution_style))

        tie_breaker = str(self.tie_breaker).strip().lower()
        if tie_breaker not in {"input_order", "exchange_name"}:
            raise ValidationError(
                "ScoreBasedRoutingPolicy.tie_breaker must be 'input_order' or 'exchange_name'.",
                tie_breaker=self.tie_breaker,
            )
        object.__setattr__(self, "tie_breaker", tie_breaker)

    def _rank_candidates(self) -> tuple[RouteCandidate, ...]:
        items = list(self.exchange_scores.items())

        if self.tie_breaker == "exchange_name":
            items = sorted(items, key=lambda item: (-(item[1]), item[0].value))
        else:
            items = sorted(items, key=lambda item: -item[1])

        return tuple(
            RouteCandidate(
                exchange=exchange,
                execution_style=self.execution_style,
                score=score,
                reason=self.reason,
            )
            for exchange, score in items
        )

    def route(self, request: RoutingRequest) -> RoutingDecision:
        ranked_candidates = self._rank_candidates()

        selected_exchange = request.exchange
        selected_score: Optional[float] = None
        if request.allow_exchange_override:
            selected_exchange = ranked_candidates[0].exchange
            selected_score = ranked_candidates[0].score

        return RoutingDecision(
            timestamp=request.timestamp,
            order_id=request.order_id,
            selected_exchange=selected_exchange,
            execution_style=self.execution_style,
            policy_name=self.policy_name,
            score=selected_score,
            ranked_candidates=ranked_candidates,
            reason=self.reason,
            metadata={"candidate_count": len(ranked_candidates)},
        )


# ============================================================================
# ORDER / FRAME HELPERS
# ============================================================================


def apply_routing_decision_to_order(
    order: Order,
    decision: RoutingDecision,
    *,
    update_status_to_submitted: bool = False,
) -> Order:
    """
    Apply routing metadata to an immutable order.

    Notes
    -----
    - exchange is updated only through a rebuilt Order object
    - routing metadata is appended under explicit keys
    - status can optionally move to SUBMITTED at routing time
    """
    if order.order_id != decision.order_id:
        raise OrderError(
            "Routing decision order_id does not match the target order.",
            order_id=order.order_id,
            decision_order_id=decision.order_id,
        )

    next_status = OrderStatus.SUBMITTED if update_status_to_submitted else order.status
    merged_metadata = dict(order.metadata)
    merged_metadata.update(
        {
            "routing_policy": decision.policy_name,
            "routing_score": decision.score,
            "routing_reason": decision.reason,
            "routed_exchange": decision.selected_exchange.value,
            "routing_execution_style": decision.execution_style.value,
            "routing_timestamp": decision.timestamp,
            "routing_candidate_count": len(decision.ranked_candidates),
        }
    )
    if decision.ranked_candidates:
        merged_metadata["routing_ranked_candidates"] = [
            candidate.to_dict() for candidate in decision.ranked_candidates
        ]

    submitted_at = order.submitted_at
    if update_status_to_submitted and submitted_at is None:
        submitted_at = decision.timestamp

    return Order(
        timestamp=order.timestamp,
        order_id=order.order_id,
        side=order.side,
        order_type=order.order_type,
        quantity=order.quantity,
        symbol=order.symbol,
        timeframe=order.timeframe,
        exchange=decision.selected_exchange,
        status=next_status,
        notional=order.notional,
        limit_price=order.limit_price,
        stop_price=order.stop_price,
        time_in_force=order.time_in_force,
        signal_name=order.signal_name,
        created_at=order.created_at,
        submitted_at=submitted_at,
        expires_at=order.expires_at,
        reason=order.reason,
        tag=order.tag,
        metadata=merged_metadata,
    )


def route_orders(
    orders: Sequence[Order] | Iterable[Order],
    *,
    policy: BaseRoutingPolicy,
    execution_style: ExecutionStyle | str = ExecutionStyle.NEXT_BAR_OPEN,
    allow_exchange_override: bool = True,
    update_status_to_submitted: bool = False,
) -> tuple[list[Order], list[RoutingDecision]]:
    """
    Route a collection of orders and return:
    - routed immutable orders
    - routing decisions
    """
    routed_orders: list[Order] = []
    decisions: list[RoutingDecision] = []

    for order in orders:
        decision = policy.route_order(
            order,
            execution_style=execution_style,
            allow_exchange_override=allow_exchange_override,
        )
        routed_order = apply_routing_decision_to_order(
            order,
            decision,
            update_status_to_submitted=update_status_to_submitted,
        )
        decisions.append(decision)
        routed_orders.append(routed_order)

    return routed_orders, decisions


def route_order_frame(
    order_frame: OrderFrame,
    *,
    policy: BaseRoutingPolicy,
    execution_style: ExecutionStyle | str = ExecutionStyle.NEXT_BAR_OPEN,
    allow_exchange_override: bool = True,
    update_status_to_submitted: bool = False,
    generated_by: Optional[str] = None,
    order_set_version: Optional[str] = None,
    metadata: Optional[MetadataDict] = None,
    validate_strict: bool = True,
) -> tuple[OrderFrame, list[RoutingDecision]]:
    """
    Route an OrderFrame and rebuild a routed validated OrderFrame.

    Important
    ---------
    Because OrderFrame requires a single exchange across all rows, this helper
    should only be used when the routing policy results in one common exchange
    for the entire routed batch.
    """
    routed_orders, decisions = route_orders(
        order_frame.to_orders(),
        policy=policy,
        execution_style=execution_style,
        allow_exchange_override=allow_exchange_override,
        update_status_to_submitted=update_status_to_submitted,
    )

    unique_exchanges = {order.exchange for order in routed_orders}
    if len(unique_exchanges) > 1:
        raise OrderError(
            "route_order_frame cannot rebuild an OrderFrame with multiple routed exchanges. "
            "Use route_orders(...) instead for fragmented multi-venue routing.",
            exchange_count=len(unique_exchanges),
            exchanges=sorted(exchange.value for exchange in unique_exchanges),
        )

    merged_metadata = dict(order_frame.metadata.metadata)
    if metadata:
        merged_metadata.update(metadata)

    routed_frame = OrderFrame.from_orders(
        routed_orders,
        asset=order_frame.metadata.asset,
        quote_currency=order_frame.metadata.quote_currency,
        timezone=order_frame.metadata.timezone,
        dataset_name=order_frame.metadata.dataset_name,
        source=order_frame.metadata.source,
        generated_by=generated_by,
        order_set_version=order_set_version,
        metadata=merged_metadata,
        validate_strict=validate_strict,
    )
    return routed_frame, decisions


__all__ = [
    "RoutingRequest",
    "RouteCandidate",
    "RoutingDecision",
    "BaseRoutingPolicy",
    "StaticExchangeRoutingPolicy",
    "SymbolMapRoutingPolicy",
    "RoundRobinRoutingPolicy",
    "ScoreBasedRoutingPolicy",
    "apply_routing_decision_to_order",
    "route_orders",
    "route_order_frame",
]