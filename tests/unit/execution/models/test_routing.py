import pandas as pd
import pytest

from btc_quant_institutional.core.enums import Exchange, ExecutionStyle, OrderStatus, OrderType, Side, TimeInForce
from btc_quant_institutional.core.exceptions import OrderError, ValidationError
from btc_quant_institutional.domain.orders import Order, OrderFrame
from btc_quant_institutional.execution.routing import (
    RouteCandidate,
    RoundRobinRoutingPolicy,
    RoutingDecision,
    RoutingRequest,
    ScoreBasedRoutingPolicy,
    StaticExchangeRoutingPolicy,
    SymbolMapRoutingPolicy,
    apply_routing_decision_to_order,
    route_order_frame,
    route_orders,
)


@pytest.fixture
def sample_order() -> Order:
    return Order(
        timestamp="2024-01-01 00:00:00+00:00",
        order_id="ord-000001",
        side=Side.BUY,
        order_type=OrderType.MARKET,
        quantity=1.5,
        symbol="BTCUSDT",
        timeframe="1h",
        exchange=Exchange.BINANCE,
        status=OrderStatus.CREATED,
        time_in_force=TimeInForce.GTC,
        metadata={"order_source": "pytest"},
    )


@pytest.fixture
def sample_order_frame(sample_order: Order) -> OrderFrame:
    order_b = Order(
        timestamp="2024-01-01 01:00:00+00:00",
        order_id="ord-000002",
        side=Side.SELL,
        order_type=OrderType.MARKET,
        quantity=0.75,
        symbol="BTCUSDT",
        timeframe="1h",
        exchange=Exchange.BINANCE,
        status=OrderStatus.CREATED,
        time_in_force=TimeInForce.GTC,
        metadata={"order_source": "pytest"},
    )
    return OrderFrame.from_orders(
        [sample_order, order_b],
        asset="BTC",
        quote_currency="USDT",
        dataset_name="pytest_orders",
        source="pytest",
        generated_by="tests",
        order_set_version="v1",
        validate_strict=True,
    )


def test_routing_request_from_order_uses_submitted_at_and_serializes(sample_order: Order) -> None:
    submitted_order = Order(
        timestamp=sample_order.timestamp,
        order_id=sample_order.order_id,
        side=sample_order.side,
        order_type=sample_order.order_type,
        quantity=sample_order.quantity,
        symbol=sample_order.symbol,
        timeframe=sample_order.timeframe,
        exchange=sample_order.exchange,
        status=sample_order.status,
        time_in_force=sample_order.time_in_force,
        submitted_at="2024-01-01 00:05:00+00:00",
        metadata=sample_order.metadata,
    )

    request = RoutingRequest.from_order(
        submitted_order,
        execution_style="mid",
        allow_exchange_override=False,
        metadata={"route_context": "pytest"},
    )

    assert request.timestamp == pd.Timestamp("2024-01-01 00:05:00", tz="UTC")
    assert request.exchange == Exchange.BINANCE
    assert request.execution_style == ExecutionStyle.MID
    assert request.allow_exchange_override is False
    assert request.metadata["order_source"] == "pytest"
    assert request.metadata["route_context"] == "pytest"
    assert request.to_dict()["execution_style"] == "mid"


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"order_id": "   "}, "order_id must be non-empty"),
        ({"symbol": ""}, "symbol must be non-empty"),
        ({"timeframe": "   "}, "timeframe must be non-empty"),
    ],
)
def test_routing_request_rejects_invalid_strings(kwargs: dict[str, object], message_fragment: str) -> None:
    base_kwargs = {
        "timestamp": "2024-01-01 00:00:00+00:00",
        "order_id": "ord-000001",
        "symbol": "BTCUSDT",
        "timeframe": "1h",
        "exchange": "binance",
    }
    base_kwargs.update(kwargs)

    with pytest.raises(ValidationError, match=message_fragment):
        RoutingRequest(**base_kwargs)


def test_route_candidate_and_decision_validate_and_serialize() -> None:
    candidate = RouteCandidate(
        exchange="okx",
        execution_style="same_bar_close",
        score=0.75,
        reason="candidate",
        metadata={"rank": 1},
    )
    decision = RoutingDecision(
        timestamp="2024-01-01 00:10:00+00:00",
        order_id="ord-000001",
        selected_exchange="okx",
        execution_style="same_bar_close",
        policy_name="pytest_policy",
        score=0.75,
        ranked_candidates=(candidate,),
        reason="selected",
        metadata={"candidate_count": 1},
    )

    assert candidate.exchange == Exchange.OKX
    assert candidate.execution_style == ExecutionStyle.SAME_BAR_CLOSE
    assert decision.selected_exchange == Exchange.OKX
    assert decision.execution_style == ExecutionStyle.SAME_BAR_CLOSE
    assert decision.to_dict()["ranked_candidates"][0]["exchange"] == "okx"

    with pytest.raises(ValidationError, match="must be finite"):
        RouteCandidate(exchange="binance", score=float("nan"))

    with pytest.raises(ValidationError, match="RouteCandidate"):
        RoutingDecision(
            timestamp="2024-01-01 00:10:00+00:00",
            order_id="ord-000001",
            selected_exchange="binance",
            execution_style="next_bar_open",
            policy_name="pytest_policy",
            ranked_candidates=("not-a-candidate",),
        )


def test_static_exchange_routing_policy_respects_override_flag(sample_order: Order) -> None:
    policy = StaticExchangeRoutingPolicy(
        exchange="bybit",
        execution_style="next_bar_vwap",
        reason="static-route",
    )

    decision_override = policy.route_order(sample_order, allow_exchange_override=True)
    decision_keep = policy.route_order(sample_order, allow_exchange_override=False)

    assert decision_override.selected_exchange == Exchange.BYBIT
    assert decision_override.execution_style == ExecutionStyle.NEXT_BAR_VWAP
    assert decision_override.metadata["requested_exchange"] == Exchange.BINANCE.value
    assert decision_keep.selected_exchange == Exchange.BINANCE


def test_symbol_map_routing_policy_routes_mapped_and_unmapped_symbols(sample_order: Order) -> None:
    policy = SymbolMapRoutingPolicy(
        symbol_to_exchange={"BTCUSDT": "coinbase", "ETHUSDT": "kraken"},
        execution_style="mid",
    )

    mapped_decision = policy.route_order(sample_order)
    assert mapped_decision.selected_exchange == Exchange.COINBASE
    assert mapped_decision.execution_style == ExecutionStyle.MID
    assert mapped_decision.metadata["mapped"] is True

    unmapped_request = RoutingRequest(
        timestamp="2024-01-01 00:00:00+00:00",
        order_id="ord-000003",
        symbol="SOLUSDT",
        timeframe="1h",
        exchange="binance",
    )
    unmapped_decision = policy.route(unmapped_request)
    assert unmapped_decision.selected_exchange == Exchange.BINANCE
    assert unmapped_decision.metadata["mapped"] is False


def test_round_robin_routing_policy_cycles_deterministically(sample_order: Order) -> None:
    policy = RoundRobinRoutingPolicy(
        exchanges=["binance", "okx", "bybit"],
        execution_style="custom",
    )

    first = policy.route_order(sample_order)
    second = policy.route_order(sample_order)
    third = policy.route_order(sample_order)
    fourth = policy.route_order(sample_order)
    keep_original = policy.route_order(sample_order, allow_exchange_override=False)

    assert [first.selected_exchange, second.selected_exchange, third.selected_exchange, fourth.selected_exchange] == [
        Exchange.BINANCE,
        Exchange.OKX,
        Exchange.BYBIT,
        Exchange.BINANCE,
    ]
    assert first.metadata["round_robin_cursor"] == 1
    assert fourth.metadata["round_robin_cursor"] == 4
    assert keep_original.selected_exchange == Exchange.BINANCE
    assert keep_original.metadata["round_robin_cursor"] == 4

    with pytest.raises(ValidationError, match="must not be empty"):
        RoundRobinRoutingPolicy(exchanges=[])


def test_score_based_routing_policy_ranks_candidates_and_tie_breaks(sample_order: Order) -> None:
    exchange_name_policy = ScoreBasedRoutingPolicy(
        exchange_scores={"okx": 0.9, "bybit": 0.9, "binance": 0.8},
        execution_style="same_bar_close",
        tie_breaker="exchange_name",
    )
    ranked = exchange_name_policy._rank_candidates()
    assert [candidate.exchange for candidate in ranked] == [Exchange.BYBIT, Exchange.OKX, Exchange.BINANCE]

    decision = exchange_name_policy.route_order(sample_order)
    assert decision.selected_exchange == Exchange.BYBIT
    assert decision.score == pytest.approx(0.9)
    assert decision.metadata["candidate_count"] == 3

    input_order_policy = ScoreBasedRoutingPolicy(
        exchange_scores={"okx": 0.9, "bybit": 0.9, "binance": 0.8},
        tie_breaker="input_order",
    )
    ranked_input_order = input_order_policy._rank_candidates()
    assert [candidate.exchange for candidate in ranked_input_order] == [Exchange.OKX, Exchange.BYBIT, Exchange.BINANCE]

    keep_exchange_decision = input_order_policy.route_order(sample_order, allow_exchange_override=False)
    assert keep_exchange_decision.selected_exchange == Exchange.BINANCE
    assert keep_exchange_decision.score is None

    with pytest.raises(ValidationError, match="tie_breaker"):
        ScoreBasedRoutingPolicy(exchange_scores={"binance": 1.0}, tie_breaker="bad")

    with pytest.raises(ValidationError, match="must not be empty"):
        ScoreBasedRoutingPolicy(exchange_scores={})


def test_apply_routing_decision_to_order_updates_exchange_metadata_and_status(sample_order: Order) -> None:
    decision = RoutingDecision(
        timestamp="2024-01-01 00:03:00+00:00",
        order_id=sample_order.order_id,
        selected_exchange="coinbase",
        execution_style="mid",
        policy_name="pytest_policy",
        score=0.8,
        ranked_candidates=(
            RouteCandidate(exchange="coinbase", execution_style="mid", score=0.8),
            RouteCandidate(exchange="binance", execution_style="mid", score=0.7),
        ),
        reason="best-score",
    )

    routed_order = apply_routing_decision_to_order(
        sample_order,
        decision,
        update_status_to_submitted=True,
    )

    assert routed_order.exchange == Exchange.COINBASE
    assert routed_order.status == OrderStatus.SUBMITTED
    assert routed_order.submitted_at == pd.Timestamp("2024-01-01 00:03:00", tz="UTC")
    assert routed_order.metadata["routing_policy"] == "pytest_policy"
    assert routed_order.metadata["routing_score"] == pytest.approx(0.8)
    assert routed_order.metadata["routing_candidate_count"] == 2
    assert routed_order.metadata["routing_ranked_candidates"][0]["exchange"] == "coinbase"
    assert routed_order.metadata["order_source"] == "pytest"

    with pytest.raises(OrderError, match="does not match"):
        apply_routing_decision_to_order(
            sample_order,
            RoutingDecision(
                timestamp="2024-01-01 00:03:00+00:00",
                order_id="other-order",
                selected_exchange="coinbase",
                execution_style="mid",
                policy_name="pytest_policy",
            ),
        )


def test_route_orders_returns_routed_orders_and_decisions(sample_order_frame: OrderFrame) -> None:
    policy = StaticExchangeRoutingPolicy(exchange="okx", execution_style="next_bar_vwap")

    routed_orders, decisions = route_orders(
        sample_order_frame.to_orders(),
        policy=policy,
        update_status_to_submitted=True,
    )

    assert len(routed_orders) == 2
    assert len(decisions) == 2
    assert all(order.exchange == Exchange.OKX for order in routed_orders)
    assert all(order.status == OrderStatus.SUBMITTED for order in routed_orders)
    assert all(decision.policy_name == "StaticExchangeRoutingPolicy" for decision in decisions)


def test_route_order_frame_rebuilds_single_exchange_frame_and_rejects_fragmented_routes(
    sample_order_frame: OrderFrame,
) -> None:
    static_policy = StaticExchangeRoutingPolicy(exchange="kraken", execution_style="next_bar_open")
    routed_frame, decisions = route_order_frame(
        sample_order_frame,
        policy=static_policy,
        update_status_to_submitted=True,
        generated_by="tests",
        order_set_version="routed-v1",
        metadata={"routing_scope": "frame"},
        validate_strict=True,
    )

    assert len(decisions) == 2
    assert routed_frame.metadata.exchange == Exchange.KRAKEN
    assert routed_frame.metadata.generated_by == "tests"
    assert routed_frame.metadata.order_set_version == "routed-v1"
    assert routed_frame.metadata.metadata["routing_scope"] == "frame"
    assert set(routed_frame.data["exchange"].unique()) == {Exchange.KRAKEN.value}

    fragmented_policy = RoundRobinRoutingPolicy(exchanges=["binance", "okx"])
    with pytest.raises(OrderError, match="multiple routed exchanges"):
        route_order_frame(
            sample_order_frame,
            policy=fragmented_policy,
            validate_strict=True,
        )