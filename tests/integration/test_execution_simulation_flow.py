import pandas as pd
import pytest

from btc_quant_institutional.core.enums import (
    Exchange,
    ExecutionStyle,
    OrderStatus,
    OrderType,
    Side,
    TimeInForce,
)
from btc_quant_institutional.domain.market_data import MarketDataFrame, OHLCVBar
from btc_quant_institutional.domain.orders import Order, OrderFrame
from btc_quant_institutional.execution.routing import StaticExchangeRoutingPolicy, route_order_frame
from btc_quant_institutional.execution.models.costs import FixedBpsCostModel
from btc_quant_institutional.execution.models.latency import FixedLatencyModel
from btc_quant_institutional.execution.models.slippage import FixedSlippageModel
from btc_quant_institutional.execution.models.spread import FixedSpreadBpsModel
from btc_quant_institutional.simulation.broker_simulator import BrokerSimulatorConfig, simulate_broker_on_order_frame
from btc_quant_institutional.simulation.fill_simulator import FillSimulationConfig
from btc_quant_institutional.simulation.market_replay import MarketReplayConfig, replay_market


@pytest.fixture
def market_data() -> MarketDataFrame:
    bars = [
        OHLCVBar(
            timestamp="2024-01-01 00:00:00+00:00",
            open=100.0,
            high=103.0,
            low=99.0,
            close=102.0,
            volume=10.0,
            symbol="BTCUSDT",
            timeframe="1h",
            exchange=Exchange.BINANCE,
        ),
        OHLCVBar(
            timestamp="2024-01-01 01:00:00+00:00",
            open=104.0,
            high=106.0,
            low=101.0,
            close=105.0,
            volume=8.0,
            symbol="BTCUSDT",
            timeframe="1h",
            exchange=Exchange.BINANCE,
        ),
        OHLCVBar(
            timestamp="2024-01-01 02:00:00+00:00",
            open=106.0,
            high=108.0,
            low=95.0,
            close=96.0,
            volume=20.0,
            symbol="BTCUSDT",
            timeframe="1h",
            exchange=Exchange.BINANCE,
        ),
        OHLCVBar(
            timestamp="2024-01-01 03:00:00+00:00",
            open=97.0,
            high=99.0,
            low=94.0,
            close=95.0,
            volume=5.0,
            symbol="BTCUSDT",
            timeframe="1h",
            exchange=Exchange.BINANCE,
        ),
    ]
    return MarketDataFrame.from_bars(
        bars,
        asset="BTC",
        quote_currency="USDT",
        dataset_name="pytest_market_data",
        source="pytest",
        validate_strict=True,
    )


@pytest.fixture
def order_frame() -> OrderFrame:
    orders = [
        Order(
            timestamp="2024-01-01 00:00:00+00:00",
            order_id="ord-000001",
            side=Side.BUY,
            order_type=OrderType.MARKET,
            quantity=2.0,
            symbol="BTCUSDT",
            timeframe="1h",
            exchange=Exchange.BINANCE,
            status=OrderStatus.CREATED,
            time_in_force=TimeInForce.GTC,
            metadata={"signal": "entry_market"},
        ),
        Order(
            timestamp="2024-01-01 01:00:00+00:00",
            order_id="ord-000002",
            side=Side.SELL,
            order_type=OrderType.LIMIT,
            quantity=1.0,
            limit_price=107.0,
            symbol="BTCUSDT",
            timeframe="1h",
            exchange=Exchange.BINANCE,
            status=OrderStatus.CREATED,
            time_in_force=TimeInForce.GTC,
            metadata={"signal": "take_profit_limit"},
        ),
    ]
    return OrderFrame.from_orders(
        orders,
        asset="BTC",
        quote_currency="USDT",
        dataset_name="pytest_orders",
        source="pytest",
        generated_by="tests.integration",
        order_set_version="v1",
        validate_strict=True,
    )


@pytest.fixture
def fill_config() -> FillSimulationConfig:
    return FillSimulationConfig(
        execution_style=ExecutionStyle.NEXT_BAR_OPEN,
        spread_model=FixedSpreadBpsModel(10.0),
        slippage_model=FixedSlippageModel(5.0),
        cost_model=FixedBpsCostModel(20.0),
        latency_model=FixedLatencyModel(0.0),
        default_fee_currency="USDT",
        fill_id_prefix="fill",
        generated_by="tests.integration.fill_sim",
        metadata={"phase": "6"},
    )


@pytest.fixture
def broker_config(fill_config: FillSimulationConfig) -> BrokerSimulatorConfig:
    return BrokerSimulatorConfig(
        fill_simulation_config=fill_config,
        auto_submit_on_accept=True,
        reject_duplicate_order_ids=True,
        generated_by="tests.integration.broker",
        metadata={"phase": "6"},
    )


@pytest.fixture
def routed_order_frame(order_frame: OrderFrame) -> OrderFrame:
    routed_frame, decisions = route_order_frame(
        order_frame,
        policy=StaticExchangeRoutingPolicy(
            exchange=Exchange.BINANCE,
            execution_style=ExecutionStyle.NEXT_BAR_OPEN,
            reason="phase6_static_route",
        ),
        execution_style=ExecutionStyle.NEXT_BAR_OPEN,
        allow_exchange_override=True,
        update_status_to_submitted=True,
        generated_by="tests.integration.routing",
        order_set_version="routed-v1",
        metadata={"routed": True},
        validate_strict=True,
    )

    assert len(decisions) == 2
    assert all(decision.selected_exchange == Exchange.BINANCE for decision in decisions)
    assert all(order.status == OrderStatus.SUBMITTED for order in routed_frame.to_orders())
    return routed_frame


def test_phase6_one_shot_flow_routes_and_simulates_broker_execution(
    routed_order_frame: OrderFrame,
    market_data: MarketDataFrame,
    broker_config: BrokerSimulatorConfig,
) -> None:
    broker, step, fill_frame = simulate_broker_on_order_frame(
        routed_order_frame,
        market_data,
        config=broker_config,
        execution_style=ExecutionStyle.NEXT_BAR_OPEN,
        fill_set_version="phase6-one-shot",
        metadata={"flow": "one_shot"},
        validate_strict=True,
        require_order_ids_subset=True,
    )

    assert step.processed_order_count == 2
    assert step.fill_count == 2
    assert step.updated_order_count == 2
    assert fill_frame is not None
    assert len(fill_frame.data) == 2
    assert fill_frame.metadata.fill_set_version == "phase6-one-shot"
    assert fill_frame.metadata.metadata["flow"] == "one_shot"

    orders = {order.order_id: order for order in broker.orders()}
    assert set(orders) == {"ord-000001", "ord-000002"}
    assert orders["ord-000001"].status == OrderStatus.FILLED
    assert orders["ord-000002"].status == OrderStatus.FILLED
    assert orders["ord-000001"].metadata["routing_policy"] == "StaticExchangeRoutingPolicy"
    assert orders["ord-000002"].metadata["routing_reason"] == "phase6_static_route"

    fills_by_order = {fill.order_id: fill for fill in broker.fills()}
    market_fill = fills_by_order["ord-000001"]
    limit_fill = fills_by_order["ord-000002"]

    assert market_fill.timestamp == pd.Timestamp("2024-01-01 00:00:00+00:00")
    assert market_fill.price == pytest.approx(100.100025)
    assert market_fill.reference_price == pytest.approx(100.0)
    assert market_fill.metadata["execution_style"] == "next_bar_open"

    assert limit_fill.timestamp == pd.Timestamp("2024-01-01 02:00:00+00:00")
    assert limit_fill.price == pytest.approx(107.0)
    assert limit_fill.reference_price == pytest.approx(107.0)
    assert limit_fill.metadata["execution_style"] == "next_bar_open"


def test_phase6_replay_flow_processes_orders_sequentially_without_future_leakage(
    routed_order_frame: OrderFrame,
    market_data: MarketDataFrame,
    broker_config: BrokerSimulatorConfig,
) -> None:
    result = replay_market(
        routed_order_frame,
        market_data,
        replay_config=MarketReplayConfig(
            step_size_bars=1,
            include_empty_steps=True,
            generated_by="tests.integration.market_replay",
            metadata={"flow": "sequential"},
        ),
        broker_config=broker_config,
        fill_set_version="phase6-replay",
        metadata={"flow": "replay"},
    )

    assert result.step_count == 4
    assert result.total_fill_count == 2
    assert result.has_fills is True
    assert result.replay_start_bar == 0
    assert result.replay_end_bar == 3
    assert result.metadata["flow"] == "sequential"
    assert result.final_fill_frame is not None
    assert result.final_fill_frame.metadata.fill_set_version == "phase6-replay"
    assert result.final_fill_frame.metadata.metadata["flow"] == "replay"

    fill_counts = [step.fill_count for step in result.steps]
    processed_counts = [step.broker_step.processed_order_count for step in result.steps]
    assert fill_counts == [1, 0, 1, 0]
    assert processed_counts == [2, 1, 1, 0]

    first_step = result.steps[0]
    third_step = result.steps[2]
    assert first_step.replay_timestamp == pd.Timestamp("2024-01-01 00:00:00+00:00")
    assert third_step.replay_timestamp == pd.Timestamp("2024-01-01 02:00:00+00:00")

    fills = result.broker.fills()
    assert [fill.order_id for fill in fills] == ["ord-000001", "ord-000002"]
    assert [fill.timestamp for fill in fills] == [
        pd.Timestamp("2024-01-01 00:00:00+00:00"),
        pd.Timestamp("2024-01-01 02:00:00+00:00"),
    ]
    assert result.broker.status_counts() == {"filled": 2}


def test_phase6_one_shot_and_replay_are_final_state_consistent(
    routed_order_frame: OrderFrame,
    market_data: MarketDataFrame,
    broker_config: BrokerSimulatorConfig,
) -> None:
    one_shot_broker, one_shot_step, one_shot_fill_frame = simulate_broker_on_order_frame(
        routed_order_frame,
        market_data,
        config=broker_config,
        execution_style=ExecutionStyle.NEXT_BAR_OPEN,
        fill_set_version="phase6-one-shot-consistency",
        metadata={"flow": "one_shot_consistency"},
    )
    replay_result = replay_market(
        routed_order_frame,
        market_data,
        replay_config=MarketReplayConfig(step_size_bars=1, include_empty_steps=True),
        broker_config=broker_config,
        fill_set_version="phase6-replay-consistency",
        metadata={"flow": "replay_consistency"},
    )

    assert one_shot_step.fill_count == replay_result.total_fill_count == 2
    assert one_shot_fill_frame is not None
    assert replay_result.final_fill_frame is not None

    one_shot_orders = {order.order_id: order.status for order in one_shot_broker.orders()}
    replay_orders = {order.order_id: order.status for order in replay_result.broker.orders()}
    assert one_shot_orders == replay_orders == {
        "ord-000001": OrderStatus.FILLED,
        "ord-000002": OrderStatus.FILLED,
    }

    one_shot_fills = [(fill.order_id, fill.timestamp, fill.quantity) for fill in one_shot_broker.fills()]
    replay_fills = [(fill.order_id, fill.timestamp, fill.quantity) for fill in replay_result.broker.fills()]
    assert one_shot_fills == replay_fills