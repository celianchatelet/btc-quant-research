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
from btc_quant_institutional.core.exceptions import FillError, OrderError, StateError, ValidationError
from btc_quant_institutional.domain.market_data import MarketDataFrame, OHLCVBar
from btc_quant_institutional.domain.orders import Order, OrderFrame
from btc_quant_institutional.execution.models.costs import FixedBpsCostModel
from btc_quant_institutional.execution.models.latency import FixedLatencyModel
from btc_quant_institutional.execution.models.slippage import FixedSlippageModel
from btc_quant_institutional.execution.models.spread import FixedSpreadBpsModel
from btc_quant_institutional.simulation.broker_simulator import (
    BrokerOrderState,
    BrokerSimulationStep,
    BrokerSimulator,
    BrokerSimulatorConfig,
    simulate_broker_on_order_frame,
)
from btc_quant_institutional.simulation.fill_simulator import FillSimulationConfig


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
    ]
    return MarketDataFrame.from_bars(
        bars,
        asset="BTC",
        quote_currency="USDT",
        dataset_name="pytest_bars",
        source="pytest",
        validate_strict=True,
    )


@pytest.fixture
def default_fill_config() -> FillSimulationConfig:
    return FillSimulationConfig(
        execution_style=ExecutionStyle.NEXT_BAR_OPEN,
        spread_model=FixedSpreadBpsModel(10.0),
        slippage_model=FixedSlippageModel(5.0),
        cost_model=FixedBpsCostModel(20.0),
        latency_model=FixedLatencyModel(0.0),
        default_fee_currency="USDT",
        fill_id_prefix="fill",
        generated_by="tests.fill_simulator",
        metadata={"scope": "broker-tests"},
    )


@pytest.fixture
def broker_config(default_fill_config: FillSimulationConfig) -> BrokerSimulatorConfig:
    return BrokerSimulatorConfig(
        fill_simulation_config=default_fill_config,
        auto_submit_on_accept=True,
        reject_duplicate_order_ids=True,
        generated_by="tests.broker_simulator",
        metadata={"broker": "pytest"},
    )


@pytest.fixture
def created_order() -> Order:
    return Order(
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
        metadata={"source": "pytest"},
    )


@pytest.fixture
def submitted_limit_order() -> Order:
    return Order(
        timestamp="2024-01-01 01:00:00+00:00",
        order_id="ord-000002",
        side=Side.SELL,
        order_type=OrderType.LIMIT,
        quantity=1.0,
        limit_price=107.0,
        symbol="BTCUSDT",
        timeframe="1h",
        exchange=Exchange.BINANCE,
        status=OrderStatus.SUBMITTED,
        submitted_at="2024-01-01 01:00:00+00:00",
        time_in_force=TimeInForce.GTC,
        metadata={"source": "pytest"},
    )


@pytest.fixture
def order_frame(created_order: Order, submitted_limit_order: Order) -> OrderFrame:
    return OrderFrame.from_orders(
        [created_order, submitted_limit_order],
        asset="BTC",
        quote_currency="USDT",
        dataset_name="pytest_orders",
        source="pytest",
        generated_by="tests",
        order_set_version="v1",
        validate_strict=True,
    )


def test_broker_simulator_config_validates_fill_config() -> None:
    config = BrokerSimulatorConfig(fill_simulation_config=FillSimulationConfig())
    assert isinstance(config.fill_simulation_config, FillSimulationConfig)

    with pytest.raises(ValidationError, match="FillSimulationConfig"):
        BrokerSimulatorConfig(fill_simulation_config=object())  # type: ignore[arg-type]


def test_broker_order_state_properties_and_serialization(created_order: Order) -> None:
    state = BrokerOrderState(
        order=created_order.with_status(OrderStatus.PARTIALLY_FILLED, submitted_at="2024-01-01 00:00:00+00:00"),
        accepted_at=pd.Timestamp("2024-01-01 00:00:00+00:00"),
        last_updated_at=pd.Timestamp("2024-01-01 00:30:00+00:00"),
        terminal_reason=None,
        metadata={"scope": "pytest"},
    )

    assert state.order_id == created_order.order_id
    assert state.status == OrderStatus.PARTIALLY_FILLED
    assert state.is_active is True
    assert state.is_terminal is False
    assert state.fill_count == 0
    assert state.filled_quantity == pytest.approx(0.0)
    assert state.remaining_quantity == pytest.approx(created_order.quantity)
    assert state.to_dict()["status"] == "partially_filled"


def test_accept_order_auto_submits_and_tracks_state(broker_config: BrokerSimulatorConfig, created_order: Order) -> None:
    broker = BrokerSimulator(config=broker_config)

    state = broker.accept_order(
        created_order,
        accepted_at="2024-01-01 00:00:05+00:00",
        metadata={"accepted_via": "unit_test"},
    )

    assert broker.n_orders == 1
    assert broker.order_ids == [created_order.order_id]
    assert broker.has_order(created_order.order_id) is True
    assert state.order.status == OrderStatus.SUBMITTED
    assert state.order.submitted_at == pd.Timestamp("2024-01-01 00:00:05+00:00")
    assert state.order.metadata["accepted_by_broker"] is True
    assert state.metadata["broker"] == "pytest"
    assert state.metadata["accepted_via"] == "unit_test"
    assert broker.status_counts() == {"submitted": 1}


def test_accept_duplicate_order_id_rejects_or_replaces(created_order: Order, broker_config: BrokerSimulatorConfig) -> None:
    rejecting_broker = BrokerSimulator(config=broker_config)
    rejecting_broker.accept_order(created_order, accepted_at="2024-01-01 00:00:00+00:00")

    with pytest.raises(OrderError, match="duplicate order_id"):
        rejecting_broker.accept_order(created_order, accepted_at="2024-01-01 00:00:01+00:00")

    replacing_broker = BrokerSimulator(
        config=BrokerSimulatorConfig(
            fill_simulation_config=broker_config.fill_simulation_config,
            auto_submit_on_accept=False,
            reject_duplicate_order_ids=False,
        )
    )
    first = replacing_broker.accept_order(created_order, accepted_at="2024-01-01 00:00:00+00:00")
    replacement = created_order.with_status(OrderStatus.CREATED)
    second = replacing_broker.accept_order(replacement, accepted_at="2024-01-01 00:01:00+00:00")

    assert replacing_broker.n_orders == 1
    assert first.accepted_at == pd.Timestamp("2024-01-01 00:00:00+00:00")
    assert second.accepted_at == pd.Timestamp("2024-01-01 00:01:00+00:00")
    assert replacing_broker.get_state(created_order.order_id).accepted_at == pd.Timestamp("2024-01-01 00:01:00+00:00")


def test_submit_cancel_and_expire_order_enforce_lifecycle_rules(created_order: Order, broker_config: BrokerSimulatorConfig) -> None:
    broker = BrokerSimulator(
        config=BrokerSimulatorConfig(
            fill_simulation_config=broker_config.fill_simulation_config,
            auto_submit_on_accept=False,
        )
    )
    broker.accept_order(created_order, accepted_at="2024-01-01 00:00:00+00:00")

    submitted_state = broker.submit_order(
        created_order.order_id,
        submitted_at="2024-01-01 00:00:10+00:00",
        metadata_update={"submitted_by": "pytest"},
    )
    assert submitted_state.order.status == OrderStatus.SUBMITTED
    assert submitted_state.order.submitted_at == pd.Timestamp("2024-01-01 00:00:10+00:00")
    assert submitted_state.order.metadata["submitted_by"] == "pytest"

    cancelled_state = broker.cancel_order(
        created_order.order_id,
        cancelled_at="2024-01-01 00:00:20+00:00",
        reason="manual_cancel",
        metadata_update={"cancelled_by": "pytest"},
    )
    assert cancelled_state.order.status == OrderStatus.CANCELLED
    assert cancelled_state.terminal_reason == "manual_cancel"
    assert cancelled_state.order.metadata["cancel_reason"] == "manual_cancel"
    assert cancelled_state.order.metadata["cancelled_by"] == "pytest"

    with pytest.raises(StateError, match="terminal order"):
        broker.cancel_order(created_order.order_id)

    broker.reset()
    broker.accept_order(created_order, accepted_at="2024-01-01 00:00:00+00:00")
    expired_state = broker.expire_order(
        created_order.order_id,
        expired_at="2024-01-01 00:10:00+00:00",
        reason="time_limit",
        metadata_update={"expired_by": "pytest"},
    )
    assert expired_state.order.status == OrderStatus.EXPIRED
    assert expired_state.terminal_reason == "time_limit"
    assert expired_state.order.metadata["expiry_reason"] == "time_limit"
    assert expired_state.order.metadata["expired_by"] == "pytest"


def test_unknown_order_id_access_raises(broker_config: BrokerSimulatorConfig) -> None:
    broker = BrokerSimulator(config=broker_config)

    with pytest.raises(OrderError, match="Unknown order_id"):
        broker.get_order("missing")

    with pytest.raises(OrderError, match="Unknown order_id"):
        broker.get_state("missing")

    with pytest.raises(OrderError, match="Unknown order_id"):
        broker.get_fills("missing")


def test_process_market_data_auto_submits_created_orders_and_accumulates_fills(
    broker_config: BrokerSimulatorConfig,
    market_data: MarketDataFrame,
    created_order: Order,
) -> None:
    broker = BrokerSimulator(
        config=BrokerSimulatorConfig(
            fill_simulation_config=broker_config.fill_simulation_config,
            auto_submit_on_accept=False,
            generated_by="tests.broker",
        )
    )
    broker.accept_order(created_order, accepted_at="2024-01-01 00:00:00+00:00")

    step = broker.process_market_data(market_data)

    assert isinstance(step, BrokerSimulationStep)
    assert step.timestamp_min == market_data.start_timestamp
    assert step.timestamp_max == market_data.end_timestamp
    assert step.processed_order_count == 1
    assert step.fill_count == 1
    assert step.updated_order_count == 1
    assert step.has_fills is True
    assert step.metadata["generated_by"] == "tests.broker"

    state = broker.get_state(created_order.order_id)
    assert state.order.status == OrderStatus.FILLED
    assert state.fill_count == 1
    assert state.filled_quantity == pytest.approx(2.0)
    assert state.remaining_quantity == pytest.approx(0.0)
    assert state.terminal_reason == "fully_filled"
    assert state.order.metadata["auto_submitted_during_processing"] is True
    assert state.metadata["last_checked_bar_count"] == 1
    assert state.metadata["latency_ms"] == pytest.approx(0.0)
    assert state.metadata["eligible_timestamp"] == pd.Timestamp("2024-01-01 00:00:00+00:00")

    fill = broker.fills()[0]
    assert fill.fill_id == "fill-000001"
    assert fill.order_id == created_order.order_id


def test_process_market_data_can_target_subset_of_orders(
    broker_config: BrokerSimulatorConfig,
    market_data: MarketDataFrame,
    created_order: Order,
    submitted_limit_order: Order,
) -> None:
    broker = BrokerSimulator(config=broker_config)
    broker.accept_orders(
        [created_order, submitted_limit_order],
        accepted_at="2024-01-01 00:00:00+00:00",
    )

    step = broker.process_market_data(market_data, order_ids=[submitted_limit_order.order_id])

    assert step.processed_order_count == 1
    assert len(step.results) == 1
    assert step.results[0].original_order.order_id == submitted_limit_order.order_id
    assert broker.get_state(created_order.order_id).fill_count == 0
    assert broker.get_state(submitted_limit_order.order_id).fill_count == 1


def test_process_market_data_rejects_empty_market_data(broker_config: BrokerSimulatorConfig, created_order: Order) -> None:
    broker = BrokerSimulator(config=broker_config)
    broker.accept_order(created_order, accepted_at="2024-01-01 00:00:00+00:00")

    class EmptyMarketData:
        n_rows = 0

    with pytest.raises(FillError, match="empty market data"):
        broker.process_market_data(EmptyMarketData())  # type: ignore[arg-type]


def test_to_order_frame_and_to_fill_frame_export_canonical_datasets(
    broker_config: BrokerSimulatorConfig,
    market_data: MarketDataFrame,
    created_order: Order,
    submitted_limit_order: Order,
) -> None:
    broker = BrokerSimulator(config=broker_config)
    broker.accept_orders(
        [created_order, submitted_limit_order],
        accepted_at="2024-01-01 00:00:00+00:00",
    )
    broker.process_market_data(market_data)

    order_frame = broker.to_order_frame(
        asset="BTC",
        quote_currency="USDT",
        dataset_name="broker_orders",
        source="pytest",
        generated_by="tests",
        order_set_version="v1",
        metadata={"scope": "orders"},
        validate_strict=True,
    )
    assert len(order_frame.data) == 2
    assert order_frame.metadata.dataset_name == "broker_orders"
    assert order_frame.metadata.metadata["scope"] == "orders"

    fill_frame = broker.to_fill_frame(
        order_frame=order_frame,
        generated_by="tests",
        fill_set_version="f1",
        metadata={"scope": "fills"},
        validate_strict=True,
    )
    assert len(fill_frame.data) == 2
    assert fill_frame.metadata.fill_set_version == "f1"
    assert fill_frame.metadata.metadata["scope"] == "fills"
    assert fill_frame.data["fill_id"].tolist() == ["fill-000001", "fill-000002"]


def test_to_order_frame_and_fill_frame_require_non_empty_state(broker_config: BrokerSimulatorConfig) -> None:
    broker = BrokerSimulator(config=broker_config)

    with pytest.raises(OrderError, match="empty broker state"):
        broker.to_order_frame()

    with pytest.raises(FillError, match="empty broker fill state"):
        broker.to_fill_frame()


def test_reset_clears_state_and_resets_fill_id_sequence(
    broker_config: BrokerSimulatorConfig,
    market_data: MarketDataFrame,
    created_order: Order,
) -> None:
    broker = BrokerSimulator(config=broker_config)
    broker.accept_order(created_order, accepted_at="2024-01-01 00:00:00+00:00")
    broker.process_market_data(market_data)
    assert broker.fills()[0].fill_id == "fill-000001"

    broker.reset()
    assert broker.n_orders == 0
    assert broker.order_ids == []
    assert broker.fills() == []

    broker.accept_order(created_order, accepted_at="2024-01-01 00:00:00+00:00")
    broker.process_market_data(market_data)
    assert broker.fills()[0].fill_id == "fill-000001"


def test_simulate_broker_on_order_frame_returns_broker_step_and_fill_frame(
    broker_config: BrokerSimulatorConfig,
    market_data: MarketDataFrame,
    order_frame: OrderFrame,
) -> None:
    broker, step, fill_frame = simulate_broker_on_order_frame(
        order_frame,
        market_data,
        config=broker_config,
        execution_style=ExecutionStyle.NEXT_BAR_OPEN,
        fill_set_version="v1",
        metadata={"batch": "pytest"},
        validate_strict=True,
        require_order_ids_subset=True,
    )

    assert isinstance(broker, BrokerSimulator)
    assert isinstance(step, BrokerSimulationStep)
    assert step.processed_order_count == 2
    assert step.fill_count == 2
    assert fill_frame is not None
    assert len(fill_frame.data) == 2
    assert fill_frame.metadata.fill_set_version == "v1"
    assert fill_frame.metadata.metadata["batch"] == "pytest"
    assert broker.status_counts() == {"filled": 2}