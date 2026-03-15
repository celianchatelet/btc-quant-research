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
from btc_quant_institutional.core.exceptions import FillError, ValidationError
from btc_quant_institutional.domain.market_data import MarketDataFrame, OHLCVBar
from btc_quant_institutional.domain.orders import Order, OrderFrame
from btc_quant_institutional.execution.models.costs import FixedBpsCostModel
from btc_quant_institutional.execution.models.latency import FixedLatencyModel
from btc_quant_institutional.execution.models.slippage import FixedSlippageModel
from btc_quant_institutional.execution.models.spread import FixedSpreadBpsModel
from btc_quant_institutional.simulation.broker_simulator import BrokerSimulationStep, BrokerSimulatorConfig
from btc_quant_institutional.simulation.fill_simulator import FillSimulationConfig
from btc_quant_institutional.simulation.market_replay import (
    MarketReplayConfig,
    MarketReplayEngine,
    MarketReplayResult,
    MarketReplayStep,
    _resolve_replay_bounds,
    _slice_market_data_by_iloc,
    replay_market,
)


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
        dataset_name="pytest_bars",
        source="pytest",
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
        generated_by="tests.fill_simulator",
        metadata={"scope": "market-replay"},
    )


@pytest.fixture
def broker_config(fill_config: FillSimulationConfig) -> BrokerSimulatorConfig:
    return BrokerSimulatorConfig(
        fill_simulation_config=fill_config,
        auto_submit_on_accept=True,
        reject_duplicate_order_ids=True,
        generated_by="tests.broker_simulator",
        metadata={"broker": "pytest"},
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
            metadata={"source": "pytest"},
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
            status=OrderStatus.SUBMITTED,
            submitted_at="2024-01-01 01:00:00+00:00",
            time_in_force=TimeInForce.GTC,
            metadata={"source": "pytest"},
        ),
    ]
    return OrderFrame.from_orders(
        orders,
        asset="BTC",
        quote_currency="USDT",
        dataset_name="pytest_orders",
        source="pytest",
        generated_by="tests",
        order_set_version="v1",
        validate_strict=True,
    )


@pytest.fixture
def unfillable_order_frame() -> OrderFrame:
    orders = [
        Order(
            timestamp="2024-01-01 00:00:00+00:00",
            order_id="ord-no-fill-1",
            side=Side.BUY,
            order_type=OrderType.LIMIT,
            quantity=1.0,
            limit_price=80.0,
            symbol="BTCUSDT",
            timeframe="1h",
            exchange=Exchange.BINANCE,
            status=OrderStatus.SUBMITTED,
            submitted_at="2024-01-01 00:00:00+00:00",
            time_in_force=TimeInForce.GTC,
        )
    ]
    return OrderFrame.from_orders(
        orders,
        asset="BTC",
        quote_currency="USDT",
        dataset_name="pytest_orders_empty",
        source="pytest",
        generated_by="tests",
        order_set_version="v1",
        validate_strict=True,
    )


def test_market_replay_config_validates_integer_bounds_and_step_size() -> None:
    config = MarketReplayConfig(
        step_size_bars=2,
        start_bar=1,
        end_bar=3,
        warmup_bars=1,
        include_empty_steps=False,
        generated_by="tests.market_replay",
        metadata={"scope": "pytest"},
    )

    assert config.step_size_bars == 2
    assert config.start_bar == 1
    assert config.end_bar == 3
    assert config.warmup_bars == 1
    assert config.include_empty_steps is False
    assert config.metadata == {"scope": "pytest"}

    with pytest.raises(ValidationError, match="step_size_bars must be a strictly positive integer"):
        MarketReplayConfig(step_size_bars=0)

    with pytest.raises(ValidationError, match="start_bar must be a non-negative integer"):
        MarketReplayConfig(start_bar=-1)

    with pytest.raises(ValidationError, match="end_bar must be a non-negative integer"):
        MarketReplayConfig(end_bar=-1)

    with pytest.raises(ValidationError, match="warmup_bars must be a non-negative integer"):
        MarketReplayConfig(warmup_bars=-1)


def test_slice_market_data_by_iloc_returns_expected_chunk(market_data: MarketDataFrame) -> None:
    chunk = _slice_market_data_by_iloc(market_data, start_idx=1, end_idx_inclusive=2)

    assert chunk.n_rows == 2
    assert chunk.start_timestamp == pd.Timestamp("2024-01-01 01:00:00+00:00")
    assert chunk.end_timestamp == pd.Timestamp("2024-01-01 02:00:00+00:00")
    assert chunk.data["close"].tolist() == [105.0, 96.0]


@pytest.mark.parametrize(
    ("start_idx", "end_idx_inclusive", "message_fragment"),
    [
        (-1, 0, "Invalid market-data iloc slice"),
        (2, 1, "Invalid market-data iloc slice"),
        (10, 12, "empty market-data chunk"),
    ],
)
def test_slice_market_data_by_iloc_rejects_invalid_ranges(
    market_data: MarketDataFrame,
    start_idx: int,
    end_idx_inclusive: int,
    message_fragment: str,
) -> None:
    with pytest.raises((ValidationError, FillError), match=message_fragment):
        _slice_market_data_by_iloc(
            market_data,
            start_idx=start_idx,
            end_idx_inclusive=end_idx_inclusive,
        )


def test_resolve_replay_bounds_applies_warmup_and_caps_end(market_data: MarketDataFrame) -> None:
    config = MarketReplayConfig(start_bar=0, end_bar=99, warmup_bars=2)

    replay_start, replay_end = _resolve_replay_bounds(market_data, config)

    assert replay_start == 2
    assert replay_end == 3


@pytest.mark.parametrize(
    ("config", "message_fragment"),
    [
        (MarketReplayConfig(start_bar=10), "outside the available market-data range"),
        (MarketReplayConfig(start_bar=2, end_bar=1), "earlier than replay_start"),
    ],
)
def test_resolve_replay_bounds_rejects_invalid_ranges(
    market_data: MarketDataFrame,
    config: MarketReplayConfig,
    message_fragment: str,
) -> None:
    with pytest.raises(ValidationError, match=message_fragment):
        _resolve_replay_bounds(market_data, config)


def test_resolve_replay_bounds_rejects_empty_market_data() -> None:
    class EmptyMarketData:
        n_rows = 0

    with pytest.raises(FillError, match="empty MarketDataFrame"):
        _resolve_replay_bounds(EmptyMarketData(), MarketReplayConfig())


def test_market_replay_step_properties_and_serialization(market_data: MarketDataFrame) -> None:
    broker_step = BrokerSimulationStep(
        timestamp_min=market_data.start_timestamp,
        timestamp_max=market_data.end_timestamp,
        processed_order_count=2,
        updated_order_count=1,
        fill_count=3,
        results=(),
        metadata={"scope": "pytest"},
    )
    revealed_chunk = _slice_market_data_by_iloc(market_data, start_idx=1, end_idx_inclusive=2)
    step = MarketReplayStep(
        step_index=4,
        bar_start=1,
        bar_end=2,
        revealed_market_data=revealed_chunk,
        broker_step=broker_step,
        metadata={"kind": "unit_test"},
    )

    assert step.replay_timestamp == pd.Timestamp("2024-01-01 02:00:00+00:00")
    assert step.n_revealed_bars == 2
    assert step.fill_count == 3
    assert step.to_dict()["processed_order_count"] == 2
    assert step.to_dict()["metadata"] == {"kind": "unit_test"}


def test_market_replay_result_properties_and_serialization(
    market_data: MarketDataFrame,
    order_frame: OrderFrame,
    broker_config: BrokerSimulatorConfig,
) -> None:
    engine = MarketReplayEngine(broker_config=broker_config)
    replayed = engine.replay(order_frame, market_data, fill_set_version="v1")

    result = MarketReplayResult(
        broker=replayed.broker,
        steps=replayed.steps,
        order_frame=order_frame,
        final_fill_frame=replayed.final_fill_frame,
        replay_start_bar=replayed.replay_start_bar,
        replay_end_bar=replayed.replay_end_bar,
        metadata={"scope": "pytest"},
    )

    assert result.step_count == len(replayed.steps)
    assert result.total_fill_count == sum(step.fill_count for step in replayed.steps)
    assert result.has_fills is True
    assert result.final_timestamp == replayed.steps[-1].replay_timestamp
    payload = result.to_dict()
    assert payload["replay_start_bar"] == 0
    assert payload["broker_status_counts"] == {"filled": 2}
    assert payload["metadata"] == {"scope": "pytest"}


def test_market_replay_engine_replays_sequential_chunks_and_builds_fill_frame(
    market_data: MarketDataFrame,
    order_frame: OrderFrame,
    broker_config: BrokerSimulatorConfig,
) -> None:
    engine = MarketReplayEngine(
        replay_config=MarketReplayConfig(
            step_size_bars=2,
            include_empty_steps=True,
            generated_by="tests.market_replay",
            metadata={"replay": "pytest"},
        ),
        broker_config=broker_config,
    )

    result = engine.replay(
        order_frame,
        market_data,
        accepted_at="2024-01-01 00:00:00+00:00",
        fill_set_version="fill-v1",
        metadata={"batch": "pytest"},
        validate_strict=True,
        require_order_ids_subset=True,
    )

    assert result.replay_start_bar == 0
    assert result.replay_end_bar == 3
    assert result.step_count == 2
    assert result.total_fill_count == 2
    assert result.has_fills is True
    assert result.final_timestamp == pd.Timestamp("2024-01-01 03:00:00+00:00")
    assert result.metadata["step_size_bars"] == 2
    assert result.metadata["replay"] == "pytest"

    first_step, second_step = result.steps
    assert first_step.bar_start == 0 and first_step.bar_end == 1
    assert first_step.n_revealed_bars == 2
    assert first_step.broker_step.processed_order_count == 2
    assert first_step.fill_count == 1
    assert second_step.bar_start == 2 and second_step.bar_end == 3
    assert second_step.n_revealed_bars == 2
    assert second_step.broker_step.processed_order_count == 1
    assert second_step.fill_count == 1

    assert result.final_fill_frame is not None
    assert len(result.final_fill_frame.data) == 2
    assert result.final_fill_frame.metadata.fill_set_version == "fill-v1"
    assert result.final_fill_frame.metadata.metadata["batch"] == "pytest"
    assert result.final_fill_frame.data["fill_id"].tolist() == ["fill-000001", "fill-000002"]
    assert result.broker.status_counts() == {"filled": 2}


def test_market_replay_engine_can_skip_empty_steps_when_configured(
    market_data: MarketDataFrame,
    unfillable_order_frame: OrderFrame,
    broker_config: BrokerSimulatorConfig,
) -> None:
    engine = MarketReplayEngine(
        replay_config=MarketReplayConfig(
            step_size_bars=2,
            include_empty_steps=False,
        ),
        broker_config=broker_config,
    )

    result = engine.replay(unfillable_order_frame, market_data)

    assert result.step_count == 2
    assert [step.bar_start for step in result.steps] == [0, 2]
    assert all(step.fill_count == 0 for step in result.steps)
    assert result.total_fill_count == 0


def test_market_replay_engine_supports_warmup_and_no_fill_result(
    market_data: MarketDataFrame,
    unfillable_order_frame: OrderFrame,
    broker_config: BrokerSimulatorConfig,
) -> None:
    engine = MarketReplayEngine(
        replay_config=MarketReplayConfig(
            warmup_bars=1,
            start_bar=0,
            end_bar=3,
            step_size_bars=1,
            include_empty_steps=True,
        ),
        broker_config=broker_config,
    )

    result = engine.replay(unfillable_order_frame, market_data)

    assert result.replay_start_bar == 1
    assert result.replay_end_bar == 3
    assert result.step_count == 3
    assert result.total_fill_count == 0
    assert result.has_fills is False
    assert result.final_fill_frame is None
    assert result.broker.status_counts() == {"submitted": 1}


def test_market_replay_engine_rejects_empty_order_frame(
    market_data: MarketDataFrame,
    broker_config: BrokerSimulatorConfig,
) -> None:
    class EmptyOrderFrame:
        n_rows = 0

    engine = MarketReplayEngine(broker_config=broker_config)

    with pytest.raises(ValidationError, match="requires a non-empty OrderFrame"):
        engine.replay(EmptyOrderFrame(), market_data)


def test_replay_market_wrapper_matches_engine_output(
    market_data: MarketDataFrame,
    order_frame: OrderFrame,
    broker_config: BrokerSimulatorConfig,
) -> None:
    replay_config = MarketReplayConfig(step_size_bars=1, include_empty_steps=True)

    direct = MarketReplayEngine(
        replay_config=replay_config,
        broker_config=broker_config,
    ).replay(order_frame, market_data, fill_set_version="v1")
    wrapped = replay_market(
        order_frame,
        market_data,
        replay_config=replay_config,
        broker_config=broker_config,
        fill_set_version="v1",
    )

    assert wrapped.step_count == direct.step_count
    assert wrapped.total_fill_count == direct.total_fill_count
    assert wrapped.replay_start_bar == direct.replay_start_bar
    assert wrapped.replay_end_bar == direct.replay_end_bar
    assert wrapped.broker.status_counts() == direct.broker.status_counts()
    assert wrapped.final_fill_frame is not None
    assert direct.final_fill_frame is not None
    assert wrapped.final_fill_frame.data["fill_id"].tolist() == direct.final_fill_frame.data["fill_id"].tolist()