import pandas as pd
import pytest

from btc_quant_institutional.core.enums import (
    Exchange,
    FillType,
    LiquiditySide,
    OrderStatus,
    OrderType,
    Side,
    TimeInForce,
)
from btc_quant_institutional.core.exceptions import FillError, OrderError, ValidationError
from btc_quant_institutional.domain.orders import Order, OrderFrame
from btc_quant_institutional.execution.fills import (
    ExecutionFillRequest,
    FillBuildConfig,
    FillIdGenerator,
    OrderFillBuilder,
    aggregate_filled_quantity,
    compute_fill_notional,
    compute_remaining_quantity,
    compute_slippage_bps,
    derive_order_status_from_fills,
    fill_frame_from_fills,
    fill_frame_from_order_frame,
    fill_from_order,
    fill_from_request,
    fills_from_order_requests,
    infer_fill_type,
    update_order_from_fills,
)


@pytest.fixture
def sample_order() -> Order:
    return Order(
        timestamp="2024-01-01 00:00:00+00:00",
        order_id="ord-000001",
        side=Side.BUY,
        order_type=OrderType.MARKET,
        quantity=2.0,
        symbol="BTCUSDT",
        timeframe="1h",
        exchange=Exchange.BINANCE,
        status=OrderStatus.SUBMITTED,
        time_in_force=TimeInForce.GTC,
        metadata={"order_source": "pytest"},
    )


@pytest.fixture
def sample_sell_order() -> Order:
    return Order(
        timestamp="2024-01-01 01:00:00+00:00",
        order_id="ord-000002",
        side=Side.SELL,
        order_type=OrderType.MARKET,
        quantity=1.0,
        symbol="BTCUSDT",
        timeframe="1h",
        exchange=Exchange.BINANCE,
        status=OrderStatus.SUBMITTED,
    )


@pytest.fixture
def sample_fill_request() -> ExecutionFillRequest:
    return ExecutionFillRequest(
        timestamp="2024-01-01 00:05:00+00:00",
        price=101.0,
        quantity=0.75,
        fee=0.05,
        fee_currency="USDT",
        reference_price=100.0,
        spread_bps=1.2,
        latency_ms=12.0,
        liquidity_side="taker",
        reason="entry",
        metadata={"source": "pytest"},
    )


@pytest.fixture
def sample_order_frame(sample_order: Order, sample_sell_order: Order) -> OrderFrame:
    return OrderFrame.from_orders(
        [sample_order, sample_sell_order],
        asset="BTC",
        quote_currency="USDT",
        dataset_name="pytest_orders",
        source="pytest",
        generated_by="tests",
        order_set_version="v1",
        validate_strict=True,
    )


def test_execution_fill_request_validates_and_serializes(sample_fill_request: ExecutionFillRequest) -> None:
    assert sample_fill_request.timestamp == pd.Timestamp("2024-01-01 00:05:00", tz="UTC")
    assert sample_fill_request.price == 101.0
    assert sample_fill_request.quantity == 0.75
    assert sample_fill_request.notional == 75.75
    assert sample_fill_request.liquidity_side == LiquiditySide.TAKER
    assert sample_fill_request.to_dict()["liquidity_side"] == "taker"


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"price": 0.0}, "strictly positive"),
        ({"quantity": 0.0}, "strictly positive"),
        ({"fee": -1.0, "fee_currency": "USDT"}, "non-negative"),
        ({"fee": 0.1, "fee_currency": None}, "fee_currency is required"),
        ({"reference_price": 0.0}, "strictly positive"),
        ({"spread_bps": -0.1}, "non-negative"),
        ({"latency_ms": -1.0}, "non-negative"),
    ],
)
def test_execution_fill_request_rejects_invalid_inputs(kwargs: dict[str, object], message_fragment: str) -> None:
    base_kwargs = {
        "timestamp": "2024-01-01 00:00:00+00:00",
        "price": 100.0,
        "quantity": 1.0,
    }
    base_kwargs.update(kwargs)

    with pytest.raises(ValidationError, match=message_fragment):
        ExecutionFillRequest(**base_kwargs)


def test_fill_build_config_and_id_generator_validate_and_emit_deterministic_ids() -> None:
    config = FillBuildConfig(
        fee_currency="USDT",
        default_liquidity_side="maker",
        default_reason="baseline",
        fill_id_prefix="fill",
        metadata={"run": "pytest"},
    )
    assert config.default_liquidity_side == LiquiditySide.MAKER

    generator = FillIdGenerator(prefix="fill", start=7)
    assert generator.peek() == "fill-000007"
    assert generator.next() == "fill-000007"
    assert generator.next() == "fill-000008"

    with pytest.raises(ValidationError, match="non-empty"):
        FillBuildConfig(fill_id_prefix="  ")

    with pytest.raises(ValidationError, match="strictly positive"):
        FillIdGenerator(prefix="fill", start=0)


@pytest.mark.parametrize(
    ("side", "executed_price", "reference_price", "expected_bps"),
    [
        (Side.BUY, 101.0, 100.0, 100.0),
        (Side.SELL, 99.0, 100.0, 101.01010101010101),
    ],
)
def test_compute_helpers_return_expected_values(
    side: Side,
    executed_price: float,
    reference_price: float,
    expected_bps: float,
) -> None:
    assert compute_fill_notional(100.0, 2.5) == 250.0
    assert compute_remaining_quantity(2.0, 0.5) == 1.5
    assert infer_fill_type(order_quantity=2.0, cumulative_filled_quantity=1.0) == FillType.PARTIAL
    assert infer_fill_type(order_quantity=2.0, cumulative_filled_quantity=2.0) == FillType.FULL
    assert compute_slippage_bps(
        side=side,
        executed_price=executed_price,
        reference_price=reference_price,
    ) == pytest.approx(expected_bps)


def test_compute_remaining_quantity_and_aggregate_fills_reject_invalid_states(sample_order: Order) -> None:
    fill_a = fill_from_order(
        sample_order,
        fill_id="fill-000001",
        timestamp="2024-01-01 00:05:00+00:00",
        executed_price=100.0,
        executed_quantity=0.5,
        cumulative_filled_quantity=0.5,
    )
    fill_b = fill_from_order(
        sample_order,
        fill_id="fill-000002",
        timestamp="2024-01-01 00:06:00+00:00",
        executed_price=100.5,
        executed_quantity=0.75,
        cumulative_filled_quantity=1.25,
    )

    assert aggregate_filled_quantity([fill_a, fill_b], order_id=sample_order.order_id) == 1.25

    with pytest.raises(FillError, match="cannot exceed order quantity"):
        compute_remaining_quantity(1.0, 1.1)

    with pytest.raises(FillError, match="different order_id"):
        aggregate_filled_quantity([fill_a, fill_b], order_id="other-order")


def test_fill_from_order_infers_partial_fill_slippage_and_merges_metadata(sample_order: Order) -> None:
    fill = fill_from_order(
        sample_order,
        fill_id="fill-000001",
        timestamp="2024-01-01 00:05:00+00:00",
        executed_price=101.0,
        executed_quantity=0.75,
        cumulative_filled_quantity=0.75,
        fee=0.1,
        fee_currency="USDT",
        liquidity_side="maker",
        reference_price=100.0,
        spread_bps=2.0,
        latency_ms=15.0,
        reason="entry",
        metadata={"fill_source": "pytest"},
    )

    assert fill.order_id == sample_order.order_id
    assert fill.fill_type == FillType.PARTIAL
    assert fill.remaining_quantity == 1.25
    assert fill.is_partial is True
    assert fill.notional == pytest.approx(75.75)
    assert fill.slippage_bps == pytest.approx(100.0)
    assert fill.liquidity_side == LiquiditySide.MAKER
    assert fill.metadata["order_source"] == "pytest"
    assert fill.metadata["fill_source"] == "pytest"


def test_fill_from_request_applies_defaults_and_batch_builds_fills(sample_order: Order) -> None:
    requests = [
        ExecutionFillRequest(
            timestamp="2024-01-01 00:05:00+00:00",
            price=100.0,
            quantity=0.5,
        ),
        ExecutionFillRequest(
            timestamp="2024-01-01 00:10:00+00:00",
            price=100.5,
            quantity=1.5,
            fee=0.2,
            fee_currency="USDT",
            reference_price=100.0,
        ),
    ]

    single_fill = fill_from_request(
        sample_order,
        requests[0],
        fill_id="fill-000001",
        cumulative_filled_quantity=0.5,
        default_liquidity_side="unknown",
        default_reason="default-reason",
        metadata={"batch": "single"},
    )
    assert single_fill.reason == "default-reason"
    assert single_fill.liquidity_side == LiquiditySide.UNKNOWN
    assert single_fill.metadata["batch"] == "single"

    fills = fills_from_order_requests(
        sample_order,
        requests,
        fill_id_prefix="fill",
        default_fee_currency="USDT",
        default_liquidity_side="taker",
        default_reason="batched",
        metadata={"batch": "multi"},
    )

    assert [fill.fill_id for fill in fills] == ["fill-000001", "fill-000002"]
    assert fills[0].fill_type == FillType.PARTIAL
    assert fills[1].fill_type == FillType.FULL
    assert fills[1].fee_currency == "USDT"
    assert fills[1].liquidity_side == LiquiditySide.TAKER
    assert fills[1].reason == "batched"
    assert fills[1].metadata["batch"] == "multi"


def test_fill_frame_helpers_build_valid_fill_frames(
    sample_order: Order,
    sample_sell_order: Order,
    sample_order_frame: OrderFrame,
) -> None:
    fills = [
        fill_from_order(
            sample_order,
            fill_id="fill-000001",
            timestamp="2024-01-01 00:05:00+00:00",
            executed_price=100.0,
            executed_quantity=2.0,
            cumulative_filled_quantity=2.0,
        ),
        fill_from_order(
            sample_sell_order,
            fill_id="fill-000002",
            timestamp="2024-01-01 01:05:00+00:00",
            executed_price=101.0,
            executed_quantity=1.0,
            cumulative_filled_quantity=1.0,
        ),
    ]

    fill_frame = fill_frame_from_fills(
        fills,
        asset="BTC",
        dataset_name="pytest_fills",
        source="pytest",
        generated_by="tests",
        fill_set_version="v1",
        metadata={"scope": "all"},
    )
    assert len(fill_frame.data) == 2
    assert fill_frame.metadata.dataset_name == "pytest_fills"

    aligned_fill_frame = fill_frame_from_order_frame(
        sample_order_frame,
        fills,
        generated_by="tests",
        fill_set_version="v1",
        metadata={"scope": "aligned"},
    )
    assert len(aligned_fill_frame.data) == 2
    assert set(aligned_fill_frame.data["order_id"].tolist()) == {
        sample_order.order_id,
        sample_sell_order.order_id,
    }

    with pytest.raises(FillError, match="empty fill collection"):
        fill_frame_from_fills([])


def test_order_status_derivation_and_update_from_fills(sample_order: Order) -> None:
    partial_fill = fill_from_order(
        sample_order,
        fill_id="fill-000001",
        timestamp="2024-01-01 00:05:00+00:00",
        executed_price=100.0,
        executed_quantity=0.5,
        cumulative_filled_quantity=0.5,
    )
    full_fill = fill_from_order(
        sample_order,
        fill_id="fill-000002",
        timestamp="2024-01-01 00:10:00+00:00",
        executed_price=100.5,
        executed_quantity=1.5,
        cumulative_filled_quantity=2.0,
    )

    assert derive_order_status_from_fills(sample_order, [partial_fill]) == OrderStatus.PARTIALLY_FILLED
    assert derive_order_status_from_fills(sample_order, [partial_fill, full_fill]) == OrderStatus.FILLED

    updated_order = update_order_from_fills(
        sample_order,
        [partial_fill, full_fill],
        metadata_update={"updated_by": "pytest"},
    )
    assert updated_order.status == OrderStatus.FILLED
    assert updated_order.submitted_at == partial_fill.timestamp
    assert updated_order.metadata["filled_quantity"] == 2.0
    assert updated_order.metadata["last_fill_timestamp"] == full_fill.timestamp
    assert updated_order.metadata["updated_by"] == "pytest"


def test_update_order_from_fills_rejects_mismatched_order_ids(
    sample_order: Order,
    sample_sell_order: Order,
) -> None:
    foreign_fill = fill_from_order(
        sample_sell_order,
        fill_id="fill-000002",
        timestamp="2024-01-01 01:05:00+00:00",
        executed_price=101.0,
        executed_quantity=1.0,
        cumulative_filled_quantity=1.0,
    )

    with pytest.raises(OrderError, match="different order_id"):
        update_order_from_fills(sample_order, [foreign_fill])


def test_order_fill_builder_preserves_id_continuity_and_can_build_fill_frame(
    sample_order: Order,
    sample_sell_order: Order,
    sample_order_frame: OrderFrame,
) -> None:
    builder = OrderFillBuilder(
        FillBuildConfig(
            fee_currency="USDT",
            default_liquidity_side="maker",
            default_reason="builder-default",
            fill_id_prefix="fill",
            metadata={"run": "pytest"},
        )
    )

    first_fill = builder.build_fill(
        sample_order,
        ExecutionFillRequest(
            timestamp="2024-01-01 00:05:00+00:00",
            price=100.0,
            quantity=0.5,
        ),
        cumulative_filled_quantity=0.5,
        metadata={"scope": "single"},
    )
    assert first_fill.fill_id == "fill-000001"
    assert first_fill.reason == "builder-default"
    assert first_fill.liquidity_side == LiquiditySide.MAKER
    assert first_fill.metadata["run"] == "pytest"
    assert first_fill.metadata["scope"] == "single"

    fill_frame = builder.build_fill_frame(
        sample_order_frame,
        {
            sample_order.order_id: [
                ExecutionFillRequest(
                    timestamp="2024-01-01 00:10:00+00:00",
                    price=100.2,
                    quantity=1.5,
                )
            ],
            sample_sell_order.order_id: [
                ExecutionFillRequest(
                    timestamp="2024-01-01 01:05:00+00:00",
                    price=101.0,
                    quantity=1.0,
                )
            ],
        },
        generated_by="tests",
        fill_set_version="v1",
        metadata={"scope": "frame"},
    )

    assert len(fill_frame.data) == 2
    assert fill_frame.data["fill_id"].tolist() == ["fill-000002", "fill-000003"]

    with pytest.raises(FillError, match="Unknown order_id"):
        builder.build_fill_frame(
            sample_order_frame,
            {
                "missing-order": [
                    ExecutionFillRequest(
                        timestamp="2024-01-01 00:00:00+00:00",
                        price=100.0,
                        quantity=0.1,
                    )
                ]
            },
        )