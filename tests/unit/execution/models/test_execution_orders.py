import pandas as pd
import pytest

from btc_quant_institutional.core.constants import (
    COL_EXCHANGE,
    COL_SYMBOL,
    COL_TIMEFRAME,
    COL_TIMESTAMP,
)
from btc_quant_institutional.core.enums import (
    Exchange,
    OrderStatus,
    OrderType,
    Side,
    SignalSide,
    SignalType,
    TimeInForce,
)
from btc_quant_institutional.core.exceptions import OrderError, ValidationError
from btc_quant_institutional.domain.signals import SignalFrame, SignalSpec, TradingSignal
from btc_quant_institutional.execution.orders import (
    ExecutionOrderRequest,
    OrderIdGenerator,
    OrderTranslationConfig,
    SignalOrderTranslator,
    compute_submission_timestamp,
    order_for_target_position_change,
    order_frame_from_signal_frame,
    order_from_request,
    order_from_signal,
    order_request_from_signal,
    orders_from_signal_frame,
    timeframe_to_timedelta,
)


@pytest.fixture
def sample_signal() -> TradingSignal:
    return TradingSignal(
        timestamp="2024-01-01 00:00:00+00:00",
        name="signal_momentum",
        value=1.0,
        side=SignalSide.LONG,
        symbol="BTCUSDT",
        timeframe="1h",
        exchange=Exchange.BINANCE,
        confidence=0.8,
        strength=0.6,
        horizon_bars=3,
        decision_lag_bars=1,
        metadata={"source": "pytest"},
    )


@pytest.fixture
def sample_short_signal() -> TradingSignal:
    return TradingSignal(
        timestamp="2024-01-01 01:00:00+00:00",
        name="signal_reversion",
        value=-1.0,
        side=SignalSide.SHORT,
        symbol="BTCUSDT",
        timeframe="1h",
        exchange=Exchange.BINANCE,
        confidence=0.55,
        strength=0.4,
        horizon_bars=2,
        decision_lag_bars=2,
        metadata={"source": "pytest"},
    )


@pytest.fixture
def sample_signal_frame() -> SignalFrame:
    timestamps = pd.date_range("2024-01-01 00:00:00", periods=3, freq="h", tz="UTC")
    signal_name = "signal_alpha"

    data = pd.DataFrame(
        {
            COL_TIMESTAMP: timestamps,
            signal_name: [1.0, -1.0, 0.0],
            f"{signal_name}_side": [
                SignalSide.LONG.value,
                SignalSide.SHORT.value,
                SignalSide.FLAT.value,
            ],
            f"{signal_name}_confidence": [0.9, 0.8, 0.7],
            f"{signal_name}_strength": [0.6, 0.5, 0.0],
            COL_SYMBOL: ["BTCUSDT"] * 3,
            COL_TIMEFRAME: ["1h"] * 3,
            COL_EXCHANGE: [Exchange.BINANCE.value] * 3,
        }
    )

    spec = SignalSpec(
        name=signal_name,
        signal_type=SignalType.DIRECTIONAL,
        side_semantics=SignalSide.LONG_FLAT_SHORT,
        horizon_bars=2,
        decision_lag_bars=1,
        allows_flat=True,
        nullable=False,
    )

    return SignalFrame.from_dataframe(
        data,
        signal_specs=(spec,),
        symbol="BTCUSDT",
        asset="BTC",
        quote_currency="USDT",
        timeframe="1h",
        exchange=Exchange.BINANCE,
        dataset_name="pytest_signals",
        source="pytest",
        validate_strict=True,
    )


def test_execution_order_request_validates_and_serializes() -> None:
    request = ExecutionOrderRequest(
        timestamp="2024-01-01 00:00:00+00:00",
        side="buy",
        quantity=2.5,
        order_type="limit",
        time_in_force="gtc",
        limit_price=100.0,
        decision_lag_bars=2,
        signal_name="signal_alpha",
        reason="entry",
        tag="momentum",
        metadata={"k": "v"},
    )

    assert request.timestamp == pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
    assert request.side == Side.BUY
    assert request.order_type == OrderType.LIMIT
    assert request.time_in_force == TimeInForce.GTC
    assert request.quantity == 2.5
    assert request.limit_price == 100.0
    assert request.to_dict()["side"] == "buy"


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"quantity": 0.0}, "strictly positive"),
        ({"order_type": "limit", "limit_price": None}, "require limit_price"),
        ({"order_type": "stop", "stop_price": None}, "require stop_price"),
        (
            {"order_type": "market", "limit_price": 100.0},
            "must not define limit_price or stop_price",
        ),
    ],
)
def test_execution_order_request_rejects_invalid_inputs(kwargs: dict[str, object], message_fragment: str) -> None:
    base_kwargs = {
        "timestamp": "2024-01-01 00:00:00+00:00",
        "side": "buy",
        "quantity": 1.0,
        "order_type": "market",
        "time_in_force": "gtc",
    }
    base_kwargs.update(kwargs)

    with pytest.raises(ValidationError, match=message_fragment):
        ExecutionOrderRequest(**base_kwargs)


def test_order_translation_config_validates_prefix_and_created_at_mode() -> None:
    config = OrderTranslationConfig(
        quantity=1.5,
        order_type="market",
        time_in_force="gtc",
        default_status="created",
        submit_immediately=True,
        created_at_mode="submission",
        order_id_prefix="ord",
    )

    assert config.quantity == 1.5
    assert config.order_type == OrderType.MARKET
    assert config.default_status == OrderStatus.CREATED
    assert config.created_at_mode == "submission"

    with pytest.raises(ValidationError, match="created_at_mode"):
        OrderTranslationConfig(quantity=1.0, created_at_mode="bad-mode")


def test_order_id_generator_emits_deterministic_sequence() -> None:
    generator = OrderIdGenerator(prefix="ord", start=7)

    assert generator.peek() == "ord-000007"
    assert generator.next() == "ord-000007"
    assert generator.next() == "ord-000008"


@pytest.mark.parametrize(
    ("timeframe", "expected"),
    [
        ("1m", pd.Timedelta(minutes=1)),
        ("15m", pd.Timedelta(minutes=15)),
        ("1h", pd.Timedelta(hours=1)),
        ("4h", pd.Timedelta(hours=4)),
        ("1d", pd.Timedelta(days=1)),
    ],
)
def test_timeframe_helpers_return_expected_offsets(timeframe: str, expected: pd.Timedelta) -> None:
    assert timeframe_to_timedelta(timeframe) == expected

    submitted_at = compute_submission_timestamp(
        "2024-01-01 00:00:00+00:00",
        timeframe=timeframe,
        decision_lag_bars=2,
    )
    assert submitted_at == pd.Timestamp("2024-01-01 00:00:00", tz="UTC") + 2 * expected


def test_order_request_from_signal_maps_signal_side_and_merges_metadata(
    sample_signal: TradingSignal,
    sample_short_signal: TradingSignal,
) -> None:
    long_request = order_request_from_signal(
        sample_signal,
        quantity=2.0,
        metadata={"extra": 1},
    )
    short_request = order_request_from_signal(sample_short_signal, quantity=3.0)

    assert long_request.side == Side.BUY
    assert short_request.side == Side.SELL
    assert long_request.signal_name == sample_signal.name
    assert long_request.metadata["source"] == "pytest"
    assert long_request.metadata["extra"] == 1

    flat_signal = TradingSignal(
        timestamp="2024-01-01 00:00:00+00:00",
        name="signal_flat",
        value=0.0,
        side=SignalSide.FLAT,
        symbol="BTCUSDT",
        timeframe="1h",
        exchange=Exchange.BINANCE,
        horizon_bars=1,
        decision_lag_bars=1,
    )
    with pytest.raises(OrderError, match="flat signal"):
        order_request_from_signal(flat_signal, quantity=1.0)


def test_order_from_request_populates_created_and_submitted_timestamps() -> None:
    request = ExecutionOrderRequest(
        timestamp="2024-01-01 00:00:00+00:00",
        side=Side.BUY,
        quantity=1.0,
        decision_lag_bars=2,
    )

    order = order_from_request(
        request,
        order_id="ord-000001",
        symbol="BTCUSDT",
        timeframe="1h",
        exchange=Exchange.BINANCE,
        status=OrderStatus.CREATED,
        created_at_mode="submission",
        submit_immediately=True,
    )

    assert order.order_id == "ord-000001"
    assert order.exchange == Exchange.BINANCE
    assert order.created_at == pd.Timestamp("2024-01-01 02:00:00", tz="UTC")
    assert order.submitted_at == pd.Timestamp("2024-01-01 02:00:00", tz="UTC")
    assert order.status == OrderStatus.CREATED


def test_order_from_signal_derives_submission_time_from_decision_lag(
    sample_short_signal: TradingSignal,
) -> None:
    order = order_from_signal(
        sample_short_signal,
        order_id="ord-000002",
        quantity=1.25,
        order_type="market",
        status="created",
        created_at_mode="timestamp",
        submit_immediately=True,
        reason="signal_translation",
        tag="alpha",
        metadata={"layer": "execution"},
    )

    assert order.side == Side.SELL
    assert order.timestamp == pd.Timestamp("2024-01-01 01:00:00", tz="UTC")
    assert order.created_at == pd.Timestamp("2024-01-01 01:00:00", tz="UTC")
    assert order.submitted_at == pd.Timestamp("2024-01-01 03:00:00", tz="UTC")
    assert order.reason == "signal_translation"
    assert order.tag == "alpha"
    assert order.metadata["source"] == "pytest"
    assert order.metadata["layer"] == "execution"


@pytest.mark.parametrize(
    ("current_quantity", "target_quantity", "expected_side", "expected_quantity"),
    [
        (0.0, 2.0, Side.BUY, 2.0),
        (3.0, 1.0, Side.SELL, 2.0),
        (-1.0, 1.5, Side.BUY, 2.5),
    ],
)
def test_order_for_target_position_change_builds_expected_delta_order(
    current_quantity: float,
    target_quantity: float,
    expected_side: Side,
    expected_quantity: float,
) -> None:
    order = order_for_target_position_change(
        timestamp="2024-01-01 00:00:00+00:00",
        symbol="BTCUSDT",
        timeframe="1h",
        exchange=Exchange.BINANCE,
        current_quantity=current_quantity,
        target_quantity=target_quantity,
        order_id="ord-target",
        decision_lag_bars=1,
    )

    assert order is not None
    assert order.side == expected_side
    assert order.quantity == expected_quantity
    assert order.submitted_at == pd.Timestamp("2024-01-01 01:00:00", tz="UTC")


def test_order_for_target_position_change_returns_none_when_already_at_target() -> None:
    order = order_for_target_position_change(
        timestamp="2024-01-01 00:00:00+00:00",
        symbol="BTCUSDT",
        timeframe="1h",
        exchange=Exchange.BINANCE,
        current_quantity=1.0,
        target_quantity=1.0,
        order_id="ord-noop",
    )

    assert order is None


def test_signal_order_translator_translates_individual_signals(sample_signal: TradingSignal) -> None:
    translator = SignalOrderTranslator(
        OrderTranslationConfig(
            quantity=2.0,
            order_type="market",
            time_in_force="gtc",
            default_status="created",
            submit_immediately=True,
            created_at_mode="timestamp",
            order_id_prefix="ord",
            metadata={"from_config": True},
        )
    )

    order = translator.translate_signal(sample_signal, metadata={"extra": True})

    assert order.order_id == "ord-000001"
    assert order.side == Side.BUY
    assert order.quantity == 2.0
    assert order.metadata["from_config"] is True
    assert order.metadata["extra"] is True
    assert order.submitted_at == pd.Timestamp("2024-01-01 01:00:00", tz="UTC")


def test_orders_from_signal_frame_translates_non_flat_signals(sample_signal_frame: SignalFrame) -> None:
    orders = orders_from_signal_frame(
        sample_signal_frame,
        quantity=1.0,
        order_id_prefix="ord",
        skip_flat=True,
        skip_zero_values=True,
    )

    assert len(orders) == 2
    assert [order.order_id for order in orders] == ["ord-000001", "ord-000002"]
    assert [order.side for order in orders] == [Side.BUY, Side.SELL]
    assert all(order.signal_name == "signal_alpha" for order in orders)


def test_order_frame_from_signal_frame_returns_validated_order_frame(sample_signal_frame: SignalFrame) -> None:
    order_frame = order_frame_from_signal_frame(
        sample_signal_frame,
        quantity=1.0,
        order_id_prefix="ord",
        skip_flat=True,
        skip_zero_values=True,
        generated_by="pytest",
        order_set_version="v1",
    )

    assert order_frame.n_rows == 2
    assert order_frame.metadata.asset == "BTC"
    assert order_frame.metadata.quote_currency == "USDT"
    assert order_frame.metadata.generated_by == "pytest"
    assert order_frame.metadata.order_set_version == "v1"