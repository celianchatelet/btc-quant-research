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
from btc_quant_institutional.simulation.fill_simulator import (
    FillSimulationConfig,
    simulate_order_fills,
    simulate_order_frame_fills,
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
def submitted_market_buy() -> Order:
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
        submitted_at="2024-01-01 00:00:00+00:00",
        time_in_force=TimeInForce.GTC,
        metadata={"source": "pytest"},
    )


@pytest.fixture
def default_config() -> FillSimulationConfig:
    return FillSimulationConfig(
        execution_style=ExecutionStyle.NEXT_BAR_OPEN,
        spread_model=FixedSpreadBpsModel(10.0),
        slippage_model=FixedSlippageModel(5.0),
        cost_model=FixedBpsCostModel(20.0),
        latency_model=FixedLatencyModel(0.0),
        default_fee_currency="USDT",
        fill_id_prefix="fill",
        generated_by="tests",
        metadata={"sim": "pytest"},
    )


@pytest.fixture
def order_frame(submitted_market_buy: Order) -> OrderFrame:
    second_order = Order(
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
    )
    return OrderFrame.from_orders(
        [submitted_market_buy, second_order],
        asset="BTC",
        quote_currency="USDT",
        dataset_name="pytest_orders",
        source="pytest",
        generated_by="tests",
        order_set_version="v1",
        validate_strict=True,
    )


def test_fill_simulation_config_validates_components_and_strings() -> None:
    config = FillSimulationConfig(
        execution_style="mid",
        default_fee_currency=" USDT ",
        fill_id_prefix=" fill ",
    )

    assert config.execution_style == ExecutionStyle.MID
    assert config.default_fee_currency == "USDT"
    assert config.fill_id_prefix == "fill"

    with pytest.raises(ValidationError, match="BaseSpreadModel"):
        FillSimulationConfig(spread_model=object())

    with pytest.raises(ValidationError, match="strictly positive"):
        FillSimulationConfig(max_bar_participation=0.0)

    with pytest.raises(ValidationError, match="non-empty"):
        FillSimulationConfig(default_fee_currency="   ")


def test_simulate_market_order_applies_spread_slippage_costs_and_latency(
    market_data: MarketDataFrame,
    submitted_market_buy: Order,
    default_config: FillSimulationConfig,
) -> None:
    config = FillSimulationConfig(
        execution_style=ExecutionStyle.NEXT_BAR_OPEN,
        spread_model=default_config.spread_model,
        slippage_model=default_config.slippage_model,
        cost_model=default_config.cost_model,
        latency_model=FixedLatencyModel(1.0),
        default_fee_currency="USDT",
        fill_id_prefix="fill",
        generated_by="tests",
        metadata={"scope": "market"},
    )

    result = simulate_order_fills(submitted_market_buy, market_data, config=config)

    assert result.has_fills is True
    assert result.is_fully_filled is True
    assert result.filled_quantity == pytest.approx(2.0)
    assert result.remaining_quantity == pytest.approx(0.0)
    assert result.eligible_timestamp == pd.Timestamp("2024-01-01 00:00:00.001000+00:00")
    assert result.terminal_reason == "fully_filled"
    assert result.checked_bar_count == 1
    assert result.updated_order.status == OrderStatus.FILLED
    assert result.updated_order.metadata["terminal_reason"] == "fully_filled"
    assert result.metadata["execution_style"] == "next_bar_open"

    fill = result.fills[0]
    # 104 + half spread(10bps)=104.052 + slippage(5bps)=104.104026
    assert fill.timestamp == pd.Timestamp("2024-01-01 01:00:00+00:00")
    assert fill.price == pytest.approx(104.104026)
    assert fill.quantity == pytest.approx(2.0)
    assert fill.reference_price == pytest.approx(104.0)
    assert fill.spread_bps == pytest.approx(10.0)
    assert fill.slippage_bps == pytest.approx(5.0)
    assert fill.fee == pytest.approx(fill.notional * 0.002)
    assert fill.fee_currency == "USDT"
    assert fill.reason == "simulated_market"
    assert fill.metadata["execution_style"] == "next_bar_open"
    assert fill.metadata["cost_breakdown"]["commission"] == pytest.approx(fill.fee)


def test_simulate_limit_order_fills_at_better_open_without_spread_or_slippage_by_default(
    market_data: MarketDataFrame,
) -> None:
    order = Order(
        timestamp="2024-01-01 00:00:00+00:00",
        order_id="ord-limit-1",
        side=Side.BUY,
        order_type=OrderType.LIMIT,
        quantity=1.0,
        limit_price=105.0,
        symbol="BTCUSDT",
        timeframe="1h",
        exchange=Exchange.BINANCE,
        status=OrderStatus.SUBMITTED,
        submitted_at="2024-01-01 00:00:00+00:00",
        time_in_force=TimeInForce.GTC,
    )

    result = simulate_order_fills(
        order,
        market_data,
        config=FillSimulationConfig(cost_model=FixedBpsCostModel(1.0), default_fee_currency="USDT"),
    )

    fill = result.fills[0]
    assert fill.price == pytest.approx(100.0)
    assert fill.reference_price == pytest.approx(100.0)
    assert fill.spread_bps == pytest.approx(0.0)
    assert fill.slippage_bps == pytest.approx(0.0)
    assert fill.liquidity_side.value == "maker"
    assert result.updated_order.status == OrderStatus.FILLED


def test_simulate_stop_order_uses_gap_through_open_and_taker_liquidity(
    market_data: MarketDataFrame,
) -> None:
    order = Order(
        timestamp="2024-01-01 00:00:00+00:00",
        order_id="ord-stop-1",
        side=Side.BUY,
        order_type=OrderType.STOP,
        quantity=1.0,
        stop_price=103.0,
        symbol="BTCUSDT",
        timeframe="1h",
        exchange=Exchange.BINANCE,
        status=OrderStatus.SUBMITTED,
        submitted_at="2024-01-01 00:00:00+00:00",
        time_in_force=TimeInForce.GTC,
    )

    result = simulate_order_fills(
        order,
        market_data,
        config=FillSimulationConfig(
            spread_model=FixedSpreadBpsModel(0.0),
            slippage_model=FixedSlippageModel(0.0),
            cost_model=FixedBpsCostModel(1.0),
            latency_model=FixedLatencyModel(0.0),
            default_fee_currency="USDT",
        ),
    )

    fill = result.fills[0]
    assert fill.timestamp == pd.Timestamp("2024-01-01 00:00:00+00:00")
    assert fill.reference_price == pytest.approx(103.0)
    assert fill.price == pytest.approx(103.0)
    assert fill.liquidity_side.value == "taker"
    assert fill.reason == "simulated_stop"


def test_simulate_partial_fills_across_bars_with_participation_cap(
    market_data: MarketDataFrame,
    submitted_market_buy: Order,
) -> None:
    config = FillSimulationConfig(
        max_bar_participation=0.25,
        spread_model=FixedSpreadBpsModel(0.0),
        slippage_model=FixedSlippageModel(0.0),
        cost_model=FixedBpsCostModel(1.0),
        latency_model=FixedLatencyModel(0.0),
        allow_partial_fills=True,
        default_fee_currency="USDT",
    )
    large_order = Order(
        timestamp=submitted_market_buy.timestamp,
        order_id="ord-large-1",
        side=Side.BUY,
        order_type=OrderType.MARKET,
        quantity=7.0,
        symbol=submitted_market_buy.symbol,
        timeframe=submitted_market_buy.timeframe,
        exchange=submitted_market_buy.exchange,
        status=OrderStatus.SUBMITTED,
        submitted_at=submitted_market_buy.submitted_at,
        time_in_force=TimeInForce.GTC,
    )

    result = simulate_order_fills(large_order, market_data, config=config)

    assert len(result.fills) == 3
    assert [fill.quantity for fill in result.fills] == pytest.approx([2.5, 2.0, 2.5])
    assert [fill.fill_type.value for fill in result.fills] == ["partial", "partial", "full"]
    assert result.filled_quantity == pytest.approx(7.0)
    assert result.updated_order.status == OrderStatus.FILLED
    assert result.last_fill_timestamp == pd.Timestamp("2024-01-01 02:00:00+00:00")


def test_fok_order_cancels_when_first_eligible_bar_cannot_complete(
    market_data: MarketDataFrame,
    submitted_market_buy: Order,
) -> None:
    order = Order(
        timestamp=submitted_market_buy.timestamp,
        order_id="ord-fok-1",
        side=Side.BUY,
        order_type=OrderType.MARKET,
        quantity=3.0,
        symbol=submitted_market_buy.symbol,
        timeframe=submitted_market_buy.timeframe,
        exchange=submitted_market_buy.exchange,
        status=OrderStatus.SUBMITTED,
        submitted_at=submitted_market_buy.submitted_at,
        time_in_force=TimeInForce.FOK,
    )
    config = FillSimulationConfig(
        max_bar_participation=0.25,
        spread_model=FixedSpreadBpsModel(0.0),
        slippage_model=FixedSlippageModel(0.0),
        cost_model=FixedBpsCostModel(1.0),
        latency_model=FixedLatencyModel(0.0),
        default_fee_currency="USDT",
    )

    result = simulate_order_fills(order, market_data, config=config)

    assert result.has_fills is False
    assert result.checked_bar_count == 1
    assert result.terminal_reason == "fok_cannot_complete"
    assert result.updated_order.status == OrderStatus.CANCELLED
    assert result.updated_order.metadata["terminal_reason"] == "fok_cannot_complete"


def test_day_limit_order_expires_unfilled_when_never_touched(market_data: MarketDataFrame) -> None:
    order = Order(
        timestamp="2024-01-01 00:00:00+00:00",
        order_id="ord-day-1",
        side=Side.BUY,
        order_type=OrderType.LIMIT,
        quantity=1.0,
        limit_price=90.0,
        symbol="BTCUSDT",
        timeframe="1h",
        exchange=Exchange.BINANCE,
        status=OrderStatus.SUBMITTED,
        submitted_at="2024-01-01 00:00:00+00:00",
        time_in_force=TimeInForce.DAY,
    )

    result = simulate_order_fills(order, market_data, config=FillSimulationConfig())

    assert result.has_fills is False
    assert result.checked_bar_count == 4
    assert result.terminal_reason == "day_order_expired_unfilled"
    assert result.updated_order.status == OrderStatus.EXPIRED


@pytest.mark.parametrize(
    ("order_overrides", "message_fragment"),
    [
        ({"symbol": "ETHUSDT"}, "symbol differs"),
        ({"timeframe": "4h"}, "timeframe differs"),
        ({"exchange": Exchange.OKX}, "exchange differs"),
        ({"status": OrderStatus.CANCELLED}, "expects an active/submitted order"),
    ],
)
def test_simulate_order_fills_rejects_incompatible_order_and_market_data(
    market_data: MarketDataFrame,
    submitted_market_buy: Order,
    order_overrides: dict[str, object],
    message_fragment: str,
) -> None:
    kwargs = {
        "timestamp": submitted_market_buy.timestamp,
        "order_id": submitted_market_buy.order_id,
        "side": submitted_market_buy.side,
        "order_type": submitted_market_buy.order_type,
        "quantity": submitted_market_buy.quantity,
        "symbol": submitted_market_buy.symbol,
        "timeframe": submitted_market_buy.timeframe,
        "exchange": submitted_market_buy.exchange,
        "status": submitted_market_buy.status,
        "submitted_at": submitted_market_buy.submitted_at,
        "time_in_force": submitted_market_buy.time_in_force,
        "metadata": submitted_market_buy.metadata,
    }
    kwargs.update(order_overrides)
    order = Order(**kwargs)

    with pytest.raises(FillError, match=message_fragment):
        simulate_order_fills(order, market_data)


def test_simulate_order_frame_fills_returns_results_and_fill_frame(
    market_data: MarketDataFrame,
    order_frame: OrderFrame,
) -> None:
    config = FillSimulationConfig(
        spread_model=FixedSpreadBpsModel(0.0),
        slippage_model=FixedSlippageModel(0.0),
        cost_model=FixedBpsCostModel(1.0),
        latency_model=FixedLatencyModel(0.0),
        default_fee_currency="USDT",
        fill_id_prefix="fill",
        generated_by="tests.fill_sim",
    )

    results, fill_frame = simulate_order_frame_fills(
        order_frame,
        market_data,
        config=config,
        generated_by="tests",
        fill_set_version="v1",
        metadata={"batch": "pytest"},
        validate_strict=True,
    )

    assert len(results) == 2
    assert fill_frame is not None
    assert len(fill_frame.data) == 2
    assert fill_frame.metadata.fill_set_version == "v1"
    assert fill_frame.metadata.generated_by == "tests"
    assert fill_frame.metadata.metadata["batch"] == "pytest"
    assert fill_frame.data["fill_id"].tolist() == ["fill-000001", "fill-000002"]
    assert set(fill_frame.data["order_id"].tolist()) == {"ord-000001", "ord-000002"}


def test_simulate_order_frame_fills_returns_none_when_no_order_fills(market_data: MarketDataFrame) -> None:
    order = Order(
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
        expires_at="2024-01-01 03:30:00+00:00",
    )
    frame = OrderFrame.from_orders(
        [order],
        asset="BTC",
        quote_currency="USDT",
        dataset_name="pytest_orders_empty",
        source="pytest",
        validate_strict=True,
    )

    results, fill_frame = simulate_order_frame_fills(frame, market_data, config=FillSimulationConfig())

    assert len(results) == 1
    assert results[0].has_fills is False
    assert fill_frame is None