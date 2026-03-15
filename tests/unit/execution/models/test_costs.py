import pytest

from btc_quant_institutional.core.constants import BPS_DENOMINATOR
from btc_quant_institutional.core.enums import LiquiditySide, Side
from btc_quant_institutional.core.exceptions import ValidationError
from btc_quant_institutional.execution.models.costs import (
    BorrowFundingCostModel,
    CompositeCostModel,
    CostBreakdown,
    CostContext,
    FixedBpsCostModel,
    FlatFeeCostModel,
    MakerTakerCostModel,
    ZeroCostModel,
    aggregate_cost_breakdowns,
    bps_to_fraction,
    compute_notional,
    cost_bps_from_amount,
    cost_from_bps,
    fraction_to_bps,
)


def test_compute_notional_returns_price_times_quantity() -> None:
    assert compute_notional(100.0, 2.5) == pytest.approx(250.0)
    assert compute_notional(25000.0, 0.01) == pytest.approx(250.0)


@pytest.mark.parametrize(
    ("price", "quantity", "message_fragment"),
    [
        (0.0, 1.0, "price must be strictly positive"),
        (-1.0, 1.0, "price must be strictly positive"),
        (100.0, 0.0, "quantity must be strictly positive"),
        (100.0, -1.0, "quantity must be strictly positive"),
    ],
)
def test_compute_notional_rejects_invalid_inputs(
    price: float,
    quantity: float,
    message_fragment: str,
) -> None:
    with pytest.raises(ValidationError, match=message_fragment):
        compute_notional(price, quantity)


@pytest.mark.parametrize(
    ("value_bps", "expected_fraction"),
    [
        (0.0, 0.0),
        (12.5, 0.00125),
        (100.0, 0.01),
    ],
)
def test_bps_to_fraction_returns_expected_values(value_bps: float, expected_fraction: float) -> None:
    assert bps_to_fraction(value_bps) == pytest.approx(expected_fraction)


@pytest.mark.parametrize(
    ("value_fraction", "expected_bps"),
    [
        (0.0, 0.0),
        (0.00125, 12.5),
        (0.01, 100.0),
    ],
)
def test_fraction_to_bps_returns_expected_values(value_fraction: float, expected_bps: float) -> None:
    assert fraction_to_bps(value_fraction) == pytest.approx(expected_bps)


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"value_bps": -1.0}, "value_bps must be non-negative"),
        ({"value_fraction": -0.1}, "value_fraction must be non-negative"),
        ({"notional": -1.0, "cost_bps": 10.0}, "notional must be non-negative"),
        ({"notional": 100.0, "cost_bps": -1.0}, "cost_bps must be non-negative"),
        ({"notional": 0.0, "cost_amount": 1.0}, "notional must be strictly positive"),
        ({"notional": 100.0, "cost_amount": -1.0}, "cost_amount must be non-negative"),
    ],
)
def test_low_level_cost_helpers_reject_invalid_inputs(
    kwargs: dict[str, float],
    message_fragment: str,
) -> None:
    if "value_bps" in kwargs:
        with pytest.raises(ValidationError, match=message_fragment):
            bps_to_fraction(kwargs["value_bps"])
    elif "value_fraction" in kwargs:
        with pytest.raises(ValidationError, match=message_fragment):
            fraction_to_bps(kwargs["value_fraction"])
    elif "cost_bps" in kwargs:
        with pytest.raises(ValidationError, match=message_fragment):
            cost_from_bps(kwargs["notional"], kwargs["cost_bps"])
    else:
        with pytest.raises(ValidationError, match=message_fragment):
            cost_bps_from_amount(kwargs["notional"], kwargs["cost_amount"])


@pytest.mark.parametrize(
    ("notional", "cost_bps", "expected_amount"),
    [
        (100.0, 10.0, 0.1),
        (250.0, 4.0, 0.1),
    ],
)
def test_cost_from_bps_returns_expected_cash_amount(
    notional: float,
    cost_bps: float,
    expected_amount: float,
) -> None:
    assert cost_from_bps(notional, cost_bps) == pytest.approx(expected_amount)


@pytest.mark.parametrize(
    ("notional", "cost_amount", "expected_bps"),
    [
        (100.0, 0.1, 10.0),
        (250.0, 0.1, 4.0),
    ],
)
def test_cost_bps_from_amount_returns_expected_bps(
    notional: float,
    cost_amount: float,
    expected_bps: float,
) -> None:
    assert cost_bps_from_amount(notional, cost_amount) == pytest.approx(expected_bps)


def test_cost_breakdown_computes_totals_and_serializes() -> None:
    breakdown = CostBreakdown(
        notional=1000.0,
        commission=1.5,
        exchange_fee=0.5,
        clearing_fee=0.2,
        regulatory_fee=0.1,
        flat_fee=0.25,
        borrow_fee=0.45,
        currency="USDT",
        metadata={"source": "pytest"},
    )

    expected_total = 1.5 + 0.5 + 0.2 + 0.1 + 0.25 + 0.45
    assert breakdown.total_cost == pytest.approx(expected_total)
    assert breakdown.total_cost_bps == pytest.approx((expected_total / 1000.0) * BPS_DENOMINATOR)
    assert breakdown.to_dict()["currency"] == "USDT"
    assert breakdown.to_dict()["metadata"] == {"source": "pytest"}


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"notional": -1.0}, "CostBreakdown.notional must be non-negative"),
        ({"commission": -0.1}, "commission must be non-negative"),
        ({"exchange_fee": -0.1}, "exchange_fee must be non-negative"),
        ({"clearing_fee": -0.1}, "clearing_fee must be non-negative"),
        ({"regulatory_fee": -0.1}, "regulatory_fee must be non-negative"),
        ({"flat_fee": -0.1}, "flat_fee must be non-negative"),
        ({"borrow_fee": -0.1}, "borrow_fee must be non-negative"),
        ({"currency": "   "}, "CostBreakdown.currency must be non-empty"),
    ],
)
def test_cost_breakdown_rejects_invalid_inputs(
    kwargs: dict[str, float | str],
    message_fragment: str,
) -> None:
    base_kwargs = {"notional": 100.0, "currency": "USDT"}
    base_kwargs.update(kwargs)

    with pytest.raises(ValidationError, match=message_fragment):
        CostBreakdown(**base_kwargs)


def test_cost_breakdown_add_merges_components_and_metadata() -> None:
    left = CostBreakdown(
        notional=100.0,
        commission=0.1,
        exchange_fee=0.2,
        currency="USDT",
        metadata={"left": True, "shared": "left"},
    )
    right = CostBreakdown(
        notional=50.0,
        flat_fee=0.3,
        borrow_fee=0.4,
        currency="USDT",
        metadata={"right": True, "shared": "right"},
    )

    merged = left.add(right)
    assert merged.notional == pytest.approx(150.0)
    assert merged.commission == pytest.approx(0.1)
    assert merged.exchange_fee == pytest.approx(0.2)
    assert merged.flat_fee == pytest.approx(0.3)
    assert merged.borrow_fee == pytest.approx(0.4)
    assert merged.metadata == {"left": True, "shared": "right", "right": True}


def test_cost_breakdown_add_rejects_currency_mismatch() -> None:
    left = CostBreakdown(notional=100.0, currency="USDT")
    right = CostBreakdown(notional=100.0, currency="USD")

    with pytest.raises(ValidationError, match="different currencies"):
        left.add(right)


def test_cost_breakdown_total_cost_bps_is_zero_when_notional_is_zero() -> None:
    breakdown = CostBreakdown(notional=0.0, flat_fee=1.0, currency="USDT")
    assert breakdown.total_cost == pytest.approx(1.0)
    assert breakdown.total_cost_bps == pytest.approx(0.0)


def test_cost_context_normalizes_enums_and_validates_holding_period() -> None:
    context = CostContext(
        side="buy",
        liquidity_side="maker",
        is_maker=True,
        holding_period_days=3,
        metadata={"source": "pytest"},
    )

    assert context.side == Side.BUY
    assert context.liquidity_side == LiquiditySide.MAKER
    assert context.is_maker is True
    assert context.holding_period_days == pytest.approx(3.0)
    assert context.metadata == {"source": "pytest"}

    with pytest.raises(ValidationError, match="holding_period_days must be non-negative"):
        CostContext(holding_period_days=-1.0)


def test_zero_cost_model_returns_zero_cost_breakdown() -> None:
    model = ZeroCostModel(currency="USDT")
    breakdown = model.breakdown(price=100.0, quantity=2.0)

    assert breakdown.notional == pytest.approx(200.0)
    assert breakdown.total_cost == pytest.approx(0.0)
    assert model.total_cost(price=100.0, quantity=2.0) == pytest.approx(0.0)
    assert model.total_cost_bps(price=100.0, quantity=2.0) == pytest.approx(0.0)


def test_fixed_bps_cost_model_returns_commission_on_notional() -> None:
    model = FixedBpsCostModel(cost_bps=12.0, currency="USDT")
    breakdown = model.breakdown(price=100.0, quantity=2.0)

    assert breakdown.notional == pytest.approx(200.0)
    assert breakdown.commission == pytest.approx(0.24)
    assert breakdown.total_cost_bps == pytest.approx(12.0)
    assert model.total_cost(price=100.0, quantity=2.0) == pytest.approx(0.24)


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"cost_bps": -1.0}, "cost_bps must be non-negative"),
        ({"cost_bps": 1.0, "currency": "   "}, "FixedBpsCostModel.currency must be non-empty"),
    ],
)
def test_fixed_bps_cost_model_rejects_invalid_configuration(
    kwargs: dict[str, float | str],
    message_fragment: str,
) -> None:
    with pytest.raises(ValidationError, match=message_fragment):
        FixedBpsCostModel(**kwargs)


def test_flat_fee_cost_model_returns_constant_ticket_fee() -> None:
    model = FlatFeeCostModel(flat_fee=0.75, currency="USDT")
    breakdown = model.breakdown(price=50.0, quantity=4.0)

    assert breakdown.notional == pytest.approx(200.0)
    assert breakdown.flat_fee == pytest.approx(0.75)
    assert breakdown.total_cost == pytest.approx(0.75)
    assert breakdown.total_cost_bps == pytest.approx((0.75 / 200.0) * BPS_DENOMINATOR)


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"flat_fee": -1.0}, "flat_fee must be non-negative"),
        ({"flat_fee": 1.0, "currency": "   "}, "FlatFeeCostModel.currency must be non-empty"),
    ],
)
def test_flat_fee_cost_model_rejects_invalid_configuration(
    kwargs: dict[str, float | str],
    message_fragment: str,
) -> None:
    with pytest.raises(ValidationError, match=message_fragment):
        FlatFeeCostModel(**kwargs)


def test_maker_taker_cost_model_selects_fee_from_liquidity_side() -> None:
    model = MakerTakerCostModel(
        maker_bps=2.0,
        taker_bps=5.0,
        unknown_side_bps=7.0,
        currency="USDT",
    )

    maker_breakdown = model.breakdown(
        price=100.0,
        quantity=2.0,
        context=CostContext(liquidity_side="maker"),
    )
    taker_breakdown = model.breakdown(
        price=100.0,
        quantity=2.0,
        context=CostContext(liquidity_side="taker"),
    )
    unknown_breakdown = model.breakdown(
        price=100.0,
        quantity=2.0,
        context=CostContext(liquidity_side="unknown"),
    )

    assert maker_breakdown.exchange_fee == pytest.approx(0.04)
    assert maker_breakdown.metadata["selected_fee_bps"] == pytest.approx(2.0)
    assert maker_breakdown.metadata["liquidity_side"] == "maker"

    assert taker_breakdown.exchange_fee == pytest.approx(0.10)
    assert taker_breakdown.metadata["selected_fee_bps"] == pytest.approx(5.0)
    assert taker_breakdown.metadata["liquidity_side"] == "taker"

    assert unknown_breakdown.exchange_fee == pytest.approx(0.14)
    assert unknown_breakdown.metadata["selected_fee_bps"] == pytest.approx(7.0)
    assert unknown_breakdown.metadata["liquidity_side"] == "unknown"


def test_maker_taker_cost_model_can_use_is_maker_fallback_and_default_to_taker() -> None:
    model = MakerTakerCostModel(maker_bps=1.0, taker_bps=4.0, currency="USDT")

    maker_breakdown = model.breakdown(
        price=100.0,
        quantity=1.0,
        context=CostContext(is_maker=True),
    )
    taker_breakdown = model.breakdown(
        price=100.0,
        quantity=1.0,
        context=CostContext(is_maker=False),
    )
    default_breakdown = model.breakdown(price=100.0, quantity=1.0)

    assert maker_breakdown.metadata["selected_fee_bps"] == pytest.approx(1.0)
    assert maker_breakdown.exchange_fee == pytest.approx(0.01)

    assert taker_breakdown.metadata["selected_fee_bps"] == pytest.approx(4.0)
    assert taker_breakdown.exchange_fee == pytest.approx(0.04)

    assert default_breakdown.metadata["selected_fee_bps"] == pytest.approx(4.0)
    assert default_breakdown.exchange_fee == pytest.approx(0.04)


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"maker_bps": -1.0, "taker_bps": 1.0}, "maker_bps must be non-negative"),
        ({"maker_bps": 1.0, "taker_bps": -1.0}, "taker_bps must be non-negative"),
        ({"maker_bps": 1.0, "taker_bps": 2.0, "unknown_side_bps": -1.0}, "unknown_side_bps must be non-negative"),
        ({"maker_bps": 1.0, "taker_bps": 2.0, "currency": "   "}, "MakerTakerCostModel.currency must be non-empty"),
    ],
)
def test_maker_taker_cost_model_rejects_invalid_configuration(
    kwargs: dict[str, float | str],
    message_fragment: str,
) -> None:
    with pytest.raises(ValidationError, match=message_fragment):
        MakerTakerCostModel(**kwargs)


def test_borrow_funding_cost_model_charges_according_to_side_and_holding_period() -> None:
    model = BorrowFundingCostModel(
        annualized_bps=365.0,
        charge_long=False,
        charge_short=True,
        currency="USDT",
    )

    short_context = CostContext(side="sell", holding_period_days=10.0)
    short_breakdown = model.breakdown(price=100.0, quantity=2.0, context=short_context)
    expected_fee = 200.0 * (365.0 / BPS_DENOMINATOR) * (10.0 / 365.0)

    assert short_breakdown.borrow_fee == pytest.approx(expected_fee)
    assert short_breakdown.metadata["annualized_bps"] == pytest.approx(365.0)
    assert short_breakdown.metadata["holding_period_days"] == pytest.approx(10.0)
    assert short_breakdown.metadata["charged"] is True

    long_context = CostContext(side=Side.BUY, holding_period_days=10.0)
    long_breakdown = model.breakdown(price=100.0, quantity=2.0, context=long_context)
    assert long_breakdown.borrow_fee == pytest.approx(0.0)
    assert long_breakdown.metadata["charged"] is False

    zero_holding_breakdown = model.breakdown(
        price=100.0,
        quantity=2.0,
        context=CostContext(side="sell", holding_period_days=0.0),
    )
    assert zero_holding_breakdown.borrow_fee == pytest.approx(0.0)
    assert zero_holding_breakdown.metadata["charged"] is True


@pytest.mark.parametrize(
    ("context", "message_fragment"),
    [
        (None, "requires context.side and context.holding_period_days"),
        (CostContext(side="buy"), "requires context.side and context.holding_period_days"),
        (CostContext(holding_period_days=1.0), "requires context.side and context.holding_period_days"),
    ],
)
def test_borrow_funding_cost_model_requires_side_and_holding_period(
    context: CostContext | None,
    message_fragment: str,
) -> None:
    model = BorrowFundingCostModel(annualized_bps=100.0)

    with pytest.raises(ValidationError, match=message_fragment):
        model.breakdown(price=100.0, quantity=1.0, context=context)


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"annualized_bps": -1.0}, "annualized_bps must be non-negative"),
        ({"annualized_bps": 1.0, "currency": "   "}, "BorrowFundingCostModel.currency must be non-empty"),
    ],
)
def test_borrow_funding_cost_model_rejects_invalid_configuration(
    kwargs: dict[str, float | str],
    message_fragment: str,
) -> None:
    with pytest.raises(ValidationError, match=message_fragment):
        BorrowFundingCostModel(**kwargs)


def test_composite_cost_model_sums_submodel_breakdowns() -> None:
    model = CompositeCostModel(
        models=(
            FixedBpsCostModel(cost_bps=10.0, currency="USDT"),
            FlatFeeCostModel(flat_fee=0.5, currency="USDT"),
            MakerTakerCostModel(maker_bps=1.0, taker_bps=3.0, currency="USDT"),
        )
    )

    breakdown = model.breakdown(
        price=100.0,
        quantity=2.0,
        context=CostContext(liquidity_side="maker"),
    )

    expected_total = cost_from_bps(200.0, 10.0) + 0.5 + cost_from_bps(200.0, 1.0)
    assert breakdown.notional == pytest.approx(600.0)
    assert breakdown.commission == pytest.approx(0.2)
    assert breakdown.flat_fee == pytest.approx(0.5)
    assert breakdown.exchange_fee == pytest.approx(0.02)
    assert breakdown.total_cost == pytest.approx(expected_total)
    assert breakdown.total_cost_bps == pytest.approx((expected_total / 600.0) * BPS_DENOMINATOR)
    assert breakdown.metadata["selected_fee_bps"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"models": ()}, "at least one model"),
        ({"models": (ZeroCostModel(), object())}, "must only contain BaseCostModel instances"),
    ],
)
def test_composite_cost_model_rejects_invalid_configuration(
    kwargs: dict[str, object],
    message_fragment: str,
) -> None:
    with pytest.raises(ValidationError, match=message_fragment):
        CompositeCostModel(**kwargs)


def test_aggregate_cost_breakdowns_sums_multiple_breakdowns() -> None:
    breakdowns = [
        CostBreakdown(notional=100.0, commission=0.1, currency="USDT", metadata={"a": 1}),
        CostBreakdown(notional=50.0, exchange_fee=0.2, currency="USDT", metadata={"b": 2}),
        CostBreakdown(notional=25.0, flat_fee=0.3, currency="USDT", metadata={"c": 3}),
    ]

    total = aggregate_cost_breakdowns(breakdowns)

    assert total.notional == pytest.approx(175.0)
    assert total.commission == pytest.approx(0.1)
    assert total.exchange_fee == pytest.approx(0.2)
    assert total.flat_fee == pytest.approx(0.3)
    assert total.total_cost == pytest.approx(0.6)
    assert total.metadata == {"a": 1, "b": 2, "c": 3}


def test_aggregate_cost_breakdowns_rejects_empty_input() -> None:
    with pytest.raises(ValidationError, match="requires at least one breakdown"):
        aggregate_cost_breakdowns([])