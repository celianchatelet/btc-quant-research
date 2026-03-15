import pytest

from btc_quant_institutional.core.constants import BPS_DENOMINATOR
from btc_quant_institutional.core.enums import Side
from btc_quant_institutional.core.exceptions import ValidationError
from btc_quant_institutional.execution.models.spread import (
    FixedHalfSpreadBpsModel,
    FixedSpreadBpsModel,
    MinMaxSpreadBpsModel,
    RelativeSpreadModel,
    SpreadQuote,
    apply_half_spread_to_mid,
    compute_half_spread_bps_from_bid_ask,
    compute_mid_from_bid_ask,
    compute_spread_abs_from_bid_ask,
    compute_spread_bps_from_bid_ask,
    execution_price_from_mid_and_spread_bps,
    quote_from_mid_and_half_spread_bps,
    quote_from_mid_and_spread_bps,
    quote_from_reference_and_spread_abs,
)


def test_spread_quote_computes_derived_metrics_and_execution_prices() -> None:
    quote = SpreadQuote(bid=99.0, ask=101.0)

    assert quote.mid == 100.0
    assert quote.spread_abs == 2.0
    assert quote.half_spread_abs == 1.0
    assert quote.spread_bps == pytest.approx(200.0)
    assert quote.half_spread_bps == pytest.approx(100.0)
    assert quote.execution_price(Side.BUY) == 101.0
    assert quote.execution_price("sell") == 99.0
    assert quote.to_dict()["mid"] == 100.0


def test_spread_quote_rejects_invalid_bid_ask_inputs() -> None:
    with pytest.raises(ValidationError, match="bid must be strictly positive"):
        SpreadQuote(bid=0.0, ask=101.0)

    with pytest.raises(ValidationError, match="ask must be strictly positive"):
        SpreadQuote(bid=100.0, ask=-1.0)

    with pytest.raises(ValidationError, match="ask >= bid"):
        SpreadQuote(bid=101.0, ask=100.0)


@pytest.mark.parametrize(
    ("bid", "ask", "expected_mid", "expected_abs", "expected_bps"),
    [
        (99.0, 101.0, 100.0, 2.0, 200.0),
        (100.0, 100.0, 100.0, 0.0, 0.0),
    ],
)
def test_spread_helper_functions_return_expected_values(
    bid: float,
    ask: float,
    expected_mid: float,
    expected_abs: float,
    expected_bps: float,
) -> None:
    assert compute_mid_from_bid_ask(bid, ask) == pytest.approx(expected_mid)
    assert compute_spread_abs_from_bid_ask(bid, ask) == pytest.approx(expected_abs)
    assert compute_spread_bps_from_bid_ask(bid, ask) == pytest.approx(expected_bps)
    assert compute_half_spread_bps_from_bid_ask(bid, ask) == pytest.approx(0.5 * expected_bps)


def test_quote_from_mid_and_spread_bps_builds_symmetric_quote() -> None:
    quote = quote_from_mid_and_spread_bps(mid_price=100.0, spread_bps=20.0)

    assert quote.bid == pytest.approx(99.9)
    assert quote.ask == pytest.approx(100.1)
    assert quote.spread_bps == pytest.approx(20.0)


def test_quote_from_mid_and_half_spread_bps_matches_full_spread_construction() -> None:
    quote = quote_from_mid_and_half_spread_bps(mid_price=100.0, half_spread_bps=5.0)

    assert quote.bid == pytest.approx(99.95)
    assert quote.ask == pytest.approx(100.05)
    assert quote.half_spread_bps == pytest.approx(5.0)
    assert quote.spread_bps == pytest.approx(10.0)


def test_quote_from_reference_and_spread_abs_builds_expected_quote() -> None:
    quote = quote_from_reference_and_spread_abs(reference_price=100.0, spread_abs=4.0)

    assert quote.bid == pytest.approx(98.0)
    assert quote.ask == pytest.approx(102.0)
    assert quote.mid == pytest.approx(100.0)
    assert quote.spread_abs == pytest.approx(4.0)


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"mid_price": 0.0, "spread_bps": 10.0}, "mid_price must be strictly positive"),
        ({"mid_price": 100.0, "spread_bps": -1.0}, "spread_bps must be non-negative"),
    ],
)
def test_quote_from_mid_and_spread_bps_rejects_invalid_inputs(
    kwargs: dict[str, float],
    message_fragment: str,
) -> None:
    with pytest.raises(ValidationError, match=message_fragment):
        quote_from_mid_and_spread_bps(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"reference_price": 0.0, "spread_abs": 1.0}, "reference_price must be strictly positive"),
        ({"reference_price": 100.0, "spread_abs": -1.0}, "spread_abs must be non-negative"),
    ],
)
def test_quote_from_reference_and_spread_abs_rejects_invalid_inputs(
    kwargs: dict[str, float],
    message_fragment: str,
) -> None:
    with pytest.raises(ValidationError, match=message_fragment):
        quote_from_reference_and_spread_abs(**kwargs)


@pytest.mark.parametrize(
    ("side", "expected_price"),
    [
        (Side.BUY, 100.05),
        ("sell", 99.95),
    ],
)
def test_apply_half_spread_to_mid_adjusts_price_by_side(side: Side | str, expected_price: float) -> None:
    adjusted_price = apply_half_spread_to_mid(100.0, side=side, half_spread_bps=5.0)
    assert adjusted_price == pytest.approx(expected_price)


def test_execution_price_from_mid_and_spread_bps_respects_side() -> None:
    assert execution_price_from_mid_and_spread_bps(100.0, side="buy", spread_bps=10.0) == pytest.approx(100.05)
    assert execution_price_from_mid_and_spread_bps(100.0, side=Side.SELL, spread_bps=10.0) == pytest.approx(99.95)


def test_fixed_spread_bps_model_quotes_and_executes_consistently() -> None:
    model = FixedSpreadBpsModel(spread_bps_value=12.0)
    quote = model.quote(100.0)

    assert quote.spread_bps == pytest.approx(12.0)
    assert model.spread_bps(100.0) == pytest.approx(12.0)
    assert model.half_spread_bps(100.0) == pytest.approx(6.0)
    assert model.execution_price(100.0, side="buy") == pytest.approx(100.06)
    assert model.execution_price(100.0, side="sell") == pytest.approx(99.94)


def test_fixed_half_spread_bps_model_quotes_expected_spread() -> None:
    model = FixedHalfSpreadBpsModel(half_spread_bps_value=7.5)
    quote = model.quote(100.0)

    assert quote.half_spread_bps == pytest.approx(7.5)
    assert quote.spread_bps == pytest.approx(15.0)


def test_relative_spread_model_uses_fraction_of_reference_price() -> None:
    model = RelativeSpreadModel(spread_fraction=0.0015)
    quote = model.quote(200.0)

    expected_spread_abs = 200.0 * 0.0015
    expected_half = 0.5 * expected_spread_abs

    assert model.configured_spread_bps == pytest.approx(0.0015 * BPS_DENOMINATOR)
    assert quote.bid == pytest.approx(200.0 - expected_half)
    assert quote.ask == pytest.approx(200.0 + expected_half)
    assert quote.spread_abs == pytest.approx(expected_spread_abs)


@pytest.mark.parametrize(
    ("raw_spread_bps", "min_spread_bps", "max_spread_bps", "expected_clipped"),
    [
        (2.0, 5.0, 20.0, 5.0),
        (12.0, 5.0, 20.0, 12.0),
        (25.0, 5.0, 20.0, 20.0),
    ],
)
def test_min_max_spread_bps_model_clips_to_bounds(
    raw_spread_bps: float,
    min_spread_bps: float,
    max_spread_bps: float,
    expected_clipped: float,
) -> None:
    model = MinMaxSpreadBpsModel(
        raw_spread_bps=raw_spread_bps,
        min_spread_bps=min_spread_bps,
        max_spread_bps=max_spread_bps,
    )

    assert model.clipped_spread_bps == pytest.approx(expected_clipped)
    assert model.quote(100.0).spread_bps == pytest.approx(expected_clipped)


@pytest.mark.parametrize(
    ("constructor", "kwargs", "message_fragment"),
    [
        (FixedSpreadBpsModel, {"spread_bps_value": -1.0}, "spread_bps_value must be non-negative"),
        (FixedHalfSpreadBpsModel, {"half_spread_bps_value": -1.0}, "half_spread_bps_value must be non-negative"),
        (RelativeSpreadModel, {"spread_fraction": -0.1}, "spread_fraction must be non-negative"),
        (
            MinMaxSpreadBpsModel,
            {"raw_spread_bps": 10.0, "min_spread_bps": 20.0, "max_spread_bps": 5.0},
            "min_spread_bps <= max_spread_bps",
        ),
    ],
)
def test_spread_models_reject_invalid_configurations(
    constructor,
    kwargs: dict[str, float],
    message_fragment: str,
) -> None:
    with pytest.raises(ValidationError, match=message_fragment):
        constructor(**kwargs)