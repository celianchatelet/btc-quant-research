import pandas as pd
import pytest

from btc_quant_institutional.core.constants import BPS_DENOMINATOR
from btc_quant_institutional.core.enums import Side
from btc_quant_institutional.core.exceptions import ValidationError
from btc_quant_institutional.execution.models.slippage import (
    CompositeSlippageModel,
    FixedSlippageModel,
    ParticipationSlippageModel,
    PercentageOfSpreadSlippageModel,
    SlippageContext,
    SquareRootImpactSlippageModel,
    VolatilityScaledSlippageModel,
    apply_slippage_to_price,
    signed_price_impact,
    slippage_amount_from_price,
    slippage_bps_from_fraction,
    slippage_fraction_from_bps,
)


def test_slippage_context_validates_and_normalizes_fields() -> None:
    context = SlippageContext(
        quantity=2.5,
        volatility=0.02,
        participation_rate=0.10,
        bar_volume=1000.0,
        adv=5000.0,
        latency_ms=12.0,
        metadata={"source": "pytest"},
    )

    assert context.quantity == 2.5
    assert context.volatility == 0.02
    assert context.participation_rate == 0.10
    assert context.bar_volume == 1000.0
    assert context.adv == 5000.0
    assert context.latency_ms == 12.0
    assert context.metadata == {"source": "pytest"}


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"quantity": 0.0}, "quantity must be strictly positive"),
        ({"volatility": -0.01}, "volatility must be non-negative"),
        ({"participation_rate": -0.1}, "participation_rate must be non-negative"),
        ({"bar_volume": 0.0}, "bar_volume must be strictly positive"),
        ({"adv": -1.0}, "adv must be strictly positive"),
        ({"latency_ms": -5.0}, "latency_ms must be non-negative"),
    ],
)
def test_slippage_context_rejects_invalid_inputs(
    kwargs: dict[str, float],
    message_fragment: str,
) -> None:
    with pytest.raises(ValidationError, match=message_fragment):
        SlippageContext(**kwargs)


@pytest.mark.parametrize(
    ("slippage_bps", "expected_fraction"),
    [
        (0.0, 0.0),
        (12.5, 12.5 / BPS_DENOMINATOR),
        (100.0, 0.01),
    ],
)
def test_slippage_fraction_from_bps_returns_expected_fraction(
    slippage_bps: float,
    expected_fraction: float,
) -> None:
    assert slippage_fraction_from_bps(slippage_bps) == pytest.approx(expected_fraction)


@pytest.mark.parametrize(
    ("slippage_fraction", "expected_bps"),
    [
        (0.0, 0.0),
        (0.0015, 15.0),
        (0.01, 100.0),
    ],
)
def test_slippage_bps_from_fraction_returns_expected_bps(
    slippage_fraction: float,
    expected_bps: float,
) -> None:
    assert slippage_bps_from_fraction(slippage_fraction) == pytest.approx(expected_bps)


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"slippage_bps": -1.0}, "slippage_bps must be non-negative"),
        ({"slippage_fraction": -0.1}, "slippage_fraction must be non-negative"),
        ({"reference_price": 0.0, "slippage_bps": 10.0}, "reference_price must be strictly positive"),
    ],
)
def test_low_level_slippage_helpers_reject_invalid_inputs(
    kwargs: dict[str, float],
    message_fragment: str,
) -> None:
    if "slippage_fraction" in kwargs:
        with pytest.raises(ValidationError, match=message_fragment):
            slippage_bps_from_fraction(kwargs["slippage_fraction"])
    elif "reference_price" in kwargs:
        with pytest.raises(ValidationError, match=message_fragment):
            slippage_amount_from_price(kwargs["reference_price"], kwargs["slippage_bps"])
    else:
        with pytest.raises(ValidationError, match=message_fragment):
            slippage_fraction_from_bps(kwargs["slippage_bps"])


def test_slippage_amount_from_price_returns_absolute_price_adjustment() -> None:
    assert slippage_amount_from_price(100.0, 10.0) == pytest.approx(0.1)
    assert slippage_amount_from_price(250.0, 4.0) == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("side", "expected_price"),
    [
        (Side.BUY, 100.1),
        ("sell", 99.9),
    ],
)
def test_apply_slippage_to_price_worsens_execution_by_side(
    side: Side | str,
    expected_price: float,
) -> None:
    assert apply_slippage_to_price(100.0, side=side, slippage_bps=10.0) == pytest.approx(expected_price)


@pytest.mark.parametrize(
    ("reference_price", "realized_price", "side", "expected_bps"),
    [
        (100.0, 100.2, Side.BUY, 20.0),
        (100.0, 99.8, "sell", (100.0 / 99.8 - 1.0) * BPS_DENOMINATOR),
    ],
)
def test_signed_price_impact_returns_positive_adverse_impact(
    reference_price: float,
    realized_price: float,
    side: Side | str,
    expected_bps: float,
) -> None:
    assert signed_price_impact(reference_price, realized_price, side=side) == pytest.approx(expected_bps)


@pytest.mark.parametrize(
    ("reference_price", "realized_price", "side"),
    [
        (100.0, 99.9, Side.BUY),
        (100.0, 100.1, Side.SELL),
    ],
)
def test_signed_price_impact_can_be_negative_when_execution_improves(
    reference_price: float,
    realized_price: float,
    side: Side | str,
) -> None:
    assert signed_price_impact(reference_price, realized_price, side=side) < 0.0


def test_fixed_slippage_model_returns_constant_bps_and_execution_prices() -> None:
    model = FixedSlippageModel(slippage_bps_value=7.5)

    assert model.slippage_bps(100.0, side="buy") == pytest.approx(7.5)
    assert model.slippage_amount(100.0, side="sell") == pytest.approx(0.075)
    assert model.execution_price(100.0, side="buy") == pytest.approx(100.075)
    assert model.execution_price(100.0, side="sell") == pytest.approx(99.925)


@pytest.mark.parametrize(
    ("spread_bps", "fraction_of_spread", "expected_bps"),
    [
        (10.0, 0.25, 2.5),
        (12.0, 0.5, 6.0),
    ],
)
def test_percentage_of_spread_slippage_model_scales_spread(
    spread_bps: float,
    fraction_of_spread: float,
    expected_bps: float,
) -> None:
    model = PercentageOfSpreadSlippageModel(
        spread_bps=spread_bps,
        fraction_of_spread=fraction_of_spread,
    )

    assert model.slippage_bps(100.0, side="buy") == pytest.approx(expected_bps)
    assert model.execution_price(100.0, side="buy") == pytest.approx(100.0 * (1.0 + expected_bps / BPS_DENOMINATOR))


def test_volatility_scaled_slippage_model_uses_context_and_clips_bounds() -> None:
    model = VolatilityScaledSlippageModel(
        volatility_multiplier=0.5,
        min_slippage_bps=5.0,
        max_slippage_bps=20.0,
    )

    clipped_low = model.slippage_bps(100.0, side="buy", context=SlippageContext(volatility=0.0002))
    unclipped = model.slippage_bps(100.0, side="buy", context=SlippageContext(volatility=0.002))
    clipped_high = model.slippage_bps(100.0, side="buy", context=SlippageContext(volatility=0.01))

    assert clipped_low == pytest.approx(5.0)
    assert unclipped == pytest.approx(10.0)
    assert clipped_high == pytest.approx(20.0)


def test_participation_slippage_model_uses_context_and_clips_bounds() -> None:
    model = ParticipationSlippageModel(
        participation_multiplier_bps=50.0,
        min_slippage_bps=1.0,
        max_slippage_bps=12.0,
    )

    clipped_low = model.slippage_bps(100.0, side="buy", context=SlippageContext(participation_rate=0.0))
    unclipped = model.slippage_bps(100.0, side="sell", context=SlippageContext(participation_rate=0.10))
    clipped_high = model.slippage_bps(100.0, side="buy", context=SlippageContext(participation_rate=0.50))

    assert clipped_low == pytest.approx(1.0)
    assert unclipped == pytest.approx(5.0)
    assert clipped_high == pytest.approx(12.0)


def test_square_root_impact_slippage_model_uses_sqrt_participation_and_bounds() -> None:
    model = SquareRootImpactSlippageModel(
        impact_coefficient_bps=20.0,
        min_slippage_bps=2.0,
        max_slippage_bps=8.0,
    )

    clipped_low = model.slippage_bps(100.0, side="buy", context=SlippageContext(participation_rate=0.0))
    unclipped = model.slippage_bps(100.0, side="buy", context=SlippageContext(participation_rate=0.09))
    clipped_high = model.slippage_bps(100.0, side="buy", context=SlippageContext(participation_rate=0.25))

    assert clipped_low == pytest.approx(2.0)
    assert unclipped == pytest.approx(6.0)
    assert clipped_high == pytest.approx(8.0)


@pytest.mark.parametrize(
    ("model", "context", "message_fragment"),
    [
        (VolatilityScaledSlippageModel(), None, "requires context.volatility"),
        (VolatilityScaledSlippageModel(), SlippageContext(quantity=1.0), "requires context.volatility"),
        (ParticipationSlippageModel(), None, "requires context.participation_rate"),
        (ParticipationSlippageModel(), SlippageContext(quantity=1.0), "requires context.participation_rate"),
        (SquareRootImpactSlippageModel(), None, "requires context.participation_rate"),
        (SquareRootImpactSlippageModel(), SlippageContext(quantity=1.0), "requires context.participation_rate"),
    ],
)
def test_context_dependent_models_require_expected_context_fields(
    model,
    context: SlippageContext | None,
    message_fragment: str,
) -> None:
    with pytest.raises(ValidationError, match=message_fragment):
        model.slippage_bps(100.0, side="buy", context=context)


def test_composite_slippage_model_sums_components_and_applies_caps() -> None:
    composite = CompositeSlippageModel(
        models=(
            FixedSlippageModel(2.0),
            PercentageOfSpreadSlippageModel(spread_bps=8.0, fraction_of_spread=0.25),
            ParticipationSlippageModel(participation_multiplier_bps=40.0),
        ),
        min_slippage_bps=1.0,
        max_slippage_bps=10.0,
    )

    context = SlippageContext(participation_rate=0.10)
    total_bps = composite.slippage_bps(
        100.0,
        side="buy",
        context=context,
        timestamp=pd.Timestamp("2024-01-01 00:00:00+00:00"),
    )

    assert total_bps == pytest.approx(8.0)
    assert composite.execution_price(100.0, side="buy", context=context) == pytest.approx(100.08)

    capped = CompositeSlippageModel(
        models=(FixedSlippageModel(7.0), FixedSlippageModel(6.0)),
        max_slippage_bps=10.0,
    )
    assert capped.slippage_bps(100.0, side="sell") == pytest.approx(10.0)


@pytest.mark.parametrize(
    ("constructor", "kwargs", "message_fragment"),
    [
        (FixedSlippageModel, {"slippage_bps_value": -1.0}, "slippage_bps_value must be non-negative"),
        (
            PercentageOfSpreadSlippageModel,
            {"spread_bps": -1.0, "fraction_of_spread": 0.5},
            "spread_bps must be non-negative",
        ),
        (
            PercentageOfSpreadSlippageModel,
            {"spread_bps": 10.0, "fraction_of_spread": -0.1},
            "fraction_of_spread must be non-negative",
        ),
        (
            VolatilityScaledSlippageModel,
            {"volatility_multiplier": -1.0},
            "volatility_multiplier must be non-negative",
        ),
        (
            VolatilityScaledSlippageModel,
            {"min_slippage_bps": 10.0, "max_slippage_bps": 5.0},
            "min_slippage_bps <= max_slippage_bps",
        ),
        (
            ParticipationSlippageModel,
            {"participation_multiplier_bps": -1.0},
            "participation_multiplier_bps must be non-negative",
        ),
        (
            ParticipationSlippageModel,
            {"min_slippage_bps": 10.0, "max_slippage_bps": 5.0},
            "min_slippage_bps <= max_slippage_bps",
        ),
        (
            SquareRootImpactSlippageModel,
            {"impact_coefficient_bps": -1.0},
            "impact_coefficient_bps must be non-negative",
        ),
        (
            SquareRootImpactSlippageModel,
            {"min_slippage_bps": 5.0, "max_slippage_bps": 2.0},
            "min_slippage_bps <= max_slippage_bps",
        ),
        (
            CompositeSlippageModel,
            {"models": ()},
            "at least one model",
        ),
        (
            CompositeSlippageModel,
            {"models": (FixedSlippageModel(1.0), object())},
            "must only contain BaseSlippageModel instances",
        ),
        (
            CompositeSlippageModel,
            {"models": (FixedSlippageModel(1.0),), "min_slippage_bps": 5.0, "max_slippage_bps": 2.0},
            "min_slippage_bps <= max_slippage_bps",
        ),
    ],
)
def test_slippage_models_reject_invalid_configurations(
    constructor,
    kwargs: dict[str, object],
    message_fragment: str,
) -> None:
    with pytest.raises(ValidationError, match=message_fragment):
        constructor(**kwargs)