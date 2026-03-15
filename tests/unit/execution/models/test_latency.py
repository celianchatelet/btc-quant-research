import pandas as pd
import pytest

from btc_quant_institutional.core.exceptions import ValidationError
from btc_quant_institutional.execution.models.latency import (
    CompositeLatencyModel,
    CongestionScaledLatencyModel,
    FixedLatencyModel,
    LatencyContext,
    LatencyEstimate,
    MinMaxLatencyModel,
    NormalLatencyModel,
    UniformJitterLatencyModel,
    VolatilityScaledLatencyModel,
    ZeroLatencyModel,
    apply_latency_to_timestamp,
    elapsed_latency_ms,
    latency_ms_to_timedelta,
    timedelta_to_latency_ms,
)


def test_latency_ms_to_timedelta_and_back_are_consistent() -> None:
    delta = latency_ms_to_timedelta(12.5)

    assert isinstance(delta, pd.Timedelta)
    assert delta == pd.to_timedelta(12.5, unit="ms")
    assert timedelta_to_latency_ms(delta) == pytest.approx(12.5)


@pytest.mark.parametrize(
    ("latency_ms", "message_fragment"),
    [
        (-1.0, "latency_ms must be non-negative"),
        (float("nan"), "latency_ms must be non-negative"),
    ],
)
def test_latency_ms_to_timedelta_rejects_invalid_inputs(
    latency_ms: float,
    message_fragment: str,
) -> None:
    with pytest.raises(ValidationError, match=message_fragment):
        latency_ms_to_timedelta(latency_ms)


def test_timedelta_to_latency_ms_rejects_invalid_inputs() -> None:
    with pytest.raises(ValidationError, match="delta must be a pandas Timedelta"):
        timedelta_to_latency_ms("1ms")  # type: ignore[arg-type]

    with pytest.raises(ValidationError, match="delta must be non-negative"):
        timedelta_to_latency_ms(pd.to_timedelta(-1.0, unit="ms"))


def test_apply_latency_to_timestamp_and_elapsed_latency_ms() -> None:
    submitted_at = pd.Timestamp("2024-01-01 00:00:00+00:00")

    effective_at = apply_latency_to_timestamp(submitted_at, 25.0)

    assert effective_at == pd.Timestamp("2024-01-01 00:00:00.025000+00:00")
    assert elapsed_latency_ms(submitted_at, effective_at) == pytest.approx(25.0)


def test_elapsed_latency_ms_rejects_effective_before_submitted() -> None:
    submitted_at = pd.Timestamp("2024-01-01 00:00:01+00:00")
    effective_at = pd.Timestamp("2024-01-01 00:00:00.999000+00:00")

    with pytest.raises(ValidationError, match="effective_at must be >="):
        elapsed_latency_ms(submitted_at, effective_at)


def test_latency_context_validates_and_normalizes_optional_fields() -> None:
    context = LatencyContext(
        volatility=0.02,
        participation_rate=0.10,
        congestion_level=2.5,
        queue_depth=150.0,
        bar_volume=1000.0,
        metadata={"source": "pytest"},
    )

    assert context.volatility == pytest.approx(0.02)
    assert context.participation_rate == pytest.approx(0.10)
    assert context.congestion_level == pytest.approx(2.5)
    assert context.queue_depth == pytest.approx(150.0)
    assert context.bar_volume == pytest.approx(1000.0)
    assert context.metadata == {"source": "pytest"}


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"volatility": -0.01}, "volatility must be non-negative"),
        ({"participation_rate": -0.1}, "participation_rate must be non-negative"),
        ({"congestion_level": -1.0}, "congestion_level must be non-negative"),
        ({"queue_depth": -1.0}, "queue_depth must be non-negative"),
        ({"bar_volume": -1.0}, "bar_volume must be non-negative"),
    ],
)
def test_latency_context_rejects_invalid_inputs(
    kwargs: dict[str, float],
    message_fragment: str,
) -> None:
    with pytest.raises(ValidationError, match=message_fragment):
        LatencyContext(**kwargs)


def test_latency_estimate_exposes_timedelta_effective_timestamp_and_serialization() -> None:
    estimate = LatencyEstimate(
        latency_ms=15.0,
        source="pytest_model",
        components={"base": 10.0, "extra": 5.0},
        metadata={"seed": 42},
    )

    submitted_at = pd.Timestamp("2024-01-01 00:00:00+00:00")

    assert estimate.timedelta == pd.to_timedelta(15.0, unit="ms")
    assert estimate.effective_timestamp(submitted_at) == pd.Timestamp("2024-01-01 00:00:00.015000+00:00")
    assert estimate.to_dict() == {
        "latency_ms": 15.0,
        "source": "pytest_model",
        "components": {"base": 10.0, "extra": 5.0},
        "metadata": {"seed": 42},
    }


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"latency_ms": -1.0}, "latency_ms must be non-negative"),
        ({"source": "   "}, "LatencyEstimate.source cannot be blank"),
    ],
)
def test_latency_estimate_rejects_invalid_inputs(
    kwargs: dict[str, object],
    message_fragment: str,
) -> None:
    base_kwargs = {"latency_ms": 10.0}
    base_kwargs.update(kwargs)

    with pytest.raises(ValidationError, match=message_fragment):
        LatencyEstimate(**base_kwargs)


def test_zero_latency_model_returns_zero_latency() -> None:
    model = ZeroLatencyModel()

    estimate = model.estimate()

    assert estimate.latency_ms == pytest.approx(0.0)
    assert estimate.source == "zero_latency"
    assert model.latency_ms() == pytest.approx(0.0)
    assert model.effective_timestamp("2024-01-01 00:00:00+00:00") == pd.Timestamp(
        "2024-01-01 00:00:00+00:00"
    )


def test_fixed_latency_model_returns_constant_latency_and_components() -> None:
    model = FixedLatencyModel(latency_ms_value=12.0)

    estimate = model.estimate()

    assert estimate.latency_ms == pytest.approx(12.0)
    assert estimate.source == "fixed_latency"
    assert estimate.components == {"base_latency_ms": 12.0}
    assert model.latency_ms() == pytest.approx(12.0)


def test_fixed_latency_model_rejects_invalid_configuration() -> None:
    with pytest.raises(ValidationError, match="latency_ms_value must be non-negative"):
        FixedLatencyModel(latency_ms_value=-1.0)


@pytest.mark.parametrize(
    ("raw_latency_ms", "min_latency_ms", "max_latency_ms", "expected_latency_ms"),
    [
        (2.0, 5.0, 20.0, 5.0),
        (12.0, 5.0, 20.0, 12.0),
        (25.0, 5.0, 20.0, 20.0),
    ],
)
def test_min_max_latency_model_clips_to_bounds(
    raw_latency_ms: float,
    min_latency_ms: float,
    max_latency_ms: float,
    expected_latency_ms: float,
) -> None:
    model = MinMaxLatencyModel(
        raw_latency_ms=raw_latency_ms,
        min_latency_ms=min_latency_ms,
        max_latency_ms=max_latency_ms,
    )

    estimate = model.estimate()

    assert model.clipped_latency_ms == pytest.approx(expected_latency_ms)
    assert estimate.latency_ms == pytest.approx(expected_latency_ms)
    assert estimate.source == "min_max_latency"
    assert estimate.components["raw_latency_ms"] == pytest.approx(raw_latency_ms)


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"raw_latency_ms": -1.0}, "raw_latency_ms must be non-negative"),
        ({"raw_latency_ms": 10.0, "min_latency_ms": -1.0}, "min_latency_ms must be non-negative"),
        ({"raw_latency_ms": 10.0, "max_latency_ms": -1.0}, "max_latency_ms must be non-negative"),
        (
            {"raw_latency_ms": 10.0, "min_latency_ms": 20.0, "max_latency_ms": 5.0},
            "min_latency_ms <= max_latency_ms",
        ),
    ],
)
def test_min_max_latency_model_rejects_invalid_configuration(
    kwargs: dict[str, float],
    message_fragment: str,
) -> None:
    with pytest.raises(ValidationError, match=message_fragment):
        MinMaxLatencyModel(**kwargs)


def test_volatility_scaled_latency_model_uses_context_and_clips_bounds() -> None:
    model = VolatilityScaledLatencyModel(
        base_latency_ms=5.0,
        volatility_multiplier_ms=1000.0,
        min_latency_ms=10.0,
        max_latency_ms=20.0,
    )

    low = model.estimate(context=LatencyContext(volatility=0.001))
    mid = model.estimate(context=LatencyContext(volatility=0.010))
    high = model.estimate(context=LatencyContext(volatility=0.050))

    assert low.latency_ms == pytest.approx(10.0)
    assert mid.latency_ms == pytest.approx(15.0)
    assert high.latency_ms == pytest.approx(20.0)

    assert mid.components["base_latency_ms"] == pytest.approx(5.0)
    assert mid.components["volatility_component_ms"] == pytest.approx(10.0)
    assert mid.metadata["volatility"] == pytest.approx(0.010)


def test_volatility_scaled_latency_model_requires_context_volatility() -> None:
    model = VolatilityScaledLatencyModel()

    with pytest.raises(ValidationError, match="requires context.volatility"):
        model.estimate()

    with pytest.raises(ValidationError, match="requires context.volatility"):
        model.estimate(context=LatencyContext())


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"base_latency_ms": -1.0}, "base_latency_ms must be non-negative"),
        ({"volatility_multiplier_ms": -1.0}, "volatility_multiplier_ms must be non-negative"),
        ({"min_latency_ms": -1.0}, "min_latency_ms must be non-negative"),
        ({"max_latency_ms": -1.0}, "max_latency_ms must be non-negative"),
        (
            {
                "base_latency_ms": 1.0,
                "volatility_multiplier_ms": 1.0,
                "min_latency_ms": 10.0,
                "max_latency_ms": 5.0,
            },
            "min_latency_ms <= max_latency_ms",
        ),
    ],
)
def test_volatility_scaled_latency_model_rejects_invalid_configuration(
    kwargs: dict[str, float],
    message_fragment: str,
) -> None:
    with pytest.raises(ValidationError, match=message_fragment):
        VolatilityScaledLatencyModel(**kwargs)


def test_congestion_scaled_latency_model_uses_context_and_clips_bounds() -> None:
    model = CongestionScaledLatencyModel(
        base_latency_ms=2.0,
        congestion_multiplier_ms=10.0,
        min_latency_ms=5.0,
        max_latency_ms=15.0,
    )

    low = model.estimate(context=LatencyContext(congestion_level=0.0))
    mid = model.estimate(context=LatencyContext(congestion_level=0.5))
    high = model.estimate(context=LatencyContext(congestion_level=2.0))

    assert low.latency_ms == pytest.approx(5.0)
    assert mid.latency_ms == pytest.approx(7.0)
    assert high.latency_ms == pytest.approx(15.0)

    assert mid.components["base_latency_ms"] == pytest.approx(2.0)
    assert mid.components["congestion_component_ms"] == pytest.approx(5.0)
    assert mid.metadata["congestion_level"] == pytest.approx(0.5)


def test_congestion_scaled_latency_model_requires_context_congestion_level() -> None:
    model = CongestionScaledLatencyModel()

    with pytest.raises(ValidationError, match="requires context.congestion_level"):
        model.estimate()

    with pytest.raises(ValidationError, match="requires context.congestion_level"):
        model.estimate(context=LatencyContext())


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"base_latency_ms": -1.0}, "base_latency_ms must be non-negative"),
        ({"congestion_multiplier_ms": -1.0}, "congestion_multiplier_ms must be non-negative"),
        ({"min_latency_ms": -1.0}, "min_latency_ms must be non-negative"),
        ({"max_latency_ms": -1.0}, "max_latency_ms must be non-negative"),
        (
            {
                "base_latency_ms": 1.0,
                "congestion_multiplier_ms": 1.0,
                "min_latency_ms": 10.0,
                "max_latency_ms": 5.0,
            },
            "min_latency_ms <= max_latency_ms",
        ),
    ],
)
def test_congestion_scaled_latency_model_rejects_invalid_configuration(
    kwargs: dict[str, float],
    message_fragment: str,
) -> None:
    with pytest.raises(ValidationError, match=message_fragment):
        CongestionScaledLatencyModel(**kwargs)


def test_uniform_jitter_latency_model_is_seeded_and_bounded() -> None:
    model = UniformJitterLatencyModel(
        min_latency_ms=5.0,
        max_latency_ms=15.0,
        seed=123,
    )

    first = model.estimate()
    second = model.estimate()

    assert first.latency_ms == pytest.approx(second.latency_ms)
    assert 5.0 <= first.latency_ms <= 15.0
    assert first.source == "uniform_jitter_latency"
    assert first.components == {"min_latency_ms": 5.0, "max_latency_ms": 15.0}
    assert first.metadata == {"seed": 123}


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"min_latency_ms": -1.0}, "min_latency_ms must be non-negative"),
        ({"max_latency_ms": -1.0}, "max_latency_ms must be non-negative"),
        (
            {"min_latency_ms": 10.0, "max_latency_ms": 5.0},
            "min_latency_ms <= max_latency_ms",
        ),
        (
            {"min_latency_ms": 1.0, "max_latency_ms": 2.0, "seed": 1.5},
            "seed must be an integer",
        ),
    ],
)
def test_uniform_jitter_latency_model_rejects_invalid_configuration(
    kwargs: dict[str, object],
    message_fragment: str,
) -> None:
    with pytest.raises(ValidationError, match=message_fragment):
        UniformJitterLatencyModel(**kwargs)


def test_normal_latency_model_is_seeded_and_applies_clipping() -> None:
    seeded_model = NormalLatencyModel(
        mean_latency_ms=10.0,
        std_latency_ms=2.0,
        min_latency_ms=5.0,
        max_latency_ms=20.0,
        seed=42,
    )

    first = seeded_model.estimate()
    second = seeded_model.estimate()

    assert first.latency_ms == pytest.approx(second.latency_ms)
    assert 5.0 <= first.latency_ms <= 20.0
    assert first.source == "normal_latency"
    assert first.components["mean_latency_ms"] == pytest.approx(10.0)
    assert first.components["std_latency_ms"] == pytest.approx(2.0)
    assert first.metadata == {"seed": 42}

    clipped_floor_model = NormalLatencyModel(
        mean_latency_ms=1.0,
        std_latency_ms=0.0,
        min_latency_ms=5.0,
        seed=7,
    )
    assert clipped_floor_model.estimate().latency_ms == pytest.approx(5.0)

    clipped_cap_model = NormalLatencyModel(
        mean_latency_ms=20.0,
        std_latency_ms=0.0,
        min_latency_ms=0.0,
        max_latency_ms=10.0,
        seed=7,
    )
    assert clipped_cap_model.estimate().latency_ms == pytest.approx(10.0)


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"mean_latency_ms": -1.0, "std_latency_ms": 1.0}, "mean_latency_ms must be non-negative"),
        ({"mean_latency_ms": 1.0, "std_latency_ms": -1.0}, "std_latency_ms must be non-negative"),
        ({"mean_latency_ms": 1.0, "std_latency_ms": 1.0, "min_latency_ms": -1.0}, "min_latency_ms must be non-negative"),
        ({"mean_latency_ms": 1.0, "std_latency_ms": 1.0, "max_latency_ms": -1.0}, "max_latency_ms must be non-negative"),
        (
            {"mean_latency_ms": 1.0, "std_latency_ms": 1.0, "min_latency_ms": 10.0, "max_latency_ms": 5.0},
            "min_latency_ms <= max_latency_ms",
        ),
        (
            {"mean_latency_ms": 1.0, "std_latency_ms": 1.0, "seed": 1.5},
            "seed must be an integer",
        ),
    ],
)
def test_normal_latency_model_rejects_invalid_configuration(
    kwargs: dict[str, object],
    message_fragment: str,
) -> None:
    with pytest.raises(ValidationError, match=message_fragment):
        NormalLatencyModel(**kwargs)


def test_composite_latency_model_sums_components_and_applies_caps() -> None:
    model = CompositeLatencyModel(
        models=(
            FixedLatencyModel(5.0),
            VolatilityScaledLatencyModel(
                base_latency_ms=1.0,
                volatility_multiplier_ms=1000.0,
                min_latency_ms=0.0,
                max_latency_ms=100.0,
            ),
            CongestionScaledLatencyModel(
                base_latency_ms=2.0,
                congestion_multiplier_ms=10.0,
                min_latency_ms=0.0,
                max_latency_ms=100.0,
            ),
        ),
        min_latency_ms=0.0,
        max_latency_ms=20.0,
    )

    estimate = model.estimate(
        submitted_at="2024-01-01 00:00:00+00:00",
        context=LatencyContext(volatility=0.005, congestion_level=0.5),
    )

    expected_raw = 5.0 + (1.0 + 5.0) + (2.0 + 5.0)
    assert estimate.latency_ms == pytest.approx(18.0)
    assert estimate.source == "composite_latency"
    assert estimate.components["fixed_latency"] == pytest.approx(5.0)
    assert estimate.components["volatility_scaled_latency"] == pytest.approx(6.0)
    assert estimate.components["congestion_scaled_latency"] == pytest.approx(7.0)
    assert estimate.metadata["raw_latency_ms"] == pytest.approx(expected_raw)
    assert estimate.metadata["component_count"] == 3

    capped_model = CompositeLatencyModel(
        models=(FixedLatencyModel(7.0), FixedLatencyModel(8.0)),
        max_latency_ms=10.0,
    )
    assert capped_model.estimate().latency_ms == pytest.approx(10.0)


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"models": ()}, "at least one model"),
        (
            {"models": (FixedLatencyModel(1.0), object())},
            "must only contain BaseLatencyModel instances",
        ),
        (
            {"models": (FixedLatencyModel(1.0),), "min_latency_ms": -1.0},
            "min_latency_ms must be non-negative",
        ),
        (
            {"models": (FixedLatencyModel(1.0),), "max_latency_ms": -1.0},
            "max_latency_ms must be non-negative",
        ),
        (
            {"models": (FixedLatencyModel(1.0),), "min_latency_ms": 10.0, "max_latency_ms": 5.0},
            "min_latency_ms <= max_latency_ms",
        ),
    ],
)
def test_composite_latency_model_rejects_invalid_configuration(
    kwargs: dict[str, object],
    message_fragment: str,
) -> None:
    with pytest.raises(ValidationError, match=message_fragment):
        CompositeLatencyModel(**kwargs)