import numpy as np
import pandas as pd
import pytest

from btc_quant_institutional.core.constants import (
    COL_CLOSE,
    COL_EXCHANGE,
    COL_HIGH,
    COL_LOW,
    COL_OPEN,
    COL_SYMBOL,
    COL_TIMEFRAME,
    COL_TIMESTAMP,
    COL_VOLUME,
)
from btc_quant_institutional.core.exceptions import ValidationError
from btc_quant_institutional.domain.market_data import MarketDataFrame
from btc_quant_institutional.strategies.targets.returns_target import (
    ReturnsTargetBuilder,
    ReturnsTargetSpec,
    build_returns_target,
    build_returns_target_frame,
)


@pytest.fixture
def sample_price_df() -> pd.DataFrame:
    timestamps = pd.date_range("2024-01-01 00:00:00", periods=6, freq="h", tz="UTC")
    close = pd.Series([100.0, 105.0, 102.0, 108.0, 120.0, 118.0], dtype=float)

    return pd.DataFrame(
        {
            COL_TIMESTAMP: timestamps,
            COL_OPEN: close - 1.0,
            COL_HIGH: close + 2.0,
            COL_LOW: close - 2.0,
            COL_CLOSE: close,
            COL_VOLUME: [10.0, 12.0, 11.0, 15.0, 14.0, 13.0],
            COL_SYMBOL: "BTCUSDT",
            COL_TIMEFRAME: "1h",
            COL_EXCHANGE: "binance",
        }
    )


@pytest.fixture
def sample_market_data(sample_price_df: pd.DataFrame) -> MarketDataFrame:
    return MarketDataFrame.from_dataframe(
        sample_price_df,
        symbol="BTCUSDT",
        asset="BTC",
        quote_currency="USDT",
        timeframe="1h",
        exchange="binance",
        dataset_name="pytest_btc_1h",
        source="pytest",
        validate_strict=True,
    )


def test_returns_target_spec_exposes_canonical_names() -> None:
    spec_simple = ReturnsTargetSpec(horizon=1, return_type="simple")
    spec_log = ReturnsTargetSpec(horizon=4, return_type="log", name="my_target")

    assert spec_simple.label_column == "label_fwd_ret_1"
    assert spec_simple.target_name == "label_fwd_ret_1"

    assert spec_log.label_column == "label_fwd_log_ret_4"
    assert spec_log.target_name == "my_target"


def test_returns_target_spec_to_dict_contains_expected_fields() -> None:
    spec = ReturnsTargetSpec(
        horizon=4,
        return_type="log",
        price_column=COL_CLOSE,
        prediction_timestamp_lag=1,
        clip=0.2,
        name="target_lr_4",
    )

    payload = spec.to_dict()

    assert payload["target_name"] == "target_lr_4"
    assert payload["label_column"] == "label_fwd_log_ret_4"
    assert payload["horizon"] == 4
    assert payload["return_type"] == "log"
    assert payload["price_column"] == COL_CLOSE
    assert payload["prediction_timestamp_lag"] == 1
    assert payload["clip"] == 0.2


def test_builder_transform_returns_single_canonical_target_column(
    sample_price_df: pd.DataFrame,
) -> None:
    spec = ReturnsTargetSpec(
        horizon=2,
        return_type="simple",
    )
    builder = ReturnsTargetBuilder(spec=spec)

    result = builder.transform(sample_price_df)

    expected = np.array(
        [
            102.0 / 100.0 - 1.0,
            108.0 / 105.0 - 1.0,
            120.0 / 102.0 - 1.0,
            118.0 / 108.0 - 1.0,
            np.nan,
            np.nan,
        ],
        dtype=float,
    )

    assert list(result.columns) == [
        COL_TIMESTAMP,
        "label_fwd_ret_2",
        COL_SYMBOL,
        COL_TIMEFRAME,
        COL_EXCHANGE,
    ]
    assert result[COL_TIMESTAMP].equals(sample_price_df[COL_TIMESTAMP])
    np.testing.assert_allclose(
        result["label_fwd_ret_2"].to_numpy(),
        expected,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_builder_can_rename_output_to_target_name(sample_price_df: pd.DataFrame) -> None:
    spec = ReturnsTargetSpec(
        horizon=1,
        return_type="simple",
        name="target_fwd_ret_1",
    )
    builder = ReturnsTargetBuilder(
        spec=spec,
        rename_output_to_target_name=True,
    )

    result = builder.transform(sample_price_df)

    assert list(result.columns) == [
        COL_TIMESTAMP,
        "target_fwd_ret_1",
        COL_SYMBOL,
        COL_TIMEFRAME,
        COL_EXCHANGE,
    ]
    assert "label_fwd_ret_1" not in result.columns


def test_builder_parameter_snapshot_contains_expected_fields() -> None:
    spec = ReturnsTargetSpec(
        horizon=4,
        return_type="log",
        prediction_timestamp_lag=1,
        clip=0.1,
        name="ret_target_4",
    )
    builder = ReturnsTargetBuilder(
        spec=spec,
        rename_output_to_target_name=True,
    )

    snapshot = builder.parameter_snapshot()

    assert snapshot["target"]["horizon"] == 4
    assert snapshot["target"]["return_type"] == "log"
    assert snapshot["target"]["clip"] == 0.1
    assert snapshot["target"]["target_name"] == "ret_target_4"
    assert snapshot["rename_output_to_target_name"] is True


def test_builder_to_label_spec_returns_canonical_spec_when_not_renamed() -> None:
    spec = ReturnsTargetSpec(
        horizon=1,
        return_type="simple",
    )
    builder = ReturnsTargetBuilder(spec=spec, rename_output_to_target_name=False)

    label_spec = builder.to_label_spec()

    assert label_spec.name == "label_fwd_ret_1"
    assert label_spec.label_type.value == "forward_return"
    assert label_spec.horizon_bars == 1
    assert label_spec.dtype == "float64"
    assert label_spec.metadata["return_type"] == "simple"


def test_builder_to_label_spec_updates_name_when_renamed() -> None:
    spec = ReturnsTargetSpec(
        horizon=4,
        return_type="log",
        name="ret_target_4",
    )
    builder = ReturnsTargetBuilder(spec=spec, rename_output_to_target_name=True)

    label_spec = builder.to_label_spec()

    assert label_spec.name == "ret_target_4"
    assert label_spec.label_type.value == "forward_return"
    assert label_spec.horizon_bars == 4
    assert label_spec.metadata["source_label_column"] == "label_fwd_log_ret_4"
    assert label_spec.metadata["target_name"] == "ret_target_4"


def test_fit_is_stateless_and_returns_self(sample_price_df: pd.DataFrame) -> None:
    spec = ReturnsTargetSpec(horizon=1)
    builder = ReturnsTargetBuilder(spec=spec)

    fitted = builder.fit(sample_price_df)
    assert fitted is builder


def test_builder_converts_market_data_to_label_frame(
    sample_market_data: MarketDataFrame,
) -> None:
    spec = ReturnsTargetSpec(
        horizon=2,
        return_type="simple",
    )
    builder = ReturnsTargetBuilder(spec=spec)

    label_frame = builder.to_label_frame_from_market_data(
        sample_market_data,
        generated_by="pytest",
        label_set_version="unit-test-v1",
        metadata={"suite": "unit"},
        validate_strict=True,
    )

    assert [spec.name for spec in label_frame.label_specs] == ["label_fwd_ret_2"]
    assert label_frame.metadata.generated_by == "pytest"
    assert label_frame.metadata.label_set_version == "unit-test-v1"
    assert label_frame.metadata.metadata["label_family"] == "returns_target"
    assert label_frame.metadata.metadata["suite"] == "unit"
    assert label_frame.data[COL_TIMESTAMP].equals(sample_market_data.data[COL_TIMESTAMP])
    assert pd.isna(label_frame.data.iloc[-1]["label_fwd_ret_2"])


def test_builder_converts_market_data_to_label_frame_with_renamed_target(
    sample_market_data: MarketDataFrame,
) -> None:
    spec = ReturnsTargetSpec(
        horizon=1,
        return_type="simple",
        name="target_fwd_ret_1",
    )
    builder = ReturnsTargetBuilder(
        spec=spec,
        rename_output_to_target_name=True,
    )

    label_frame = builder.to_label_frame_from_market_data(
        sample_market_data,
        generated_by="pytest",
        label_set_version="rename-v1",
        metadata={"case": "renamed"},
        validate_strict=True,
    )

    assert [spec.name for spec in label_frame.label_specs] == ["target_fwd_ret_1"]
    assert "target_fwd_ret_1" in label_frame.data.columns
    assert "label_fwd_ret_1" not in label_frame.data.columns
    assert label_frame.metadata.metadata["case"] == "renamed"


def test_build_returns_target_convenience_wrapper(sample_price_df: pd.DataFrame) -> None:
    result = build_returns_target(
        sample_price_df,
        horizon=1,
        return_type="simple",
        name="target_fwd_ret_1",
        rename_output_to_target_name=True,
    )

    assert list(result.columns) == [
        COL_TIMESTAMP,
        "target_fwd_ret_1",
        COL_SYMBOL,
        COL_TIMEFRAME,
        COL_EXCHANGE,
    ]


def test_build_returns_target_frame_convenience_wrapper(
    sample_market_data: MarketDataFrame,
) -> None:
    label_frame = build_returns_target_frame(
        sample_market_data,
        horizon=1,
        return_type="simple",
        name="target_fwd_ret_1",
        rename_output_to_target_name=True,
        generated_by="pytest-wrapper",
        label_set_version="wrapper-v1",
        metadata={"source": "convenience"},
        validate_strict=True,
    )

    assert [spec.name for spec in label_frame.label_specs] == ["target_fwd_ret_1"]
    assert label_frame.metadata.generated_by == "pytest-wrapper"
    assert label_frame.metadata.label_set_version == "wrapper-v1"
    assert label_frame.metadata.metadata["source"] == "convenience"


@pytest.mark.parametrize(
    ("kwargs", "expected_message"),
    [
        ({"horizon": 0}, "strictly positive"),
        ({"horizon": "bad"}, "must be an integer"),
        ({"horizon": 1, "return_type": "weird"}, "return_type"),
        ({"horizon": 1, "price_column": ""}, "price_column"),
        ({"horizon": 1, "prediction_timestamp_lag": -1}, "must be >= 0"),
        ({"horizon": 1, "clip": 0.0}, "clip must be strictly positive"),
    ],
)
def test_returns_target_spec_validates_configuration(
    kwargs: dict,
    expected_message: str,
) -> None:
    with pytest.raises(ValidationError, match=expected_message):
        ReturnsTargetSpec(**kwargs)


def test_builder_validates_spec_instance() -> None:
    with pytest.raises(ValidationError, match="ReturnsTargetBuilder.spec"):
        ReturnsTargetBuilder(spec="not_a_spec")  # type: ignore[arg-type]


def test_builder_validates_rename_flag_type() -> None:
    spec = ReturnsTargetSpec(horizon=1)
    with pytest.raises(ValidationError, match="rename_output_to_target_name"):
        ReturnsTargetBuilder(
            spec=spec,
            rename_output_to_target_name="yes",  # type: ignore[arg-type]
        )