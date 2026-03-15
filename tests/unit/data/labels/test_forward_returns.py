import math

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
from btc_quant_institutional.data.labels.forward_returns import (
    ForwardReturnLabelBuilder,
    ForwardReturnNaming,
    build_forward_return_label_frame,
    build_forward_return_labels,
)
from btc_quant_institutional.domain.market_data import MarketDataFrame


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


def test_forward_return_naming_helpers_return_canonical_names() -> None:
    assert ForwardReturnNaming.simple(1) == "label_fwd_ret_1"
    assert ForwardReturnNaming.simple(24) == "label_fwd_ret_24"
    assert ForwardReturnNaming.log(4) == "label_fwd_log_ret_4"


def test_builder_computes_simple_forward_returns_for_multiple_horizons(
    sample_price_df: pd.DataFrame,
) -> None:
    builder = ForwardReturnLabelBuilder(horizons=(1, 2), return_type="simple")

    result = builder.transform(sample_price_df)

    expected_h1 = [
        105.0 / 100.0 - 1.0,
        102.0 / 105.0 - 1.0,
        108.0 / 102.0 - 1.0,
        120.0 / 108.0 - 1.0,
        118.0 / 120.0 - 1.0,
        np.nan,
    ]
    expected_h2 = [
        102.0 / 100.0 - 1.0,
        108.0 / 105.0 - 1.0,
        120.0 / 102.0 - 1.0,
        118.0 / 108.0 - 1.0,
        np.nan,
        np.nan,
    ]

    assert list(result.columns) == [
        COL_TIMESTAMP,
        "label_fwd_ret_1",
        "label_fwd_ret_2",
        COL_SYMBOL,
        COL_TIMEFRAME,
        COL_EXCHANGE,
    ]
    assert result[COL_TIMESTAMP].equals(sample_price_df[COL_TIMESTAMP])
    np.testing.assert_allclose(
        result["label_fwd_ret_1"].to_numpy(),
        np.array(expected_h1, dtype=float),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        result["label_fwd_ret_2"].to_numpy(),
        np.array(expected_h2, dtype=float),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_builder_computes_log_forward_returns(sample_price_df: pd.DataFrame) -> None:
    builder = ForwardReturnLabelBuilder(horizons=(1,), return_type="log")

    result = builder.transform(sample_price_df)

    expected = np.array(
        [
            math.log(105.0 / 100.0),
            math.log(102.0 / 105.0),
            math.log(108.0 / 102.0),
            math.log(120.0 / 108.0),
            math.log(118.0 / 120.0),
            np.nan,
        ],
        dtype=float,
    )

    np.testing.assert_allclose(
        result["label_fwd_log_ret_1"].to_numpy(),
        expected,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_builder_applies_optional_clipping(sample_price_df: pd.DataFrame) -> None:
    builder = ForwardReturnLabelBuilder(horizons=(1,), return_type="simple", clip=0.03)

    result = builder.transform(sample_price_df)

    expected_unclipped = np.array(
        [
            0.05,
            -0.02857142857142857,
            0.05882352941176472,
            0.11111111111111116,
            -0.01666666666666672,
            np.nan,
        ],
        dtype=float,
    )
    expected_clipped = np.clip(expected_unclipped, -0.03, 0.03)

    np.testing.assert_allclose(
        result["label_fwd_ret_1"].to_numpy(),
        expected_clipped,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_fit_is_stateless_and_returns_self(sample_price_df: pd.DataFrame) -> None:
    builder = ForwardReturnLabelBuilder(horizons=(1,))
    fitted = builder.fit(sample_price_df)
    assert fitted is builder


def test_build_forward_return_labels_accepts_scalar_horizon(
    sample_price_df: pd.DataFrame,
) -> None:
    result = build_forward_return_labels(
        sample_price_df,
        horizons=2,
        return_type="simple",
    )

    assert list(result.columns) == [
        COL_TIMESTAMP,
        "label_fwd_ret_2",
        COL_SYMBOL,
        COL_TIMEFRAME,
        COL_EXCHANGE,
    ]
    assert result["label_fwd_ret_2"].iloc[:2].notna().all()
    assert result["label_fwd_ret_2"].iloc[-2:].isna().all()


def test_builder_produces_label_specs_with_expected_metadata() -> None:
    builder = ForwardReturnLabelBuilder(
        horizons=(1, 4),
        return_type="log",
        price_column=COL_CLOSE,
        prediction_timestamp_lag=1,
        clip=0.2,
    )

    specs = builder.label_specs()

    assert len(specs) == 2
    assert [spec.name for spec in specs] == ["label_fwd_log_ret_1", "label_fwd_log_ret_4"]
    assert [spec.horizon_bars for spec in specs] == [1, 4]
    assert all(spec.label_type.value == "forward_return" for spec in specs)
    assert all(spec.prediction_timestamp_lag == 1 for spec in specs)
    assert all(spec.nullable is True for spec in specs)
    assert all(spec.dtype == "float64" for spec in specs)
    assert specs[0].metadata["clip"] == 0.2
    assert specs[0].metadata["return_type"] == "log"


def test_builder_converts_market_data_to_label_frame(
    sample_market_data: MarketDataFrame,
) -> None:
    builder = ForwardReturnLabelBuilder(horizons=(1, 2), return_type="simple")

    label_frame = builder.to_label_frame_from_market_data(
        sample_market_data,
        generated_by="pytest",
        label_set_version="unit-test-v1",
        metadata={"suite": "unit"},
        validate_strict=True,
    )

    assert [spec.name for spec in label_frame.label_specs] == [
        "label_fwd_ret_1",
        "label_fwd_ret_2",
    ]
    assert label_frame.metadata.generated_by == "pytest"
    assert label_frame.metadata.label_set_version == "unit-test-v1"
    assert label_frame.metadata.metadata["label_family"] == "forward_returns"
    assert label_frame.metadata.metadata["suite"] == "unit"
    assert label_frame.data[COL_TIMESTAMP].equals(sample_market_data.data[COL_TIMESTAMP])
    assert label_frame.data.iloc[-1]["label_fwd_ret_1"] != label_frame.data.iloc[-1]["label_fwd_ret_1"]


def test_build_forward_return_label_frame_convenience_wrapper(
    sample_market_data: MarketDataFrame,
) -> None:
    label_frame = build_forward_return_label_frame(
        sample_market_data,
        horizons=(1,),
        return_type="simple",
        generated_by="pytest-wrapper",
        label_set_version="wrapper-v1",
        metadata={"source": "convenience"},
        validate_strict=True,
    )

    assert [spec.name for spec in label_frame.label_specs] == ["label_fwd_ret_1"]
    assert label_frame.metadata.generated_by == "pytest-wrapper"
    assert label_frame.metadata.label_set_version == "wrapper-v1"
    assert label_frame.metadata.metadata["source"] == "convenience"


@pytest.mark.parametrize(
    ("kwargs", "expected_message"),
    [
        ({"horizons": ()}, "At least one forward-return horizon"),
        ({"horizons": (1, 1)}, "must be unique"),
        ({"horizons": (0,)}, "strictly positive"),
        ({"horizons": (1,), "return_type": "weird"}, "return_type"),
        ({"horizons": (1,), "clip": 0.0}, "clip must be strictly positive"),
    ],
)
def test_builder_validates_configuration(kwargs: dict, expected_message: str) -> None:
    with pytest.raises(ValidationError, match=expected_message):
        ForwardReturnLabelBuilder(**kwargs)


def test_transform_rejects_duplicate_timestamps(sample_price_df: pd.DataFrame) -> None:
    duplicated = pd.concat([sample_price_df, sample_price_df.iloc[[0]]], ignore_index=True)
    duplicated.loc[len(duplicated) - 1, COL_CLOSE] = 999.0

    builder = ForwardReturnLabelBuilder(horizons=(1,))

    with pytest.raises(ValidationError, match="unique timestamps"):
        builder.transform(duplicated)


def test_transform_rejects_non_positive_prices(sample_price_df: pd.DataFrame) -> None:
    broken = sample_price_df.copy()
    broken.loc[2, COL_CLOSE] = 0.0

    builder = ForwardReturnLabelBuilder(horizons=(1,))

    with pytest.raises(ValidationError, match="strictly positive prices"):
        builder.transform(broken)