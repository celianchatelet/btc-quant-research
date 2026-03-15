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
from btc_quant_institutional.data.labels.classification import (
    ClassificationNaming,
    ReturnClassificationLabelBuilder,
    build_classification_label_frame,
    build_classification_labels,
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


def test_classification_naming_helpers_return_canonical_names() -> None:
    assert ClassificationNaming.binary(1) == "label_cls_up_1"
    assert ClassificationNaming.binary(24) == "label_cls_up_24"
    assert ClassificationNaming.ternary(4) == "label_cls_dir_4"


def test_builder_computes_binary_classification_labels(
    sample_price_df: pd.DataFrame,
) -> None:
    builder = ReturnClassificationLabelBuilder(
        horizons=(1, 2),
        scheme="binary",
        threshold=0.0,
        return_type="simple",
    )

    result = builder.transform(sample_price_df)

    expected_h1 = np.array([1.0, 0.0, 1.0, 1.0, 0.0, np.nan], dtype=float)
    expected_h2 = np.array([1.0, 1.0, 1.0, 1.0, np.nan, np.nan], dtype=float)

    assert list(result.columns) == [
        COL_TIMESTAMP,
        "label_cls_up_1",
        "label_cls_up_2",
        COL_SYMBOL,
        COL_TIMEFRAME,
        COL_EXCHANGE,
    ]
    assert result[COL_TIMESTAMP].equals(sample_price_df[COL_TIMESTAMP])
    np.testing.assert_allclose(
        result["label_cls_up_1"].to_numpy(),
        expected_h1,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        result["label_cls_up_2"].to_numpy(),
        expected_h2,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_builder_computes_ternary_classification_labels_with_threshold(
    sample_price_df: pd.DataFrame,
) -> None:
    builder = ReturnClassificationLabelBuilder(
        horizons=(1,),
        scheme="ternary",
        threshold=0.03,
        return_type="simple",
    )

    result = builder.transform(sample_price_df)

    expected = np.array([1.0, 0.0, 1.0, 1.0, 0.0, np.nan], dtype=float)

    np.testing.assert_allclose(
        result["label_cls_dir_1"].to_numpy(),
        expected,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_builder_computes_log_return_based_binary_labels(
    sample_price_df: pd.DataFrame,
) -> None:
    threshold = math.log(1.04)

    builder = ReturnClassificationLabelBuilder(
        horizons=(1,),
        scheme="binary",
        threshold=threshold,
        return_type="log",
    )

    result = builder.transform(sample_price_df)

    expected = np.array([1.0, 0.0, 1.0, 1.0, 0.0, np.nan], dtype=float)

    np.testing.assert_allclose(
        result["label_cls_up_1"].to_numpy(),
        expected,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_fit_is_stateless_and_returns_self(sample_price_df: pd.DataFrame) -> None:
    builder = ReturnClassificationLabelBuilder(horizons=(1,))
    fitted = builder.fit(sample_price_df)
    assert fitted is builder


def test_build_classification_labels_accepts_scalar_horizon(
    sample_price_df: pd.DataFrame,
) -> None:
    result = build_classification_labels(
        sample_price_df,
        horizons=2,
        scheme="ternary",
        threshold=0.0,
        return_type="simple",
    )

    assert list(result.columns) == [
        COL_TIMESTAMP,
        "label_cls_dir_2",
        COL_SYMBOL,
        COL_TIMEFRAME,
        COL_EXCHANGE,
    ]
    assert result["label_cls_dir_2"].iloc[:4].notna().all()
    assert result["label_cls_dir_2"].iloc[-2:].isna().all()


def test_builder_produces_label_specs_with_expected_metadata() -> None:
    builder = ReturnClassificationLabelBuilder(
        horizons=(1, 4),
        scheme="ternary",
        threshold=0.002,
        return_type="log",
        price_column=COL_CLOSE,
        prediction_timestamp_lag=1,
    )

    specs = builder.label_specs()

    assert len(specs) == 2
    assert [spec.name for spec in specs] == ["label_cls_dir_1", "label_cls_dir_4"]
    assert [spec.horizon_bars for spec in specs] == [1, 4]
    assert all(spec.label_type.value == "classification" for spec in specs)
    assert all(spec.prediction_timestamp_lag == 1 for spec in specs)
    assert all(spec.nullable is True for spec in specs)
    assert all(spec.dtype == "float64" for spec in specs)
    assert all(spec.classes == (-1, 0, 1) for spec in specs)
    assert specs[0].metadata["threshold"] == 0.002
    assert specs[0].metadata["scheme"] == "ternary"
    assert specs[0].metadata["return_type"] == "log"


def test_builder_converts_market_data_to_label_frame(
    sample_market_data: MarketDataFrame,
) -> None:
    builder = ReturnClassificationLabelBuilder(
        horizons=(1, 2),
        scheme="binary",
        threshold=0.0,
        return_type="simple",
    )

    label_frame = builder.to_label_frame_from_market_data(
        sample_market_data,
        generated_by="pytest",
        label_set_version="unit-test-v1",
        metadata={"suite": "unit"},
        validate_strict=True,
    )

    assert [spec.name for spec in label_frame.label_specs] == [
        "label_cls_up_1",
        "label_cls_up_2",
    ]
    assert label_frame.metadata.generated_by == "pytest"
    assert label_frame.metadata.label_set_version == "unit-test-v1"
    assert label_frame.metadata.metadata["label_family"] == "classification"
    assert label_frame.metadata.metadata["suite"] == "unit"
    assert label_frame.data[COL_TIMESTAMP].equals(sample_market_data.data[COL_TIMESTAMP])
    assert pd.isna(label_frame.data.iloc[-1]["label_cls_up_1"])


def test_build_classification_label_frame_convenience_wrapper(
    sample_market_data: MarketDataFrame,
) -> None:
    label_frame = build_classification_label_frame(
        sample_market_data,
        horizons=(1,),
        scheme="ternary",
        threshold=0.0,
        return_type="simple",
        generated_by="pytest-wrapper",
        label_set_version="wrapper-v1",
        metadata={"source": "convenience"},
        validate_strict=True,
    )

    assert [spec.name for spec in label_frame.label_specs] == ["label_cls_dir_1"]
    assert label_frame.metadata.generated_by == "pytest-wrapper"
    assert label_frame.metadata.label_set_version == "wrapper-v1"
    assert label_frame.metadata.metadata["source"] == "convenience"


@pytest.mark.parametrize(
    ("kwargs", "expected_message"),
    [
        ({"horizons": ()}, "At least one classification horizon"),
        ({"horizons": (1, 1)}, "must be unique"),
        ({"horizons": (0,)}, "strictly positive"),
        ({"horizons": (1,), "scheme": "weird"}, "scheme"),
        ({"horizons": (1,), "return_type": "weird"}, "return_type"),
        ({"horizons": (1,), "threshold": -0.001}, "threshold must be >="),
    ],
)
def test_builder_validates_configuration(kwargs: dict, expected_message: str) -> None:
    with pytest.raises(ValidationError, match=expected_message):
        ReturnClassificationLabelBuilder(**kwargs)


def test_transform_rejects_duplicate_timestamps(sample_price_df: pd.DataFrame) -> None:
    duplicated = pd.concat([sample_price_df, sample_price_df.iloc[[0]]], ignore_index=True)
    duplicated.loc[len(duplicated) - 1, COL_CLOSE] = 999.0

    builder = ReturnClassificationLabelBuilder(horizons=(1,))

    with pytest.raises(ValidationError, match="unique timestamps"):
        builder.transform(duplicated)


def test_transform_rejects_non_positive_prices(sample_price_df: pd.DataFrame) -> None:
    broken = sample_price_df.copy()
    broken.loc[2, COL_CLOSE] = 0.0

    builder = ReturnClassificationLabelBuilder(horizons=(1,))

    with pytest.raises(ValidationError, match="strictly positive prices"):
        builder.transform(broken)