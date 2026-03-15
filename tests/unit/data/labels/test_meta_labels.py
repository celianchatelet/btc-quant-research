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
from btc_quant_institutional.data.labels.meta_labels import (
    MetaLabelBuilder,
    MetaLabelNaming,
    build_meta_label_frame,
    build_meta_labels,
)
from btc_quant_institutional.domain.market_data import MarketDataFrame


@pytest.fixture
def sample_meta_df() -> pd.DataFrame:
    timestamps = pd.date_range("2024-01-01 00:00:00", periods=7, freq="h", tz="UTC")

    return pd.DataFrame(
        {
            COL_TIMESTAMP: timestamps,
            COL_OPEN: [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0],
            COL_HIGH: [101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0],
            COL_LOW: [99.0, 100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
            COL_CLOSE: [100.5, 101.5, 102.5, 103.5, 104.5, 105.5, 106.5],
            COL_VOLUME: [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
            COL_SYMBOL: "BTCUSDT",
            COL_TIMEFRAME: "1h",
            COL_EXCHANGE: "binance",
            "primary_signal": [1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0],
            "future_return": [0.020, -0.030, 0.010, -0.005, 0.010, np.nan, np.nan],
            "event_label": [1.0, -1.0, 0.0, -1.0, 1.0, np.nan, np.nan],
        }
    )


@pytest.fixture
def sample_market_data(sample_meta_df: pd.DataFrame) -> MarketDataFrame:
    return MarketDataFrame.from_dataframe(
        sample_meta_df[
            [
                COL_TIMESTAMP,
                COL_OPEN,
                COL_HIGH,
                COL_LOW,
                COL_CLOSE,
                COL_VOLUME,
                COL_SYMBOL,
                COL_TIMEFRAME,
                COL_EXCHANGE,
                "primary_signal",
                "future_return",
                "event_label",
            ]
        ],
        symbol="BTCUSDT",
        asset="BTC",
        quote_currency="USDT",
        timeframe="1h",
        exchange="binance",
        dataset_name="pytest_btc_1h_meta",
        source="pytest",
        validate_strict=True,
    )


def test_meta_label_naming_helpers_return_canonical_names() -> None:
    assert MetaLabelNaming.label() == "label_meta"
    assert MetaLabelNaming.label("entry") == "label_meta_entry"
    assert MetaLabelNaming.aligned_outcome() == "label_meta_aligned_outcome"
    assert MetaLabelNaming.aligned_outcome("entry") == "label_meta_aligned_outcome_entry"
    assert MetaLabelNaming.active() == "label_meta_active"
    assert MetaLabelNaming.active("entry") == "label_meta_active_entry"


def test_builder_computes_side_return_meta_labels(sample_meta_df: pd.DataFrame) -> None:
    builder = MetaLabelBuilder(
        primary_signal_column="primary_signal",
        outcome_column="future_return",
        mode="side_return",
        threshold=0.0,
        inactive_policy="nan",
        include_aligned_outcome=True,
        include_active_mask=True,
    )

    result = builder.transform(sample_meta_df)

    expected_meta = np.array([1.0, 1.0, np.nan, 0.0, 0.0, np.nan, np.nan], dtype=float)
    expected_aligned = np.array([0.020, 0.030, 0.000, -0.005, -0.010, np.nan, np.nan], dtype=float)
    expected_active = np.array([1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0], dtype=float)

    assert list(result.columns) == [
        COL_TIMESTAMP,
        "label_meta",
        "label_meta_aligned_outcome",
        "label_meta_active",
        COL_SYMBOL,
        COL_TIMEFRAME,
        COL_EXCHANGE,
    ]
    assert result[COL_TIMESTAMP].equals(sample_meta_df[COL_TIMESTAMP])

    np.testing.assert_allclose(
        result["label_meta"].to_numpy(),
        expected_meta,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        result["label_meta_aligned_outcome"].to_numpy(),
        expected_aligned,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        result["label_meta_active"].to_numpy(),
        expected_active,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_builder_computes_long_only_return_meta_labels(sample_meta_df: pd.DataFrame) -> None:
    builder = MetaLabelBuilder(
        primary_signal_column="primary_signal",
        outcome_column="future_return",
        mode="long_only_return",
        threshold=0.0,
        inactive_policy="nan",
        include_aligned_outcome=True,
        include_active_mask=True,
    )

    result = builder.transform(sample_meta_df)

    expected_meta = np.array([1.0, np.nan, np.nan, 0.0, np.nan, np.nan, np.nan], dtype=float)
    expected_aligned = np.array([0.020, -0.030, 0.010, -0.005, 0.010, np.nan, np.nan], dtype=float)
    expected_active = np.array([1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0], dtype=float)

    np.testing.assert_allclose(
        result["label_meta"].to_numpy(),
        expected_meta,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        result["label_meta_aligned_outcome"].to_numpy(),
        expected_aligned,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        result["label_meta_active"].to_numpy(),
        expected_active,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_builder_computes_event_label_meta_labels(sample_meta_df: pd.DataFrame) -> None:
    builder = MetaLabelBuilder(
        primary_signal_column="primary_signal",
        outcome_column="event_label",
        mode="event_label",
        inactive_policy="nan",
        include_aligned_outcome=True,
        include_active_mask=True,
    )

    result = builder.transform(sample_meta_df)

    expected_meta = np.array([1.0, 1.0, np.nan, 0.0, 0.0, np.nan, np.nan], dtype=float)
    expected_aligned = np.array([1.0, 1.0, 0.0, -1.0, -1.0, np.nan, np.nan], dtype=float)
    expected_active = np.array([1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0], dtype=float)

    np.testing.assert_allclose(
        result["label_meta"].to_numpy(),
        expected_meta,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        result["label_meta_aligned_outcome"].to_numpy(),
        expected_aligned,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        result["label_meta_active"].to_numpy(),
        expected_active,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_builder_supports_zero_inactive_policy(sample_meta_df: pd.DataFrame) -> None:
    builder = MetaLabelBuilder(
        primary_signal_column="primary_signal",
        outcome_column="future_return",
        mode="side_return",
        threshold=0.0,
        inactive_policy="zero",
        include_aligned_outcome=True,
        include_active_mask=True,
    )

    result = builder.transform(sample_meta_df)

    expected_meta = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, np.nan], dtype=float)

    np.testing.assert_allclose(
        result["label_meta"].to_numpy(),
        expected_meta,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_builder_supports_custom_output_suffix(sample_meta_df: pd.DataFrame) -> None:
    builder = MetaLabelBuilder(
        primary_signal_column="primary_signal",
        outcome_column="future_return",
        mode="side_return",
        output_suffix="entry",
        include_aligned_outcome=True,
        include_active_mask=True,
    )

    result = builder.transform(sample_meta_df)

    assert list(result.columns) == [
        COL_TIMESTAMP,
        "label_meta_entry",
        "label_meta_aligned_outcome_entry",
        "label_meta_active_entry",
        COL_SYMBOL,
        COL_TIMEFRAME,
        COL_EXCHANGE,
    ]


def test_fit_is_stateless_and_returns_self(sample_meta_df: pd.DataFrame) -> None:
    builder = MetaLabelBuilder(
        primary_signal_column="primary_signal",
        outcome_column="future_return",
    )
    fitted = builder.fit(sample_meta_df)
    assert fitted is builder


def test_build_meta_labels_convenience_wrapper(sample_meta_df: pd.DataFrame) -> None:
    result = build_meta_labels(
        sample_meta_df,
        primary_signal_column="primary_signal",
        outcome_column="future_return",
        mode="side_return",
        threshold=0.0,
        inactive_policy="nan",
        output_suffix="entry",
        include_aligned_outcome=True,
        include_active_mask=True,
    )

    assert "label_meta_entry" in result.columns
    assert "label_meta_aligned_outcome_entry" in result.columns
    assert "label_meta_active_entry" in result.columns


def test_builder_produces_label_specs_with_expected_metadata() -> None:
    builder = MetaLabelBuilder(
        primary_signal_column="primary_signal",
        outcome_column="future_return",
        mode="side_return",
        threshold=0.001,
        inactive_policy="nan",
        output_suffix="entry",
        include_aligned_outcome=True,
        include_active_mask=True,
        prediction_timestamp_lag=1,
    )

    specs = builder.label_specs()

    assert [spec.name for spec in specs] == [
        "label_meta_entry",
        "label_meta_aligned_outcome_entry",
        "label_meta_active_entry",
    ]
    assert specs[0].label_type.value == "meta_label"
    assert specs[0].prediction_timestamp_lag == 1
    assert specs[0].nullable is True
    assert specs[0].dtype == "float64"
    assert specs[0].classes == (0, 1)
    assert specs[0].metadata["mode"] == "side_return"
    assert specs[0].metadata["threshold"] == 0.001
    assert specs[0].metadata["inactive_policy"] == "nan"
    assert specs[0].metadata["primary_signal_column"] == "primary_signal"
    assert specs[0].metadata["outcome_column"] == "future_return"
    assert specs[1].metadata["role"] == "aligned_outcome"
    assert specs[2].metadata["role"] == "active_mask"


def test_builder_converts_market_data_to_label_frame(
    sample_market_data: MarketDataFrame,
) -> None:
    builder = MetaLabelBuilder(
        primary_signal_column="primary_signal",
        outcome_column="future_return",
        mode="side_return",
        threshold=0.0,
        inactive_policy="nan",
        include_aligned_outcome=True,
        include_active_mask=True,
    )

    label_frame = builder.to_label_frame_from_market_data(
        sample_market_data,
        generated_by="pytest",
        label_set_version="unit-test-v1",
        metadata={"suite": "unit"},
        validate_strict=True,
    )

    assert [spec.name for spec in label_frame.label_specs] == [
        "label_meta",
        "label_meta_aligned_outcome",
        "label_meta_active",
    ]
    assert label_frame.metadata.generated_by == "pytest"
    assert label_frame.metadata.label_set_version == "unit-test-v1"
    assert label_frame.metadata.metadata["label_family"] == "meta_labels"
    assert label_frame.metadata.metadata["suite"] == "unit"
    assert label_frame.data[COL_TIMESTAMP].equals(sample_market_data.data[COL_TIMESTAMP])
    assert pd.isna(label_frame.data.iloc[-1]["label_meta"])


def test_build_meta_label_frame_convenience_wrapper(
    sample_market_data: MarketDataFrame,
) -> None:
    label_frame = build_meta_label_frame(
        sample_market_data,
        primary_signal_column="primary_signal",
        outcome_column="future_return",
        mode="side_return",
        threshold=0.0,
        inactive_policy="nan",
        output_suffix="entry",
        include_aligned_outcome=True,
        include_active_mask=True,
        generated_by="pytest-wrapper",
        label_set_version="wrapper-v1",
        metadata={"source": "convenience"},
        validate_strict=True,
    )

    assert [spec.name for spec in label_frame.label_specs] == [
        "label_meta_entry",
        "label_meta_aligned_outcome_entry",
        "label_meta_active_entry",
    ]
    assert label_frame.metadata.generated_by == "pytest-wrapper"
    assert label_frame.metadata.label_set_version == "wrapper-v1"
    assert label_frame.metadata.metadata["source"] == "convenience"


@pytest.mark.parametrize(
    ("kwargs", "expected_message"),
    [
        (
            {"primary_signal_column": "", "outcome_column": "future_return"},
            "primary_signal_column must be a non-empty string",
        ),
        (
            {"primary_signal_column": "primary_signal", "outcome_column": ""},
            "outcome_column must be a non-empty string",
        ),
        (
            {
                "primary_signal_column": "primary_signal",
                "outcome_column": "future_return",
                "mode": "weird",
            },
            "mode must be one of",
        ),
        (
            {
                "primary_signal_column": "primary_signal",
                "outcome_column": "future_return",
                "inactive_policy": "weird",
            },
            "inactive_policy",
        ),
        (
            {
                "primary_signal_column": "primary_signal",
                "outcome_column": "future_return",
                "threshold": "bad",
            },
            "threshold must be numeric",
        ),
    ],
)
def test_builder_validates_configuration(kwargs: dict, expected_message: str) -> None:
    with pytest.raises(ValidationError, match=expected_message):
        MetaLabelBuilder(**kwargs)


def test_transform_rejects_duplicate_timestamps(sample_meta_df: pd.DataFrame) -> None:
    duplicated = pd.concat([sample_meta_df, sample_meta_df.iloc[[0]]], ignore_index=True)
    duplicated.loc[len(duplicated) - 1, "primary_signal"] = 1.0

    builder = MetaLabelBuilder(
        primary_signal_column="primary_signal",
        outcome_column="future_return",
    )

    with pytest.raises(ValidationError, match="unique timestamps"):
        builder.transform(duplicated)


def test_transform_rejects_non_numeric_primary_signal(sample_meta_df: pd.DataFrame) -> None:
    broken = sample_meta_df.copy()
    broken["primary_signal"] = broken["primary_signal"].astype(object)
    broken.loc[2, "primary_signal"] = "bad"

    builder = MetaLabelBuilder(
        primary_signal_column="primary_signal",
        outcome_column="future_return",
    )

    with pytest.raises(ValidationError, match="non-numeric primary signal"):
        builder.transform(broken)


def test_transform_rejects_all_nan_primary_signal(sample_meta_df: pd.DataFrame) -> None:
    broken = sample_meta_df.copy()
    broken["primary_signal"] = np.nan

    builder = MetaLabelBuilder(
        primary_signal_column="primary_signal",
        outcome_column="future_return",
    )

    with pytest.raises(ValidationError, match="contains no valid values"):
        builder.transform(broken)