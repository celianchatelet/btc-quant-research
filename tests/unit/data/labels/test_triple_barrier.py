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
from btc_quant_institutional.data.labels.triple_barrier import (
    TripleBarrierLabelBuilder,
    TripleBarrierNaming,
    build_triple_barrier_label_frame,
    build_triple_barrier_labels,
)
from btc_quant_institutional.domain.market_data import MarketDataFrame


@pytest.fixture
def sample_price_df() -> pd.DataFrame:
    timestamps = pd.date_range("2024-01-01 00:00:00", periods=6, freq="h", tz="UTC")

    # Construit pour produire, avec horizon=2 et barrières à 1% :
    # row 0 -> lower hit
    # row 1 -> upper hit
    # row 2 -> vertical / neutral
    # row 3 -> vertical / neutral
    # rows 4-5 -> NaN structurels
    return pd.DataFrame(
        {
            COL_TIMESTAMP: timestamps,
            COL_OPEN: [100.0, 99.0, 100.5, 100.2, 100.9, 100.0],
            COL_HIGH: [100.5, 99.5, 100.8, 100.4, 101.0, 100.2],
            COL_LOW: [99.7, 98.5, 99.7, 99.8, 100.2, 99.9],
            COL_CLOSE: [100.0, 99.0, 100.5, 100.2, 100.9, 100.0],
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


@pytest.fixture
def ambiguous_intrabar_df() -> pd.DataFrame:
    timestamps = pd.date_range("2024-01-01 00:00:00", periods=3, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            COL_TIMESTAMP: timestamps,
            COL_OPEN: [100.0, 100.0, 100.0],
            COL_HIGH: [100.0, 101.5, 100.0],
            COL_LOW: [100.0, 98.5, 100.0],
            COL_CLOSE: [100.0, 100.2, 100.0],
            COL_VOLUME: [10.0, 10.0, 10.0],
            COL_SYMBOL: "BTCUSDT",
            COL_TIMEFRAME: "1h",
            COL_EXCHANGE: "binance",
        }
    )


def test_triple_barrier_naming_helpers_return_canonical_names() -> None:
    assert TripleBarrierNaming.label(1, "binary") == "label_tb_bin_1"
    assert TripleBarrierNaming.label(24, "ternary") == "label_tb_ter_24"
    assert TripleBarrierNaming.event_return(6) == "label_tb_event_ret_6"
    assert TripleBarrierNaming.event_step(6) == "label_tb_event_step_6"
    assert TripleBarrierNaming.hit_type(6) == "label_tb_hit_type_6"


def test_builder_computes_close_mode_ternary_labels_with_auxiliary_columns(
    sample_price_df: pd.DataFrame,
) -> None:
    builder = TripleBarrierLabelBuilder(
        horizons=(2,),
        upper_barrier=0.01,
        lower_barrier=0.01,
        scheme="ternary",
        barrier_observation_mode="close",
        include_event_return=True,
        include_event_step=True,
        include_hit_type=True,
    )

    result = builder.transform(sample_price_df)

    expected_labels = np.array([-1.0, 1.0, 0.0, 0.0, np.nan, np.nan], dtype=float)
    expected_event_returns = np.array(
        [
            99.0 / 100.0 - 1.0,
            100.5 / 99.0 - 1.0,
            100.9 / 100.5 - 1.0,
            100.0 / 100.2 - 1.0,
            np.nan,
            np.nan,
        ],
        dtype=float,
    )
    expected_event_steps = np.array([1.0, 1.0, 2.0, 2.0, np.nan, np.nan], dtype=float)
    expected_hit_types = ["lower", "upper", "vertical", "vertical", None, None]

    assert list(result.columns) == [
        COL_TIMESTAMP,
        "label_tb_ter_2",
        "label_tb_event_ret_2",
        "label_tb_event_step_2",
        "label_tb_hit_type_2",
        COL_SYMBOL,
        COL_TIMEFRAME,
        COL_EXCHANGE,
    ]
    assert result[COL_TIMESTAMP].equals(sample_price_df[COL_TIMESTAMP])

    np.testing.assert_allclose(
        result["label_tb_ter_2"].to_numpy(),
        expected_labels,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        result["label_tb_event_ret_2"].to_numpy(),
        expected_event_returns,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        result["label_tb_event_step_2"].to_numpy(),
        expected_event_steps,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    assert result["label_tb_hit_type_2"].tolist() == expected_hit_types


def test_builder_computes_intrabar_mode_binary_labels(sample_price_df: pd.DataFrame) -> None:
    builder = TripleBarrierLabelBuilder(
        horizons=(2,),
        upper_barrier=0.01,
        lower_barrier=0.01,
        scheme="binary",
        barrier_observation_mode="intrabar",
        include_event_return=True,
        include_event_step=True,
        include_hit_type=True,
    )

    result = builder.transform(sample_price_df)

    expected_labels = np.array([0.0, 1.0, 0.0, 0.0, np.nan, np.nan], dtype=float)
    expected_event_returns = np.array(
        [
            98.5 / 100.0 - 1.0,
            100.8 / 99.0 - 1.0,
            100.9 / 100.5 - 1.0,
            100.0 / 100.2 - 1.0,
            np.nan,
            np.nan,
        ],
        dtype=float,
    )
    expected_event_steps = np.array([1.0, 1.0, 2.0, 2.0, np.nan, np.nan], dtype=float)

    np.testing.assert_allclose(
        result["label_tb_bin_2"].to_numpy(),
        expected_labels,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        result["label_tb_event_ret_2"].to_numpy(),
        expected_event_returns,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        result["label_tb_event_step_2"].to_numpy(),
        expected_event_steps,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    assert result["label_tb_hit_type_2"].tolist() == [
        "lower",
        "upper",
        "vertical",
        "vertical",
        None,
        None,
    ]


def test_intrabar_ambiguous_touch_is_handled_conservatively_for_ternary(
    ambiguous_intrabar_df: pd.DataFrame,
) -> None:
    builder = TripleBarrierLabelBuilder(
        horizons=(1,),
        upper_barrier=0.01,
        lower_barrier=0.01,
        scheme="ternary",
        barrier_observation_mode="intrabar",
        include_event_return=True,
        include_event_step=True,
        include_hit_type=True,
    )

    result = builder.transform(ambiguous_intrabar_df)

    assert result.loc[0, "label_tb_ter_1"] == 0.0
    assert result.loc[0, "label_tb_hit_type_1"] == "ambiguous"
    assert result.loc[0, "label_tb_event_step_1"] == 1.0
    assert result.loc[0, "label_tb_event_ret_1"] == pytest.approx(100.2 / 100.0 - 1.0)


def test_intrabar_ambiguous_touch_is_handled_conservatively_for_binary(
    ambiguous_intrabar_df: pd.DataFrame,
) -> None:
    builder = TripleBarrierLabelBuilder(
        horizons=(1,),
        upper_barrier=0.01,
        lower_barrier=0.01,
        scheme="binary",
        barrier_observation_mode="intrabar",
        include_event_return=True,
        include_event_step=True,
        include_hit_type=True,
    )

    result = builder.transform(ambiguous_intrabar_df)

    assert result.loc[0, "label_tb_bin_1"] == 0.0
    assert result.loc[0, "label_tb_hit_type_1"] == "ambiguous"
    assert result.loc[0, "label_tb_event_step_1"] == 1.0
    assert result.loc[0, "label_tb_event_ret_1"] == pytest.approx(100.2 / 100.0 - 1.0)


def test_builder_computes_log_return_event_values(sample_price_df: pd.DataFrame) -> None:
    builder = TripleBarrierLabelBuilder(
        horizons=(2,),
        upper_barrier=0.01,
        lower_barrier=0.01,
        scheme="ternary",
        return_type="log",
        barrier_observation_mode="close",
        include_event_return=True,
        include_event_step=True,
    )

    result = builder.transform(sample_price_df)

    expected_event_returns = np.array(
        [
            math.log(99.0 / 100.0),
            math.log(100.5 / 99.0),
            math.log(100.9 / 100.5),
            math.log(100.0 / 100.2),
            np.nan,
            np.nan,
        ],
        dtype=float,
    )

    np.testing.assert_allclose(
        result["label_tb_event_ret_2"].to_numpy(),
        expected_event_returns,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_fit_is_stateless_and_returns_self(sample_price_df: pd.DataFrame) -> None:
    builder = TripleBarrierLabelBuilder(
        horizons=(2,),
        upper_barrier=0.01,
        lower_barrier=0.01,
    )
    fitted = builder.fit(sample_price_df)
    assert fitted is builder


def test_build_triple_barrier_labels_accepts_scalar_horizon(
    sample_price_df: pd.DataFrame,
) -> None:
    result = build_triple_barrier_labels(
        sample_price_df,
        horizons=2,
        upper_barrier=0.01,
        lower_barrier=0.01,
        scheme="ternary",
        barrier_observation_mode="close",
        include_event_return=True,
        include_event_step=True,
    )

    assert list(result.columns) == [
        COL_TIMESTAMP,
        "label_tb_ter_2",
        "label_tb_event_ret_2",
        "label_tb_event_step_2",
        COL_SYMBOL,
        COL_TIMEFRAME,
        COL_EXCHANGE,
    ]
    assert result["label_tb_ter_2"].iloc[:4].notna().all()
    assert result["label_tb_ter_2"].iloc[-2:].isna().all()


def test_builder_produces_label_specs_with_expected_metadata() -> None:
    builder = TripleBarrierLabelBuilder(
        horizons=(2, 4),
        upper_barrier=0.01,
        lower_barrier=0.02,
        scheme="binary",
        return_type="log",
        price_column=COL_CLOSE,
        barrier_observation_mode="intrabar",
        include_event_return=True,
        include_event_step=True,
        include_hit_type=True,
        prediction_timestamp_lag=1,
    )

    specs = builder.label_specs()

    assert [spec.name for spec in specs] == [
        "label_tb_bin_2",
        "label_tb_event_ret_2",
        "label_tb_event_step_2",
        "label_tb_hit_type_2",
        "label_tb_bin_4",
        "label_tb_event_ret_4",
        "label_tb_event_step_4",
        "label_tb_hit_type_4",
    ]
    assert specs[0].label_type.value == "triple_barrier"
    assert specs[0].horizon_bars == 2
    assert specs[0].prediction_timestamp_lag == 1
    assert specs[0].classes == (0, 1)
    assert specs[0].metadata["upper_barrier"] == 0.01
    assert specs[0].metadata["lower_barrier"] == 0.02
    assert specs[0].metadata["return_type"] == "log"
    assert specs[0].metadata["barrier_observation_mode"] == "intrabar"
    assert specs[1].metadata["role"] == "event_return"
    assert specs[2].metadata["role"] == "event_step"
    assert specs[3].metadata["role"] == "hit_type"


def test_builder_converts_market_data_to_label_frame(
    sample_market_data: MarketDataFrame,
) -> None:
    builder = TripleBarrierLabelBuilder(
        horizons=(2,),
        upper_barrier=0.01,
        lower_barrier=0.01,
        scheme="ternary",
        barrier_observation_mode="close",
        include_event_return=True,
        include_event_step=True,
    )

    label_frame = builder.to_label_frame_from_market_data(
        sample_market_data,
        generated_by="pytest",
        label_set_version="unit-test-v1",
        metadata={"suite": "unit"},
        validate_strict=True,
    )

    assert [spec.name for spec in label_frame.label_specs] == [
        "label_tb_ter_2",
        "label_tb_event_ret_2",
        "label_tb_event_step_2",
    ]
    assert label_frame.metadata.generated_by == "pytest"
    assert label_frame.metadata.label_set_version == "unit-test-v1"
    assert label_frame.metadata.metadata["label_family"] == "triple_barrier"
    assert label_frame.metadata.metadata["suite"] == "unit"
    assert label_frame.data[COL_TIMESTAMP].equals(sample_market_data.data[COL_TIMESTAMP])
    assert pd.isna(label_frame.data.iloc[-1]["label_tb_ter_2"])


def test_build_triple_barrier_label_frame_convenience_wrapper(
    sample_market_data: MarketDataFrame,
) -> None:
    label_frame = build_triple_barrier_label_frame(
        sample_market_data,
        horizons=(2,),
        upper_barrier=0.01,
        lower_barrier=0.01,
        scheme="binary",
        barrier_observation_mode="close",
        include_event_return=True,
        include_event_step=True,
        generated_by="pytest-wrapper",
        label_set_version="wrapper-v1",
        metadata={"source": "convenience"},
        validate_strict=True,
    )

    assert [spec.name for spec in label_frame.label_specs] == [
        "label_tb_bin_2",
        "label_tb_event_ret_2",
        "label_tb_event_step_2",
    ]
    assert label_frame.metadata.generated_by == "pytest-wrapper"
    assert label_frame.metadata.label_set_version == "wrapper-v1"
    assert label_frame.metadata.metadata["source"] == "convenience"


@pytest.mark.parametrize(
    ("kwargs", "expected_message"),
    [
        (
            {"horizons": (), "upper_barrier": 0.01, "lower_barrier": 0.01},
            "At least one triple-barrier horizon",
        ),
        (
            {"horizons": (1, 1), "upper_barrier": 0.01, "lower_barrier": 0.01},
            "must be unique",
        ),
        (
            {"horizons": (0,), "upper_barrier": 0.01, "lower_barrier": 0.01},
            "strictly positive",
        ),
        (
            {"horizons": (1,), "upper_barrier": 0.0, "lower_barrier": 0.01},
            "upper_barrier must be strictly positive",
        ),
        (
            {"horizons": (1,), "upper_barrier": 0.01, "lower_barrier": 0.0},
            "lower_barrier must be strictly positive",
        ),
        (
            {"horizons": (1,), "upper_barrier": 0.01, "lower_barrier": 0.01, "scheme": "weird"},
            "scheme",
        ),
        (
            {
                "horizons": (1,),
                "upper_barrier": 0.01,
                "lower_barrier": 0.01,
                "return_type": "weird",
            },
            "return_type",
        ),
        (
            {
                "horizons": (1,),
                "upper_barrier": 0.01,
                "lower_barrier": 0.01,
                "barrier_observation_mode": "weird",
            },
            "barrier_observation_mode",
        ),
    ],
)
def test_builder_validates_configuration(kwargs: dict, expected_message: str) -> None:
    with pytest.raises(ValidationError, match=expected_message):
        TripleBarrierLabelBuilder(**kwargs)


def test_transform_rejects_duplicate_timestamps(sample_price_df: pd.DataFrame) -> None:
    duplicated = pd.concat([sample_price_df, sample_price_df.iloc[[0]]], ignore_index=True)
    duplicated.loc[len(duplicated) - 1, COL_CLOSE] = 999.0

    builder = TripleBarrierLabelBuilder(
        horizons=(2,),
        upper_barrier=0.01,
        lower_barrier=0.01,
    )

    with pytest.raises(ValidationError, match="unique timestamps"):
        builder.transform(duplicated)


def test_transform_rejects_non_positive_prices(sample_price_df: pd.DataFrame) -> None:
    broken = sample_price_df.copy()
    broken.loc[2, COL_CLOSE] = 0.0

    builder = TripleBarrierLabelBuilder(
        horizons=(2,),
        upper_barrier=0.01,
        lower_barrier=0.01,
    )

    with pytest.raises(ValidationError, match="strictly positive prices"):
        builder.transform(broken)


def test_transform_rejects_invalid_intrabar_ranges(sample_price_df: pd.DataFrame) -> None:
    broken = sample_price_df.copy()
    broken.loc[1, COL_LOW] = broken.loc[1, COL_HIGH] + 1.0

    builder = TripleBarrierLabelBuilder(
        horizons=(2,),
        upper_barrier=0.01,
        lower_barrier=0.01,
        barrier_observation_mode="intrabar",
    )

    with pytest.raises(ValidationError, match="low > high"):
        builder.transform(broken)