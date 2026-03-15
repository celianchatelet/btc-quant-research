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
from btc_quant_institutional.domain.market_data import MarketDataFrame
from btc_quant_institutional.pipelines.label_pipeline import (
    LabelPipeline,
    LabelPipelineConfig,
    run_label_pipeline,
)


@pytest.fixture
def sample_market_df() -> pd.DataFrame:
    periods = 72
    timestamps = pd.date_range("2024-01-01 00:00:00", periods=periods, freq="h", tz="UTC")

    base = np.linspace(100.0, 118.0, periods)
    wave = 1.5 * np.sin(np.linspace(0.0, 8.0 * np.pi, periods))
    close = base + wave
    open_ = close - 0.25
    high = close + 0.6
    low = close - 0.8
    volume = 1000.0 + 100.0 * np.cos(np.linspace(0.0, 4.0 * np.pi, periods))

    df = pd.DataFrame(
        {
            COL_TIMESTAMP: timestamps,
            COL_OPEN: open_,
            COL_HIGH: high,
            COL_LOW: low,
            COL_CLOSE: close,
            COL_VOLUME: volume,
            COL_SYMBOL: "BTCUSDT",
            COL_TIMEFRAME: "1h",
            COL_EXCHANGE: "binance",
        }
    )

    # Columns used later by meta-label tests.
    df["primary_signal"] = np.where(
        np.arange(periods) % 3 == 0,
        1.0,
        np.where(np.arange(periods) % 5 == 0, -1.0, 0.0),
    )
    return df


@pytest.fixture
def sample_market_frame(sample_market_df: pd.DataFrame) -> MarketDataFrame:
    return MarketDataFrame.from_dataframe(
        sample_market_df[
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
            ]
        ],
        symbol="BTCUSDT",
        asset="BTC",
        quote_currency="USDT",
        timeframe="1h",
        exchange="binance",
        dataset_name="test_btc_1h",
        source="pytest",
        validate_strict=True,
    )


@pytest.mark.parametrize(
    ("task", "parameters", "expected_columns"),
    [
        (
            "forward_returns",
            {"horizons": (1, 4), "return_type": "simple"},
            ["label_fwd_ret_1", "label_fwd_ret_4"],
        ),
        (
            "classification",
            {"horizons": (1, 4), "scheme": "ternary", "threshold": 0.0},
            ["label_cls_dir_1", "label_cls_dir_4"],
        ),
        (
            "triple_barrier",
            {
                "horizons": (6,),
                "upper_barrier": 0.01,
                "lower_barrier": 0.01,
                "scheme": "ternary",
                "include_event_return": True,
                "include_event_step": True,
            },
            ["label_tb_ter_6", "label_tb_event_ret_6", "label_tb_event_step_6"],
        ),
        (
            "returns_target",
            {"horizon": 4, "return_type": "simple"},
            ["label_fwd_ret_4"],
        ),
        (
            "direction_target",
            {"horizon": 4, "scheme": "binary", "threshold": 0.0},
            ["label_cls_up_4"],
        ),
        (
            "barrier_target",
            {
                "horizon": 6,
                "upper_barrier": 0.01,
                "lower_barrier": 0.01,
                "scheme": "binary",
                "include_event_return": True,
            },
            ["label_tb_bin_6", "label_tb_event_ret_6"],
        ),
    ],
)
def test_run_label_pipeline_supports_core_tasks_on_dataframe(
    sample_market_df: pd.DataFrame,
    task: str,
    parameters: dict,
    expected_columns: list[str],
) -> None:
    result = run_label_pipeline(
        sample_market_df,
        task=task,
        parameters=parameters,
        prefer_frame_output=False,
    )

    assert result.task == task
    assert result.label_frame is None
    assert result.is_frame_output is False
    assert COL_TIMESTAMP in result.data.columns

    for column in expected_columns:
        assert column in result.data.columns
        assert column in result.output_columns

    assert len(result.data) == len(sample_market_df)
    assert result.metadata["pipeline"] == "label_pipeline"
    assert result.metadata["task"] == task
    assert result.metadata["output"]["row_count"] == len(sample_market_df)


def test_run_label_pipeline_builds_meta_labels_from_existing_columns(
    sample_market_df: pd.DataFrame,
) -> None:
    working_df = run_label_pipeline(
        sample_market_df,
        task="forward_returns",
        parameters={"horizons": (1,), "return_type": "simple"},
        prefer_frame_output=False,
    ).data.merge(
        sample_market_df[[COL_TIMESTAMP, "primary_signal"]],
        on=COL_TIMESTAMP,
        how="left",
    )

    result = run_label_pipeline(
        working_df,
        task="meta_labels",
        parameters={
            "primary_signal_column": "primary_signal",
            "outcome_column": "label_fwd_ret_1",
            "mode": "side_return",
            "threshold": 0.0,
            "inactive_policy": "nan",
        },
        prefer_frame_output=False,
    )

    assert "label_meta" in result.data.columns
    assert "label_meta_aligned_outcome" in result.data.columns
    assert "label_meta_active" in result.data.columns

    active_rows = result.data["label_meta_active"] == 1.0
    assert active_rows.any()
    assert set(result.data.loc[active_rows, "label_meta"].dropna().unique()).issubset({0.0, 1.0})

    inactive_rows = result.data["label_meta_active"] == 0.0
    assert inactive_rows.any()
    assert result.data.loc[inactive_rows, "label_meta"].isna().all()


def test_label_pipeline_returns_valid_label_frame_for_market_data_input(
    sample_market_frame: MarketDataFrame,
) -> None:
    config = LabelPipelineConfig(
        task="forward_returns",
        parameters={"horizons": (1, 4), "return_type": "simple"},
        prefer_frame_output=True,
        validate_strict=True,
        generated_by="pytest",
        label_set_version="test-v1",
        metadata={"suite": "integration"},
    )

    pipeline = LabelPipeline(config=config)
    result = pipeline.run(sample_market_frame)

    assert result.label_frame is not None
    assert result.is_frame_output is True
    assert result.label_frame.metadata.generated_by == "pytest"
    assert result.label_frame.metadata.label_set_version == "test-v1"
    assert result.label_frame.metadata.symbol == "BTCUSDT"

    expected_label_names = [spec.name for spec in result.label_frame.label_specs]
    assert expected_label_names == ["label_fwd_ret_1", "label_fwd_ret_4"]
    assert list(result.output_columns) == expected_label_names + [COL_SYMBOL, COL_TIMEFRAME, COL_EXCHANGE]

    assert len(result.label_frame.data) == len(sample_market_frame.data)
    assert result.label_frame.data[COL_TIMESTAMP].equals(sample_market_frame.data[COL_TIMESTAMP])


def test_label_pipeline_raises_on_timestamp_misalignment_from_custom_builder_output(
    sample_market_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = LabelPipelineConfig(
        task="forward_returns",
        parameters={"horizons": (1,), "return_type": "simple"},
        prefer_frame_output=False,
    )
    pipeline = LabelPipeline(config=config)

    original_builder = pipeline._get_builder()
    original_transform = original_builder.transform

    class BrokenBuilder:
        def parameter_snapshot(self) -> dict:
            return original_builder.parameter_snapshot()

        def transform(self, data: pd.DataFrame) -> pd.DataFrame:
            out = original_transform(data)
            out.loc[0, COL_TIMESTAMP] = out.loc[1, COL_TIMESTAMP]
            return out

    monkeypatch.setattr(pipeline, "_get_builder", lambda: BrokenBuilder())

    with pytest.raises(Exception) as exc_info:
        pipeline.run(sample_market_df)

    assert "timestamps" in str(exc_info.value).lower() or "duplicated" in str(exc_info.value).lower()