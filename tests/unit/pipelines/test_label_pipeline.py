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
from btc_quant_institutional.core.enums import FeatureGroup, LabelType
from btc_quant_institutional.core.exceptions import PipelineError, ValidationError
from btc_quant_institutional.domain.features import FeatureFrame, FeatureSpec
from btc_quant_institutional.domain.labels import LabelFrame, LabelSpec
from btc_quant_institutional.domain.market_data import MarketDataFrame
from btc_quant_institutional.pipelines.label_pipeline import (
    LABEL_PIPELINE_TASKS,
    LabelPipeline,
    LabelPipelineConfig,
    _extract_frame_data,
    _normalize_metadata,
    _normalize_task,
    _validate_timestamped_dataframe,
    run_label_pipeline,
)


@pytest.fixture
def sample_market_df() -> pd.DataFrame:
    periods = 32
    timestamps = pd.date_range("2024-01-01 00:00:00", periods=periods, freq="h", tz="UTC")

    close = np.linspace(100.0, 110.0, periods)
    df = pd.DataFrame(
        {
            COL_TIMESTAMP: timestamps,
            COL_OPEN: close - 0.2,
            COL_HIGH: close + 0.5,
            COL_LOW: close - 0.7,
            COL_CLOSE: close,
            COL_VOLUME: np.linspace(1000.0, 1300.0, periods),
            COL_SYMBOL: "BTCUSDT",
            COL_TIMEFRAME: "1h",
            COL_EXCHANGE: "binance",
        }
    )

    df["primary_signal"] = np.where(np.arange(periods) % 4 == 0, 1.0, 0.0)
    return df


@pytest.fixture
def sample_market_frame(sample_market_df: pd.DataFrame) -> MarketDataFrame:
    return MarketDataFrame.from_dataframe(
        sample_market_df,
        symbol="BTCUSDT",
        asset="BTC",
        quote_currency="USDT",
        timeframe="1h",
        exchange="binance",
        dataset_name="unit_market",
        source="pytest",
        validate_strict=True,
    )


@pytest.fixture
def sample_feature_frame(sample_market_df: pd.DataFrame) -> FeatureFrame:
    feature_df = pd.DataFrame(
        {
            COL_TIMESTAMP: sample_market_df[COL_TIMESTAMP],
            "feat_ret_1": sample_market_df[COL_CLOSE].pct_change(),
            "feat_mom_3": sample_market_df[COL_CLOSE].pct_change(3),
        }
    )

    specs = (
        FeatureSpec(
            name="feat_ret_1",
            group=FeatureGroup.RETURNS,
            source_columns=(COL_CLOSE,),
            lookback=1,
            nullable=True,
        ),
        FeatureSpec(
            name="feat_mom_3",
            group=FeatureGroup.MOMENTUM,
            source_columns=(COL_CLOSE,),
            lookback=3,
            nullable=True,
        ),
    )

    return FeatureFrame.from_dataframe(
        feature_df,
        feature_specs=specs,
        symbol="BTCUSDT",
        asset="BTC",
        quote_currency="USDT",
        timeframe="1h",
        exchange="binance",
        dataset_name="unit_features",
        source="pytest",
        validate_strict=True,
    )


def test_normalize_task_accepts_known_task_with_whitespace_and_case() -> None:
    normalized = _normalize_task("  FoRwArD_ReTuRnS  ")

    assert normalized == "forward_returns"
    assert normalized in LABEL_PIPELINE_TASKS


def test_normalize_task_rejects_unknown_task() -> None:
    with pytest.raises(ValidationError, match="Unsupported label pipeline task"):
        _normalize_task("unknown_task")


def test_normalize_metadata_returns_empty_dict_when_none() -> None:
    assert _normalize_metadata(None) == {}


def test_normalize_metadata_returns_copied_mapping() -> None:
    raw = {"suite": "unit", "version": 1}
    normalized = _normalize_metadata(raw)

    assert normalized == raw
    assert normalized is not raw


def test_normalize_metadata_rejects_non_mapping() -> None:
    with pytest.raises(ValidationError, match="metadata must be a mapping"):
        _normalize_metadata(["not", "a", "mapping"])


def test_extract_frame_data_supports_market_feature_and_dataframe_inputs(
    sample_market_df: pd.DataFrame,
    sample_market_frame: MarketDataFrame,
    sample_feature_frame: FeatureFrame,
) -> None:
    market_df, market_type = _extract_frame_data(sample_market_frame)
    feature_df, feature_type = _extract_frame_data(sample_feature_frame)
    plain_df, plain_type = _extract_frame_data(sample_market_df)

    assert market_type == "market_data_frame"
    assert feature_type == "feature_frame"
    assert plain_type == "dataframe"

    assert isinstance(market_df, pd.DataFrame)
    assert isinstance(feature_df, pd.DataFrame)
    assert isinstance(plain_df, pd.DataFrame)

    assert market_df.equals(sample_market_frame.data)
    assert feature_df.equals(sample_feature_frame.data)
    assert plain_df.equals(sample_market_df)


def test_extract_frame_data_rejects_unsupported_input_type() -> None:
    with pytest.raises(ValidationError, match="Label pipeline input must be a MarketDataFrame"):
        _extract_frame_data(["not", "a", "dataframe"])


def test_validate_timestamped_dataframe_resets_index_sorts_and_normalizes_timezone() -> None:
    timestamps = pd.to_datetime(
        ["2024-01-01 03:00:00", "2024-01-01 01:00:00", "2024-01-01 02:00:00"],
        utc=False,
    )
    df = pd.DataFrame({"x": [3, 1, 2]}, index=pd.Index(timestamps, name=COL_TIMESTAMP))

    result = _validate_timestamped_dataframe(df)

    assert COL_TIMESTAMP in result.columns
    assert result[COL_TIMESTAMP].is_monotonic_increasing
    assert str(result[COL_TIMESTAMP].dtype).startswith("datetime64[ns, UTC]")


def test_validate_timestamped_dataframe_rejects_invalid_timestamps() -> None:
    df = pd.DataFrame(
        {
            COL_TIMESTAMP: [pd.Timestamp("2024-01-01T00:00:00Z"), "bad-timestamp"],
            "x": [1, 2],
        }
    )

    with pytest.raises(ValidationError, match="invalid timestamps"):
        _validate_timestamped_dataframe(df)


def test_validate_timestamped_dataframe_rejects_duplicate_timestamps() -> None:
    ts = pd.Timestamp("2024-01-01T00:00:00Z")
    df = pd.DataFrame({COL_TIMESTAMP: [ts, ts], "x": [1, 2]})

    with pytest.raises(ValidationError, match="unique timestamps"):
        _validate_timestamped_dataframe(df)


def test_label_pipeline_config_normalizes_and_serializes() -> None:
    config = LabelPipelineConfig(
        task="  RETURNS_TARGET ",
        parameters={"horizon": 4, "return_type": "simple"},
        validate_strict=True,
        prefer_frame_output=False,
        generated_by=" pytest ",
        label_set_version=" v1 ",
        metadata={"suite": "unit"},
    )

    payload = config.to_dict()

    assert config.task == "returns_target"
    assert config.parameters == {"horizon": 4, "return_type": "simple"}
    assert config.generated_by == "pytest"
    assert config.label_set_version == "v1"
    assert payload["task"] == "returns_target"
    assert payload["metadata"] == {"suite": "unit"}


def test_label_pipeline_config_rejects_non_mapping_parameters() -> None:
    with pytest.raises(ValidationError, match="parameters must be a mapping"):
        LabelPipelineConfig(task="forward_returns", parameters=["bad"])


def test_label_pipeline_rejects_invalid_config_object() -> None:
    with pytest.raises(ValidationError, match="LabelPipeline.config must be a LabelPipelineConfig"):
        LabelPipeline(config="bad-config")  # type: ignore[arg-type]


def test_label_pipeline_run_on_dataframe_returns_dataframe_only(
    sample_market_df: pd.DataFrame,
) -> None:
    config = LabelPipelineConfig(
        task="forward_returns",
        parameters={"horizons": (1, 3), "return_type": "simple"},
        prefer_frame_output=False,
        metadata={"suite": "unit"},
    )

    result = LabelPipeline(config=config).run(sample_market_df)

    assert result.task == "forward_returns"
    assert result.label_frame is None
    assert result.is_frame_output is False
    assert "label_fwd_ret_1" in result.data.columns
    assert "label_fwd_ret_3" in result.data.columns
    assert result.output_columns == (
        "label_fwd_ret_1",
        "label_fwd_ret_3",
        COL_SYMBOL,
        COL_TIMEFRAME,
        COL_EXCHANGE,
    )
    assert result.metadata["pipeline"] == "label_pipeline"
    assert result.metadata["task"] == "forward_returns"
    assert result.metadata["source_type"] == "dataframe"
    assert result.metadata["input"]["row_count"] == len(sample_market_df)
    assert result.metadata["user_metadata"] == {"suite": "unit"}


def test_label_pipeline_run_on_market_data_builds_label_frame(
    sample_market_frame: MarketDataFrame,
) -> None:
    config = LabelPipelineConfig(
        task="forward_returns",
        parameters={"horizons": (1,), "return_type": "simple"},
        prefer_frame_output=True,
        generated_by="pytest",
        label_set_version="unit-v1",
        metadata={"suite": "unit"},
    )

    result = LabelPipeline(config=config).run(sample_market_frame)

    assert isinstance(result.label_frame, LabelFrame)
    assert result.is_frame_output is True
    assert result.label_frame is not None
    assert result.label_frame.metadata.generated_by == "pytest"
    assert result.label_frame.metadata.label_set_version == "unit-v1"
    assert result.label_frame.metadata.symbol == "BTCUSDT"
    assert [spec.name for spec in result.label_frame.label_specs] == ["label_fwd_ret_1"]
    assert result.label_frame.data[COL_TIMESTAMP].equals(sample_market_frame.data[COL_TIMESTAMP])


def test_label_pipeline_run_on_feature_frame_builds_label_frame(
    sample_feature_frame: FeatureFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = LabelPipelineConfig(
        task="classification",
        parameters={"horizons": (1,), "scheme": "binary", "threshold": 0.0},
        prefer_frame_output=True,
        generated_by="pytest",
    )
    pipeline = LabelPipeline(config=config)

    class DummyFeatureCompatibleBuilder:
        def transform(self, data: pd.DataFrame) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    COL_TIMESTAMP: data[COL_TIMESTAMP],
                    "label_dummy_feature_target": (
                        pd.to_numeric(data["feat_ret_1"], errors="coerce") > 0.0
                    ).astype(float),
                }
            )

        def label_specs(self) -> tuple[LabelSpec, ...]:
            return (
                LabelSpec(
                    name="label_dummy_feature_target",
                    label_type=LabelType.CLASSIFICATION,
                    horizon_bars=1,
                    nullable=False,
                    classes=(0.0, 1.0),
                ),
            )

        def parameter_snapshot(self) -> dict:
            return {"dummy": True, "source": "feature_frame_unit_test"}

    monkeypatch.setattr(pipeline, "_get_builder", lambda: DummyFeatureCompatibleBuilder())

    result = pipeline.run(sample_feature_frame)

    assert isinstance(result.label_frame, LabelFrame)
    assert result.label_frame is not None
    assert result.is_frame_output is True
    assert result.label_frame.metadata.symbol == "BTCUSDT"
    assert result.label_frame.data[COL_TIMESTAMP].equals(sample_feature_frame.data[COL_TIMESTAMP])
    assert "label_dummy_feature_target" in result.label_frame.data.columns
    assert [spec.name for spec in result.label_frame.label_specs] == [
        "label_dummy_feature_target"
    ]


def test_label_pipeline_raises_on_output_row_count_mismatch(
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

    class BrokenBuilder:
        def parameter_snapshot(self) -> dict:
            return original_builder.parameter_snapshot()

        def transform(self, data: pd.DataFrame) -> pd.DataFrame:
            out = original_builder.transform(data)
            return out.iloc[:-1].reset_index(drop=True)

    monkeypatch.setattr(pipeline, "_get_builder", lambda: BrokenBuilder())

    with pytest.raises(PipelineError, match="row count does not match input"):
        pipeline.run(sample_market_df)


def test_label_pipeline_raises_on_internal_builder_exception_wrapped_as_pipeline_error(
    sample_market_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = LabelPipelineConfig(
        task="forward_returns",
        parameters={"horizons": (1,), "return_type": "simple"},
        prefer_frame_output=False,
    )
    pipeline = LabelPipeline(config=config)

    class BrokenBuilder:
        def transform(self, data: pd.DataFrame) -> pd.DataFrame:
            raise RuntimeError("unexpected low-level failure")

    monkeypatch.setattr(pipeline, "_get_builder", lambda: BrokenBuilder())

    with pytest.raises(PipelineError, match="failed during label generation"):
        pipeline.run(sample_market_df)


def test_run_label_pipeline_convenience_function_matches_class_api(
    sample_market_df: pd.DataFrame,
) -> None:
    direct = run_label_pipeline(
        sample_market_df,
        task="classification",
        parameters={"horizons": (1,), "scheme": "binary", "threshold": 0.0},
        prefer_frame_output=False,
        metadata={"suite": "unit"},
    )

    manual = LabelPipeline(
        LabelPipelineConfig(
            task="classification",
            parameters={"horizons": (1,), "scheme": "binary", "threshold": 0.0},
            prefer_frame_output=False,
            metadata={"suite": "unit"},
        )
    ).run(sample_market_df)

    assert direct.task == manual.task
    assert list(direct.output_columns) == list(manual.output_columns)
    assert direct.data.equals(manual.data)
    assert direct.metadata["task"] == "classification"