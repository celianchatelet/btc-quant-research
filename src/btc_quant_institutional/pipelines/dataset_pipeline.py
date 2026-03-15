
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

import pandas as pd

from btc_quant_institutional.adapters.storage.json_store import JsonStore, JsonStoreConfig
from btc_quant_institutional.adapters.storage.parquet_store import (
    ParquetStore,
    ParquetStoreConfig,
    ParquetWriteResult,
)
from btc_quant_institutional.core.exceptions import DataCleaningError, ValidationError
from btc_quant_institutional.core.logging import setup_logger
from btc_quant_institutional.core.paths import (
    DATA_ARTIFACTS_DIR,
    DATA_DATASETS_DIR,
    DATA_INTERIM_DIR,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    ensure_project_directories,
)
from btc_quant_institutional.core.types import MetadataDict
from btc_quant_institutional.core.utils import filter_none_values
from btc_quant_institutional.data.cleaning.candles import (
    CandleCleaner,
    CandleCleaningConfig,
    CandleCleaningResult,
)
from btc_quant_institutional.data.cleaning.duplicates import (
    DuplicateCleaner,
    DuplicateCleaningConfig,
    DuplicateCleaningResult,
)
from btc_quant_institutional.data.cleaning.missing_data import (
    MissingDataCleaner,
    MissingDataCleaningConfig,
    MissingDataCleaningResult,
)
from btc_quant_institutional.data.cleaning.outliers import (
    OutlierCleaner,
    OutlierCleaningConfig,
    OutlierCleaningResult,
)
from btc_quant_institutional.data.cleaning.timestamp import (
    TimestampCleaner,
    TimestampCleaningConfig,
    TimestampCleaningResult,
)
from btc_quant_institutional.data.loaders.dataset_loader import (
    DatasetLoadResult,
    DatasetLoader,
    DatasetLoaderConfig,
)
from btc_quant_institutional.data.registry import (
    DATASET_STAGE_DATASETS,
    DATASET_STAGE_INTERIM,
    DATASET_STAGE_PROCESSED,
    DATASET_STAGE_RAW,
    DEFAULT_REGISTRY,
    DatasetRegistry,
    DatasetSpec,
)
from btc_quant_institutional.data.validators import (
    DataFrameValidationReport,
    validate_dataframe,
)


# ============================================================================
# DEFAULT DATASET NAMES
# ============================================================================

DEFAULT_INPUT_DATASET_NAME = "btc_1h_ohlcv_raw"
DEFAULT_INTERIM_DATASET_NAME = "btc_1h_ohlcv_interim"
DEFAULT_OUTPUT_DATASET_NAME = "btc_1h_ohlcv_processed"


# ============================================================================
# CONFIG
# ============================================================================


@dataclass(frozen=True)
class DatasetPipelineConfig:
    """
    Configuration for the canonical dataset build pipeline.

    Parameters
    ----------
    source_path :
        Raw source file path.
    input_dataset_name :
        Registry dataset used at load time.
    output_dataset_name :
        Registry dataset persisted as final output.
    interim_dataset_name :
        Optional registry dataset persisted after normalization / before
        outlier handling.
    source_format :
        Optional explicit source format ("csv" / "parquet").
    symbol / timeframe / exchange :
        Optional metadata overrides propagated to the loader.
    column_aliases :
        Optional source-column aliases forwarded to the loader / candle cleaner.
    loader_validate :
        Whether schema validation should run during load.
        Usually False for raw external files.
    write_interim_dataset :
        Whether to persist an interim normalized parquet snapshot.
    interim_output_path :
        Optional custom path for interim parquet output.
    output_path :
        Optional custom path for final parquet output.
    manifest_path :
        Optional custom path for the build-manifest JSON.
    overwrite :
        Whether existing outputs may be overwritten.
    validate_final :
        Whether final output should be validated against the target dataset spec.
    parquet_store_config / json_store_config / loader_config :
        Optional subordinate adapter configs.
    candle_cleaning_config / timestamp_cleaning_config / missing_data_cleaning_config
    / duplicate_cleaning_config / outlier_cleaning_config :
        Cleaning configs for each step.
    """

    source_path: str | Path
    input_dataset_name: str = DEFAULT_INPUT_DATASET_NAME
    output_dataset_name: str = DEFAULT_OUTPUT_DATASET_NAME
    interim_dataset_name: Optional[str] = DEFAULT_INTERIM_DATASET_NAME
    source_format: Optional[str] = None

    symbol: Optional[str] = None
    timeframe: Optional[str] = None
    exchange: Optional[str] = None
    column_aliases: Optional[Mapping[str, str]] = None

    loader_validate: bool = False
    write_interim_dataset: bool = False
    interim_output_path: Optional[str | Path] = None
    output_path: Optional[str | Path] = None
    manifest_path: Optional[str | Path] = None
    overwrite: bool = True
    validate_final: bool = True

    loader_config: Optional[DatasetLoaderConfig] = None
    parquet_store_config: Optional[ParquetStoreConfig] = None
    json_store_config: Optional[JsonStoreConfig] = None

    candle_cleaning_config: CandleCleaningConfig = field(default_factory=CandleCleaningConfig)
    timestamp_cleaning_config: TimestampCleaningConfig = field(default_factory=TimestampCleaningConfig)
    missing_data_cleaning_config: MissingDataCleaningConfig = field(default_factory=MissingDataCleaningConfig)
    duplicate_cleaning_config: DuplicateCleaningConfig = field(default_factory=DuplicateCleaningConfig)
    outlier_cleaning_config: OutlierCleaningConfig = field(default_factory=OutlierCleaningConfig)

    def __post_init__(self) -> None:
        if not str(self.source_path).strip():
            raise ValidationError("DatasetPipelineConfig.source_path must be non-empty.")

        if not str(self.input_dataset_name).strip():
            raise ValidationError("DatasetPipelineConfig.input_dataset_name must be non-empty.")

        if not str(self.output_dataset_name).strip():
            raise ValidationError("DatasetPipelineConfig.output_dataset_name must be non-empty.")

        if self.interim_dataset_name is not None and not str(self.interim_dataset_name).strip():
            raise ValidationError(
                "DatasetPipelineConfig.interim_dataset_name must be non-empty when provided."
            )


# ============================================================================
# RESULT MODELS
# ============================================================================


@dataclass(frozen=True)
class DatasetPipelineArtifacts:
    """
    Paths generated by the pipeline.
    """

    source_path: str
    interim_output_path: Optional[str] = None
    final_output_path: Optional[str] = None
    manifest_path: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return filter_none_values(
            {
                "source_path": self.source_path,
                "interim_output_path": self.interim_output_path,
                "final_output_path": self.final_output_path,
                "manifest_path": self.manifest_path,
            }
        )


@dataclass(frozen=True)
class DatasetPipelineResult:
    """
    End-to-end dataset build result.
    """

    dataframe: pd.DataFrame
    input_dataset_name: str
    output_dataset_name: str
    row_count: int
    column_count: int
    artifacts: DatasetPipelineArtifacts
    load_report: dict[str, Any]
    cleaning_reports: dict[str, Any]
    validation_report: Optional[dict[str, Any]] = None
    interim_write_report: Optional[dict[str, Any]] = None
    final_write_report: Optional[dict[str, Any]] = None
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_dataset_name": self.input_dataset_name,
            "output_dataset_name": self.output_dataset_name,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "artifacts": self.artifacts.to_dict(),
            "load_report": dict(self.load_report),
            "cleaning_reports": dict(self.cleaning_reports),
            **filter_none_values(
                {
                    "validation_report": self.validation_report,
                    "interim_write_report": self.interim_write_report,
                    "final_write_report": self.final_write_report,
                }
            ),
            "metadata": dict(self.metadata),
        }


# ============================================================================
# PIPELINE
# ============================================================================


class DatasetBuildPipeline:
    """
    Canonical dataset build pipeline.

    Typical usage
    -------------
    >>> pipeline = DatasetBuildPipeline()
    >>> result = pipeline.run(
    ...     DatasetPipelineConfig(source_path="data/raw/btc_1h.csv")
    ... )
    >>> df = result.dataframe
    """

    def __init__(
        self,
        *,
        registry: Optional[DatasetRegistry] = None,
        loader: Optional[DatasetLoader] = None,
        parquet_store: Optional[ParquetStore] = None,
        json_store: Optional[JsonStore] = None,
        logger_name: str = "btc_quant_institutional.dataset_pipeline",
    ) -> None:
        self.registry = registry or DEFAULT_REGISTRY
        self.loader = loader or DatasetLoader(registry=self.registry)
        self.parquet_store = parquet_store or ParquetStore()
        self.json_store = json_store or JsonStore()
        self.logger = setup_logger(name=logger_name)

    # ------------------------------------------------------------------
    # registry / path helpers
    # ------------------------------------------------------------------

    def get_dataset_spec(self, dataset_name: str) -> DatasetSpec:
        try:
            return self.registry.get(dataset_name)
        except Exception as exc:
            raise ValidationError(
                "Unknown dataset_name provided to DatasetBuildPipeline.",
                dataset_name=dataset_name,
            ) from exc

    def _stage_base_dir(self, stage: str) -> Path:
        normalized = str(stage).strip().lower()

        if normalized == DATASET_STAGE_RAW:
            return DATA_RAW_DIR
        if normalized == DATASET_STAGE_INTERIM:
            return DATA_INTERIM_DIR
        if normalized == DATASET_STAGE_PROCESSED:
            return DATA_PROCESSED_DIR
        if normalized == DATASET_STAGE_DATASETS:
            return DATA_DATASETS_DIR

        return DATA_ARTIFACTS_DIR

    def default_dataset_output_path(self, dataset_spec: DatasetSpec) -> Path:
        """
        Resolve a default parquet path from registry metadata.
        """
        base_dir = self._stage_base_dir(dataset_spec.stage)
        return base_dir / f"{dataset_spec.name}.parquet"

    def default_manifest_path(self, output_dataset_name: str) -> Path:
        return DATA_ARTIFACTS_DIR / f"{output_dataset_name}.build_manifest.json"

    # ------------------------------------------------------------------
    # low-level execution blocks
    # ------------------------------------------------------------------

    def _load_source(self, config: DatasetPipelineConfig) -> DatasetLoadResult:
        self.logger.info(
            "Loading source dataset '%s' from %s",
            config.input_dataset_name,
            config.source_path,
        )
        return self.loader.load(
            path=config.source_path,
            dataset_name=config.input_dataset_name,
            source_format=config.source_format,
            symbol=config.symbol,
            timeframe=config.timeframe,
            exchange=config.exchange,
            column_aliases=config.column_aliases,
            validate=config.loader_validate,
        )

    def _clean_candles(
        self,
        df: pd.DataFrame,
        config: DatasetPipelineConfig,
    ) -> CandleCleaningResult:
        cleaner = CandleCleaner(config=config.candle_cleaning_config)
        return cleaner.clean(df)

    def _clean_timestamps(
        self,
        df: pd.DataFrame,
        config: DatasetPipelineConfig,
    ) -> TimestampCleaningResult:
        cleaner = TimestampCleaner(config=config.timestamp_cleaning_config)
        return cleaner.clean(df)

    def _clean_missing_data(
        self,
        df: pd.DataFrame,
        config: DatasetPipelineConfig,
    ) -> MissingDataCleaningResult:
        cleaner = MissingDataCleaner(config=config.missing_data_cleaning_config)
        return cleaner.clean(df)

    def _clean_duplicates(
        self,
        df: pd.DataFrame,
        config: DatasetPipelineConfig,
    ) -> DuplicateCleaningResult:
        cleaner = DuplicateCleaner(config=config.duplicate_cleaning_config)
        return cleaner.clean(df)

    def _clean_outliers(
        self,
        df: pd.DataFrame,
        config: DatasetPipelineConfig,
    ) -> OutlierCleaningResult:
        cleaner = OutlierCleaner(config=config.outlier_cleaning_config)
        return cleaner.clean(df)

    def _validate_final_output(
        self,
        df: pd.DataFrame,
        *,
        output_spec: DatasetSpec,
        enabled: bool,
    ) -> Optional[DataFrameValidationReport]:
        if not enabled:
            return None

        return validate_dataframe(
            data=df,
            schema=output_spec.schema,
            raise_on_error=True,
            enforce_non_empty=True,
        )

    def _write_dataset(
        self,
        df: pd.DataFrame,
        *,
        dataset_spec: DatasetSpec,
        path: str | Path,
        overwrite: bool,
        metadata: Optional[MetadataDict] = None,
    ) -> ParquetWriteResult:
        return self.parquet_store.write(
            data=df,
            path=path,
            dataset_spec=dataset_spec,
            overwrite=overwrite,
            metadata=metadata,
            validate_before_write=False,
        )

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def run(self, config: DatasetPipelineConfig) -> DatasetPipelineResult:
        """
        Execute the canonical dataset build pipeline.
        """
        if not isinstance(config, DatasetPipelineConfig):
            raise ValidationError(
                "DatasetBuildPipeline.run expects a DatasetPipelineConfig.",
                received_type=type(config).__name__,
            )

        ensure_project_directories()

        input_spec = self.get_dataset_spec(config.input_dataset_name)
        output_spec = self.get_dataset_spec(config.output_dataset_name)

        interim_spec: Optional[DatasetSpec] = None
        if config.write_interim_dataset:
            if config.interim_dataset_name is None:
                raise ValidationError(
                    "write_interim_dataset=True requires interim_dataset_name."
                )
            interim_spec = self.get_dataset_spec(config.interim_dataset_name)

        # --------------------------------------------------------------
        # load
        # --------------------------------------------------------------
        load_result = self._load_source(config)
        df = load_result.dataframe.copy()

        # --------------------------------------------------------------
        # cleaning chain
        # --------------------------------------------------------------
        candle_result = self._clean_candles(df, config)
        df_after_candles = candle_result.dataframe

        timestamp_result = self._clean_timestamps(df_after_candles, config)
        df_after_timestamps = timestamp_result.dataframe

        missing_result = self._clean_missing_data(df_after_timestamps, config)
        df_after_missing = missing_result.dataframe

        duplicate_result = self._clean_duplicates(df_after_missing, config)
        df_after_duplicates = duplicate_result.dataframe

        interim_write_report: Optional[dict[str, Any]] = None
        interim_output_path: Optional[str] = None

        # Optional interim snapshot before statistical outlier handling.
        if config.write_interim_dataset and interim_spec is not None:
            resolved_interim_path = (
                Path(config.interim_output_path)
                if config.interim_output_path is not None
                else self.default_dataset_output_path(interim_spec)
            )
            interim_write = self._write_dataset(
                df_after_duplicates,
                dataset_spec=interim_spec,
                path=resolved_interim_path,
                overwrite=config.overwrite,
                metadata={
                    "pipeline_stage": "interim_normalized",
                    "input_dataset_name": input_spec.name,
                    "output_dataset_name": interim_spec.name,
                },
            )
            interim_write_report = interim_write.to_dict()
            interim_output_path = str(resolved_interim_path)

        outlier_result = self._clean_outliers(df_after_duplicates, config)
        final_df = outlier_result.dataframe.copy()

        # Drop temporary outlier flag columns before final schema validation.
        # These columns are useful during cleaning diagnostics but are not part
        # of the canonical processed market_data contract.
        temporary_outlier_flag_columns = [
            "is_return_outlier",
            "is_volume_outlier",
            "is_any_outlier",
        ]

        final_df = final_df.drop(
            columns=[col for col in temporary_outlier_flag_columns if col in final_df.columns],
            errors="ignore",
        )

        # --------------------------------------------------------------
        # final validation
        # --------------------------------------------------------------
        validation_report = self._validate_final_output(
            final_df,
            output_spec=output_spec,
            enabled=config.validate_final,
        )

        # --------------------------------------------------------------
        # final persistence
        # --------------------------------------------------------------
        resolved_output_path = (
            Path(config.output_path)
            if config.output_path is not None
            else self.default_dataset_output_path(output_spec)
        )

        final_write = self._write_dataset(
            final_df,
            dataset_spec=output_spec,
            path=resolved_output_path,
            overwrite=config.overwrite,
            metadata={
                "pipeline_stage": "processed_final",
                "input_dataset_name": input_spec.name,
                "output_dataset_name": output_spec.name,
                "source_path": str(config.source_path),
            },
        )

        # --------------------------------------------------------------
        # manifest
        # --------------------------------------------------------------
        cleaning_reports = {
            "candles": candle_result.report.to_dict(),
            "timestamps": timestamp_result.report.to_dict(),
            "missing_data": missing_result.report.to_dict(),
            "duplicates": duplicate_result.report.to_dict(),
            "outliers": outlier_result.report.to_dict(),
        }

        resolved_manifest_path = (
            Path(config.manifest_path)
            if config.manifest_path is not None
            else self.default_manifest_path(config.output_dataset_name)
        )

        artifacts = DatasetPipelineArtifacts(
            source_path=str(config.source_path),
            interim_output_path=interim_output_path,
            final_output_path=str(resolved_output_path),
            manifest_path=str(resolved_manifest_path),
        )

        result = DatasetPipelineResult(
            dataframe=final_df,
            input_dataset_name=input_spec.name,
            output_dataset_name=output_spec.name,
            row_count=int(len(final_df)),
            column_count=int(len(final_df.columns)),
            artifacts=artifacts,
            load_report=load_result.to_dict(),
            cleaning_reports=cleaning_reports,
            validation_report=validation_report.to_dict() if validation_report is not None else None,
            interim_write_report=interim_write_report,
            final_write_report=final_write.to_dict(),
            metadata={
                "source_format": load_result.source_format,
                "validate_final": config.validate_final,
                "write_interim_dataset": config.write_interim_dataset,
            },
        )

        self.json_store.write(
            payload=result.to_dict(),
            path=resolved_manifest_path,
            overwrite=config.overwrite,
            envelope=False,
        )

        self.logger.info(
            "Dataset pipeline completed: %s -> %s (%d rows, %d columns)",
            config.input_dataset_name,
            config.output_dataset_name,
            result.row_count,
            result.column_count,
        )

        return result

    def run_dataframe(self, config: DatasetPipelineConfig) -> pd.DataFrame:
        """
        Convenience wrapper returning only the final dataframe.
        """
        return self.run(config).dataframe


# ============================================================================
# MODULE-LEVEL CONVENIENCE FUNCTIONS
# ============================================================================


def run_dataset_pipeline(config: DatasetPipelineConfig) -> DatasetPipelineResult:
    """
    Run the canonical dataset build pipeline.
    """
    return DatasetBuildPipeline().run(config)


def build_dataset(
    *,
    source_path: str | Path,
    input_dataset_name: str = DEFAULT_INPUT_DATASET_NAME,
    output_dataset_name: str = DEFAULT_OUTPUT_DATASET_NAME,
    source_format: Optional[str] = None,
    symbol: Optional[str] = None,
    timeframe: Optional[str] = None,
    exchange: Optional[str] = None,
    column_aliases: Optional[Mapping[str, str]] = None,
    loader_validate: bool = False,
    validate_final: bool = True,
    output_path: Optional[str | Path] = None,
    overwrite: bool = True,
) -> DatasetPipelineResult:
    """
    Functional convenience entry point for scripts.
    """
    config = DatasetPipelineConfig(
        source_path=source_path,
        input_dataset_name=input_dataset_name,
        output_dataset_name=output_dataset_name,
        source_format=source_format,
        symbol=symbol,
        timeframe=timeframe,
        exchange=exchange,
        column_aliases=column_aliases,
        loader_validate=loader_validate,
        validate_final=validate_final,
        output_path=output_path,
        overwrite=overwrite,
    )
    return run_dataset_pipeline(config)


__all__ = [
    "DEFAULT_INPUT_DATASET_NAME",
    "DEFAULT_INTERIM_DATASET_NAME",
    "DEFAULT_OUTPUT_DATASET_NAME",
    "DatasetPipelineConfig",
    "DatasetPipelineArtifacts",
    "DatasetPipelineResult",
    "DatasetBuildPipeline",
    "run_dataset_pipeline",
    "build_dataset",
]