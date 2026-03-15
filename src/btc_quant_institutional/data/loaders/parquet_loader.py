
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

import pandas as pd

from btc_quant_institutional.adapters.data_sources.parquet import (
    ParquetDataSource,
    ParquetLoadResult,
    ParquetReadConfig,
)
from btc_quant_institutional.core.exceptions import LoaderError, ValidationError
from btc_quant_institutional.core.types import MetadataDict
from btc_quant_institutional.core.utils import filter_none_values
from btc_quant_institutional.data.registry import (
    DEFAULT_REGISTRY,
    DatasetRegistry,
    DatasetSpec,
)
from btc_quant_institutional.data.validators import (
    DataFrameValidationReport,
    validate_dataframe,
)


# ============================================================================
# CONFIG
# ============================================================================


@dataclass(frozen=True)
class ParquetLoaderConfig:
    """
    Configuration for parquet dataset loading.

    Parameters
    ----------
    validate_against_dataset_schema :
        Whether the loaded dataframe should be validated against the schema
        referenced by the DatasetSpec.
    pass_dataset_metadata :
        Whether symbol / timeframe / exchange from DatasetSpec should be passed
        into the parquet adapter when absent from the file.
    source_config :
        Optional configuration for the low-level parquet data source.
    """

    validate_against_dataset_schema: bool = True
    pass_dataset_metadata: bool = True
    source_config: Optional[ParquetReadConfig] = None


# ============================================================================
# RESULT MODEL
# ============================================================================


@dataclass(frozen=True)
class ParquetLoaderResult:
    """
    Result returned by the parquet dataset loader.
    """

    dataframe: pd.DataFrame
    dataset_name: str
    source_path: str
    row_count: int
    column_count: int
    source_result: dict[str, Any]
    validation_report: Optional[dict[str, Any]] = None
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "source_path": self.source_path,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "source_result": dict(self.source_result),
            **filter_none_values({"validation_report": self.validation_report}),
            "metadata": dict(self.metadata),
        }


# ============================================================================
# LOADER
# ============================================================================


class ParquetLoader:
    """
    High-level parquet loader aware of dataset registry metadata and schemas.

    Typical usage
    -------------
    >>> loader = ParquetLoader()
    >>> result = loader.load(
    ...     "data/processed/btc_1h_ohlcv.parquet",
    ...     dataset_name="btc_1h_ohlcv_processed",
    ... )
    >>> df = result.dataframe
    """

    def __init__(
        self,
        *,
        registry: Optional[DatasetRegistry] = None,
        config: Optional[ParquetLoaderConfig] = None,
        source: Optional[ParquetDataSource] = None,
    ) -> None:
        self.registry = registry or DEFAULT_REGISTRY
        self.config = config or ParquetLoaderConfig()
        self.source = source or ParquetDataSource(config=self.config.source_config)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def get_dataset_spec(self, dataset_name: str) -> DatasetSpec:
        """
        Return a registered DatasetSpec.
        """
        try:
            return self.registry.get(dataset_name)
        except Exception as exc:
            raise LoaderError(
                "Unknown dataset requested from Parquet loader.",
                dataset_name=dataset_name,
            ) from exc

    def _resolve_dataset_metadata(
        self,
        dataset_spec: DatasetSpec,
        *,
        symbol: Optional[str],
        timeframe: Optional[str],
        exchange: Optional[str],
    ) -> dict[str, Optional[str]]:
        if not self.config.pass_dataset_metadata:
            return {
                "symbol": symbol,
                "timeframe": timeframe,
                "exchange": exchange,
            }

        return {
            "symbol": symbol if symbol is not None else dataset_spec.symbol,
            "timeframe": timeframe if timeframe is not None else dataset_spec.timeframe,
            "exchange": exchange if exchange is not None else dataset_spec.exchange,
        }

    def _validate_loaded_dataframe(
        self,
        df: pd.DataFrame,
        dataset_spec: DatasetSpec,
        *,
        enabled: bool,
    ) -> Optional[DataFrameValidationReport]:
        if not enabled:
            return None

        return validate_dataframe(
            data=df,
            schema=dataset_spec.schema,
            raise_on_error=True,
        )

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def load(
        self,
        path: str | Path,
        *,
        dataset_name: str,
        symbol: Optional[str] = None,
        timeframe: Optional[str] = None,
        exchange: Optional[str] = None,
        column_aliases: Optional[Mapping[str, str]] = None,
        validate: Optional[bool] = None,
        pandas_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> ParquetLoaderResult:
        """
        Load a parquet file into a dataframe associated with a registered dataset.

        Parameters
        ----------
        path :
            Parquet source path.
        dataset_name :
            Name of the registered dataset in the dataset registry.
        symbol / timeframe / exchange :
            Optional overrides for dataset metadata injection.
        column_aliases :
            Optional one-off column aliases for the underlying adapter.
        validate :
            Optional override for schema validation against the dataset schema.
        pandas_kwargs :
            Optional kwargs forwarded to pandas.read_parquet via the adapter.
        """
        if not str(dataset_name).strip():
            raise ValidationError("ParquetLoader.load requires a non-empty dataset_name.")

        dataset_spec = self.get_dataset_spec(dataset_name)
        resolved_metadata = self._resolve_dataset_metadata(
            dataset_spec,
            symbol=symbol,
            timeframe=timeframe,
            exchange=exchange,
        )

        try:
            source_result: ParquetLoadResult = self.source.load(
                path=path,
                symbol=resolved_metadata["symbol"],
                timeframe=resolved_metadata["timeframe"],
                exchange=resolved_metadata["exchange"],
                column_aliases=column_aliases,
                validate=False,
                pandas_kwargs=pandas_kwargs,
            )
        except Exception as exc:
            raise LoaderError(
                "Parquet source loading failed.",
                dataset_name=dataset_spec.name,
                source_path=str(path),
                error_type=type(exc).__name__,
                error_message=str(exc),
            ) from exc

        validation_enabled = (
            self.config.validate_against_dataset_schema
            if validate is None
            else bool(validate)
        )

        try:
            validation_report = self._validate_loaded_dataframe(
                source_result.dataframe,
                dataset_spec,
                enabled=validation_enabled,
            )
        except Exception as exc:
            raise LoaderError(
                "Parquet dataset validation failed.",
                dataset_name=dataset_spec.name,
                source_path=str(path),
                schema_name=dataset_spec.schema_name,
                error_type=type(exc).__name__,
                error_message=str(exc),
            ) from exc

        return ParquetLoaderResult(
            dataframe=source_result.dataframe,
            dataset_name=dataset_spec.name,
            source_path=source_result.source_path,
            row_count=source_result.row_count,
            column_count=source_result.column_count,
            source_result=source_result.to_dict(),
            validation_report=validation_report.to_dict() if validation_report is not None else None,
            metadata={
                "schema_name": dataset_spec.schema_name,
                "stage": dataset_spec.stage,
                "symbol": resolved_metadata["symbol"],
                "timeframe": resolved_metadata["timeframe"],
                "exchange": resolved_metadata["exchange"],
            },
        )

    def load_dataframe(
        self,
        path: str | Path,
        *,
        dataset_name: str,
        symbol: Optional[str] = None,
        timeframe: Optional[str] = None,
        exchange: Optional[str] = None,
        column_aliases: Optional[Mapping[str, str]] = None,
        validate: Optional[bool] = None,
        pandas_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> pd.DataFrame:
        """
        Convenience wrapper returning only the dataframe.
        """
        return self.load(
            path=path,
            dataset_name=dataset_name,
            symbol=symbol,
            timeframe=timeframe,
            exchange=exchange,
            column_aliases=column_aliases,
            validate=validate,
            pandas_kwargs=pandas_kwargs,
        ).dataframe


# ============================================================================
# MODULE-LEVEL CONVENIENCE FUNCTIONS
# ============================================================================


def load_parquet_dataset(
    path: str | Path,
    *,
    dataset_name: str,
    registry: Optional[DatasetRegistry] = None,
    config: Optional[ParquetLoaderConfig] = None,
    symbol: Optional[str] = None,
    timeframe: Optional[str] = None,
    exchange: Optional[str] = None,
    column_aliases: Optional[Mapping[str, str]] = None,
    validate: Optional[bool] = None,
    pandas_kwargs: Optional[Mapping[str, Any]] = None,
) -> pd.DataFrame:
    """
    Load a registered dataset from parquet and return the dataframe.
    """
    loader = ParquetLoader(registry=registry, config=config)
    return loader.load_dataframe(
        path=path,
        dataset_name=dataset_name,
        symbol=symbol,
        timeframe=timeframe,
        exchange=exchange,
        column_aliases=column_aliases,
        validate=validate,
        pandas_kwargs=pandas_kwargs,
    )


__all__ = [
    "ParquetLoaderConfig",
    "ParquetLoaderResult",
    "ParquetLoader",
    "load_parquet_dataset",
]