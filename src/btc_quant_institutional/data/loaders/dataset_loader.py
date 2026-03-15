
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

import pandas as pd

from btc_quant_institutional.core.exceptions import LoaderError, ValidationError
from btc_quant_institutional.core.types import MetadataDict
from btc_quant_institutional.core.utils import filter_none_values
from btc_quant_institutional.data.loaders.csv_loader import (
    CSVLoader,
    CSVLoaderConfig,
    CSVLoaderResult,
)
from btc_quant_institutional.data.loaders.parquet_loader import (
    ParquetLoader,
    ParquetLoaderConfig,
    ParquetLoaderResult,
)
from btc_quant_institutional.data.registry import (
    DEFAULT_REGISTRY,
    DatasetRegistry,
    DatasetSpec,
)


# ============================================================================
# SUPPORTED FORMATS
# ============================================================================

SOURCE_FORMAT_CSV = "csv"
SOURCE_FORMAT_PARQUET = "parquet"

SUPPORTED_SOURCE_FORMATS = {
    SOURCE_FORMAT_CSV,
    SOURCE_FORMAT_PARQUET,
}


# ============================================================================
# CONFIG
# ============================================================================


@dataclass(frozen=True)
class DatasetLoaderConfig:
    """
    Configuration for unified dataset loading.

    Parameters
    ----------
    infer_format_from_suffix :
        Whether the source format should be inferred from the file suffix when
        not explicitly provided.
    default_format :
        Optional fallback format used when inference is disabled or impossible.
    csv_loader_config :
        Optional config for the delegated CSV loader.
    parquet_loader_config :
        Optional config for the delegated Parquet loader.
    """

    infer_format_from_suffix: bool = True
    default_format: Optional[str] = None
    csv_loader_config: Optional[CSVLoaderConfig] = None
    parquet_loader_config: Optional[ParquetLoaderConfig] = None

    def __post_init__(self) -> None:
        if self.default_format is None:
            return

        normalized = str(self.default_format).strip().lower()
        if normalized not in SUPPORTED_SOURCE_FORMATS:
            raise ValidationError(
                "DatasetLoaderConfig.default_format is invalid.",
                default_format=self.default_format,
                supported_formats=sorted(SUPPORTED_SOURCE_FORMATS),
            )
        object.__setattr__(self, "default_format", normalized)


# ============================================================================
# RESULT MODEL
# ============================================================================


@dataclass(frozen=True)
class DatasetLoadResult:
    """
    Unified dataset-load result returned by DatasetLoader.
    """

    dataframe: pd.DataFrame
    dataset_name: str
    source_path: str
    source_format: str
    row_count: int
    column_count: int
    delegated_result: dict[str, Any]
    metadata: MetadataDict = field(default_factory=dict)
    validation_report: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "source_path": self.source_path,
            "source_format": self.source_format,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "delegated_result": dict(self.delegated_result),
            **filter_none_values({"validation_report": self.validation_report}),
            "metadata": dict(self.metadata),
        }


# ============================================================================
# LOADER
# ============================================================================


class DatasetLoader:
    """
    Unified dataset loader delegating to CSV or Parquet loaders.

    Typical usage
    -------------
    >>> loader = DatasetLoader()
    >>> result = loader.load(
    ...     "data/raw/btc_1h.csv",
    ...     dataset_name="btc_1h_ohlcv_raw",
    ... )
    >>> df = result.dataframe
    """

    def __init__(
        self,
        *,
        registry: Optional[DatasetRegistry] = None,
        config: Optional[DatasetLoaderConfig] = None,
        csv_loader: Optional[CSVLoader] = None,
        parquet_loader: Optional[ParquetLoader] = None,
    ) -> None:
        self.registry = registry or DEFAULT_REGISTRY
        self.config = config or DatasetLoaderConfig()
        self.csv_loader = csv_loader or CSVLoader(
            registry=self.registry,
            config=self.config.csv_loader_config,
        )
        self.parquet_loader = parquet_loader or ParquetLoader(
            registry=self.registry,
            config=self.config.parquet_loader_config,
        )

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def get_dataset_spec(self, dataset_name: str) -> DatasetSpec:
        """
        Return a registered dataset spec.
        """
        try:
            return self.registry.get(dataset_name)
        except Exception as exc:
            raise LoaderError(
                "Unknown dataset requested from DatasetLoader.",
                dataset_name=dataset_name,
            ) from exc

    def infer_source_format(self, path: str | Path) -> str:
        """
        Infer the dataset source format from a file suffix.
        """
        suffix = Path(path).suffix.lower()

        if suffix == ".csv":
            return SOURCE_FORMAT_CSV
        if suffix == ".parquet":
            return SOURCE_FORMAT_PARQUET

        raise LoaderError(
            "Unable to infer dataset source format from file suffix.",
            source_path=str(path),
            suffix=suffix,
            supported_formats=sorted(SUPPORTED_SOURCE_FORMATS),
        )

    def resolve_source_format(
        self,
        path: str | Path,
        *,
        source_format: Optional[str],
    ) -> str:
        """
        Resolve the effective source format.
        """
        if source_format is not None:
            normalized = str(source_format).strip().lower()
            if normalized not in SUPPORTED_SOURCE_FORMATS:
                raise LoaderError(
                    "Unsupported dataset source format.",
                    source_format=source_format,
                    supported_formats=sorted(SUPPORTED_SOURCE_FORMATS),
                )
            return normalized

        if self.config.infer_format_from_suffix:
            return self.infer_source_format(path)

        if self.config.default_format is not None:
            return self.config.default_format

        raise LoaderError(
            "Dataset source format could not be resolved.",
            source_path=str(path),
            supported_formats=sorted(SUPPORTED_SOURCE_FORMATS),
        )

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def load(
        self,
        path: str | Path,
        *,
        dataset_name: str,
        source_format: Optional[str] = None,
        symbol: Optional[str] = None,
        timeframe: Optional[str] = None,
        exchange: Optional[str] = None,
        column_aliases: Optional[Mapping[str, str]] = None,
        validate: Optional[bool] = None,
        pandas_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> DatasetLoadResult:
        """
        Load a dataset from CSV or Parquet.

        Parameters
        ----------
        path :
            Source dataset path.
        dataset_name :
            Registered dataset name from the dataset registry.
        source_format :
            Optional explicit source format. Supported: "csv", "parquet".
        symbol / timeframe / exchange :
            Optional metadata overrides propagated to the delegated loader.
        column_aliases :
            Optional aliases passed to the delegated loader.
        validate :
            Optional schema-validation override passed to the delegated loader.
        pandas_kwargs :
            Optional pandas kwargs passed to the delegated loader.
        """
        if not str(dataset_name).strip():
            raise ValidationError("DatasetLoader.load requires a non-empty dataset_name.")

        dataset_spec = self.get_dataset_spec(dataset_name)
        effective_format = self.resolve_source_format(path, source_format=source_format)

        if effective_format == SOURCE_FORMAT_CSV:
            try:
                delegated: CSVLoaderResult = self.csv_loader.load(
                    path=path,
                    dataset_name=dataset_spec.name,
                    symbol=symbol,
                    timeframe=timeframe,
                    exchange=exchange,
                    column_aliases=column_aliases,
                    validate=validate,
                    pandas_kwargs=pandas_kwargs,
                )
            except Exception as exc:
                raise LoaderError(
                    "Unified dataset loading via CSV loader failed.",
                    dataset_name=dataset_spec.name,
                    source_path=str(path),
                    source_format=effective_format,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                ) from exc

            return DatasetLoadResult(
                dataframe=delegated.dataframe,
                dataset_name=delegated.dataset_name,
                source_path=delegated.source_path,
                source_format=effective_format,
                row_count=delegated.row_count,
                column_count=delegated.column_count,
                delegated_result=delegated.to_dict(),
                validation_report=delegated.validation_report,
                metadata={
                    **delegated.metadata,
                    "loader": "csv",
                },
            )

        if effective_format == SOURCE_FORMAT_PARQUET:
            try:
                delegated = self.parquet_loader.load(
                    path=path,
                    dataset_name=dataset_spec.name,
                    symbol=symbol,
                    timeframe=timeframe,
                    exchange=exchange,
                    column_aliases=column_aliases,
                    validate=validate,
                    pandas_kwargs=pandas_kwargs,
                )
            except Exception as exc:
                raise LoaderError(
                    "Unified dataset loading via Parquet loader failed.",
                    dataset_name=dataset_spec.name,
                    source_path=str(path),
                    source_format=effective_format,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                ) from exc

            return DatasetLoadResult(
                dataframe=delegated.dataframe,
                dataset_name=delegated.dataset_name,
                source_path=delegated.source_path,
                source_format=effective_format,
                row_count=delegated.row_count,
                column_count=delegated.column_count,
                delegated_result=delegated.to_dict(),
                validation_report=delegated.validation_report,
                metadata={
                    **delegated.metadata,
                    "loader": "parquet",
                },
            )

        raise LoaderError(
            "Unsupported source format reached internal dispatch.",
            source_format=effective_format,
        )

    def load_dataframe(
        self,
        path: str | Path,
        *,
        dataset_name: str,
        source_format: Optional[str] = None,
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
            source_format=source_format,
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


def load_dataset(
    path: str | Path,
    *,
    dataset_name: str,
    registry: Optional[DatasetRegistry] = None,
    config: Optional[DatasetLoaderConfig] = None,
    source_format: Optional[str] = None,
    symbol: Optional[str] = None,
    timeframe: Optional[str] = None,
    exchange: Optional[str] = None,
    column_aliases: Optional[Mapping[str, str]] = None,
    validate: Optional[bool] = None,
    pandas_kwargs: Optional[Mapping[str, Any]] = None,
) -> pd.DataFrame:
    """
    Load a registered dataset from CSV or Parquet and return the dataframe.
    """
    loader = DatasetLoader(registry=registry, config=config)
    return loader.load_dataframe(
        path=path,
        dataset_name=dataset_name,
        source_format=source_format,
        symbol=symbol,
        timeframe=timeframe,
        exchange=exchange,
        column_aliases=column_aliases,
        validate=validate,
        pandas_kwargs=pandas_kwargs,
    )


__all__ = [
    "SOURCE_FORMAT_CSV",
    "SOURCE_FORMAT_PARQUET",
    "SUPPORTED_SOURCE_FORMATS",
    "DatasetLoaderConfig",
    "DatasetLoadResult",
    "DatasetLoader",
    "load_dataset",
]