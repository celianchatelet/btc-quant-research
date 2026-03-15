
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from btc_quant_institutional.adapters.storage.local_fs import LocalFileSystem, get_local_fs
from btc_quant_institutional.core.exceptions import StorageError, ValidationError
from btc_quant_institutional.core.types import MetadataDict
from btc_quant_institutional.core.utils import filter_none_values, safe_copy_df
from btc_quant_institutional.data.registry import DatasetSpec
from btc_quant_institutional.data.validators import (
    DataFrameValidationReport,
    validate_dataframe,
)


# ============================================================================
# CONFIG
# ============================================================================


@dataclass(frozen=True)
class ParquetStoreConfig:
    """
    Configuration for parquet storage operations.

    Parameters
    ----------
    compression :
        Compression codec used by pandas.to_parquet.
    engine :
        Optional parquet engine.
    index :
        Whether dataframe index should be written.
    write_metadata_sidecar :
        Whether a JSON sidecar file should be written next to the parquet file.
    metadata_suffix :
        Sidecar file suffix.
    validate_before_write :
        Whether dataset validation should run before writing when a DatasetSpec
        is provided.
    read_validate :
        Whether validation should run automatically on reads when a DatasetSpec
        is provided.
    pandas_write_kwargs :
        Additional kwargs forwarded to pandas.DataFrame.to_parquet.
    pandas_read_kwargs :
        Additional kwargs forwarded to pandas.read_parquet.
    """

    compression: str = "snappy"
    engine: str | None = None
    index: bool = False
    write_metadata_sidecar: bool = True
    metadata_suffix: str = ".metadata.json"
    validate_before_write: bool = False
    read_validate: bool = False
    pandas_write_kwargs: dict[str, Any] = field(default_factory=dict)
    pandas_read_kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.compression).strip():
            raise ValidationError("ParquetStoreConfig.compression must be non-empty.")
        if not str(self.metadata_suffix).strip():
            raise ValidationError("ParquetStoreConfig.metadata_suffix must be non-empty.")


# ============================================================================
# RESULT MODELS
# ============================================================================


@dataclass(frozen=True)
class ParquetWriteResult:
    """
    Result of a parquet write operation.
    """

    path: str
    row_count: int
    column_count: int
    dataset_name: Optional[str] = None
    metadata_path: Optional[str] = None
    validation_report: Optional[dict[str, Any]] = None
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "row_count": self.row_count,
            "column_count": self.column_count,
            **filter_none_values(
                {
                    "dataset_name": self.dataset_name,
                    "metadata_path": self.metadata_path,
                    "validation_report": self.validation_report,
                }
            ),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ParquetReadResult:
    """
    Result of a parquet read operation.
    """

    dataframe: pd.DataFrame
    path: str
    row_count: int
    column_count: int
    dataset_name: Optional[str] = None
    metadata_path: Optional[str] = None
    loaded_metadata: Optional[dict[str, Any]] = None
    validation_report: Optional[dict[str, Any]] = None
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "row_count": self.row_count,
            "column_count": self.column_count,
            **filter_none_values(
                {
                    "dataset_name": self.dataset_name,
                    "metadata_path": self.metadata_path,
                    "loaded_metadata": self.loaded_metadata,
                    "validation_report": self.validation_report,
                }
            ),
            "metadata": dict(self.metadata),
        }


# ============================================================================
# STORE
# ============================================================================


class ParquetStore:
    """
    Local parquet storage adapter.

    Typical usage
    -------------
    >>> store = ParquetStore()
    >>> store.write(df, "data/processed/btc_1h.parquet")
    >>> df2 = store.read_dataframe("data/processed/btc_1h.parquet")
    """

    def __init__(
        self,
        *,
        fs: Optional[LocalFileSystem] = None,
        config: Optional[ParquetStoreConfig] = None,
    ) -> None:
        self.fs = fs or get_local_fs()
        self.config = config or ParquetStoreConfig()

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def resolve_path(self, path: str | Path) -> Path:
        return self.fs.resolve_path(path)

    def metadata_path_for(self, parquet_path: str | Path) -> Path:
        resolved = self.resolve_path(parquet_path)
        file_name = f"{resolved.name}{self.config.metadata_suffix}"
        return resolved.with_name(file_name)

    def _serialize_metadata_payload(
        self,
        *,
        parquet_path: Path,
        data: pd.DataFrame,
        dataset_spec: Optional[DatasetSpec],
        extra_metadata: Optional[MetadataDict],
        validation_report: Optional[DataFrameValidationReport],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "parquet_path": str(parquet_path),
            "row_count": int(len(data)),
            "column_count": int(len(data.columns)),
            "columns": [str(column) for column in data.columns],
            "dataset": dataset_spec.to_dict() if dataset_spec is not None else None,
            "validation_report": (
                validation_report.to_dict() if validation_report is not None else None
            ),
            "extra_metadata": dict(extra_metadata or {}),
        }
        return payload

    def _validate_if_requested(
        self,
        data: pd.DataFrame,
        dataset_spec: Optional[DatasetSpec],
        *,
        enabled: bool,
    ) -> Optional[DataFrameValidationReport]:
        if not enabled or dataset_spec is None:
            return None

        return validate_dataframe(
            data=data,
            schema=dataset_spec.schema,
            raise_on_error=True,
        )

    def _write_metadata_sidecar(
        self,
        parquet_path: Path,
        payload: dict[str, Any],
    ) -> Path:
        metadata_path = self.metadata_path_for(parquet_path)
        self.fs.write_json(metadata_path, payload, atomic=True)
        return metadata_path

    def _load_metadata_sidecar(self, parquet_path: str | Path) -> tuple[Optional[Path], Optional[dict[str, Any]]]:
        metadata_path = self.metadata_path_for(parquet_path)
        if not self.fs.exists(metadata_path):
            return None, None

        loaded = self.fs.read_json(metadata_path)
        if loaded is not None and not isinstance(loaded, dict):
            raise StorageError(
                "Parquet metadata sidecar must contain a JSON object.",
                path=str(metadata_path),
                loaded_type=type(loaded).__name__,
            )

        return metadata_path, loaded

    # ------------------------------------------------------------------
    # write
    # ------------------------------------------------------------------

    def write(
        self,
        data: pd.DataFrame,
        path: str | Path,
        *,
        dataset_spec: Optional[DatasetSpec] = None,
        overwrite: bool = True,
        metadata: Optional[MetadataDict] = None,
        write_sidecar: Optional[bool] = None,
        validate_before_write: Optional[bool] = None,
        pandas_kwargs: Optional[dict[str, Any]] = None,
    ) -> ParquetWriteResult:
        """
        Write a dataframe to parquet.

        Parameters
        ----------
        data :
            Dataframe to persist.
        path :
            Destination parquet path.
        dataset_spec :
            Optional dataset definition used for validation and sidecar metadata.
        overwrite :
            Whether an existing parquet file may be replaced.
        metadata :
            Optional extra metadata persisted in the sidecar.
        write_sidecar :
            Optional override for metadata sidecar writing.
        validate_before_write :
            Optional override for pre-write validation.
        pandas_kwargs :
            Optional kwargs forwarded to pandas.DataFrame.to_parquet.
        """
        if not isinstance(data, pd.DataFrame):
            raise ValidationError(
                "ParquetStore.write expects a pandas DataFrame.",
                data_type=type(data).__name__,
            )

        df = safe_copy_df(data)
        if df is None:
            raise ValidationError("ParquetStore.write received an invalid dataframe.")

        destination = self.resolve_path(path)

        if destination.exists() and not overwrite:
            raise StorageError(
                "Destination parquet file already exists and overwrite is disabled.",
                path=str(destination),
            )

        if destination.suffix.lower() != ".parquet":
            raise StorageError(
                "Destination path must use the .parquet extension.",
                path=str(destination),
            )

        validation_enabled = (
            self.config.validate_before_write
            if validate_before_write is None
            else bool(validate_before_write)
        )
        validation_report = self._validate_if_requested(
            df,
            dataset_spec,
            enabled=validation_enabled,
        )

        self.fs.ensure_dir(destination.parent)

        to_parquet_kwargs: dict[str, Any] = {
            "compression": self.config.compression,
            "index": self.config.index,
        }
        if self.config.engine is not None:
            to_parquet_kwargs["engine"] = self.config.engine
        to_parquet_kwargs.update(dict(self.config.pandas_write_kwargs))
        if pandas_kwargs:
            to_parquet_kwargs.update(dict(pandas_kwargs))

        try:
            df.to_parquet(destination, **to_parquet_kwargs)
        except Exception as exc:
            raise StorageError(
                "Failed to write parquet file.",
                path=str(destination),
                error_type=type(exc).__name__,
                error_message=str(exc),
            ) from exc

        should_write_sidecar = (
            self.config.write_metadata_sidecar
            if write_sidecar is None
            else bool(write_sidecar)
        )

        metadata_path: Optional[Path] = None
        if should_write_sidecar:
            payload = self._serialize_metadata_payload(
                parquet_path=destination,
                data=df,
                dataset_spec=dataset_spec,
                extra_metadata=metadata,
                validation_report=validation_report,
            )
            metadata_path = self._write_metadata_sidecar(destination, payload)

        return ParquetWriteResult(
            path=str(destination),
            row_count=int(len(df)),
            column_count=int(len(df.columns)),
            dataset_name=dataset_spec.name if dataset_spec is not None else None,
            metadata_path=str(metadata_path) if metadata_path is not None else None,
            validation_report=validation_report.to_dict() if validation_report is not None else None,
            metadata=dict(metadata or {}),
        )

    # ------------------------------------------------------------------
    # read
    # ------------------------------------------------------------------

    def read(
        self,
        path: str | Path,
        *,
        dataset_spec: Optional[DatasetSpec] = None,
        load_sidecar: bool = True,
        validate: Optional[bool] = None,
        pandas_kwargs: Optional[dict[str, Any]] = None,
    ) -> ParquetReadResult:
        """
        Read a parquet file and optionally validate it.
        """
        source = self.resolve_path(path)
        if not source.exists():
            raise StorageError(
                "Parquet file does not exist.",
                path=str(source),
            )
        if not source.is_file():
            raise StorageError(
                "Parquet path is not a file.",
                path=str(source),
            )

        read_kwargs: dict[str, Any] = {}
        if self.config.engine is not None:
            read_kwargs["engine"] = self.config.engine
        read_kwargs.update(dict(self.config.pandas_read_kwargs))
        if pandas_kwargs:
            read_kwargs.update(dict(pandas_kwargs))

        try:
            df = pd.read_parquet(source, **read_kwargs)
        except Exception as exc:
            raise StorageError(
                "Failed to read parquet file.",
                path=str(source),
                error_type=type(exc).__name__,
                error_message=str(exc),
            ) from exc

        if not isinstance(df, pd.DataFrame):
            raise StorageError(
                "pandas.read_parquet did not return a DataFrame.",
                path=str(source),
            )

        loaded_metadata_path: Optional[Path] = None
        loaded_metadata: Optional[dict[str, Any]] = None
        if load_sidecar:
            loaded_metadata_path, loaded_metadata = self._load_metadata_sidecar(source)

        validation_enabled = self.config.read_validate if validate is None else bool(validate)
        validation_report = self._validate_if_requested(
            df,
            dataset_spec,
            enabled=validation_enabled,
        )

        return ParquetReadResult(
            dataframe=df,
            path=str(source),
            row_count=int(len(df)),
            column_count=int(len(df.columns)),
            dataset_name=dataset_spec.name if dataset_spec is not None else None,
            metadata_path=str(loaded_metadata_path) if loaded_metadata_path is not None else None,
            loaded_metadata=loaded_metadata,
            validation_report=validation_report.to_dict() if validation_report is not None else None,
        )

    def read_dataframe(
        self,
        path: str | Path,
        *,
        dataset_spec: Optional[DatasetSpec] = None,
        load_sidecar: bool = True,
        validate: Optional[bool] = None,
        pandas_kwargs: Optional[dict[str, Any]] = None,
    ) -> pd.DataFrame:
        """
        Convenience wrapper returning only the dataframe.
        """
        return self.read(
            path=path,
            dataset_spec=dataset_spec,
            load_sidecar=load_sidecar,
            validate=validate,
            pandas_kwargs=pandas_kwargs,
        ).dataframe

    # ------------------------------------------------------------------
    # metadata helpers
    # ------------------------------------------------------------------

    def read_metadata(self, parquet_path: str | Path) -> Optional[dict[str, Any]]:
        """
        Read the metadata sidecar for a parquet file if it exists.
        """
        _, payload = self._load_metadata_sidecar(parquet_path)
        return payload

    def write_metadata(
        self,
        parquet_path: str | Path,
        payload: dict[str, Any],
    ) -> Path:
        """
        Write or overwrite the metadata sidecar for a parquet file.
        """
        if not isinstance(payload, dict):
            raise ValidationError(
                "ParquetStore.write_metadata expects a dict payload.",
                payload_type=type(payload).__name__,
            )

        resolved = self.resolve_path(parquet_path)
        return self._write_metadata_sidecar(resolved, payload)

    def delete(
        self,
        parquet_path: str | Path,
        *,
        delete_sidecar: bool = True,
        missing_ok: bool = True,
    ) -> None:
        """
        Delete a parquet file and optionally its metadata sidecar.
        """
        resolved = self.resolve_path(parquet_path)
        self.fs.delete_file(resolved, missing_ok=missing_ok)

        if delete_sidecar:
            metadata_path = self.metadata_path_for(resolved)
            self.fs.delete_file(metadata_path, missing_ok=True)


# ============================================================================
# MODULE-LEVEL CONVENIENCE
# ============================================================================

DEFAULT_PARQUET_STORE = ParquetStore()


def get_parquet_store(
    *,
    fs: Optional[LocalFileSystem] = None,
    config: Optional[ParquetStoreConfig] = None,
) -> ParquetStore:
    """
    Return a parquet store instance.
    """
    if fs is None and config is None:
        return DEFAULT_PARQUET_STORE
    return ParquetStore(fs=fs, config=config)


__all__ = [
    "ParquetStoreConfig",
    "ParquetWriteResult",
    "ParquetReadResult",
    "ParquetStore",
    "DEFAULT_PARQUET_STORE",
    "get_parquet_store",
]