
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from btc_quant_institutional.adapters.storage.local_fs import LocalFileSystem, get_local_fs
from btc_quant_institutional.core.exceptions import StorageError, ValidationError
from btc_quant_institutional.core.types import MetadataDict
from btc_quant_institutional.core.utils import filter_none_values


# ============================================================================
# CONFIG
# ============================================================================


@dataclass(frozen=True)
class JsonStoreConfig:
    """
    Configuration for JSON storage operations.

    Parameters
    ----------
    indent :
        JSON indentation level.
    sort_keys :
        Whether keys should be sorted during serialization.
    ensure_ascii :
        Whether to force ASCII escaping.
    encoding :
        Text encoding used for JSON files.
    atomic_writes :
        Whether writes should use the local filesystem atomic write path.
    validate_extension :
        Whether write/read paths should be constrained to `.json`.
    """

    indent: int = 2
    sort_keys: bool = True
    ensure_ascii: bool = False
    encoding: str = "utf-8"
    atomic_writes: bool = True
    validate_extension: bool = True

    def __post_init__(self) -> None:
        if self.indent < 0:
            raise ValidationError(
                "JsonStoreConfig.indent must be >= 0.",
                indent=self.indent,
            )
        if not str(self.encoding).strip():
            raise ValidationError("JsonStoreConfig.encoding must be non-empty.")


# ============================================================================
# RESULT MODELS
# ============================================================================


@dataclass(frozen=True)
class JsonWriteResult:
    """
    Result of a JSON write operation.
    """

    path: str
    payload_type: str
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "payload_type": self.payload_type,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class JsonReadResult:
    """
    Result of a JSON read operation.
    """

    path: str
    payload: Any
    payload_type: str
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "payload_type": self.payload_type,
            "metadata": dict(self.metadata),
        }


# ============================================================================
# STORE
# ============================================================================


class JsonStore:
    """
    Local JSON storage adapter.

    Typical usage
    -------------
    >>> store = JsonStore()
    >>> store.write({"hello": "world"}, "reports/example.json")
    >>> payload = store.read_payload("reports/example.json")
    """

    def __init__(
        self,
        *,
        fs: Optional[LocalFileSystem] = None,
        config: Optional[JsonStoreConfig] = None,
    ) -> None:
        self.fs = fs or get_local_fs()
        self.config = config or JsonStoreConfig()

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def resolve_path(self, path: str | Path) -> Path:
        return self.fs.resolve_path(path)

    def _validate_json_path(self, path: Path) -> None:
        if self.config.validate_extension and path.suffix.lower() != ".json":
            raise StorageError(
                "JSON store path must use the .json extension.",
                path=str(path),
            )

    def _build_envelope(
        self,
        payload: Any,
        *,
        metadata: Optional[MetadataDict] = None,
    ) -> dict[str, Any]:
        return {
            "payload": payload,
            "metadata": dict(metadata or {}),
        }

    # ------------------------------------------------------------------
    # write
    # ------------------------------------------------------------------

    def write(
        self,
        payload: Any,
        path: str | Path,
        *,
        overwrite: bool = True,
        metadata: Optional[MetadataDict] = None,
        envelope: bool = False,
        indent: Optional[int] = None,
        sort_keys: Optional[bool] = None,
        ensure_ascii: Optional[bool] = None,
        encoding: Optional[str] = None,
        atomic: Optional[bool] = None,
    ) -> JsonWriteResult:
        """
        Serialize and write a JSON payload.

        Parameters
        ----------
        payload :
            Any JSON-serializable payload.
        path :
            Destination path.
        overwrite :
            Whether an existing file may be replaced.
        metadata :
            Optional metadata, stored only when envelope=True.
        envelope :
            Whether to wrap the payload in {"payload": ..., "metadata": ...}.
        """
        destination = self.resolve_path(path)
        self._validate_json_path(destination)

        if destination.exists() and not overwrite:
            raise StorageError(
                "Destination JSON file already exists and overwrite is disabled.",
                path=str(destination),
            )

        effective_payload = self._build_envelope(payload, metadata=metadata) if envelope else payload

        self.fs.write_json(
            path=destination,
            payload=effective_payload,
            indent=self.config.indent if indent is None else indent,
            sort_keys=self.config.sort_keys if sort_keys is None else sort_keys,
            encoding=self.config.encoding if encoding is None else encoding,
            atomic=self.config.atomic_writes if atomic is None else bool(atomic),
        )

        return JsonWriteResult(
            path=str(destination),
            payload_type=type(payload).__name__,
            metadata={
                "envelope": envelope,
                **filter_none_values({"user_metadata": metadata}),
            },
        )

    # ------------------------------------------------------------------
    # read
    # ------------------------------------------------------------------

    def read(
        self,
        path: str | Path,
        *,
        expect_envelope: bool = False,
        encoding: Optional[str] = None,
    ) -> JsonReadResult:
        """
        Read a JSON file.

        Parameters
        ----------
        expect_envelope :
            If True, the JSON object must contain "payload" and "metadata" keys.
        """
        source = self.resolve_path(path)
        self._validate_json_path(source)

        payload = self.fs.read_json(
            source,
            encoding=self.config.encoding if encoding is None else encoding,
        )

        metadata: MetadataDict = {}

        if expect_envelope:
            if not isinstance(payload, dict):
                raise StorageError(
                    "Expected JSON envelope object but found another payload type.",
                    path=str(source),
                    payload_type=type(payload).__name__,
                )
            if "payload" not in payload or "metadata" not in payload:
                raise StorageError(
                    "JSON envelope must contain 'payload' and 'metadata' keys.",
                    path=str(source),
                    keys=sorted(payload.keys()),
                )
            metadata = {"envelope_metadata": payload.get("metadata", {})}
            payload_type = type(payload.get("payload")).__name__
        else:
            payload_type = type(payload).__name__

        return JsonReadResult(
            path=str(source),
            payload=payload,
            payload_type=payload_type,
            metadata=metadata,
        )

    def read_payload(
        self,
        path: str | Path,
        *,
        unwrap_envelope: bool = False,
        encoding: Optional[str] = None,
    ) -> Any:
        """
        Convenience wrapper returning only the payload.

        When unwrap_envelope=True, the returned value is the inner "payload".
        """
        result = self.read(
            path=path,
            expect_envelope=unwrap_envelope,
            encoding=encoding,
        )

        if unwrap_envelope:
            return result.payload["payload"]
        return result.payload

    def read_metadata(
        self,
        path: str | Path,
        *,
        encoding: Optional[str] = None,
    ) -> MetadataDict:
        """
        Read envelope metadata from a JSON file.

        Raises
        ------
        StorageError
            If the file is not a valid envelope.
        """
        result = self.read(
            path=path,
            expect_envelope=True,
            encoding=encoding,
        )
        envelope = result.payload
        metadata = envelope.get("metadata", {})
        if not isinstance(metadata, dict):
            raise StorageError(
                "Envelope metadata must be a JSON object.",
                path=result.path,
                metadata_type=type(metadata).__name__,
            )
        return metadata

    # ------------------------------------------------------------------
    # mutation helpers
    # ------------------------------------------------------------------

    def delete(
        self,
        path: str | Path,
        *,
        missing_ok: bool = True,
    ) -> None:
        """
        Delete a JSON file.
        """
        target = self.resolve_path(path)
        self._validate_json_path(target)
        self.fs.delete_file(target, missing_ok=missing_ok)

    def exists(self, path: str | Path) -> bool:
        """
        Return whether a JSON file exists.
        """
        target = self.resolve_path(path)
        return self.fs.exists(target)


# ============================================================================
# MODULE-LEVEL CONVENIENCE
# ============================================================================

DEFAULT_JSON_STORE = JsonStore()


def get_json_store(
    *,
    fs: Optional[LocalFileSystem] = None,
    config: Optional[JsonStoreConfig] = None,
) -> JsonStore:
    """
    Return a JSON store instance.
    """
    if fs is None and config is None:
        return DEFAULT_JSON_STORE
    return JsonStore(fs=fs, config=config)


__all__ = [
    "JsonStoreConfig",
    "JsonWriteResult",
    "JsonReadResult",
    "JsonStore",
    "DEFAULT_JSON_STORE",
    "get_json_store",
]