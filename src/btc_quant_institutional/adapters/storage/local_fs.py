
from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from btc_quant_institutional.core.exceptions import StorageError, ValidationError
from btc_quant_institutional.core.paths import PROJECT_ROOT
from btc_quant_institutional.core.types import MetadataDict
from btc_quant_institutional.core.utils import filter_none_values


# ============================================================================
# CONFIG
# ============================================================================


@dataclass(frozen=True)
class LocalFileSystemConfig:
    """
    Configuration for local filesystem operations.

    Parameters
    ----------
    root :
        Root directory used to resolve relative paths.
    auto_create_directories :
        Whether parent directories should be created automatically for writes.
    json_indent :
        Default JSON indentation.
    json_sort_keys :
        Whether JSON keys should be sorted on write.
    encoding :
        Default text encoding.
    """

    root: Path = PROJECT_ROOT
    auto_create_directories: bool = True
    json_indent: int = 2
    json_sort_keys: bool = True
    encoding: str = "utf-8"

    def __post_init__(self) -> None:
        root_path = Path(self.root)
        if not str(self.encoding).strip():
            raise ValidationError("LocalFileSystemConfig.encoding must be non-empty.")
        object.__setattr__(self, "root", root_path)


# ============================================================================
# RESULT MODELS
# ============================================================================


@dataclass(frozen=True)
class FileInfo:
    """
    Lightweight file metadata container.
    """

    path: str
    exists: bool
    is_file: bool
    is_dir: bool
    size_bytes: Optional[int] = None
    suffix: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "exists": self.exists,
            "is_file": self.is_file,
            "is_dir": self.is_dir,
            **filter_none_values(
                {
                    "size_bytes": self.size_bytes,
                    "suffix": self.suffix,
                }
            ),
            "metadata": dict(self.metadata),
        }


# ============================================================================
# LOCAL FILESYSTEM ADAPTER
# ============================================================================


class LocalFileSystem:
    """
    Local filesystem adapter rooted at a configurable base directory.

    Notes
    -----
    - Relative paths are resolved relative to ``config.root``.
    - Absolute paths are preserved as-is.
    - Write operations can auto-create parent directories.
    """

    def __init__(self, config: Optional[LocalFileSystemConfig] = None) -> None:
        self.config = config or LocalFileSystemConfig()

    # ---------------------------------------------------------------------
    # path helpers
    # ---------------------------------------------------------------------

    @property
    def root(self) -> Path:
        return self.config.root

    def resolve_path(self, path: str | Path) -> Path:
        """
        Resolve a path relative to the configured root unless already absolute.
        """
        candidate = Path(path)
        if candidate.is_absolute():
            return candidate
        return (self.root / candidate).resolve()

    def relativize_path(self, path: str | Path) -> Path:
        """
        Return a path relative to the configured root when possible.
        """
        resolved = self.resolve_path(path)
        try:
            return resolved.relative_to(self.root.resolve())
        except ValueError:
            return resolved

    def exists(self, path: str | Path) -> bool:
        return self.resolve_path(path).exists()

    def is_file(self, path: str | Path) -> bool:
        return self.resolve_path(path).is_file()

    def is_dir(self, path: str | Path) -> bool:
        return self.resolve_path(path).is_dir()

    def get_info(self, path: str | Path) -> FileInfo:
        """
        Return lightweight metadata for a path.
        """
        resolved = self.resolve_path(path)
        exists = resolved.exists()
        is_file = resolved.is_file()
        is_dir = resolved.is_dir()

        size_bytes: Optional[int] = None
        if exists and is_file:
            try:
                size_bytes = int(resolved.stat().st_size)
            except OSError as exc:
                raise StorageError(
                    "Failed to stat file.",
                    path=str(resolved),
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                ) from exc

        return FileInfo(
            path=str(resolved),
            exists=exists,
            is_file=is_file,
            is_dir=is_dir,
            size_bytes=size_bytes,
            suffix=resolved.suffix or None,
        )

    # ---------------------------------------------------------------------
    # directory helpers
    # ---------------------------------------------------------------------

    def ensure_dir(self, path: str | Path) -> Path:
        """
        Ensure a directory exists and return its resolved path.
        """
        resolved = self.resolve_path(path)
        try:
            resolved.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StorageError(
                "Failed to create directory.",
                path=str(resolved),
                error_type=type(exc).__name__,
                error_message=str(exc),
            ) from exc
        return resolved

    def list_paths(
        self,
        path: str | Path,
        *,
        recursive: bool = False,
        files_only: bool = False,
        dirs_only: bool = False,
        suffix: Optional[str] = None,
        sort: bool = True,
    ) -> list[Path]:
        """
        List directory contents with basic filtering.
        """
        if files_only and dirs_only:
            raise ValidationError("files_only and dirs_only cannot both be True.")

        directory = self.resolve_path(path)
        if not directory.exists():
            raise StorageError(
                "Directory does not exist.",
                path=str(directory),
            )
        if not directory.is_dir():
            raise StorageError(
                "Path is not a directory.",
                path=str(directory),
            )

        iterator = directory.rglob("*") if recursive else directory.iterdir()
        items = [item for item in iterator]

        if files_only:
            items = [item for item in items if item.is_file()]
        if dirs_only:
            items = [item for item in items if item.is_dir()]
        if suffix is not None:
            normalized_suffix = str(suffix).strip()
            items = [item for item in items if item.suffix == normalized_suffix]

        if sort:
            items = sorted(items)

        return items

    # ---------------------------------------------------------------------
    # read helpers
    # ---------------------------------------------------------------------

    def read_text(
        self,
        path: str | Path,
        *,
        encoding: Optional[str] = None,
    ) -> str:
        """
        Read a UTF-like text file.
        """
        resolved = self.resolve_path(path)
        if not resolved.exists():
            raise StorageError(
                "Text file does not exist.",
                path=str(resolved),
            )
        if not resolved.is_file():
            raise StorageError(
                "Path is not a file.",
                path=str(resolved),
            )

        try:
            return resolved.read_text(encoding=encoding or self.config.encoding)
        except OSError as exc:
            raise StorageError(
                "Failed to read text file.",
                path=str(resolved),
                error_type=type(exc).__name__,
                error_message=str(exc),
            ) from exc

    def read_bytes(self, path: str | Path) -> bytes:
        """
        Read a binary file.
        """
        resolved = self.resolve_path(path)
        if not resolved.exists():
            raise StorageError(
                "Binary file does not exist.",
                path=str(resolved),
            )
        if not resolved.is_file():
            raise StorageError(
                "Path is not a file.",
                path=str(resolved),
            )

        try:
            return resolved.read_bytes()
        except OSError as exc:
            raise StorageError(
                "Failed to read binary file.",
                path=str(resolved),
                error_type=type(exc).__name__,
                error_message=str(exc),
            ) from exc

    def read_json(
        self,
        path: str | Path,
        *,
        encoding: Optional[str] = None,
    ) -> Any:
        """
        Read a JSON file.
        """
        raw = self.read_text(path, encoding=encoding)
        resolved = self.resolve_path(path)
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise StorageError(
                "Failed to decode JSON file.",
                path=str(resolved),
                error_type=type(exc).__name__,
                error_message=str(exc),
                line=exc.lineno,
                column=exc.colno,
            ) from exc

    # ---------------------------------------------------------------------
    # write helpers
    # ---------------------------------------------------------------------

    def _prepare_parent_dir(self, path: Path) -> None:
        parent = path.parent
        if parent.exists():
            return

        if not self.config.auto_create_directories:
            raise StorageError(
                "Parent directory does not exist and auto creation is disabled.",
                path=str(path),
                parent=str(parent),
            )

        self.ensure_dir(parent)

    def write_text(
        self,
        path: str | Path,
        content: str,
        *,
        encoding: Optional[str] = None,
        atomic: bool = True,
    ) -> Path:
        """
        Write text to a file.

        When atomic=True, content is written to a temporary file in the same
        directory and then replaced.
        """
        if not isinstance(content, str):
            raise ValidationError(
                "write_text expects string content.",
                content_type=type(content).__name__,
            )

        resolved = self.resolve_path(path)
        self._prepare_parent_dir(resolved)
        effective_encoding = encoding or self.config.encoding

        if atomic:
            return self._atomic_write_text(resolved, content, encoding=effective_encoding)

        try:
            resolved.write_text(content, encoding=effective_encoding)
        except OSError as exc:
            raise StorageError(
                "Failed to write text file.",
                path=str(resolved),
                error_type=type(exc).__name__,
                error_message=str(exc),
            ) from exc
        return resolved

    def _atomic_write_text(
        self,
        path: Path,
        content: str,
        *,
        encoding: str,
    ) -> Path:
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
        tmp_path = Path(tmp_name)
        try:
            with open(fd, "w", encoding=encoding) as handle:
                handle.write(content)
            tmp_path.replace(path)
        except OSError as exc:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            raise StorageError(
                "Failed to perform atomic text write.",
                path=str(path),
                temp_path=str(tmp_path),
                error_type=type(exc).__name__,
                error_message=str(exc),
            ) from exc
        return path

    def write_bytes(
        self,
        path: str | Path,
        content: bytes,
        *,
        atomic: bool = True,
    ) -> Path:
        """
        Write binary content to a file.
        """
        if not isinstance(content, (bytes, bytearray)):
            raise ValidationError(
                "write_bytes expects bytes-like content.",
                content_type=type(content).__name__,
            )

        resolved = self.resolve_path(path)
        self._prepare_parent_dir(resolved)
        payload = bytes(content)

        if atomic:
            return self._atomic_write_bytes(resolved, payload)

        try:
            resolved.write_bytes(payload)
        except OSError as exc:
            raise StorageError(
                "Failed to write binary file.",
                path=str(resolved),
                error_type=type(exc).__name__,
                error_message=str(exc),
            ) from exc
        return resolved

    def _atomic_write_bytes(self, path: Path, content: bytes) -> Path:
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
        tmp_path = Path(tmp_name)
        try:
            with open(fd, "wb") as handle:
                handle.write(content)
            tmp_path.replace(path)
        except OSError as exc:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            raise StorageError(
                "Failed to perform atomic binary write.",
                path=str(path),
                temp_path=str(tmp_path),
                error_type=type(exc).__name__,
                error_message=str(exc),
            ) from exc
        return path

    def write_json(
        self,
        path: str | Path,
        payload: Any,
        *,
        indent: Optional[int] = None,
        sort_keys: Optional[bool] = None,
        encoding: Optional[str] = None,
        atomic: bool = True,
    ) -> Path:
        """
        Serialize and write JSON to disk.
        """
        try:
            serialized = json.dumps(
                payload,
                indent=self.config.json_indent if indent is None else indent,
                sort_keys=self.config.json_sort_keys if sort_keys is None else sort_keys,
                ensure_ascii=False,
            )
        except (TypeError, ValueError) as exc:
            raise StorageError(
                "Failed to serialize JSON payload.",
                error_type=type(exc).__name__,
                error_message=str(exc),
            ) from exc

        return self.write_text(
            path=path,
            content=serialized,
            encoding=encoding,
            atomic=atomic,
        )

    # ---------------------------------------------------------------------
    # mutation helpers
    # ---------------------------------------------------------------------

    def delete_file(self, path: str | Path, *, missing_ok: bool = True) -> None:
        """
        Delete a file.
        """
        resolved = self.resolve_path(path)
        if not resolved.exists():
            if missing_ok:
                return
            raise StorageError(
                "File does not exist.",
                path=str(resolved),
            )
        if not resolved.is_file():
            raise StorageError(
                "Path is not a file.",
                path=str(resolved),
            )

        try:
            resolved.unlink()
        except OSError as exc:
            raise StorageError(
                "Failed to delete file.",
                path=str(resolved),
                error_type=type(exc).__name__,
                error_message=str(exc),
            ) from exc

    def delete_dir(
        self,
        path: str | Path,
        *,
        recursive: bool = False,
        missing_ok: bool = True,
    ) -> None:
        """
        Delete a directory.

        When recursive=False, the directory must be empty.
        """
        resolved = self.resolve_path(path)
        if not resolved.exists():
            if missing_ok:
                return
            raise StorageError(
                "Directory does not exist.",
                path=str(resolved),
            )
        if not resolved.is_dir():
            raise StorageError(
                "Path is not a directory.",
                path=str(resolved),
            )

        try:
            if recursive:
                shutil.rmtree(resolved)
            else:
                resolved.rmdir()
        except OSError as exc:
            raise StorageError(
                "Failed to delete directory.",
                path=str(resolved),
                recursive=recursive,
                error_type=type(exc).__name__,
                error_message=str(exc),
            ) from exc

    def copy_file(
        self,
        source: str | Path,
        destination: str | Path,
        *,
        overwrite: bool = True,
    ) -> Path:
        """
        Copy a file from source to destination.
        """
        src = self.resolve_path(source)
        dst = self.resolve_path(destination)

        if not src.exists():
            raise StorageError(
                "Source file does not exist.",
                source_path=str(src),
            )
        if not src.is_file():
            raise StorageError(
                "Source path is not a file.",
                source_path=str(src),
            )
        if dst.exists() and not overwrite:
            raise StorageError(
                "Destination already exists and overwrite is disabled.",
                destination_path=str(dst),
            )

        self._prepare_parent_dir(dst)

        try:
            shutil.copy2(src, dst)
        except OSError as exc:
            raise StorageError(
                "Failed to copy file.",
                source_path=str(src),
                destination_path=str(dst),
                error_type=type(exc).__name__,
                error_message=str(exc),
            ) from exc

        return dst

    def move_file(
        self,
        source: str | Path,
        destination: str | Path,
        *,
        overwrite: bool = True,
    ) -> Path:
        """
        Move a file from source to destination.
        """
        src = self.resolve_path(source)
        dst = self.resolve_path(destination)

        if not src.exists():
            raise StorageError(
                "Source file does not exist.",
                source_path=str(src),
            )
        if not src.is_file():
            raise StorageError(
                "Source path is not a file.",
                source_path=str(src),
            )
        if dst.exists() and not overwrite:
            raise StorageError(
                "Destination already exists and overwrite is disabled.",
                destination_path=str(dst),
            )

        self._prepare_parent_dir(dst)

        try:
            moved = shutil.move(str(src), str(dst))
        except OSError as exc:
            raise StorageError(
                "Failed to move file.",
                source_path=str(src),
                destination_path=str(dst),
                error_type=type(exc).__name__,
                error_message=str(exc),
            ) from exc

        return Path(moved)

    # ---------------------------------------------------------------------
    # utility helpers
    # ---------------------------------------------------------------------

    def touch(self, path: str | Path, *, exist_ok: bool = True) -> Path:
        """
        Create an empty file or update its modification time.
        """
        resolved = self.resolve_path(path)
        self._prepare_parent_dir(resolved)
        try:
            resolved.touch(exist_ok=exist_ok)
        except OSError as exc:
            raise StorageError(
                "Failed to touch file.",
                path=str(resolved),
                error_type=type(exc).__name__,
                error_message=str(exc),
            ) from exc
        return resolved

    def glob(
        self,
        pattern: str,
        *,
        relative_to_root: bool = True,
        sort: bool = True,
    ) -> list[Path]:
        """
        Glob files relative to the configured root by default.
        """
        base = self.root if relative_to_root else Path(".")
        items = list(base.glob(pattern))
        if sort:
            items = sorted(items)
        return items

    def ensure_dirs(self, paths: Iterable[str | Path]) -> list[Path]:
        """
        Ensure multiple directories exist.
        """
        return [self.ensure_dir(path) for path in paths]


# ============================================================================
# MODULE-LEVEL DEFAULT ADAPTER
# ============================================================================

DEFAULT_LOCAL_FS = LocalFileSystem()


def get_local_fs(config: Optional[LocalFileSystemConfig] = None) -> LocalFileSystem:
    """
    Return a LocalFileSystem instance.
    """
    return DEFAULT_LOCAL_FS if config is None else LocalFileSystem(config=config)


__all__ = [
    "LocalFileSystemConfig",
    "FileInfo",
    "LocalFileSystem",
    "DEFAULT_LOCAL_FS",
    "get_local_fs",
]