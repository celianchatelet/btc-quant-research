
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from .exceptions import ValidationError


# ============================================================================
# BASIC NONE / EMPTY HELPERS
# ============================================================================


def is_none_or_empty(value: Any) -> bool:
    """
    Return True if a value is None or logically empty.

    Supported empty cases:
    - None
    - empty string
    - empty sequence / mapping / set
    - empty pandas Series / DataFrame
    """
    if value is None:
        return True

    if isinstance(value, str):
        return value.strip() == ""

    if isinstance(value, pd.Series | pd.DataFrame):
        return value.empty

    if isinstance(value, Mapping | Sequence | set):
        return len(value) == 0

    return False


def coalesce(*values: Any, default: Any = None) -> Any:
    """
    Return the first value that is not None, otherwise return default.
    """
    for value in values:
        if value is not None:
            return value
    return default


# ============================================================================
# DICT HELPERS
# ============================================================================


def deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """
    Recursively merge two dictionaries.

    Values from `override` take precedence over `base`.

    Notes
    -----
    - nested dicts are merged recursively
    - non-dict values are replaced
    - input dictionaries are not mutated
    """
    merged: dict[str, Any] = dict(base)

    for key, value in override.items():
        base_value = merged.get(key)

        if isinstance(base_value, dict) and isinstance(value, dict):
            merged[key] = deep_merge_dicts(base_value, value)
        else:
            merged[key] = value

    return merged


def flatten_dict(
    data: Mapping[str, Any],
    *,
    parent_key: str = "",
    sep: str = ".",
) -> dict[str, Any]:
    """
    Flatten a nested dictionary.

    Example
    -------
    {"a": {"b": 1}} -> {"a.b": 1}
    """
    items: dict[str, Any] = {}

    for key, value in data.items():
        new_key = f"{parent_key}{sep}{key}" if parent_key else str(key)

        if isinstance(value, Mapping):
            items.update(flatten_dict(value, parent_key=new_key, sep=sep))
        else:
            items[new_key] = value

    return items


def filter_none_values(data: Mapping[str, Any]) -> dict[str, Any]:
    """
    Return a new dict without keys whose value is None.
    """
    return {key: value for key, value in data.items() if value is not None}


# ============================================================================
# TIME / TIMESTAMP HELPERS
# ============================================================================


def to_timestamp(value: Any, *, utc: bool = True) -> pd.Timestamp:
    """
    Convert a value to pandas Timestamp.

    Raises
    ------
    ValidationError
        If conversion fails.
    """
    try:
        ts = pd.Timestamp(value)
        if utc:
            if ts.tzinfo is None:
                return ts.tz_localize("UTC")
            return ts.tz_convert("UTC")
        return ts
    except Exception as exc:
        raise ValidationError("Failed to convert value to timestamp.", value=value) from exc


def to_datetime(value: Any) -> datetime:
    """
    Convert a value to a Python datetime in UTC-naive form if possible.
    """
    ts = to_timestamp(value, utc=False)
    return ts.to_pydatetime()


def utc_now() -> pd.Timestamp:
    """
    Return current UTC timestamp as pandas Timestamp.
    """
    return pd.Timestamp.utcnow()


def ensure_monotonic_increasing_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a DataFrame sorted by index if the index is not monotonic increasing.

    This helper does not validate index uniqueness.
    """
    if df.index.is_monotonic_increasing:
        return df
    return df.sort_index()


# ============================================================================
# DATAFRAME VALIDATION HELPERS
# ============================================================================


def ensure_columns(df: pd.DataFrame, required_columns: Iterable[str]) -> None:
    """
    Validate that a DataFrame contains all required columns.

    Raises
    ------
    ValidationError
        If one or more required columns are missing.
    """
    required = list(required_columns)
    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValidationError(
            "DataFrame is missing required columns.",
            missing_columns=missing,
            available_columns=list(df.columns),
        )


def drop_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a DataFrame with duplicated column names removed, keeping first.
    """
    return df.loc[:, ~df.columns.duplicated()].copy()


def safe_copy_df(df: pd.DataFrame | None) -> pd.DataFrame | None:
    """
    Return a defensive copy of a DataFrame, preserving None.
    """
    if df is None:
        return None
    return df.copy(deep=True)


# ============================================================================
# SERIALIZATION HELPERS
# ============================================================================


def make_json_serializable(value: Any) -> Any:
    """
    Convert common Python / pandas / pathlib objects into JSON-serializable forms.

    Supported conversions include:
    - Path -> str
    - pandas Timestamp -> ISO string
    - datetime/date -> ISO string
    - dataclass -> dict
    - mapping / list / tuple / set -> recursively converted
    """
    if value is None or isinstance(value, str | int | float | bool):
        return value

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if isinstance(value, datetime | date):
        return value.isoformat()

    if is_dataclass(value):
        return make_json_serializable(asdict(value))

    if isinstance(value, Mapping):
        return {
            str(key): make_json_serializable(sub_value)
            for key, sub_value in value.items()
        }

    if isinstance(value, list | tuple | set):
        return [make_json_serializable(item) for item in value]

    if hasattr(value, "to_dict") and callable(value.to_dict):
        return make_json_serializable(value.to_dict())

    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except Exception:
            pass

    return str(value)


def to_pretty_json(data: Any, *, indent: int = 2, sort_keys: bool = True) -> str:
    """
    Serialize data to a pretty JSON string.
    """
    serializable = make_json_serializable(data)
    return json.dumps(serializable, indent=indent, sort_keys=sort_keys, ensure_ascii=False)


def write_json(
    path: str | Path,
    data: Any,
    *,
    indent: int = 2,
    sort_keys: bool = True,
) -> Path:
    """
    Write JSON data to disk, creating parent directories if needed.
    """
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        to_pretty_json(data, indent=indent, sort_keys=sort_keys),
        encoding="utf-8",
    )
    return output_path


def read_json(path: str | Path) -> Any:
    """
    Read JSON data from disk.
    """
    input_path = Path(path)
    return json.loads(input_path.read_text(encoding="utf-8"))


# ============================================================================
# HASHING / REPRODUCIBILITY HELPERS
# ============================================================================


def stable_hash_object(obj: Any) -> str:
    """
    Compute a stable SHA256 hash from a JSON-serializable representation of obj.

    Useful for:
    - config fingerprints
    - artifact versioning
    - experiment identity
    """
    payload = to_pretty_json(obj, indent=None, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def dataframe_fingerprint(df: pd.DataFrame) -> str:
    """
    Compute a stable fingerprint for a DataFrame content and structure.

    Notes
    -----
    This is intended for reproducibility / cache identity, not cryptographic
    security guarantees.
    """
    frame = df.copy()
    frame = frame.sort_index(axis=0).sort_index(axis=1)

    payload = {
        "columns": [str(col) for col in frame.columns],
        "index_name": frame.index.name,
        "shape": frame.shape,
        "data": make_json_serializable(frame.reset_index().to_dict(orient="records")),
    }
    return stable_hash_object(payload)


# ============================================================================
# FILESYSTEM HELPERS
# ============================================================================


def ensure_directory(path: str | Path) -> Path:
    """
    Ensure that a directory exists and return it as Path.
    """
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def ensure_parent_directory(path: str | Path) -> Path:
    """
    Ensure that the parent directory of a file path exists.

    Returns the original path as Path.
    """
    resolved_path = Path(path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    return resolved_path


# ============================================================================
# SMALL COLLECTION HELPERS
# ============================================================================


def chunked(sequence: Sequence[Any], size: int) -> list[list[Any]]:
    """
    Split a sequence into chunks of fixed size.

    Raises
    ------
    ValidationError
        If size <= 0.
    """
    if size <= 0:
        raise ValidationError("Chunk size must be strictly positive.", size=size)

    return [list(sequence[i : i + size]) for i in range(0, len(sequence), size)]


def unique_preserve_order(values: Iterable[Any]) -> list[Any]:
    """
    Return unique values while preserving first-seen order.
    """
    seen: set[Any] = set()
    result: list[Any] = []

    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)

    return result


# ============================================================================
# SIMPLE NAMING HELPERS
# ============================================================================


def make_run_id(prefix: str = "run") -> str:
    """
    Build a timestamp-based run identifier in UTC.

    Example
    -------
    run_20260314_071530
    """
    timestamp = utc_now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{timestamp}"


def normalize_name(value: str, *, lowercase: bool = True) -> str:
    """
    Normalize a free-form name into a filesystem / identifier friendly format.
    """
    normalized = value.strip().replace(" ", "_").replace("-", "_")
    while "__" in normalized:
        normalized = normalized.replace("__", "_")
    return normalized.lower() if lowercase else normalized