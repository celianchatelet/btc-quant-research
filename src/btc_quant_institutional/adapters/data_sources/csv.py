
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import pandas as pd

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
from btc_quant_institutional.core.exceptions import DataError, ValidationError
from btc_quant_institutional.core.types import MetadataDict
from btc_quant_institutional.data.validators import validate_market_data_dataframe


# ============================================================================
# DEFAULT COLUMN ALIASES
# ============================================================================

DEFAULT_COLUMN_ALIASES: dict[str, str] = {
    "timestamp": COL_TIMESTAMP,
    "time": COL_TIMESTAMP,
    "date": COL_TIMESTAMP,
    "datetime": COL_TIMESTAMP,
    "open_time": COL_TIMESTAMP,
    "ts": COL_TIMESTAMP,
    "o": COL_OPEN,
    "open": COL_OPEN,
    "h": COL_HIGH,
    "high": COL_HIGH,
    "l": COL_LOW,
    "low": COL_LOW,
    "c": COL_CLOSE,
    "close": COL_CLOSE,
    "v": COL_VOLUME,
    "volume": COL_VOLUME,
    "vol": COL_VOLUME,
    "symbol": COL_SYMBOL,
    "ticker": COL_SYMBOL,
    "asset": COL_SYMBOL,
    "timeframe": COL_TIMEFRAME,
    "interval": COL_TIMEFRAME,
    "tf": COL_TIMEFRAME,
    "exchange": COL_EXCHANGE,
    "venue": COL_EXCHANGE,
}


# ============================================================================
# CONFIG
# ============================================================================


@dataclass(frozen=True)
class CSVReadConfig:
    """
    Configuration for CSV ingestion.

    Parameters
    ----------
    sep :
        CSV delimiter.
    encoding :
        File encoding.
    header :
        Header row index passed to pandas.
    parse_timestamps :
        Whether to parse the canonical timestamp column to UTC datetimes.
    lowercase_columns :
        Whether to lowercase raw CSV column names before alias normalization.
    strip_columns :
        Whether to strip whitespace from raw column names.
    apply_default_aliases :
        Whether default aliases should be applied.
    column_aliases :
        User overrides / additional aliases.
    sort_by_timestamp :
        Whether to sort the dataframe by canonical timestamp.
    drop_duplicate_timestamps :
        Whether duplicated timestamps should be dropped.
    duplicate_keep :
        Which duplicate row to keep when dropping duplicates.
    coerce_numeric_ohlcv :
        Whether OHLCV columns should be coerced to numeric.
    validate :
        Whether canonical market-data validation should run.
    pandas_kwargs :
        Extra kwargs forwarded to pandas.read_csv.
    """

    sep: str = ","
    encoding: str = "utf-8"
    header: int | None = 0
    parse_timestamps: bool = True
    lowercase_columns: bool = True
    strip_columns: bool = True
    apply_default_aliases: bool = True
    column_aliases: Mapping[str, str] = field(default_factory=dict)
    sort_by_timestamp: bool = True
    drop_duplicate_timestamps: bool = False
    duplicate_keep: str = "last"
    coerce_numeric_ohlcv: bool = True
    validate: bool = False
    pandas_kwargs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.sep):
            raise ValidationError("CSVReadConfig.sep must be non-empty.")
        if self.duplicate_keep not in {"first", "last"}:
            raise ValidationError(
                "CSVReadConfig.duplicate_keep must be 'first' or 'last'.",
                duplicate_keep=self.duplicate_keep,
            )


# ============================================================================
# RESULT MODEL
# ============================================================================


@dataclass(frozen=True)
class CSVLoadResult:
    """
    Result returned by the CSV adapter.
    """

    dataframe: pd.DataFrame
    source_path: str
    row_count: int
    column_count: int
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "metadata": dict(self.metadata),
        }


# ============================================================================
# HELPERS
# ============================================================================


def _normalize_raw_column_name(
    column_name: Any,
    *,
    lowercase: bool,
    strip: bool,
) -> str:
    name = str(column_name)
    if strip:
        name = name.strip()
    if lowercase:
        name = name.lower()
    return name


def _build_alias_mapping(
    *,
    apply_default_aliases: bool,
    user_aliases: Mapping[str, str],
) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if apply_default_aliases:
        mapping.update(DEFAULT_COLUMN_ALIASES)

    for raw_name, canonical_name in user_aliases.items():
        normalized_raw_name = str(raw_name).strip().lower()
        normalized_canonical_name = str(canonical_name).strip()
        if not normalized_raw_name or not normalized_canonical_name:
            raise ValidationError(
                "CSV column aliases must contain non-empty keys and values.",
                raw_name=raw_name,
                canonical_name=canonical_name,
            )
        mapping[normalized_raw_name] = normalized_canonical_name

    return mapping


def _rename_columns(
    df: pd.DataFrame,
    *,
    lowercase_columns: bool,
    strip_columns: bool,
    alias_mapping: Mapping[str, str],
) -> pd.DataFrame:
    renamed_columns: dict[str, str] = {}
    seen_targets: dict[str, str] = {}

    for raw_column in df.columns:
        normalized_raw = _normalize_raw_column_name(
            raw_column,
            lowercase=lowercase_columns,
            strip=strip_columns,
        )
        target = alias_mapping.get(normalized_raw, normalized_raw)

        if target in seen_targets and seen_targets[target] != str(raw_column):
            raise DataError(
                "Column normalization created duplicate target names.",
                raw_column=str(raw_column),
                target_column=target,
                conflicting_source_column=seen_targets[target],
            )

        seen_targets[target] = str(raw_column)
        renamed_columns[raw_column] = target

    return df.rename(columns=renamed_columns)


def _parse_timestamp_column(df: pd.DataFrame) -> pd.DataFrame:
    if COL_TIMESTAMP not in df.columns:
        return df

    parsed = pd.to_datetime(df[COL_TIMESTAMP], utc=True, errors="coerce")
    invalid_count = int(parsed.isna().sum())
    if invalid_count > 0:
        raise DataError(
            "Timestamp parsing failed for one or more rows.",
            column_name=COL_TIMESTAMP,
            invalid_count=invalid_count,
        )

    df = df.copy()
    df[COL_TIMESTAMP] = parsed
    return df


def _coerce_numeric_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    df = df.copy()
    for column in columns:
        if column not in df.columns:
            continue
        coerced = pd.to_numeric(df[column], errors="coerce")
        invalid_count = int(coerced.isna().sum() - df[column].isna().sum())
        if invalid_count > 0:
            raise DataError(
                "Numeric coercion failed for one or more rows.",
                column_name=column,
                invalid_count=invalid_count,
            )
        df[column] = coerced
    return df


def _sort_and_optionally_deduplicate(
    df: pd.DataFrame,
    *,
    sort_by_timestamp: bool,
    drop_duplicate_timestamps: bool,
    duplicate_keep: str,
) -> pd.DataFrame:
    if COL_TIMESTAMP not in df.columns:
        return df

    output = df.copy()

    if sort_by_timestamp:
        output = output.sort_values(COL_TIMESTAMP, kind="mergesort").reset_index(drop=True)

    if drop_duplicate_timestamps:
        output = output.drop_duplicates(subset=[COL_TIMESTAMP], keep=duplicate_keep).reset_index(drop=True)

    return output


def _inject_metadata_columns(
    df: pd.DataFrame,
    *,
    symbol: Optional[str],
    timeframe: Optional[str],
    exchange: Optional[str],
) -> pd.DataFrame:
    output = df.copy()

    if symbol is not None and COL_SYMBOL not in output.columns:
        output[COL_SYMBOL] = str(symbol).strip()

    if timeframe is not None and COL_TIMEFRAME not in output.columns:
        output[COL_TIMEFRAME] = str(timeframe).strip()

    if exchange is not None and COL_EXCHANGE not in output.columns:
        output[COL_EXCHANGE] = str(exchange).strip()

    return output


# ============================================================================
# ADAPTER
# ============================================================================


class CSVDataSource:
    """
    Local CSV data-source adapter.

    Typical usage
    -------------
    >>> adapter = CSVDataSource()
    >>> result = adapter.load("data/raw/btc_1h.csv", symbol="BTC", timeframe="1h")
    >>> df = result.dataframe
    """

    def __init__(self, config: Optional[CSVReadConfig] = None) -> None:
        self.config = config or CSVReadConfig()

    def load(
        self,
        path: str | Path,
        *,
        symbol: Optional[str] = None,
        timeframe: Optional[str] = None,
        exchange: Optional[str] = None,
        column_aliases: Optional[Mapping[str, str]] = None,
        validate: Optional[bool] = None,
        pandas_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> CSVLoadResult:
        """
        Load and normalize a CSV file.

        Parameters
        ----------
        path :
            Path to the CSV file.
        symbol / timeframe / exchange :
            Optional metadata columns injected when absent.
        column_aliases :
            Optional one-off alias overrides/additions.
        validate :
            Optional per-call override for canonical market-data validation.
        pandas_kwargs :
            Optional extra pandas.read_csv kwargs merged on top of config.

        Returns
        -------
        CSVLoadResult
        """
        source_path = Path(path)
        if not source_path.exists():
            raise DataError(
                "CSV source file does not exist.",
                source_path=str(source_path),
            )
        if not source_path.is_file():
            raise DataError(
                "CSV source path is not a file.",
                source_path=str(source_path),
            )

        merged_aliases: dict[str, str] = dict(self.config.column_aliases)
        if column_aliases:
            merged_aliases.update(dict(column_aliases))

        alias_mapping = _build_alias_mapping(
            apply_default_aliases=self.config.apply_default_aliases,
            user_aliases=merged_aliases,
        )

        read_csv_kwargs: dict[str, Any] = {
            "sep": self.config.sep,
            "encoding": self.config.encoding,
            "header": self.config.header,
        }
        read_csv_kwargs.update(dict(self.config.pandas_kwargs))
        if pandas_kwargs:
            read_csv_kwargs.update(dict(pandas_kwargs))

        try:
            df = pd.read_csv(source_path, **read_csv_kwargs)
        except Exception as exc:
            raise DataError(
                "Failed to read CSV file.",
                source_path=str(source_path),
                error_type=type(exc).__name__,
                error_message=str(exc),
            ) from exc

        if not isinstance(df, pd.DataFrame):
            raise DataError(
                "pandas.read_csv did not return a DataFrame.",
                source_path=str(source_path),
            )

        df = _rename_columns(
            df,
            lowercase_columns=self.config.lowercase_columns,
            strip_columns=self.config.strip_columns,
            alias_mapping=alias_mapping,
        )

        df = _inject_metadata_columns(
            df,
            symbol=symbol,
            timeframe=timeframe,
            exchange=exchange,
        )

        if self.config.parse_timestamps:
            df = _parse_timestamp_column(df)

        if self.config.coerce_numeric_ohlcv:
            df = _coerce_numeric_columns(
                df,
                columns=(COL_OPEN, COL_HIGH, COL_LOW, COL_CLOSE, COL_VOLUME),
            )

        df = _sort_and_optionally_deduplicate(
            df,
            sort_by_timestamp=self.config.sort_by_timestamp,
            drop_duplicate_timestamps=self.config.drop_duplicate_timestamps,
            duplicate_keep=self.config.duplicate_keep,
        )

        should_validate = self.config.validate if validate is None else bool(validate)
        if should_validate:
            validate_market_data_dataframe(df, raise_on_error=True)

        return CSVLoadResult(
            dataframe=df,
            source_path=str(source_path),
            row_count=int(len(df)),
            column_count=int(len(df.columns)),
            metadata={
                "symbol": symbol,
                "timeframe": timeframe,
                "exchange": exchange,
                "validated": should_validate,
            },
        )

    def load_dataframe(
        self,
        path: str | Path,
        *,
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


def load_csv_market_data(
    path: str | Path,
    *,
    symbol: Optional[str] = None,
    timeframe: Optional[str] = None,
    exchange: Optional[str] = None,
    config: Optional[CSVReadConfig] = None,
    column_aliases: Optional[Mapping[str, str]] = None,
    validate: Optional[bool] = None,
    pandas_kwargs: Optional[Mapping[str, Any]] = None,
) -> pd.DataFrame:
    """
    Load a CSV file as normalized market data and return a dataframe.
    """
    adapter = CSVDataSource(config=config)
    return adapter.load_dataframe(
        path=path,
        symbol=symbol,
        timeframe=timeframe,
        exchange=exchange,
        column_aliases=column_aliases,
        validate=validate,
        pandas_kwargs=pandas_kwargs,
    )


__all__ = [
    "DEFAULT_COLUMN_ALIASES",
    "CSVReadConfig",
    "CSVLoadResult",
    "CSVDataSource",
    "load_csv_market_data",
]