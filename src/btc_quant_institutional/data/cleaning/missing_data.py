
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Sequence

import pandas as pd

from btc_quant_institutional.core.constants import (
    COL_CLOSE,
    COL_HIGH,
    COL_LOW,
    COL_OPEN,
    COL_SYMBOL,
    COL_TIMESTAMP,
    COL_VOLUME,
    OHLCV_COLUMNS,
)
from btc_quant_institutional.core.exceptions import DataCleaningError, MissingDataError, ValidationError
from btc_quant_institutional.core.types import ColumnList, MetadataDict
from btc_quant_institutional.core.utils import ensure_columns, filter_none_values, safe_copy_df


# ============================================================================
# POLICY CONSTANTS
# ============================================================================

POLICY_RAISE = "raise"
POLICY_DROP_ROWS = "drop_rows"
POLICY_FORWARD_FILL = "forward_fill"
POLICY_FILL_ZERO = "fill_zero"
POLICY_IGNORE = "ignore"

SUPPORTED_TIMESTAMP_POLICIES = {
    POLICY_RAISE,
    POLICY_DROP_ROWS,
}

SUPPORTED_PRICE_POLICIES = {
    POLICY_RAISE,
    POLICY_DROP_ROWS,
    POLICY_FORWARD_FILL,
}

SUPPORTED_VOLUME_POLICIES = {
    POLICY_RAISE,
    POLICY_DROP_ROWS,
    POLICY_FORWARD_FILL,
    POLICY_FILL_ZERO,
}

SUPPORTED_EXTRA_POLICIES = {
    POLICY_IGNORE,
    POLICY_RAISE,
    POLICY_DROP_ROWS,
    POLICY_FORWARD_FILL,
}


# ============================================================================
# COLUMN GROUPS
# ============================================================================

_PRICE_COLUMNS: tuple[str, ...] = (
    COL_OPEN,
    COL_HIGH,
    COL_LOW,
    COL_CLOSE,
)

_VOLUME_COLUMNS: tuple[str, ...] = (
    COL_VOLUME,
)


# ============================================================================
# REPORT MODELS
# ============================================================================


@dataclass(frozen=True)
class MissingDataCleaningReport:
    """
    Deterministic summary of the missing-data cleaning step.
    """

    input_rows: int
    output_rows: int
    initial_null_counts: dict[str, int] = field(default_factory=dict)
    final_null_counts: dict[str, int] = field(default_factory=dict)
    forward_filled_cell_counts: dict[str, int] = field(default_factory=dict)
    zero_filled_cell_counts: dict[str, int] = field(default_factory=dict)
    dropped_rows_timestamp: int = 0
    dropped_rows_prices: int = 0
    dropped_rows_volume: int = 0
    dropped_rows_extra: int = 0
    metadata: MetadataDict = field(default_factory=dict)

    @property
    def dropped_rows_total(self) -> int:
        return (
            self.dropped_rows_timestamp
            + self.dropped_rows_prices
            + self.dropped_rows_volume
            + self.dropped_rows_extra
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_rows": self.input_rows,
            "output_rows": self.output_rows,
            "initial_null_counts": dict(self.initial_null_counts),
            "final_null_counts": dict(self.final_null_counts),
            "forward_filled_cell_counts": dict(self.forward_filled_cell_counts),
            "zero_filled_cell_counts": dict(self.zero_filled_cell_counts),
            "dropped_rows_timestamp": self.dropped_rows_timestamp,
            "dropped_rows_prices": self.dropped_rows_prices,
            "dropped_rows_volume": self.dropped_rows_volume,
            "dropped_rows_extra": self.dropped_rows_extra,
            "dropped_rows_total": self.dropped_rows_total,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class MissingDataCleaningResult:
    """
    Output container returned by missing-data cleaning.
    """

    dataframe: pd.DataFrame
    report: MissingDataCleaningReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_count": int(len(self.dataframe)),
            "column_count": int(len(self.dataframe.columns)),
            "report": self.report.to_dict(),
        }


# ============================================================================
# CONFIG
# ============================================================================


@dataclass(frozen=True)
class MissingDataCleaningConfig:
    """
    Configuration for explicit null handling inside OHLCV datasets.

    Semantics
    ---------
    - timestamp_policy="drop_rows":
        drops rows where timestamp is null
    - *_policy="forward_fill":
        forward-fills in chronological order only; rows still null afterward
        are dropped because they cannot be repaired safely
    - volume_policy="fill_zero":
        fills missing volume with 0.0
    - extra_columns_policy applies only to non-OHLCV columns

    Parameters
    ----------
    timestamp_policy :
        Policy for null timestamps.
    price_policy :
        Policy for null OHLC prices.
    volume_policy :
        Policy for null volume.
    extra_columns_policy :
        Policy for nulls in non-OHLCV columns.
    forward_fill_limit :
        Optional max number of consecutive values to forward-fill.
        None means unlimited.
    groupby_columns_for_fill :
        Optional grouping columns for forward-fill, useful to avoid filling
        across multiple symbols. Missing grouping columns are ignored.
    preserve_column_order :
        Keep canonical column order in output.
    keep_extra_columns :
        Preserve non-OHLCV columns.
    """

    timestamp_policy: Literal["raise", "drop_rows"] = POLICY_RAISE
    price_policy: Literal["raise", "drop_rows", "forward_fill"] = POLICY_RAISE
    volume_policy: Literal["raise", "drop_rows", "forward_fill", "fill_zero"] = POLICY_RAISE
    extra_columns_policy: Literal["ignore", "raise", "drop_rows", "forward_fill"] = POLICY_IGNORE
    forward_fill_limit: Optional[int] = None
    groupby_columns_for_fill: tuple[str, ...] = (COL_SYMBOL,)
    preserve_column_order: bool = True
    keep_extra_columns: bool = True

    def __post_init__(self) -> None:
        if self.timestamp_policy not in SUPPORTED_TIMESTAMP_POLICIES:
            raise ValidationError(
                "MissingDataCleaningConfig.timestamp_policy is invalid.",
                timestamp_policy=self.timestamp_policy,
                supported_policies=sorted(SUPPORTED_TIMESTAMP_POLICIES),
            )

        if self.price_policy not in SUPPORTED_PRICE_POLICIES:
            raise ValidationError(
                "MissingDataCleaningConfig.price_policy is invalid.",
                price_policy=self.price_policy,
                supported_policies=sorted(SUPPORTED_PRICE_POLICIES),
            )

        if self.volume_policy not in SUPPORTED_VOLUME_POLICIES:
            raise ValidationError(
                "MissingDataCleaningConfig.volume_policy is invalid.",
                volume_policy=self.volume_policy,
                supported_policies=sorted(SUPPORTED_VOLUME_POLICIES),
            )

        if self.extra_columns_policy not in SUPPORTED_EXTRA_POLICIES:
            raise ValidationError(
                "MissingDataCleaningConfig.extra_columns_policy is invalid.",
                extra_columns_policy=self.extra_columns_policy,
                supported_policies=sorted(SUPPORTED_EXTRA_POLICIES),
            )

        if self.forward_fill_limit is not None and self.forward_fill_limit <= 0:
            raise ValidationError(
                "MissingDataCleaningConfig.forward_fill_limit must be > 0 when provided.",
                forward_fill_limit=self.forward_fill_limit,
            )

        normalized_groups = tuple(str(column).strip() for column in self.groupby_columns_for_fill if str(column).strip())
        object.__setattr__(self, "groupby_columns_for_fill", normalized_groups)


# ============================================================================
# LOW-LEVEL HELPERS
# ============================================================================


def _canonical_column_order(
    df: pd.DataFrame,
    *,
    keep_extra_columns: bool,
) -> ColumnList:
    canonical = [column for column in OHLCV_COLUMNS if column in df.columns]

    if not keep_extra_columns:
        return canonical

    extras = [column for column in df.columns if column not in canonical]
    return canonical + extras


def _null_counts(df: pd.DataFrame) -> dict[str, int]:
    return {str(column): int(df[column].isna().sum()) for column in df.columns}


def _effective_groupby_columns(
    df: pd.DataFrame,
    groupby_columns: Sequence[str],
) -> list[str]:
    return [column for column in groupby_columns if column in df.columns]


def _forward_fill_columns(
    df: pd.DataFrame,
    *,
    columns: Sequence[str],
    groupby_columns: Sequence[str],
    limit: Optional[int],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Forward-fill selected columns in chronological order only.

    Returns
    -------
    (dataframe, counts)
        Cleaned dataframe and number of cells filled per column.
    """
    if not columns:
        return df, {}

    working = safe_copy_df(df)
    if working is None:
        raise MissingDataError("Failed to defensively copy dataframe for forward fill.")

    target_columns = [column for column in columns if column in working.columns]
    if not target_columns:
        return working, {}

    before_missing = {column: working[column].isna().copy() for column in target_columns}
    fill_groups = _effective_groupby_columns(working, groupby_columns)

    if fill_groups:
        working[target_columns] = (
            working.groupby(fill_groups, sort=False)[target_columns]
            .ffill(limit=limit)
            .reset_index(level=fill_groups, drop=True)
        )
    else:
        working[target_columns] = working[target_columns].ffill(limit=limit)

    filled_counts: dict[str, int] = {}
    for column in target_columns:
        after_missing = working[column].isna()
        filled_counts[column] = int((before_missing[column] & ~after_missing).sum())

    return working, filled_counts


def _drop_rows_with_nulls(
    df: pd.DataFrame,
    *,
    columns: Sequence[str],
) -> tuple[pd.DataFrame, int]:
    """
    Drop rows containing nulls in any of the selected columns.
    """
    active_columns = [column for column in columns if column in df.columns]
    if not active_columns:
        return df, 0

    mask = df[active_columns].isna().any(axis=1)
    dropped_rows = int(mask.sum())
    if dropped_rows == 0:
        return df, 0

    return df.loc[~mask].copy(), dropped_rows


def _raise_if_nulls(
    df: pd.DataFrame,
    *,
    columns: Sequence[str],
    label: str,
) -> None:
    """
    Raise MissingDataError if nulls remain in selected columns.
    """
    active_columns = [column for column in columns if column in df.columns]
    if not active_columns:
        return

    null_frame = df[active_columns].isna()
    null_count = int(null_frame.sum().sum())
    if null_count == 0:
        return

    columns_with_nulls = [column for column in active_columns if bool(null_frame[column].any())]
    sample_index = df.index[null_frame.any(axis=1)][:10].tolist()

    raise MissingDataError(
        f"Missing values detected in {label}.",
        null_cell_count=null_count,
        columns_with_nulls=columns_with_nulls,
        sample_bad_index=sample_index,
    )


def _fill_zero_columns(
    df: pd.DataFrame,
    *,
    columns: Sequence[str],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Fill null values with 0.0 in selected columns.
    """
    working = safe_copy_df(df)
    if working is None:
        raise MissingDataError("Failed to defensively copy dataframe for zero fill.")

    filled_counts: dict[str, int] = {}
    for column in columns:
        if column not in working.columns:
            continue
        missing_count = int(working[column].isna().sum())
        if missing_count > 0:
            working[column] = working[column].fillna(0.0)
        filled_counts[column] = missing_count

    return working, filled_counts


# ============================================================================
# MAIN CLEANER
# ============================================================================


class MissingDataCleaner:
    """
    Deterministic cleaner for explicit missing values inside OHLCV data.
    """

    def __init__(self, config: Optional[MissingDataCleaningConfig] = None) -> None:
        self.config = config or MissingDataCleaningConfig()

    def clean(self, data: pd.DataFrame) -> MissingDataCleaningResult:
        """
        Clean explicit nulls from a dataframe.

        Raises
        ------
        ValidationError
            If the input contract is invalid.
        MissingDataError
            If configured policies require failure on missing values.
        """
        if data is None:
            raise ValidationError("MissingDataCleaner.clean received None instead of a DataFrame.")

        if not isinstance(data, pd.DataFrame):
            raise ValidationError(
                "MissingDataCleaner.clean expects a pandas DataFrame.",
                received_type=type(data).__name__,
            )

        df = safe_copy_df(data)
        if df is None:
            raise MissingDataError("Failed to create a defensive dataframe copy.")

        ensure_columns(df, OHLCV_COLUMNS)

        input_rows = int(len(df))
        initial_null_counts = _null_counts(df)

        forward_filled_cell_counts: dict[str, int] = {}
        zero_filled_cell_counts: dict[str, int] = {}

        dropped_rows_timestamp = 0
        dropped_rows_prices = 0
        dropped_rows_volume = 0
        dropped_rows_extra = 0

        # ------------------------------------------------------------------
        # timestamp nulls
        # ------------------------------------------------------------------
        timestamp_has_nulls = bool(df[COL_TIMESTAMP].isna().any())
        if timestamp_has_nulls:
            if self.config.timestamp_policy == POLICY_RAISE:
                _raise_if_nulls(df, columns=[COL_TIMESTAMP], label="timestamp column")

            df, dropped_rows_timestamp = _drop_rows_with_nulls(df, columns=[COL_TIMESTAMP])

        # ------------------------------------------------------------------
        # price nulls
        # ------------------------------------------------------------------
        if self.config.price_policy == POLICY_RAISE:
            _raise_if_nulls(df, columns=_PRICE_COLUMNS, label="OHLC price columns")

        elif self.config.price_policy == POLICY_DROP_ROWS:
            df, dropped_rows_prices = _drop_rows_with_nulls(df, columns=_PRICE_COLUMNS)

        elif self.config.price_policy == POLICY_FORWARD_FILL:
            df, fill_counts = _forward_fill_columns(
                df,
                columns=_PRICE_COLUMNS,
                groupby_columns=self.config.groupby_columns_for_fill,
                limit=self.config.forward_fill_limit,
            )
            for column, value in fill_counts.items():
                forward_filled_cell_counts[column] = forward_filled_cell_counts.get(column, 0) + value

            df, residual_drops = _drop_rows_with_nulls(df, columns=_PRICE_COLUMNS)
            dropped_rows_prices += residual_drops

        # ------------------------------------------------------------------
        # volume nulls
        # ------------------------------------------------------------------
        if self.config.volume_policy == POLICY_RAISE:
            _raise_if_nulls(df, columns=_VOLUME_COLUMNS, label="volume column")

        elif self.config.volume_policy == POLICY_DROP_ROWS:
            df, dropped_rows_volume = _drop_rows_with_nulls(df, columns=_VOLUME_COLUMNS)

        elif self.config.volume_policy == POLICY_FORWARD_FILL:
            df, fill_counts = _forward_fill_columns(
                df,
                columns=_VOLUME_COLUMNS,
                groupby_columns=self.config.groupby_columns_for_fill,
                limit=self.config.forward_fill_limit,
            )
            for column, value in fill_counts.items():
                forward_filled_cell_counts[column] = forward_filled_cell_counts.get(column, 0) + value

            df, residual_drops = _drop_rows_with_nulls(df, columns=_VOLUME_COLUMNS)
            dropped_rows_volume += residual_drops

        elif self.config.volume_policy == POLICY_FILL_ZERO:
            df, fill_counts = _fill_zero_columns(df, columns=_VOLUME_COLUMNS)
            for column, value in fill_counts.items():
                zero_filled_cell_counts[column] = zero_filled_cell_counts.get(column, 0) + value

        # ------------------------------------------------------------------
        # extra columns nulls
        # ------------------------------------------------------------------
        extra_columns = [column for column in df.columns if column not in OHLCV_COLUMNS]

        if self.config.extra_columns_policy == POLICY_RAISE:
            _raise_if_nulls(df, columns=extra_columns, label="extra columns")

        elif self.config.extra_columns_policy == POLICY_DROP_ROWS:
            df, dropped_rows_extra = _drop_rows_with_nulls(df, columns=extra_columns)

        elif self.config.extra_columns_policy == POLICY_FORWARD_FILL:
            df, fill_counts = _forward_fill_columns(
                df,
                columns=extra_columns,
                groupby_columns=self.config.groupby_columns_for_fill,
                limit=self.config.forward_fill_limit,
            )
            for column, value in fill_counts.items():
                forward_filled_cell_counts[column] = forward_filled_cell_counts.get(column, 0) + value

            df, residual_drops = _drop_rows_with_nulls(df, columns=extra_columns)
            dropped_rows_extra += residual_drops

        # POLICY_IGNORE => do nothing

        # ------------------------------------------------------------------
        # final output shape
        # ------------------------------------------------------------------
        if self.config.preserve_column_order:
            ordered_columns = _canonical_column_order(
                df,
                keep_extra_columns=self.config.keep_extra_columns,
            )
            df = df.loc[:, ordered_columns].copy()
        elif not self.config.keep_extra_columns:
            df = df.loc[:, list(OHLCV_COLUMNS)].copy()

        final_null_counts = _null_counts(df)

        report = MissingDataCleaningReport(
            input_rows=input_rows,
            output_rows=int(len(df)),
            initial_null_counts=initial_null_counts,
            final_null_counts=final_null_counts,
            forward_filled_cell_counts={k: v for k, v in forward_filled_cell_counts.items() if v > 0},
            zero_filled_cell_counts={k: v for k, v in zero_filled_cell_counts.items() if v > 0},
            dropped_rows_timestamp=dropped_rows_timestamp,
            dropped_rows_prices=dropped_rows_prices,
            dropped_rows_volume=dropped_rows_volume,
            dropped_rows_extra=dropped_rows_extra,
            metadata=filter_none_values(
                {
                    "timestamp_policy": self.config.timestamp_policy,
                    "price_policy": self.config.price_policy,
                    "volume_policy": self.config.volume_policy,
                    "extra_columns_policy": self.config.extra_columns_policy,
                    "forward_fill_limit": self.config.forward_fill_limit,
                    "groupby_columns_for_fill": list(self.config.groupby_columns_for_fill)
                    if self.config.groupby_columns_for_fill
                    else None,
                }
            ),
        )
        return MissingDataCleaningResult(dataframe=df, report=report)


# ============================================================================
# FUNCTIONAL API
# ============================================================================


def clean_missing_data(
    data: pd.DataFrame,
    *,
    config: Optional[MissingDataCleaningConfig] = None,
) -> MissingDataCleaningResult:
    """
    Functional wrapper around :class:`MissingDataCleaner`.
    """
    return MissingDataCleaner(config=config).clean(data)


__all__ = [
    "MissingDataCleaningConfig",
    "MissingDataCleaningReport",
    "MissingDataCleaningResult",
    "MissingDataCleaner",
    "clean_missing_data",
]