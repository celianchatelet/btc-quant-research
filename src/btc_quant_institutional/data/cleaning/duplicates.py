
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Sequence

import pandas as pd

from btc_quant_institutional.core.constants import (
    COL_EXCHANGE,
    COL_SYMBOL,
    COL_TIMEFRAME,
    COL_TIMESTAMP,
    OHLCV_COLUMNS,
)
from btc_quant_institutional.core.exceptions import DuplicateDataError, ValidationError
from btc_quant_institutional.core.types import ColumnList, MetadataDict
from btc_quant_institutional.core.utils import ensure_columns, filter_none_values, safe_copy_df


# ============================================================================
# POLICY CONSTANTS
# ============================================================================

POLICY_RAISE = "raise"
POLICY_KEEP_FIRST = "keep_first"
POLICY_KEEP_LAST = "keep_last"
POLICY_DROP_ALL = "drop_all"
POLICY_DROP_EXACT = "drop_exact"
POLICY_IGNORE = "ignore"

SUPPORTED_EXACT_DUPLICATE_POLICIES = {
    POLICY_IGNORE,
    POLICY_RAISE,
    POLICY_DROP_EXACT,
}

SUPPORTED_KEY_DUPLICATE_POLICIES = {
    POLICY_RAISE,
    POLICY_KEEP_FIRST,
    POLICY_KEEP_LAST,
    POLICY_DROP_ALL,
}


# ============================================================================
# REPORT MODELS
# ============================================================================


@dataclass(frozen=True)
class DuplicateCleaningReport:
    """
    Deterministic summary of duplicate handling.
    """

    input_rows: int
    output_rows: int
    exact_duplicate_row_count: int = 0
    duplicate_key_row_count: int = 0
    duplicate_key_group_count: int = 0
    dropped_exact_duplicate_rows: int = 0
    dropped_key_duplicate_rows: int = 0
    key_columns_used: list[str] = field(default_factory=list)
    metadata: MetadataDict = field(default_factory=dict)

    @property
    def dropped_rows_total(self) -> int:
        return self.dropped_exact_duplicate_rows + self.dropped_key_duplicate_rows

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_rows": self.input_rows,
            "output_rows": self.output_rows,
            "exact_duplicate_row_count": self.exact_duplicate_row_count,
            "duplicate_key_row_count": self.duplicate_key_row_count,
            "duplicate_key_group_count": self.duplicate_key_group_count,
            "dropped_exact_duplicate_rows": self.dropped_exact_duplicate_rows,
            "dropped_key_duplicate_rows": self.dropped_key_duplicate_rows,
            "dropped_rows_total": self.dropped_rows_total,
            "key_columns_used": list(self.key_columns_used),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class DuplicateCleaningResult:
    """
    Output container returned by duplicate cleaning.
    """

    dataframe: pd.DataFrame
    report: DuplicateCleaningReport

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
class DuplicateCleaningConfig:
    """
    Configuration for duplicate handling.

    Parameters
    ----------
    exact_duplicate_policy :
        Policy for fully identical rows.
        Supported:
        - "ignore"
        - "raise"
        - "drop_exact"

    key_duplicate_policy :
        Policy for duplicate business keys.
        Supported:
        - "raise"
        - "keep_first"
        - "keep_last"
        - "drop_all"

    duplicate_key_columns :
        Business key used to detect duplicated bars.
        If None, the cleaner uses a sensible default:
        - timestamp only when dataset has only OHLCV columns
        - timestamp + available metadata columns among
          [symbol, timeframe, exchange] when present

    keep_extra_columns :
        Preserve non-OHLCV columns in output.
    preserve_column_order :
        Keep canonical OHLCV columns first in output.
    """

    exact_duplicate_policy: Literal["ignore", "raise", "drop_exact"] = POLICY_IGNORE
    key_duplicate_policy: Literal["raise", "keep_first", "keep_last", "drop_all"] = POLICY_RAISE
    duplicate_key_columns: Optional[tuple[str, ...]] = None
    keep_extra_columns: bool = True
    preserve_column_order: bool = True

    def __post_init__(self) -> None:
        if self.exact_duplicate_policy not in SUPPORTED_EXACT_DUPLICATE_POLICIES:
            raise ValidationError(
                "DuplicateCleaningConfig.exact_duplicate_policy is invalid.",
                exact_duplicate_policy=self.exact_duplicate_policy,
                supported_policies=sorted(SUPPORTED_EXACT_DUPLICATE_POLICIES),
            )

        if self.key_duplicate_policy not in SUPPORTED_KEY_DUPLICATE_POLICIES:
            raise ValidationError(
                "DuplicateCleaningConfig.key_duplicate_policy is invalid.",
                key_duplicate_policy=self.key_duplicate_policy,
                supported_policies=sorted(SUPPORTED_KEY_DUPLICATE_POLICIES),
            )

        if self.duplicate_key_columns is None:
            return

        normalized = tuple(str(column).strip() for column in self.duplicate_key_columns if str(column).strip())
        if not normalized:
            raise ValidationError(
                "DuplicateCleaningConfig.duplicate_key_columns cannot be empty when provided."
            )

        object.__setattr__(self, "duplicate_key_columns", normalized)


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


def _default_duplicate_key_columns(df: pd.DataFrame) -> list[str]:
    """
    Build a conservative duplicate business key.

    Logic
    -----
    - always include timestamp
    - if symbol/timeframe/exchange are available, include them too
    """
    key_columns = [COL_TIMESTAMP]
    for column in (COL_SYMBOL, COL_TIMEFRAME, COL_EXCHANGE):
        if column in df.columns:
            key_columns.append(column)
    return key_columns


def _effective_duplicate_key_columns(
    df: pd.DataFrame,
    configured_columns: Optional[Sequence[str]],
) -> list[str]:
    if configured_columns is None:
        return _default_duplicate_key_columns(df)

    active = [column for column in configured_columns if column in df.columns]
    if not active:
        raise ValidationError(
            "None of the configured duplicate_key_columns exist in the dataframe.",
            configured_columns=list(configured_columns),
            available_columns=list(df.columns),
        )

    return active


def _exact_duplicate_mask(df: pd.DataFrame) -> pd.Series:
    """
    Mark rows that are exact duplicates of a previous row.
    """
    return df.duplicated(keep="first")


def _duplicate_key_mask(df: pd.DataFrame, key_columns: Sequence[str]) -> pd.Series:
    """
    Mark all rows belonging to duplicated business-key groups.
    """
    return df.duplicated(subset=list(key_columns), keep=False)


def _duplicate_key_group_count(df: pd.DataFrame, key_columns: Sequence[str]) -> int:
    """
    Count the number of duplicated business-key groups.
    """
    duplicated_rows = df.loc[_duplicate_key_mask(df, key_columns), list(key_columns)]
    if duplicated_rows.empty:
        return 0
    return int(duplicated_rows.value_counts().shape[0])


def _sample_duplicate_keys(
    df: pd.DataFrame,
    key_columns: Sequence[str],
    *,
    max_items: int = 10,
) -> list[dict[str, Any]]:
    """
    Return a small sample of duplicated key groups for debugging.
    """
    duplicated = df.loc[_duplicate_key_mask(df, key_columns), list(key_columns)]
    if duplicated.empty:
        return []

    counts = duplicated.value_counts().reset_index(name="duplicate_count")
    samples = counts.head(max_items).to_dict(orient="records")
    return [{str(k): v for k, v in record.items()} for record in samples]


# ============================================================================
# MAIN CLEANER
# ============================================================================


class DuplicateCleaner:
    """
    Deterministic cleaner for exact duplicates and duplicate business keys.
    """

    def __init__(self, config: Optional[DuplicateCleaningConfig] = None) -> None:
        self.config = config or DuplicateCleaningConfig()

    def clean(self, data: pd.DataFrame) -> DuplicateCleaningResult:
        """
        Clean duplicate rows from an OHLCV dataframe.

        Raises
        ------
        ValidationError
            If the input contract is invalid.
        DuplicateDataError
            If duplicate policies require failure.
        """
        if data is None:
            raise ValidationError("DuplicateCleaner.clean received None instead of a DataFrame.")

        if not isinstance(data, pd.DataFrame):
            raise ValidationError(
                "DuplicateCleaner.clean expects a pandas DataFrame.",
                received_type=type(data).__name__,
            )

        df = safe_copy_df(data)
        if df is None:
            raise DuplicateDataError("Failed to create a defensive dataframe copy.")

        ensure_columns(df, OHLCV_COLUMNS)

        input_rows = int(len(df))
        dropped_exact_duplicate_rows = 0
        dropped_key_duplicate_rows = 0

        # ------------------------------------------------------------------
        # exact duplicates
        # ------------------------------------------------------------------
        exact_mask = _exact_duplicate_mask(df)
        exact_duplicate_row_count = int(exact_mask.sum())

        if exact_duplicate_row_count > 0:
            if self.config.exact_duplicate_policy == POLICY_RAISE:
                sample_index = df.index[exact_mask][:10].tolist()
                raise DuplicateDataError(
                    "Exact duplicate rows detected.",
                    duplicate_row_count=exact_duplicate_row_count,
                    sample_bad_index=sample_index,
                )

            if self.config.exact_duplicate_policy == POLICY_DROP_EXACT:
                df = df.loc[~exact_mask].copy()
                dropped_exact_duplicate_rows = exact_duplicate_row_count

        # ------------------------------------------------------------------
        # duplicate business keys
        # ------------------------------------------------------------------
        key_columns = _effective_duplicate_key_columns(df, self.config.duplicate_key_columns)
        ensure_columns(df, key_columns)

        duplicate_key_mask = _duplicate_key_mask(df, key_columns)
        duplicate_key_row_count = int(duplicate_key_mask.sum())
        duplicate_key_group_count = _duplicate_key_group_count(df, key_columns)

        if duplicate_key_row_count > 0:
            if self.config.key_duplicate_policy == POLICY_RAISE:
                raise DuplicateDataError(
                    "Duplicate business keys detected.",
                    duplicate_row_count=duplicate_key_row_count,
                    duplicate_group_count=duplicate_key_group_count,
                    key_columns=list(key_columns),
                    sample_duplicate_keys=_sample_duplicate_keys(df, key_columns),
                )

            if self.config.key_duplicate_policy == POLICY_KEEP_FIRST:
                before_rows = len(df)
                df = df.loc[~df.duplicated(subset=key_columns, keep="first")].copy()
                dropped_key_duplicate_rows = int(before_rows - len(df))

            elif self.config.key_duplicate_policy == POLICY_KEEP_LAST:
                before_rows = len(df)
                df = df.loc[~df.duplicated(subset=key_columns, keep="last")].copy()
                dropped_key_duplicate_rows = int(before_rows - len(df))

            elif self.config.key_duplicate_policy == POLICY_DROP_ALL:
                before_rows = len(df)
                df = df.loc[~duplicate_key_mask].copy()
                dropped_key_duplicate_rows = int(before_rows - len(df))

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

        report = DuplicateCleaningReport(
            input_rows=input_rows,
            output_rows=int(len(df)),
            exact_duplicate_row_count=exact_duplicate_row_count,
            duplicate_key_row_count=duplicate_key_row_count,
            duplicate_key_group_count=duplicate_key_group_count,
            dropped_exact_duplicate_rows=dropped_exact_duplicate_rows,
            dropped_key_duplicate_rows=dropped_key_duplicate_rows,
            key_columns_used=list(key_columns),
            metadata=filter_none_values(
                {
                    "exact_duplicate_policy": self.config.exact_duplicate_policy,
                    "key_duplicate_policy": self.config.key_duplicate_policy,
                    "keep_extra_columns": self.config.keep_extra_columns,
                    "preserve_column_order": self.config.preserve_column_order,
                }
            ),
        )
        return DuplicateCleaningResult(dataframe=df, report=report)


# ============================================================================
# FUNCTIONAL API
# ============================================================================


def clean_duplicates(
    data: pd.DataFrame,
    *,
    config: Optional[DuplicateCleaningConfig] = None,
) -> DuplicateCleaningResult:
    """
    Functional wrapper around :class:`DuplicateCleaner`.
    """
    return DuplicateCleaner(config=config).clean(data)


__all__ = [
    "DuplicateCleaningConfig",
    "DuplicateCleaningReport",
    "DuplicateCleaningResult",
    "DuplicateCleaner",
    "clean_duplicates",
]