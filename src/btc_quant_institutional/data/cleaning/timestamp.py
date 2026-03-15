
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import pandas as pd

from btc_quant_institutional.core.constants import COL_TIMESTAMP, OHLCV_COLUMNS
from btc_quant_institutional.core.exceptions import DataCleaningError, TimestampError, ValidationError
from btc_quant_institutional.core.types import ColumnList, MetadataDict
from btc_quant_institutional.core.utils import ensure_columns, filter_none_values, safe_copy_df


# ============================================================================
# POLICY CONSTANTS
# ============================================================================

POLICY_RAISE = "raise"
POLICY_DROP_ROWS = "drop_rows"
POLICY_SORT = "sort"
POLICY_IGNORE = "ignore"

SUPPORTED_PARSE_POLICIES = {
    POLICY_RAISE,
    POLICY_DROP_ROWS,
}

SUPPORTED_ORDER_POLICIES = {
    POLICY_RAISE,
    POLICY_SORT,
    POLICY_IGNORE,
}

SUPPORTED_UNIQUENESS_POLICIES = {
    POLICY_RAISE,
    POLICY_IGNORE,
}

SUPPORTED_FREQUENCY_POLICIES = {
    POLICY_RAISE,
    POLICY_IGNORE,
}


# ============================================================================
# REPORT MODELS
# ============================================================================


@dataclass(frozen=True)
class TimestampCleaningReport:
    """
    Deterministic summary of timestamp cleaning and validation.
    """

    input_rows: int
    output_rows: int
    parsed_timestamp_null_count: int = 0
    dropped_unparseable_rows: int = 0
    reordered_rows_detected: bool = False
    duplicate_timestamp_count: int = 0
    frequency_gap_count: int = 0
    frequency_break_count: int = 0
    min_timestamp: Optional[str] = None
    max_timestamp: Optional[str] = None
    inferred_frequency: Optional[str] = None
    expected_frequency: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_rows": self.input_rows,
            "output_rows": self.output_rows,
            "parsed_timestamp_null_count": self.parsed_timestamp_null_count,
            "dropped_unparseable_rows": self.dropped_unparseable_rows,
            "reordered_rows_detected": self.reordered_rows_detected,
            "duplicate_timestamp_count": self.duplicate_timestamp_count,
            "frequency_gap_count": self.frequency_gap_count,
            "frequency_break_count": self.frequency_break_count,
            "min_timestamp": self.min_timestamp,
            "max_timestamp": self.max_timestamp,
            "inferred_frequency": self.inferred_frequency,
            "expected_frequency": self.expected_frequency,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class TimestampCleaningResult:
    """
    Output container returned by timestamp cleaning.
    """

    dataframe: pd.DataFrame
    report: TimestampCleaningReport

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
class TimestampCleaningConfig:
    """
    Configuration for timestamp cleaning.

    Parameters
    ----------
    parse_policy :
        Policy when timestamps cannot be parsed.
        Supported:
        - "raise"
        - "drop_rows"

    order_policy :
        Policy when timestamps are not sorted ascending.
        Supported:
        - "raise"
        - "sort"
        - "ignore"

    uniqueness_policy :
        Policy when duplicated timestamps are present.
        Supported:
        - "raise"
        - "ignore"

    frequency_policy :
        Policy when expected frequency is violated.
        Supported:
        - "raise"
        - "ignore"

    expected_frequency :
        Optional pandas-compatible frequency string, e.g. "1h", "1H", "4h", "1D".

    assume_utc_for_naive :
        If True, parsed naive timestamps are assumed UTC.

    convert_to_utc_naive :
        If True, timestamps are converted to UTC and timezone information is removed.

    preserve_column_order :
        Keep canonical OHLCV columns first in output.

    keep_extra_columns :
        Preserve non-OHLCV columns.
    """

    parse_policy: Literal["raise", "drop_rows"] = POLICY_RAISE
    order_policy: Literal["raise", "sort", "ignore"] = POLICY_RAISE
    uniqueness_policy: Literal["raise", "ignore"] = POLICY_RAISE
    frequency_policy: Literal["raise", "ignore"] = POLICY_IGNORE
    expected_frequency: Optional[str] = None
    assume_utc_for_naive: bool = True
    convert_to_utc_naive: bool = True
    preserve_column_order: bool = True
    keep_extra_columns: bool = True

    def __post_init__(self) -> None:
        if self.parse_policy not in SUPPORTED_PARSE_POLICIES:
            raise ValidationError(
                "TimestampCleaningConfig.parse_policy is invalid.",
                parse_policy=self.parse_policy,
                supported_policies=sorted(SUPPORTED_PARSE_POLICIES),
            )

        if self.order_policy not in SUPPORTED_ORDER_POLICIES:
            raise ValidationError(
                "TimestampCleaningConfig.order_policy is invalid.",
                order_policy=self.order_policy,
                supported_policies=sorted(SUPPORTED_ORDER_POLICIES),
            )

        if self.uniqueness_policy not in SUPPORTED_UNIQUENESS_POLICIES:
            raise ValidationError(
                "TimestampCleaningConfig.uniqueness_policy is invalid.",
                uniqueness_policy=self.uniqueness_policy,
                supported_policies=sorted(SUPPORTED_UNIQUENESS_POLICIES),
            )

        if self.frequency_policy not in SUPPORTED_FREQUENCY_POLICIES:
            raise ValidationError(
                "TimestampCleaningConfig.frequency_policy is invalid.",
                frequency_policy=self.frequency_policy,
                supported_policies=sorted(SUPPORTED_FREQUENCY_POLICIES),
            )

        if self.expected_frequency is not None:
            normalized = str(self.expected_frequency).strip()
            if not normalized:
                raise ValidationError(
                    "TimestampCleaningConfig.expected_frequency cannot be empty when provided."
                )
            object.__setattr__(self, "expected_frequency", normalized)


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


def _parse_timestamp_series(
    series: pd.Series,
    *,
    assume_utc_for_naive: bool,
    convert_to_utc_naive: bool,
) -> pd.Series:
    """
    Parse a timestamp series into pandas datetime.

    Strategy
    --------
    - parse using pandas.to_datetime with utc depending on config
    - if utc=True, values are normalized to timezone-aware UTC
    - if convert_to_utc_naive=True, timezone is removed afterward
    """
    parsed = pd.to_datetime(
        series,
        errors="coerce",
        utc=assume_utc_for_naive or convert_to_utc_naive,
    )

    if convert_to_utc_naive:
        # If parsed is tz-aware UTC, strip tz info to keep a clean internal axis.
        try:
            parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
        except TypeError:
            # Already naive
            pass
        except AttributeError as exc:
            raise TimestampError(
                "Failed to convert timestamp series to UTC-naive format."
            ) from exc

    return parsed


def _is_monotonic_increasing(series: pd.Series) -> bool:
    return bool(series.is_monotonic_increasing)


def _duplicate_timestamp_count(series: pd.Series) -> int:
    return int(series.duplicated(keep=False).sum())


def _sample_duplicate_timestamps(series: pd.Series, *, max_items: int = 10) -> list[str]:
    duplicated = series[series.duplicated(keep=False)]
    if duplicated.empty:
        return []
    unique_values = pd.Series(duplicated.unique()).sort_values()
    return [value.isoformat() if hasattr(value, "isoformat") else str(value) for value in unique_values.head(max_items)]


def _compute_frequency_diagnostics(
    series: pd.Series,
    *,
    expected_frequency: Optional[str],
) -> tuple[int, int, Optional[str]]:
    """
    Compute diagnostics against expected frequency.

    Returns
    -------
    frequency_gap_count, frequency_break_count, inferred_frequency
    """
    if len(series) < 3:
        return 0, 0, None

    ordered = series.sort_values().reset_index(drop=True)
    inferred_frequency = None
    try:
        inferred_frequency = pd.infer_freq(ordered)
    except (TypeError, ValueError):
        inferred_frequency = None

    if expected_frequency is None:
        return 0, 0, inferred_frequency

    expected_offset = pd.tseries.frequencies.to_offset(expected_frequency)
    deltas = ordered.diff().dropna()

    if deltas.empty:
        return 0, 0, inferred_frequency

    expected_delta = expected_offset.delta if hasattr(expected_offset, "delta") else pd.Timedelta(expected_offset)

    frequency_break_mask = deltas != expected_delta
    frequency_break_count = int(frequency_break_mask.sum())

    frequency_gap_count = int((deltas[frequency_break_mask] > expected_delta).sum())

    return frequency_gap_count, frequency_break_count, inferred_frequency


# ============================================================================
# MAIN CLEANER
# ============================================================================


class TimestampCleaner:
    """
    Deterministic timestamp cleaner and validator for OHLCV datasets.
    """

    def __init__(self, config: Optional[TimestampCleaningConfig] = None) -> None:
        self.config = config or TimestampCleaningConfig()

    def clean(self, data: pd.DataFrame) -> TimestampCleaningResult:
        """
        Clean and validate the timestamp column.

        Raises
        ------
        ValidationError
            If input is invalid.
        TimestampError
            If configured timestamp policies require failure.
        """
        if data is None:
            raise ValidationError("TimestampCleaner.clean received None instead of a DataFrame.")

        if not isinstance(data, pd.DataFrame):
            raise ValidationError(
                "TimestampCleaner.clean expects a pandas DataFrame.",
                received_type=type(data).__name__,
            )

        df = safe_copy_df(data)
        if df is None:
            raise DataCleaningError("Failed to create a defensive dataframe copy.")

        ensure_columns(df, [COL_TIMESTAMP])

        input_rows = int(len(df))

        parsed_timestamp = _parse_timestamp_series(
            df[COL_TIMESTAMP],
            assume_utc_for_naive=self.config.assume_utc_for_naive,
            convert_to_utc_naive=self.config.convert_to_utc_naive,
        )
        parsed_null_count = int(parsed_timestamp.isna().sum())

        df[COL_TIMESTAMP] = parsed_timestamp

        dropped_unparseable_rows = 0
        if parsed_null_count > 0:
            if self.config.parse_policy == POLICY_RAISE:
                sample_index = df.index[df[COL_TIMESTAMP].isna()][:10].tolist()
                raise TimestampError(
                    "Unparseable timestamp values detected.",
                    invalid_row_count=parsed_null_count,
                    sample_bad_index=sample_index,
                )

            null_mask = df[COL_TIMESTAMP].isna()
            dropped_unparseable_rows = int(null_mask.sum())
            df = df.loc[~null_mask].copy()

        reordered_rows_detected = not _is_monotonic_increasing(df[COL_TIMESTAMP])

        if reordered_rows_detected:
            if self.config.order_policy == POLICY_RAISE:
                raise TimestampError(
                    "Timestamp column is not sorted in ascending order.",
                    sample_timestamps=[
                        value.isoformat() if hasattr(value, "isoformat") else str(value)
                        for value in df[COL_TIMESTAMP].head(10).tolist()
                    ],
                )

            if self.config.order_policy == POLICY_SORT:
                df = df.sort_values(COL_TIMESTAMP, kind="mergesort").reset_index(drop=True)

        duplicate_timestamp_count = _duplicate_timestamp_count(df[COL_TIMESTAMP])
        if duplicate_timestamp_count > 0 and self.config.uniqueness_policy == POLICY_RAISE:
            raise TimestampError(
                "Duplicate timestamps detected.",
                duplicate_count=duplicate_timestamp_count,
                sample_duplicate_timestamps=_sample_duplicate_timestamps(df[COL_TIMESTAMP]),
            )

        frequency_gap_count, frequency_break_count, inferred_frequency = _compute_frequency_diagnostics(
            df[COL_TIMESTAMP],
            expected_frequency=self.config.expected_frequency,
        )

        if frequency_break_count > 0 and self.config.expected_frequency is not None:
            if self.config.frequency_policy == POLICY_RAISE:
                raise TimestampError(
                    "Timestamp frequency does not match expected frequency.",
                    expected_frequency=self.config.expected_frequency,
                    frequency_break_count=frequency_break_count,
                    frequency_gap_count=frequency_gap_count,
                    inferred_frequency=inferred_frequency,
                )

        if self.config.preserve_column_order:
            ordered_columns = _canonical_column_order(
                df,
                keep_extra_columns=self.config.keep_extra_columns,
            )
            active_columns = [column for column in ordered_columns if column in df.columns]
            df = df.loc[:, active_columns].copy()
        elif not self.config.keep_extra_columns:
            active_columns = [column for column in OHLCV_COLUMNS if column in df.columns]
            df = df.loc[:, active_columns].copy()

        min_timestamp = None
        max_timestamp = None
        if not df.empty:
            min_value = df[COL_TIMESTAMP].min()
            max_value = df[COL_TIMESTAMP].max()
            min_timestamp = min_value.isoformat() if hasattr(min_value, "isoformat") else str(min_value)
            max_timestamp = max_value.isoformat() if hasattr(max_value, "isoformat") else str(max_value)

        report = TimestampCleaningReport(
            input_rows=input_rows,
            output_rows=int(len(df)),
            parsed_timestamp_null_count=parsed_null_count,
            dropped_unparseable_rows=dropped_unparseable_rows,
            reordered_rows_detected=reordered_rows_detected,
            duplicate_timestamp_count=duplicate_timestamp_count,
            frequency_gap_count=frequency_gap_count,
            frequency_break_count=frequency_break_count,
            min_timestamp=min_timestamp,
            max_timestamp=max_timestamp,
            inferred_frequency=inferred_frequency,
            expected_frequency=self.config.expected_frequency,
            metadata=filter_none_values(
                {
                    "parse_policy": self.config.parse_policy,
                    "order_policy": self.config.order_policy,
                    "uniqueness_policy": self.config.uniqueness_policy,
                    "frequency_policy": self.config.frequency_policy,
                    "assume_utc_for_naive": self.config.assume_utc_for_naive,
                    "convert_to_utc_naive": self.config.convert_to_utc_naive,
                }
            ),
        )
        return TimestampCleaningResult(dataframe=df, report=report)


# ============================================================================
# FUNCTIONAL API
# ============================================================================


def clean_timestamps(
    data: pd.DataFrame,
    *,
    config: Optional[TimestampCleaningConfig] = None,
) -> TimestampCleaningResult:
    """
    Functional wrapper around :class:`TimestampCleaner`.
    """
    return TimestampCleaner(config=config).clean(data)


__all__ = [
    "TimestampCleaningConfig",
    "TimestampCleaningReport",
    "TimestampCleaningResult",
    "TimestampCleaner",
    "clean_timestamps",
]