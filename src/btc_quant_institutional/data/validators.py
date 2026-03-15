
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

import pandas as pd
from pandas.api import types as ptypes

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
from btc_quant_institutional.core.exceptions import (
    DuplicateDataError,
    MissingDataError,
    SchemaError,
    TimestampError,
    ValidationError,
)
from btc_quant_institutional.core.types import MetadataDict
from btc_quant_institutional.core.utils import (
    ensure_columns,
    filter_none_values,
    safe_copy_df,
)
from btc_quant_institutional.data.schemas import (
    DTYPE_ANY,
    DTYPE_BOOLEAN,
    DTYPE_CATEGORY,
    DTYPE_DATETIME,
    DTYPE_FLOAT,
    DTYPE_INTEGER,
    DTYPE_NUMERIC,
    DTYPE_STRING,
    ColumnSchema,
    DatasetSchema,
    DynamicColumnSchema,
    FEATURE_DATA_SCHEMA,
    LABEL_DATA_SCHEMA,
    MARKET_DATA_SCHEMA,
    SIGNAL_DATA_SCHEMA,
)


# ============================================================================
# VALIDATION REPORT MODELS
# ============================================================================


@dataclass(frozen=True)
class ValidationIssue:
    """
    Single validation issue.

    Parameters
    ----------
    level :
        Issue severity. Usually "error" or "warning".
    code :
        Stable machine-readable code.
    message :
        Human-readable message.
    context :
        Optional structured context for logs / debugging.
    """

    level: str
    code: str
    message: str
    context: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        level = str(self.level).strip().lower()
        if level not in {"error", "warning"}:
            raise ValidationError(
                "ValidationIssue.level must be 'error' or 'warning'.",
                level=self.level,
            )
        if not str(self.code).strip():
            raise ValidationError("ValidationIssue.code must be non-empty.")
        if not str(self.message).strip():
            raise ValidationError("ValidationIssue.message must be non-empty.")

        object.__setattr__(self, "level", level)
        object.__setattr__(self, "code", str(self.code).strip())
        object.__setattr__(self, "message", str(self.message).strip())

    @property
    def is_error(self) -> bool:
        return self.level == "error"

    @property
    def is_warning(self) -> bool:
        return self.level == "warning"

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "code": self.code,
            "message": self.message,
            "context": dict(self.context),
        }


@dataclass
class DataFrameValidationReport:
    """
    Structured validation report for a dataframe.

    Parameters
    ----------
    schema_name :
        Logical name of the validated schema.
    row_count :
        Number of rows observed.
    column_count :
        Number of columns observed.
    issues :
        Collected warnings and errors.
    metadata :
        Optional report metadata.
    """

    schema_name: str
    row_count: int
    column_count: int
    issues: list[ValidationIssue] = field(default_factory=list)
    metadata: MetadataDict = field(default_factory=dict)

    @property
    def error_count(self) -> int:
        return sum(1 for issue in self.issues if issue.is_error)

    @property
    def warning_count(self) -> int:
        return sum(1 for issue in self.issues if issue.is_warning)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.is_error]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.is_warning]

    @property
    def is_valid(self) -> bool:
        return self.error_count == 0

    def add_error(self, code: str, message: str, **context: Any) -> None:
        self.issues.append(
            ValidationIssue(
                level="error",
                code=code,
                message=message,
                context=context,
            )
        )

    def add_warning(self, code: str, message: str, **context: Any) -> None:
        self.issues.append(
            ValidationIssue(
                level="warning",
                code=code,
                message=message,
                context=context,
            )
        )

    def raise_for_errors(self) -> None:
        """
        Raise a SchemaError summarizing the report if errors are present.
        """
        if self.is_valid:
            return

        raise SchemaError(
            "DataFrame validation failed.",
            schema_name=self.schema_name,
            row_count=self.row_count,
            column_count=self.column_count,
            error_count=self.error_count,
            warning_count=self.warning_count,
            errors=[issue.to_dict() for issue in self.errors],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_name": self.schema_name,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "is_valid": self.is_valid,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "issues": [issue.to_dict() for issue in self.issues],
            "metadata": dict(self.metadata),
        }


# ============================================================================
# LOW-LEVEL HELPERS
# ============================================================================


def _normalize_dataframe_for_validation(
    data: pd.DataFrame,
    *,
    index_column: str,
) -> pd.DataFrame:
    """
    Return a defensive dataframe copy with explicit index-column semantics.

    If the canonical index column is used as the dataframe index, it is moved
    back to a normal column to avoid hidden validation ambiguity.
    """
    if not isinstance(data, pd.DataFrame):
        raise ValidationError("Input data must be a pandas DataFrame.", data_type=type(data).__name__)

    df = safe_copy_df(data)
    if df is None:
        raise ValidationError("Input dataframe must not be None.")

    if index_column not in df.columns and df.index.name == index_column:
        df = df.reset_index()

    return df


def _infer_dtype_family(series: pd.Series) -> str:
    """
    Infer a coarse dtype family from a pandas Series.
    """
    if ptypes.is_datetime64_any_dtype(series.dtype) or ptypes.is_datetime64tz_dtype(series.dtype):
        return DTYPE_DATETIME
    if ptypes.is_bool_dtype(series.dtype):
        return DTYPE_BOOLEAN
    if ptypes.is_integer_dtype(series.dtype):
        return DTYPE_INTEGER
    if ptypes.is_float_dtype(series.dtype):
        return DTYPE_FLOAT
    if ptypes.is_numeric_dtype(series.dtype):
        return DTYPE_NUMERIC
    if ptypes.is_categorical_dtype(series.dtype):
        return DTYPE_CATEGORY
    if ptypes.is_string_dtype(series.dtype) or ptypes.is_object_dtype(series.dtype):
        return DTYPE_STRING
    return DTYPE_ANY


def _dtype_matches(series: pd.Series, expected_dtype: str) -> bool:
    """
    Return whether a series is compatible with an expected coarse dtype family.
    """
    expected = str(expected_dtype).strip().lower()

    if expected == DTYPE_ANY:
        return True
    if expected == DTYPE_DATETIME:
        return (
            ptypes.is_datetime64_any_dtype(series.dtype)
            or ptypes.is_datetime64tz_dtype(series.dtype)
        )
    if expected == DTYPE_BOOLEAN:
        return ptypes.is_bool_dtype(series.dtype)
    if expected == DTYPE_INTEGER:
        return ptypes.is_integer_dtype(series.dtype)
    if expected == DTYPE_FLOAT:
        return ptypes.is_float_dtype(series.dtype)
    if expected == DTYPE_NUMERIC:
        return ptypes.is_numeric_dtype(series.dtype)
    if expected == DTYPE_CATEGORY:
        return ptypes.is_categorical_dtype(series.dtype)
    if expected == DTYPE_STRING:
        return ptypes.is_string_dtype(series.dtype) or ptypes.is_object_dtype(series.dtype)

    return True


def _non_null_unique_values(series: pd.Series) -> list[str]:
    """
    Return normalized distinct non-null string values in order of appearance.
    """
    cleaned = series.dropna()
    if cleaned.empty:
        return []
    values = cleaned.astype(str).str.strip()
    values = values[values != ""]
    return values.drop_duplicates().tolist()


def _add_dtype_issue_if_needed(
    report: DataFrameValidationReport,
    *,
    column_name: str,
    series: pd.Series,
    expected_dtype: str,
) -> None:
    if _dtype_matches(series, expected_dtype):
        return

    report.add_error(
        code="dtype_mismatch",
        message="Column dtype is incompatible with schema expectation.",
        column_name=column_name,
        expected_dtype=expected_dtype,
        actual_dtype=str(series.dtype),
        inferred_family=_infer_dtype_family(series),
    )


# ============================================================================
# STRUCTURAL VALIDATION
# ============================================================================


def validate_column_set(
    columns: Iterable[str],
    schema: DatasetSchema,
) -> DataFrameValidationReport:
    """
    Validate only the column set against a dataset schema.
    """
    normalized_columns = [str(column) for column in columns]
    report = DataFrameValidationReport(
        schema_name=schema.name,
        row_count=0,
        column_count=len(normalized_columns),
    )

    if schema.require_unique_columns:
        duplicates = sorted(
            {name for name in normalized_columns if normalized_columns.count(name) > 1}
        )
        if duplicates:
            report.add_error(
                code="duplicate_columns",
                message="Duplicate column names detected.",
                duplicate_columns=duplicates,
            )

    missing_required = schema.resolve_missing_required_columns(normalized_columns)
    if missing_required:
        report.add_error(
            code="missing_required_columns",
            message="Required exact columns are missing.",
            missing_columns=missing_required,
        )

    missing_dynamic = schema.resolve_missing_dynamic_requirements(normalized_columns)
    if missing_dynamic:
        report.add_error(
            code="missing_dynamic_columns",
            message="Required dynamic column prefixes are not sufficiently represented.",
            missing_dynamic_requirements=missing_dynamic,
        )

    if not schema.allow_extra_columns:
        unknown = schema.resolve_unknown_columns(normalized_columns)
        if unknown:
            report.add_error(
                code="unknown_columns",
                message="Unsupported extra columns detected.",
                unknown_columns=unknown,
            )

    return report


def _validate_exact_column_rules(
    df: pd.DataFrame,
    schema: DatasetSchema,
    report: DataFrameValidationReport,
) -> None:
    for column_rule in schema.exact_columns:
        if column_rule.name not in df.columns:
            continue

        series = df[column_rule.name]
        _add_dtype_issue_if_needed(
            report,
            column_name=column_rule.name,
            series=series,
            expected_dtype=column_rule.dtype,
        )

        if not column_rule.nullable and series.isna().any():
            report.add_error(
                code="nullability_violation",
                message="Non-nullable column contains null values.",
                column_name=column_rule.name,
                null_count=int(series.isna().sum()),
            )

        if column_rule.allowed_values:
            values = series.dropna().tolist()
            invalid_values = sorted({value for value in values if value not in column_rule.allowed_values})
            if invalid_values:
                report.add_error(
                    code="invalid_allowed_values",
                    message="Column contains values outside the allowed set.",
                    column_name=column_rule.name,
                    invalid_values=invalid_values,
                    allowed_values=list(column_rule.allowed_values),
                )

        if column_rule.min_value is not None and ptypes.is_numeric_dtype(series.dtype):
            invalid = series.dropna() < column_rule.min_value
            if bool(invalid.any()):
                report.add_error(
                    code="min_value_violation",
                    message="Numeric column contains values below its minimum bound.",
                    column_name=column_rule.name,
                    min_value=column_rule.min_value,
                    invalid_count=int(invalid.sum()),
                )

        if column_rule.max_value is not None and ptypes.is_numeric_dtype(series.dtype):
            invalid = series.dropna() > column_rule.max_value
            if bool(invalid.any()):
                report.add_error(
                    code="max_value_violation",
                    message="Numeric column contains values above its maximum bound.",
                    column_name=column_rule.name,
                    max_value=column_rule.max_value,
                    invalid_count=int(invalid.sum()),
                )


def _validate_dynamic_column_rules(
    df: pd.DataFrame,
    schema: DatasetSchema,
    report: DataFrameValidationReport,
) -> None:
    for rule in schema.dynamic_columns:
        matching_columns = rule.filter_matching(df.columns)

        if len(matching_columns) < rule.min_count:
            report.add_error(
                code="dynamic_min_count_violation",
                message="Dynamic prefix does not have enough matching columns.",
                prefix=rule.prefix,
                min_count=rule.min_count,
                actual_count=len(matching_columns),
            )
            continue

        for column_name in matching_columns:
            series = df[column_name]
            _add_dtype_issue_if_needed(
                report,
                column_name=column_name,
                series=series,
                expected_dtype=rule.dtype,
            )

            if not rule.nullable and series.isna().any():
                report.add_error(
                    code="dynamic_nullability_violation",
                    message="Dynamic column contains null values but rule is non-nullable.",
                    column_name=column_name,
                    prefix=rule.prefix,
                    null_count=int(series.isna().sum()),
                )


# ============================================================================
# TIMESTAMP VALIDATION
# ============================================================================


def _validate_timestamp_integrity(
    df: pd.DataFrame,
    schema: DatasetSchema,
    report: DataFrameValidationReport,
) -> None:
    if schema.index_column not in df.columns:
        report.add_error(
            code="missing_index_column",
            message="Schema index column is missing from dataframe.",
            index_column=schema.index_column,
        )
        return

    timestamp_series = pd.to_datetime(df[schema.index_column], utc=True, errors="coerce")

    invalid_count = int(timestamp_series.isna().sum())
    if invalid_count > 0:
        report.add_error(
            code="invalid_timestamps",
            message="Timestamp column contains invalid values.",
            index_column=schema.index_column,
            invalid_count=invalid_count,
        )
        return

    if schema.require_monotonic_time and not timestamp_series.is_monotonic_increasing:
        report.add_error(
            code="non_monotonic_timestamps",
            message="Timestamp column is not monotonic increasing.",
            index_column=schema.index_column,
        )

    if schema.require_unique_time:
        duplicate_count = int(timestamp_series.duplicated().sum())
        if duplicate_count > 0:
            report.add_error(
                code="duplicate_timestamps",
                message="Timestamp column contains duplicated values.",
                index_column=schema.index_column,
                duplicate_count=duplicate_count,
            )

    timezone = str(schema.timezone).strip()
    if timezone and timezone.upper() == "UTC":
        # Because we coerce with utc=True, all valid timestamps should be UTC-aware.
        if getattr(timestamp_series.dt, "tz", None) is None:
            report.add_error(
                code="timestamp_timezone_mismatch",
                message="Timestamp column is expected to be UTC-aware.",
                index_column=schema.index_column,
                expected_timezone="UTC",
            )


# ============================================================================
# MARKET-DATA SEMANTIC VALIDATION
# ============================================================================


def _validate_market_data_semantics(
    df: pd.DataFrame,
    report: DataFrameValidationReport,
) -> None:
    required = [COL_OPEN, COL_HIGH, COL_LOW, COL_CLOSE, COL_VOLUME]
    try:
        ensure_columns(df, required)
    except ValidationError:
        return

    numeric = df[required].copy()
    for column in required:
        numeric[column] = pd.to_numeric(numeric[column], errors="coerce")

    invalid_numeric = {
        column: int(numeric[column].isna().sum())
        for column in required
        if numeric[column].isna().any()
    }
    if invalid_numeric:
        report.add_error(
            code="non_numeric_ohlcv",
            message="OHLCV columns contain non-numeric values.",
            invalid_counts=invalid_numeric,
        )
        return

    for column in (COL_OPEN, COL_HIGH, COL_LOW, COL_CLOSE):
        invalid = numeric[column] <= 0
        if bool(invalid.any()):
            report.add_error(
                code="non_positive_price",
                message="Price column contains non-positive values.",
                column_name=column,
                invalid_count=int(invalid.sum()),
            )

    negative_volume = numeric[COL_VOLUME] < 0
    if bool(negative_volume.any()):
        report.add_error(
            code="negative_volume",
            message="Volume column contains negative values.",
            invalid_count=int(negative_volume.sum()),
        )

    high_invalid = (
        (numeric[COL_HIGH] < numeric[COL_OPEN])
        | (numeric[COL_HIGH] < numeric[COL_CLOSE])
        | (numeric[COL_HIGH] < numeric[COL_LOW])
    )
    if bool(high_invalid.any()):
        report.add_error(
            code="invalid_high_relationship",
            message="High price is inconsistent with open/close/low.",
            invalid_count=int(high_invalid.sum()),
        )

    low_invalid = (
        (numeric[COL_LOW] > numeric[COL_OPEN])
        | (numeric[COL_LOW] > numeric[COL_CLOSE])
        | (numeric[COL_LOW] > numeric[COL_HIGH])
    )
    if bool(low_invalid.any()):
        report.add_error(
            code="invalid_low_relationship",
            message="Low price is inconsistent with open/close/high.",
            invalid_count=int(low_invalid.sum()),
        )

    for metadata_column in (COL_SYMBOL, COL_TIMEFRAME, COL_EXCHANGE):
        if metadata_column in df.columns:
            values = _non_null_unique_values(df[metadata_column])
            if len(values) > 1:
                report.add_warning(
                    code="multiple_metadata_values",
                    message="Metadata column contains multiple distinct values.",
                    column_name=metadata_column,
                    distinct_values=values,
                )


# ============================================================================
# PUBLIC DATAFRAME VALIDATION API
# ============================================================================


def validate_dataframe(
    data: pd.DataFrame,
    schema: DatasetSchema,
    *,
    raise_on_error: bool = True,
    enforce_non_empty: bool = True,
) -> DataFrameValidationReport:
    """
    Validate a dataframe against a dataset schema.

    Parameters
    ----------
    data :
        Dataframe to validate.
    schema :
        Target dataset schema.
    raise_on_error :
        If True, raise a SchemaError on validation failure.
    enforce_non_empty :
        If True, empty datasets are treated as invalid.

    Returns
    -------
    DataFrameValidationReport
        Structured validation outcome.
    """
    df = _normalize_dataframe_for_validation(data, index_column=schema.index_column)

    report = DataFrameValidationReport(
        schema_name=schema.name,
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
    )

    if enforce_non_empty and df.empty:
        report.add_error(
            code="empty_dataframe",
            message="DataFrame is empty.",
        )
        if raise_on_error:
            report.raise_for_errors()
        return report

    structural_report = validate_column_set(df.columns, schema)
    report.issues.extend(structural_report.issues)

    _validate_exact_column_rules(df, schema, report)
    _validate_dynamic_column_rules(df, schema, report)
    _validate_timestamp_integrity(df, schema, report)

    if schema.name == MARKET_DATA_SCHEMA.name:
        _validate_market_data_semantics(df, report)

    if raise_on_error:
        report.raise_for_errors()

    return report


def validate_market_data_dataframe(
    data: pd.DataFrame,
    *,
    raise_on_error: bool = True,
    enforce_non_empty: bool = True,
) -> DataFrameValidationReport:
    """
    Validate a dataframe as canonical market data.
    """
    return validate_dataframe(
        data=data,
        schema=MARKET_DATA_SCHEMA,
        raise_on_error=raise_on_error,
        enforce_non_empty=enforce_non_empty,
    )


def validate_feature_dataframe(
    data: pd.DataFrame,
    *,
    raise_on_error: bool = True,
    enforce_non_empty: bool = True,
) -> DataFrameValidationReport:
    """
    Validate a dataframe as canonical feature data.
    """
    return validate_dataframe(
        data=data,
        schema=FEATURE_DATA_SCHEMA,
        raise_on_error=raise_on_error,
        enforce_non_empty=enforce_non_empty,
    )


def validate_label_dataframe(
    data: pd.DataFrame,
    *,
    raise_on_error: bool = True,
    enforce_non_empty: bool = True,
) -> DataFrameValidationReport:
    """
    Validate a dataframe as canonical label data.
    """
    return validate_dataframe(
        data=data,
        schema=LABEL_DATA_SCHEMA,
        raise_on_error=raise_on_error,
        enforce_non_empty=enforce_non_empty,
    )


def validate_signal_dataframe(
    data: pd.DataFrame,
    *,
    raise_on_error: bool = True,
    enforce_non_empty: bool = True,
) -> DataFrameValidationReport:
    """
    Validate a dataframe as canonical signal data.
    """
    return validate_dataframe(
        data=data,
        schema=SIGNAL_DATA_SCHEMA,
        raise_on_error=raise_on_error,
        enforce_non_empty=enforce_non_empty,
    )


# ============================================================================
# ASSERT-STYLE HELPERS
# ============================================================================


def assert_required_columns(data: pd.DataFrame, required_columns: Iterable[str]) -> None:
    """
    Assert that required columns exist.

    Raises
    ------
    MissingDataError
        If one or more columns are missing.
    """
    required = [str(column) for column in required_columns]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise MissingDataError(
            "Required columns are missing.",
            missing_columns=missing,
            available_columns=list(data.columns),
        )


def assert_unique_columns(data: pd.DataFrame) -> None:
    """
    Assert that dataframe column names are unique.

    Raises
    ------
    DuplicateDataError
        If duplicated column names are found.
    """
    duplicates = sorted({str(col) for col in data.columns if list(data.columns).count(col) > 1})
    if duplicates:
        raise DuplicateDataError(
            "Duplicated dataframe columns detected.",
            duplicate_columns=duplicates,
        )


def assert_timestamp_column_valid(
    data: pd.DataFrame,
    *,
    timestamp_column: str = COL_TIMESTAMP,
    require_monotonic: bool = True,
    require_unique: bool = True,
) -> pd.Series:
    """
    Assert that the timestamp column is present and valid.

    Returns
    -------
    pd.Series
        Parsed UTC timestamp series.
    """
    if timestamp_column not in data.columns and data.index.name == timestamp_column:
        data = data.reset_index()

    if timestamp_column not in data.columns:
        raise TimestampError(
            "Timestamp column is missing.",
            timestamp_column=timestamp_column,
        )

    parsed = pd.to_datetime(data[timestamp_column], utc=True, errors="coerce")
    invalid_count = int(parsed.isna().sum())
    if invalid_count > 0:
        raise TimestampError(
            "Timestamp column contains invalid values.",
            timestamp_column=timestamp_column,
            invalid_count=invalid_count,
        )

    if require_monotonic and not parsed.is_monotonic_increasing:
        raise TimestampError(
            "Timestamp column is not monotonic increasing.",
            timestamp_column=timestamp_column,
        )

    if require_unique:
        duplicate_count = int(parsed.duplicated().sum())
        if duplicate_count > 0:
            raise TimestampError(
                "Timestamp column contains duplicates.",
                timestamp_column=timestamp_column,
                duplicate_count=duplicate_count,
            )

    return parsed


def assert_ohlcv_integrity(data: pd.DataFrame) -> None:
    """
    Assert structural and semantic integrity for OHLCV datasets.

    Raises
    ------
    SchemaError
        If OHLCV semantics are violated.
    """
    report = validate_market_data_dataframe(data, raise_on_error=False)
    semantic_error_codes = {
        "non_numeric_ohlcv",
        "non_positive_price",
        "negative_volume",
        "invalid_high_relationship",
        "invalid_low_relationship",
    }
    semantic_errors = [issue.to_dict() for issue in report.errors if issue.code in semantic_error_codes]
    if semantic_errors:
        raise SchemaError(
            "OHLCV integrity validation failed.",
            errors=semantic_errors,
        )


# ============================================================================
# SCHEMA INSPECTION HELPERS
# ============================================================================


def collect_schema_column_expectations(schema: DatasetSchema) -> dict[str, Any]:
    """
    Return a compact dictionary describing expected columns for a schema.
    """
    return {
        "schema_name": schema.name,
        "index_column": schema.index_column,
        "required_exact_columns": list(schema.required_exact_columns),
        "optional_exact_columns": list(schema.optional_exact_columns),
        "dynamic_prefixes": list(schema.dynamic_prefixes),
        "allow_extra_columns": schema.allow_extra_columns,
    }


def summarize_dataframe_against_schema(
    data: pd.DataFrame,
    schema: DatasetSchema,
) -> dict[str, Any]:
    """
    Return a lightweight diagnostic summary without raising.
    """
    df = _normalize_dataframe_for_validation(data, index_column=schema.index_column)
    report = validate_dataframe(df, schema, raise_on_error=False)

    return {
        "shape": tuple(df.shape),
        "schema": collect_schema_column_expectations(schema),
        "report": report.to_dict(),
    }


__all__ = [
    "ValidationIssue",
    "DataFrameValidationReport",
    "validate_column_set",
    "validate_dataframe",
    "validate_market_data_dataframe",
    "validate_feature_dataframe",
    "validate_label_dataframe",
    "validate_signal_dataframe",
    "assert_required_columns",
    "assert_unique_columns",
    "assert_timestamp_column_valid",
    "assert_ohlcv_integrity",
    "collect_schema_column_expectations",
    "summarize_dataframe_against_schema",
]