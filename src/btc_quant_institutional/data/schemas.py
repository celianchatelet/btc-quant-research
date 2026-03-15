
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from btc_quant_institutional.core.constants import (
    COL_TIMESTAMP,
    COL_OPEN,
    COL_HIGH,
    COL_LOW,
    COL_CLOSE,
    COL_VOLUME,
    COL_SYMBOL,
    COL_TIMEFRAME,
    COL_EXCHANGE,
    FEATURE_PREFIX,
    LABEL_PREFIX,
    SIGNAL_PREFIX,
    OHLCV_COLUMNS,
    OHLCV_COLUMNS_WITH_METADATA,
)
from btc_quant_institutional.core.exceptions import SchemaError, ValidationError
from btc_quant_institutional.core.types import ColumnList, MetadataDict
from btc_quant_institutional.core.utils import filter_none_values


# ============================================================================
# TYPE FAMILY CONSTANTS
# ============================================================================

DTYPE_ANY = "any"
DTYPE_STRING = "string"
DTYPE_BOOLEAN = "boolean"
DTYPE_INTEGER = "integer"
DTYPE_FLOAT = "float"
DTYPE_NUMERIC = "numeric"
DTYPE_DATETIME = "datetime"
DTYPE_CATEGORY = "category"


# ============================================================================
# COLUMN SCHEMA
# ============================================================================


@dataclass(frozen=True)
class ColumnSchema:
    """
    Schema contract for a single exact column.

    Parameters
    ----------
    name :
        Exact canonical column name.
    dtype :
        Descriptive dtype family.
    required :
        Whether the column must be present.
    nullable :
        Whether null values are allowed.
    is_index :
        Whether this column is intended to be used as the dataframe index.
    description :
        Human-readable description.
    allowed_values :
        Optional finite set of allowed values.
    min_value / max_value :
        Optional numeric bounds metadata.
    metadata :
        Extensible schema metadata.
    """

    name: str
    dtype: str = DTYPE_ANY
    required: bool = True
    nullable: bool = False
    is_index: bool = False
    description: Optional[str] = None
    allowed_values: tuple[Any, ...] = field(default_factory=tuple)
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalized_name = str(self.name).strip()
        if not normalized_name:
            raise ValidationError("ColumnSchema.name must be a non-empty string.")

        if " " in normalized_name:
            raise ValidationError(
                "ColumnSchema.name must not contain spaces.",
                column_name=normalized_name,
            )

        dtype_value = str(self.dtype).strip().lower()
        if not dtype_value:
            raise ValidationError(
                "ColumnSchema.dtype must be a non-empty string.",
                column_name=normalized_name,
            )

        if self.min_value is not None and self.max_value is not None:
            if self.min_value > self.max_value:
                raise ValidationError(
                    "ColumnSchema.min_value cannot be greater than max_value.",
                    column_name=normalized_name,
                    min_value=self.min_value,
                    max_value=self.max_value,
                )

        object.__setattr__(self, "name", normalized_name)
        object.__setattr__(self, "dtype", dtype_value)

    def matches(self, column_name: str) -> bool:
        """Return whether the exact column matches this schema."""
        return str(column_name) == self.name

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "name": self.name,
            "dtype": self.dtype,
            "required": self.required,
            "nullable": self.nullable,
            "is_index": self.is_index,
            **filter_none_values(
                {
                    "description": self.description,
                    "min_value": self.min_value,
                    "max_value": self.max_value,
                }
            ),
            "allowed_values": list(self.allowed_values),
            "metadata": dict(self.metadata),
        }


# ============================================================================
# DYNAMIC / PREFIX COLUMN SCHEMA
# ============================================================================


@dataclass(frozen=True)
class DynamicColumnSchema:
    """
    Schema contract for dynamically generated columns sharing a common prefix.

    This is especially useful for:
    - engineered features: ``feat_*``
    - labels: ``label_*``
    - signals: ``signal_*``

    Parameters
    ----------
    prefix :
        Required prefix for matching dynamic columns.
    dtype :
        Descriptive dtype family for matching columns.
    nullable :
        Whether nulls are allowed in the matched dynamic columns.
    min_count :
        Minimum number of columns with this prefix required in a dataset.
    description :
        Human-readable description.
    metadata :
        Extensible metadata.
    """

    prefix: str
    dtype: str = DTYPE_NUMERIC
    nullable: bool = True
    min_count: int = 1
    description: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalized_prefix = str(self.prefix).strip()
        if not normalized_prefix:
            raise ValidationError("DynamicColumnSchema.prefix must be non-empty.")

        if " " in normalized_prefix:
            raise ValidationError(
                "DynamicColumnSchema.prefix must not contain spaces.",
                prefix=normalized_prefix,
            )

        if self.min_count < 0:
            raise ValidationError(
                "DynamicColumnSchema.min_count must be >= 0.",
                prefix=normalized_prefix,
                min_count=self.min_count,
            )

        dtype_value = str(self.dtype).strip().lower()
        if not dtype_value:
            raise ValidationError(
                "DynamicColumnSchema.dtype must be non-empty.",
                prefix=normalized_prefix,
            )

        object.__setattr__(self, "prefix", normalized_prefix)
        object.__setattr__(self, "dtype", dtype_value)

    def matches(self, column_name: str) -> bool:
        """Return whether a column name belongs to this dynamic schema."""
        return str(column_name).startswith(self.prefix)

    def filter_matching(self, columns: Iterable[str]) -> list[str]:
        """Return matching columns from an iterable."""
        return [str(column) for column in columns if self.matches(str(column))]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "prefix": self.prefix,
            "dtype": self.dtype,
            "nullable": self.nullable,
            "min_count": self.min_count,
            **filter_none_values({"description": self.description}),
            "metadata": dict(self.metadata),
        }


# ============================================================================
# DATASET SCHEMA
# ============================================================================


@dataclass(frozen=True)
class DatasetSchema:
    """
    Canonical schema contract for a dataset.

    Parameters
    ----------
    name :
        Logical schema name.
    description :
        Human-readable description.
    exact_columns :
        Exact columns supported by the dataset.
    dynamic_columns :
        Prefix-based dynamic column rules.
    index_column :
        Canonical timestamp/index column name.
    allow_extra_columns :
        Whether unmatched columns are allowed.
    require_unique_columns :
        Whether duplicated column names are forbidden.
    require_monotonic_time :
        Whether time is expected to be strictly non-decreasing.
    require_unique_time :
        Whether timestamps are expected to be unique.
    timezone :
        Expected timezone string for the timestamp column/index.
    metadata :
        Extensible schema metadata.
    """

    name: str
    description: Optional[str] = None
    exact_columns: tuple[ColumnSchema, ...] = field(default_factory=tuple)
    dynamic_columns: tuple[DynamicColumnSchema, ...] = field(default_factory=tuple)
    index_column: str = COL_TIMESTAMP
    allow_extra_columns: bool = False
    require_unique_columns: bool = True
    require_monotonic_time: bool = True
    require_unique_time: bool = True
    timezone: str = "UTC"
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalized_name = str(self.name).strip()
        if not normalized_name:
            raise ValidationError("DatasetSchema.name must be a non-empty string.")

        normalized_index = str(self.index_column).strip()
        if not normalized_index:
            raise ValidationError(
                "DatasetSchema.index_column must be a non-empty string.",
                schema_name=normalized_name,
            )

        exact_names = [column.name for column in self.exact_columns]
        duplicate_exact = {name for name in exact_names if exact_names.count(name) > 1}
        if duplicate_exact:
            raise SchemaError(
                "DatasetSchema.exact_columns contains duplicate names.",
                schema_name=normalized_name,
                duplicate_columns=sorted(duplicate_exact),
            )

        dynamic_prefixes = [rule.prefix for rule in self.dynamic_columns]
        duplicate_prefixes = {
            prefix for prefix in dynamic_prefixes if dynamic_prefixes.count(prefix) > 1
        }
        if duplicate_prefixes:
            raise SchemaError(
                "DatasetSchema.dynamic_columns contains duplicate prefixes.",
                schema_name=normalized_name,
                duplicate_prefixes=sorted(duplicate_prefixes),
            )

        index_matches = [column for column in self.exact_columns if column.name == normalized_index]
        if index_matches:
            if sum(1 for column in index_matches if column.is_index) > 1:
                raise SchemaError(
                    "DatasetSchema has multiple index columns marked as is_index=True.",
                    schema_name=normalized_name,
                    index_column=normalized_index,
                )

        object.__setattr__(self, "name", normalized_name)
        object.__setattr__(self, "index_column", normalized_index)
        object.__setattr__(self, "timezone", str(self.timezone).strip() or "UTC")

    @property
    def exact_column_names(self) -> tuple[str, ...]:
        """Return exact column names in schema order."""
        return tuple(column.name for column in self.exact_columns)

    @property
    def required_exact_columns(self) -> tuple[str, ...]:
        """Return exact required columns."""
        return tuple(column.name for column in self.exact_columns if column.required)

    @property
    def optional_exact_columns(self) -> tuple[str, ...]:
        """Return exact optional columns."""
        return tuple(column.name for column in self.exact_columns if not column.required)

    @property
    def dynamic_prefixes(self) -> tuple[str, ...]:
        """Return all dynamic prefixes."""
        return tuple(rule.prefix for rule in self.dynamic_columns)

    def get_exact_column(self, name: str) -> Optional[ColumnSchema]:
        """Return the exact column schema for a name, if present."""
        lookup = str(name)
        for column in self.exact_columns:
            if column.name == lookup:
                return column
        return None

    def get_dynamic_rule_for_column(self, name: str) -> Optional[DynamicColumnSchema]:
        """Return the matching dynamic rule for a column name, if any."""
        lookup = str(name)
        for rule in self.dynamic_columns:
            if rule.matches(lookup):
                return rule
        return None

    def is_supported_column(self, name: str) -> bool:
        """Return whether a column is supported by this dataset schema."""
        return self.get_exact_column(name) is not None or self.get_dynamic_rule_for_column(name) is not None

    def resolve_unknown_columns(self, columns: Iterable[str]) -> list[str]:
        """Return columns not covered by the schema."""
        return [str(column) for column in columns if not self.is_supported_column(str(column))]

    def resolve_missing_required_columns(self, columns: Iterable[str]) -> list[str]:
        """Return missing exact required columns."""
        observed = {str(column) for column in columns}
        return [name for name in self.required_exact_columns if name not in observed]

    def resolve_dynamic_matches(self, columns: Iterable[str]) -> dict[str, list[str]]:
        """Return matching columns for each dynamic prefix."""
        observed = [str(column) for column in columns]
        return {rule.prefix: rule.filter_matching(observed) for rule in self.dynamic_columns}

    def resolve_missing_dynamic_requirements(self, columns: Iterable[str]) -> dict[str, int]:
        """
        Return missing counts for dynamic prefix rules.

        Example
        -------
        If a rule requires at least 1 ``feat_`` column and none is present,
        the returned dictionary contains: ``{"feat_": 1}``.
        """
        missing: dict[str, int] = {}
        for rule in self.dynamic_columns:
            count = len(rule.filter_matching(columns))
            if count < rule.min_count:
                missing[rule.prefix] = rule.min_count - count
        return missing

    def validate_column_set(self, columns: Iterable[str]) -> None:
        """
        Validate a plain set/list of columns against the schema contract.

        This is intentionally structural only:
        - presence / absence
        - exact vs dynamic coverage
        - no full dtype/time validation here
        """
        normalized_columns = [str(column) for column in columns]

        if self.require_unique_columns and len(normalized_columns) != len(set(normalized_columns)):
            duplicates = sorted(
                {name for name in normalized_columns if normalized_columns.count(name) > 1}
            )
            raise SchemaError(
                "Dataset contains duplicate column names.",
                schema_name=self.name,
                duplicate_columns=duplicates,
            )

        missing_required = self.resolve_missing_required_columns(normalized_columns)
        if missing_required:
            raise SchemaError(
                "Dataset is missing required exact columns.",
                schema_name=self.name,
                missing_columns=missing_required,
            )

        missing_dynamic = self.resolve_missing_dynamic_requirements(normalized_columns)
        if missing_dynamic:
            raise SchemaError(
                "Dataset is missing required dynamic columns.",
                schema_name=self.name,
                missing_dynamic_requirements=missing_dynamic,
            )

        if not self.allow_extra_columns:
            unknown = self.resolve_unknown_columns(normalized_columns)
            if unknown:
                raise SchemaError(
                    "Dataset contains unsupported extra columns.",
                    schema_name=self.name,
                    unknown_columns=unknown,
                )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "name": self.name,
            **filter_none_values({"description": self.description}),
            "index_column": self.index_column,
            "allow_extra_columns": self.allow_extra_columns,
            "require_unique_columns": self.require_unique_columns,
            "require_monotonic_time": self.require_monotonic_time,
            "require_unique_time": self.require_unique_time,
            "timezone": self.timezone,
            "exact_columns": [column.to_dict() for column in self.exact_columns],
            "dynamic_columns": [rule.to_dict() for rule in self.dynamic_columns],
            "metadata": dict(self.metadata),
        }


# ============================================================================
# EXACT COLUMN DEFINITIONS
# ============================================================================

TIMESTAMP_COLUMN = ColumnSchema(
    name=COL_TIMESTAMP,
    dtype=DTYPE_DATETIME,
    required=True,
    nullable=False,
    is_index=True,
    description="Canonical UTC event/bar timestamp.",
)

OPEN_COLUMN = ColumnSchema(
    name=COL_OPEN,
    dtype=DTYPE_FLOAT,
    required=True,
    nullable=False,
    description="Open price.",
    min_value=0.0,
)

HIGH_COLUMN = ColumnSchema(
    name=COL_HIGH,
    dtype=DTYPE_FLOAT,
    required=True,
    nullable=False,
    description="High price.",
    min_value=0.0,
)

LOW_COLUMN = ColumnSchema(
    name=COL_LOW,
    dtype=DTYPE_FLOAT,
    required=True,
    nullable=False,
    description="Low price.",
    min_value=0.0,
)

CLOSE_COLUMN = ColumnSchema(
    name=COL_CLOSE,
    dtype=DTYPE_FLOAT,
    required=True,
    nullable=False,
    description="Close price.",
    min_value=0.0,
)

VOLUME_COLUMN = ColumnSchema(
    name=COL_VOLUME,
    dtype=DTYPE_FLOAT,
    required=True,
    nullable=False,
    description="Traded volume.",
    min_value=0.0,
)

SYMBOL_COLUMN = ColumnSchema(
    name=COL_SYMBOL,
    dtype=DTYPE_STRING,
    required=False,
    nullable=False,
    description="Logical market symbol, e.g. BTCUSDT.",
)

TIMEFRAME_COLUMN = ColumnSchema(
    name=COL_TIMEFRAME,
    dtype=DTYPE_STRING,
    required=False,
    nullable=False,
    description="Sampling timeframe, e.g. 1h.",
)

EXCHANGE_COLUMN = ColumnSchema(
    name=COL_EXCHANGE,
    dtype=DTYPE_STRING,
    required=False,
    nullable=False,
    description="Exchange / venue identifier.",
)


# ============================================================================
# DYNAMIC COLUMN DEFINITIONS
# ============================================================================

FEATURE_DYNAMIC_COLUMNS = DynamicColumnSchema(
    prefix=FEATURE_PREFIX,
    dtype=DTYPE_NUMERIC,
    nullable=True,
    min_count=1,
    description="Engineered research feature columns.",
)

LABEL_DYNAMIC_COLUMNS = DynamicColumnSchema(
    prefix=LABEL_PREFIX,
    dtype=DTYPE_NUMERIC,
    nullable=True,
    min_count=1,
    description="Supervised target / label columns.",
)

SIGNAL_DYNAMIC_COLUMNS = DynamicColumnSchema(
    prefix=SIGNAL_PREFIX,
    dtype=DTYPE_NUMERIC,
    nullable=True,
    min_count=1,
    description="Trading signal columns.",
)


# ============================================================================
# CANONICAL DATASET SCHEMAS
# ============================================================================

MARKET_DATA_SCHEMA = DatasetSchema(
    name="market_data",
    description="Canonical OHLCV market dataset with optional instrument metadata.",
    exact_columns=(
        TIMESTAMP_COLUMN,
        OPEN_COLUMN,
        HIGH_COLUMN,
        LOW_COLUMN,
        CLOSE_COLUMN,
        VOLUME_COLUMN,
        SYMBOL_COLUMN,
        TIMEFRAME_COLUMN,
        EXCHANGE_COLUMN,
    ),
    dynamic_columns=(),
    index_column=COL_TIMESTAMP,
    allow_extra_columns=False,
    require_unique_columns=True,
    require_monotonic_time=True,
    require_unique_time=True,
    timezone="UTC",
    metadata={
        "dataset_kind": "ohlcv",
        "canonical_columns": list(OHLCV_COLUMNS),
        "canonical_columns_with_metadata": list(OHLCV_COLUMNS_WITH_METADATA),
    },
)

FEATURE_DATA_SCHEMA = DatasetSchema(
    name="feature_data",
    description=(
        "Canonical engineered-feature dataset with timestamp, optional market "
        "metadata, and one or more feat_* columns."
    ),
    exact_columns=(
        TIMESTAMP_COLUMN,
        SYMBOL_COLUMN,
        TIMEFRAME_COLUMN,
        EXCHANGE_COLUMN,
    ),
    dynamic_columns=(FEATURE_DYNAMIC_COLUMNS,),
    index_column=COL_TIMESTAMP,
    allow_extra_columns=False,
    require_unique_columns=True,
    require_monotonic_time=True,
    require_unique_time=True,
    timezone="UTC",
    metadata={"dataset_kind": "features"},
)

LABEL_DATA_SCHEMA = DatasetSchema(
    name="label_data",
    description=(
        "Canonical label dataset with timestamp, optional market metadata, "
        "and one or more label_* columns."
    ),
    exact_columns=(
        TIMESTAMP_COLUMN,
        SYMBOL_COLUMN,
        TIMEFRAME_COLUMN,
        EXCHANGE_COLUMN,
    ),
    dynamic_columns=(LABEL_DYNAMIC_COLUMNS,),
    index_column=COL_TIMESTAMP,
    allow_extra_columns=False,
    require_unique_columns=True,
    require_monotonic_time=True,
    require_unique_time=True,
    timezone="UTC",
    metadata={"dataset_kind": "labels"},
)

SIGNAL_DATA_SCHEMA = DatasetSchema(
    name="signal_data",
    description=(
        "Canonical signal dataset with timestamp, optional market metadata, "
        "and one or more signal_* columns."
    ),
    exact_columns=(
        TIMESTAMP_COLUMN,
        SYMBOL_COLUMN,
        TIMEFRAME_COLUMN,
        EXCHANGE_COLUMN,
    ),
    dynamic_columns=(SIGNAL_DYNAMIC_COLUMNS,),
    index_column=COL_TIMESTAMP,
    allow_extra_columns=False,
    require_unique_columns=True,
    require_monotonic_time=True,
    require_unique_time=True,
    timezone="UTC",
    metadata={"dataset_kind": "signals"},
)


# ============================================================================
# SCHEMA LOOKUP
# ============================================================================

CANONICAL_SCHEMAS: dict[str, DatasetSchema] = {
    MARKET_DATA_SCHEMA.name: MARKET_DATA_SCHEMA,
    FEATURE_DATA_SCHEMA.name: FEATURE_DATA_SCHEMA,
    LABEL_DATA_SCHEMA.name: LABEL_DATA_SCHEMA,
    SIGNAL_DATA_SCHEMA.name: SIGNAL_DATA_SCHEMA,
}


def get_canonical_schema(name: str) -> DatasetSchema:
    """
    Return a canonical dataset schema by name.

    Parameters
    ----------
    name :
        Canonical schema name.

    Raises
    ------
    SchemaError
        If the schema name is unknown.
    """
    lookup = str(name).strip()
    try:
        return CANONICAL_SCHEMAS[lookup]
    except KeyError as exc:
        raise SchemaError(
            "Unknown canonical dataset schema.",
            schema_name=lookup,
            available_schemas=sorted(CANONICAL_SCHEMAS),
        ) from exc


def list_canonical_schema_names() -> ColumnList:
    """Return the list of available canonical schema names."""
    return sorted(CANONICAL_SCHEMAS.keys())


__all__ = [
    "DTYPE_ANY",
    "DTYPE_STRING",
    "DTYPE_BOOLEAN",
    "DTYPE_INTEGER",
    "DTYPE_FLOAT",
    "DTYPE_NUMERIC",
    "DTYPE_DATETIME",
    "DTYPE_CATEGORY",
    "ColumnSchema",
    "DynamicColumnSchema",
    "DatasetSchema",
    "TIMESTAMP_COLUMN",
    "OPEN_COLUMN",
    "HIGH_COLUMN",
    "LOW_COLUMN",
    "CLOSE_COLUMN",
    "VOLUME_COLUMN",
    "SYMBOL_COLUMN",
    "TIMEFRAME_COLUMN",
    "EXCHANGE_COLUMN",
    "FEATURE_DYNAMIC_COLUMNS",
    "LABEL_DYNAMIC_COLUMNS",
    "SIGNAL_DYNAMIC_COLUMNS",
    "MARKET_DATA_SCHEMA",
    "FEATURE_DATA_SCHEMA",
    "LABEL_DATA_SCHEMA",
    "SIGNAL_DATA_SCHEMA",
    "CANONICAL_SCHEMAS",
    "get_canonical_schema",
    "list_canonical_schema_names",
]