
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Optional

from btc_quant_institutional.core.exceptions import RegistryError, ValidationError
from btc_quant_institutional.core.types import MetadataDict
from btc_quant_institutional.core.utils import filter_none_values
from btc_quant_institutional.data.schemas import (
    DatasetSchema,
    FEATURE_DATA_SCHEMA,
    LABEL_DATA_SCHEMA,
    MARKET_DATA_SCHEMA,
    SIGNAL_DATA_SCHEMA,
    get_canonical_schema,
    list_canonical_schema_names,
)


# ============================================================================
# DATASET STAGE CONSTANTS
# ============================================================================

DATASET_STAGE_RAW = "raw"
DATASET_STAGE_INTERIM = "interim"
DATASET_STAGE_PROCESSED = "processed"
DATASET_STAGE_FEATURES = "features"
DATASET_STAGE_LABELS = "labels"
DATASET_STAGE_DATASETS = "datasets"
DATASET_STAGE_ARTIFACTS = "artifacts"

VALID_DATASET_STAGES = {
    DATASET_STAGE_RAW,
    DATASET_STAGE_INTERIM,
    DATASET_STAGE_PROCESSED,
    DATASET_STAGE_FEATURES,
    DATASET_STAGE_LABELS,
    DATASET_STAGE_DATASETS,
    DATASET_STAGE_ARTIFACTS,
}


# ============================================================================
# DATASET SPEC
# ============================================================================


@dataclass(frozen=True)
class DatasetSpec:
    """
    Canonical dataset definition.

    Parameters
    ----------
    name :
        Unique logical dataset name.
    schema_name :
        Name of the canonical schema used for validation.
    stage :
        Lifecycle/storage stage of the dataset.
    description :
        Human-readable dataset description.
    symbol :
        Optional instrument symbol, e.g. BTCUSDT.
    timeframe :
        Optional timeframe, e.g. 1h.
    exchange :
        Optional exchange / venue identifier.
    storage_format :
        Optional preferred storage format, e.g. parquet or csv.
    versioned :
        Whether the dataset should be versioned on disk.
    partition_keys :
        Optional partition keys for storage/catalog layouts.
    tags :
        Optional classification tags.
    metadata :
        Free-form metadata for future extensibility.
    """

    name: str
    schema_name: str
    stage: str
    description: Optional[str] = None
    symbol: Optional[str] = None
    timeframe: Optional[str] = None
    exchange: Optional[str] = None
    storage_format: str = "parquet"
    versioned: bool = True
    partition_keys: tuple[str, ...] = field(default_factory=tuple)
    tags: tuple[str, ...] = field(default_factory=tuple)
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalized_name = str(self.name).strip()
        if not normalized_name:
            raise ValidationError("DatasetSpec.name must be a non-empty string.")

        if " " in normalized_name:
            raise ValidationError(
                "DatasetSpec.name must not contain spaces.",
                dataset_name=normalized_name,
            )

        normalized_schema_name = str(self.schema_name).strip()
        if not normalized_schema_name:
            raise ValidationError(
                "DatasetSpec.schema_name must be a non-empty string.",
                dataset_name=normalized_name,
            )

        normalized_stage = str(self.stage).strip().lower()
        if normalized_stage not in VALID_DATASET_STAGES:
            raise ValidationError(
                "DatasetSpec.stage is invalid.",
                dataset_name=normalized_name,
                stage=normalized_stage,
                valid_stages=sorted(VALID_DATASET_STAGES),
            )

        normalized_storage_format = str(self.storage_format).strip().lower()
        if not normalized_storage_format:
            raise ValidationError(
                "DatasetSpec.storage_format must be a non-empty string.",
                dataset_name=normalized_name,
            )

        normalized_partition_keys = tuple(str(key).strip() for key in self.partition_keys if str(key).strip())
        if len(normalized_partition_keys) != len(set(normalized_partition_keys)):
            raise ValidationError(
                "DatasetSpec.partition_keys contains duplicates.",
                dataset_name=normalized_name,
                partition_keys=list(normalized_partition_keys),
            )

        normalized_tags = tuple(str(tag).strip().lower() for tag in self.tags if str(tag).strip())
        normalized_symbol = str(self.symbol).strip() if self.symbol is not None else None
        normalized_timeframe = str(self.timeframe).strip() if self.timeframe is not None else None
        normalized_exchange = str(self.exchange).strip() if self.exchange is not None else None

        object.__setattr__(self, "name", normalized_name)
        object.__setattr__(self, "schema_name", normalized_schema_name)
        object.__setattr__(self, "stage", normalized_stage)
        object.__setattr__(self, "storage_format", normalized_storage_format)
        object.__setattr__(self, "partition_keys", normalized_partition_keys)
        object.__setattr__(self, "tags", normalized_tags)
        object.__setattr__(self, "symbol", normalized_symbol or None)
        object.__setattr__(self, "timeframe", normalized_timeframe or None)
        object.__setattr__(self, "exchange", normalized_exchange or None)

        # Ensure the referenced schema exists now, not later.
        get_canonical_schema(normalized_schema_name)

    @property
    def schema(self) -> DatasetSchema:
        """Return the bound canonical schema."""
        return get_canonical_schema(self.schema_name)

    @property
    def dataset_kind(self) -> Optional[str]:
        """Return logical dataset kind from schema metadata, if available."""
        value = self.schema.metadata.get("dataset_kind")
        return str(value) if value is not None else None

    def with_updates(self, **updates: Any) -> "DatasetSpec":
        """Return a new DatasetSpec with selected fields updated."""
        return replace(self, **updates)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "name": self.name,
            "schema_name": self.schema_name,
            "stage": self.stage,
            **filter_none_values(
                {
                    "description": self.description,
                    "symbol": self.symbol,
                    "timeframe": self.timeframe,
                    "exchange": self.exchange,
                }
            ),
            "storage_format": self.storage_format,
            "versioned": self.versioned,
            "partition_keys": list(self.partition_keys),
            "tags": list(self.tags),
            "dataset_kind": self.dataset_kind,
            "metadata": dict(self.metadata),
        }


# ============================================================================
# REGISTRY
# ============================================================================


class DatasetRegistry:
    """
    In-memory dataset registry.

    This registry is the single source of truth for dataset definitions inside
    the research framework.
    """

    def __init__(self, specs: Optional[Iterable[DatasetSpec]] = None) -> None:
        self._specs: dict[str, DatasetSpec] = {}
        if specs is not None:
            for spec in specs:
                self.register(spec)

    def __contains__(self, dataset_name: object) -> bool:
        return isinstance(dataset_name, str) and dataset_name in self._specs

    def __len__(self) -> int:
        return len(self._specs)

    def __iter__(self):
        return iter(self.list_specs())

    @property
    def names(self) -> list[str]:
        """Return all registered dataset names in sorted order."""
        return sorted(self._specs.keys())

    def is_registered(self, dataset_name: str) -> bool:
        """Return whether a dataset is registered."""
        return str(dataset_name).strip() in self._specs

    def register(self, spec: DatasetSpec, *, overwrite: bool = False) -> None:
        """
        Register a dataset specification.

        Raises
        ------
        RegistryError
            If the dataset already exists and overwrite=False.
        """
        if not isinstance(spec, DatasetSpec):
            raise ValidationError(
                "register expects a DatasetSpec instance.",
                received_type=type(spec).__name__,
            )

        if spec.name in self._specs and not overwrite:
            raise RegistryError(
                "Dataset is already registered.",
                dataset_name=spec.name,
            )

        self._specs[spec.name] = spec

    def unregister(self, dataset_name: str) -> DatasetSpec:
        """
        Remove and return a dataset spec.

        Raises
        ------
        RegistryError
            If the dataset is unknown.
        """
        lookup = str(dataset_name).strip()
        if lookup not in self._specs:
            raise RegistryError(
                "Dataset is not registered.",
                dataset_name=lookup,
            )
        return self._specs.pop(lookup)

    def get(self, dataset_name: str) -> DatasetSpec:
        """
        Return a dataset spec by name.

        Raises
        ------
        RegistryError
            If the dataset is unknown.
        """
        lookup = str(dataset_name).strip()
        try:
            return self._specs[lookup]
        except KeyError as exc:
            raise RegistryError(
                "Dataset is not registered.",
                dataset_name=lookup,
                available_datasets=self.names,
            ) from exc

    def get_schema(self, dataset_name: str) -> DatasetSchema:
        """Return the schema for a registered dataset."""
        return self.get(dataset_name).schema

    def list_specs(self) -> list[DatasetSpec]:
        """Return all specs sorted by dataset name."""
        return [self._specs[name] for name in self.names]

    def list_by_stage(self, stage: str) -> list[DatasetSpec]:
        """Return all datasets for a given stage."""
        normalized_stage = str(stage).strip().lower()
        return [spec for spec in self.list_specs() if spec.stage == normalized_stage]

    def list_by_schema(self, schema_name: str) -> list[DatasetSpec]:
        """Return all datasets using a given canonical schema."""
        normalized_schema_name = str(schema_name).strip()
        return [spec for spec in self.list_specs() if spec.schema_name == normalized_schema_name]

    def list_by_symbol(self, symbol: str) -> list[DatasetSpec]:
        """Return datasets matching a symbol."""
        normalized_symbol = str(symbol).strip()
        return [spec for spec in self.list_specs() if spec.symbol == normalized_symbol]

    def list_by_timeframe(self, timeframe: str) -> list[DatasetSpec]:
        """Return datasets matching a timeframe."""
        normalized_timeframe = str(timeframe).strip()
        return [spec for spec in self.list_specs() if spec.timeframe == normalized_timeframe]

    def list_by_exchange(self, exchange: str) -> list[DatasetSpec]:
        """Return datasets matching an exchange."""
        normalized_exchange = str(exchange).strip()
        return [spec for spec in self.list_specs() if spec.exchange == normalized_exchange]

    def list_by_tag(self, tag: str) -> list[DatasetSpec]:
        """Return datasets containing a tag."""
        normalized_tag = str(tag).strip().lower()
        return [spec for spec in self.list_specs() if normalized_tag in spec.tags]

    def find(
        self,
        *,
        stage: Optional[str] = None,
        schema_name: Optional[str] = None,
        symbol: Optional[str] = None,
        timeframe: Optional[str] = None,
        exchange: Optional[str] = None,
        tag: Optional[str] = None,
    ) -> list[DatasetSpec]:
        """
        Flexible dataset search over common attributes.
        """
        specs = self.list_specs()

        if stage is not None:
            stage_value = str(stage).strip().lower()
            specs = [spec for spec in specs if spec.stage == stage_value]

        if schema_name is not None:
            schema_value = str(schema_name).strip()
            specs = [spec for spec in specs if spec.schema_name == schema_value]

        if symbol is not None:
            symbol_value = str(symbol).strip()
            specs = [spec for spec in specs if spec.symbol == symbol_value]

        if timeframe is not None:
            timeframe_value = str(timeframe).strip()
            specs = [spec for spec in specs if spec.timeframe == timeframe_value]

        if exchange is not None:
            exchange_value = str(exchange).strip()
            specs = [spec for spec in specs if spec.exchange == exchange_value]

        if tag is not None:
            tag_value = str(tag).strip().lower()
            specs = [spec for spec in specs if tag_value in spec.tags]

        return specs

    def require_one(
        self,
        *,
        stage: Optional[str] = None,
        schema_name: Optional[str] = None,
        symbol: Optional[str] = None,
        timeframe: Optional[str] = None,
        exchange: Optional[str] = None,
        tag: Optional[str] = None,
    ) -> DatasetSpec:
        """
        Return exactly one matching dataset spec.

        Raises
        ------
        RegistryError
            If zero or multiple matches are found.
        """
        matches = self.find(
            stage=stage,
            schema_name=schema_name,
            symbol=symbol,
            timeframe=timeframe,
            exchange=exchange,
            tag=tag,
        )

        if not matches:
            raise RegistryError(
                "No dataset matches the requested criteria.",
                stage=stage,
                schema_name=schema_name,
                symbol=symbol,
                timeframe=timeframe,
                exchange=exchange,
                tag=tag,
            )

        if len(matches) > 1:
            raise RegistryError(
                "Multiple datasets match the requested criteria.",
                match_count=len(matches),
                matches=[spec.name for spec in matches],
                stage=stage,
                schema_name=schema_name,
                symbol=symbol,
                timeframe=timeframe,
                exchange=exchange,
                tag=tag,
            )

        return matches[0]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the registry."""
        return {
            "count": len(self),
            "datasets": [spec.to_dict() for spec in self.list_specs()],
        }


# ============================================================================
# DEFAULT / CANONICAL DATASETS
# ============================================================================

CANONICAL_DATASET_SPECS: tuple[DatasetSpec, ...] = (
    DatasetSpec(
        name="btc_1h_ohlcv_raw",
        schema_name=MARKET_DATA_SCHEMA.name,
        stage=DATASET_STAGE_RAW,
        description="Raw BTC 1H OHLCV market data as ingested from source.",
        symbol="BTC",
        timeframe="1h",
        storage_format="parquet",
        versioned=True,
        tags=("btc", "1h", "ohlcv", "raw", "market"),
        metadata={"canonical": True},
    ),
    DatasetSpec(
        name="btc_1h_ohlcv_interim",
        schema_name=MARKET_DATA_SCHEMA.name,
        stage=DATASET_STAGE_INTERIM,
        description="Intermediate BTC 1H OHLCV data after basic normalization and harmonization.",
        symbol="BTC",
        timeframe="1h",
        storage_format="parquet",
        versioned=True,
        tags=("btc", "1h", "ohlcv", "interim", "market"),
        metadata={"canonical": True},
    ),
    DatasetSpec(
        name="btc_1h_ohlcv_processed",
        schema_name=MARKET_DATA_SCHEMA.name,
        stage=DATASET_STAGE_PROCESSED,
        description="Processed canonical BTC 1H OHLCV dataset ready for feature generation.",
        symbol="BTC",
        timeframe="1h",
        storage_format="parquet",
        versioned=True,
        tags=("btc", "1h", "ohlcv", "processed", "market"),
        metadata={"canonical": True, "research_ready": True},
    ),
    DatasetSpec(
        name="btc_1h_features",
        schema_name=FEATURE_DATA_SCHEMA.name,
        stage=DATASET_STAGE_FEATURES,
        description="Canonical BTC 1H engineered features dataset.",
        symbol="BTC",
        timeframe="1h",
        storage_format="parquet",
        versioned=True,
        tags=("btc", "1h", "features"),
        metadata={"canonical": True},
    ),
    DatasetSpec(
        name="btc_1h_labels",
        schema_name=LABEL_DATA_SCHEMA.name,
        stage=DATASET_STAGE_LABELS,
        description="Canonical BTC 1H labels / targets dataset.",
        symbol="BTC",
        timeframe="1h",
        storage_format="parquet",
        versioned=True,
        tags=("btc", "1h", "labels"),
        metadata={"canonical": True},
    ),
    DatasetSpec(
        name="btc_1h_signals",
        schema_name=SIGNAL_DATA_SCHEMA.name,
        stage=DATASET_STAGE_DATASETS,
        description="Canonical BTC 1H strategy signals dataset.",
        symbol="BTC",
        timeframe="1h",
        storage_format="parquet",
        versioned=True,
        tags=("btc", "1h", "signals"),
        metadata={"canonical": True},
    ),
)


def build_default_registry() -> DatasetRegistry:
    """
    Return a registry pre-populated with canonical dataset specs.
    """
    return DatasetRegistry(specs=CANONICAL_DATASET_SPECS)


DEFAULT_REGISTRY = build_default_registry()


# ============================================================================
# MODULE-LEVEL CONVENIENCE FUNCTIONS
# ============================================================================


def get_dataset_spec(dataset_name: str) -> DatasetSpec:
    """Return a canonical dataset spec from the default registry."""
    return DEFAULT_REGISTRY.get(dataset_name)


def get_dataset_schema(dataset_name: str) -> DatasetSchema:
    """Return the schema bound to a canonical dataset."""
    return DEFAULT_REGISTRY.get_schema(dataset_name)


def list_registered_datasets() -> list[str]:
    """Return all dataset names from the default registry."""
    return DEFAULT_REGISTRY.names


def list_registered_dataset_specs() -> list[DatasetSpec]:
    """Return all dataset specs from the default registry."""
    return DEFAULT_REGISTRY.list_specs()


def list_datasets_by_stage(stage: str) -> list[DatasetSpec]:
    """Return default-registry datasets by stage."""
    return DEFAULT_REGISTRY.list_by_stage(stage)


def list_datasets_by_schema(schema_name: str) -> list[DatasetSpec]:
    """Return default-registry datasets by schema."""
    return DEFAULT_REGISTRY.list_by_schema(schema_name)


def get_registry_summary() -> dict[str, Any]:
    """
    Return a compact summary of the canonical registry.
    """
    return {
        "dataset_count": len(DEFAULT_REGISTRY),
        "dataset_names": DEFAULT_REGISTRY.names,
        "stages": sorted({spec.stage for spec in DEFAULT_REGISTRY.list_specs()}),
        "schema_names": list_canonical_schema_names(),
    }


__all__ = [
    "DATASET_STAGE_RAW",
    "DATASET_STAGE_INTERIM",
    "DATASET_STAGE_PROCESSED",
    "DATASET_STAGE_FEATURES",
    "DATASET_STAGE_LABELS",
    "DATASET_STAGE_DATASETS",
    "DATASET_STAGE_ARTIFACTS",
    "VALID_DATASET_STAGES",
    "DatasetSpec",
    "DatasetRegistry",
    "CANONICAL_DATASET_SPECS",
    "build_default_registry",
    "DEFAULT_REGISTRY",
    "get_dataset_spec",
    "get_dataset_schema",
    "list_registered_datasets",
    "list_registered_dataset_specs",
    "list_datasets_by_stage",
    "list_datasets_by_schema",
    "get_registry_summary",
]