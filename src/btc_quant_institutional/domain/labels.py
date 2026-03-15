
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

import pandas as pd

from btc_quant_institutional.core.constants import (
    COL_EXCHANGE,
    COL_SYMBOL,
    COL_TIMEFRAME,
    COL_TIMESTAMP,
    DEFAULT_ASSET,
    DEFAULT_EXCHANGE,
    DEFAULT_QUOTE_CURRENCY,
    DEFAULT_SYMBOL,
    DEFAULT_TIMEFRAME,
    DEFAULT_TIMEZONE,
    LABEL_PREFIX,
)
from btc_quant_institutional.core.enums import AssetClass, Exchange, LabelType
from btc_quant_institutional.core.exceptions import LabelLeakageError, SchemaError, ValidationError
from btc_quant_institutional.core.types import LabelName, MetadataDict, TimestampLike
from btc_quant_institutional.core.utils import (
    ensure_monotonic_increasing_index,
    filter_none_values,
    safe_copy_df,
    to_timestamp,
)

from btc_quant_institutional.domain.features import FeatureFrame
from btc_quant_institutional.domain.market_data import MarketDataFrame


# ============================================================================
# LABEL SPECIFICATIONS
# ============================================================================


@dataclass(frozen=True)
class LabelSpec:
    """
    Specification for a single label / target column.

    Parameters
    ----------
    name :
        Canonical label column name.
    label_type :
        Logical label family.
    description :
        Human-readable description of the label.
    horizon_bars :
        Forecast horizon in bars. Must be strictly positive for future-looking labels.
    prediction_timestamp_lag :
        Number of bars between label timestamp and first tradable decision point.
        This makes temporal assumptions explicit.
    nullable :
        Whether NaNs are expected/allowed (e.g. last horizon zone, event filtering).
    dtype :
        Expected dtype family as descriptive text.
    classes :
        Optional ordered class values for classification labels.
    barrier_config :
        Optional metadata for barrier/event-style labels.
    metadata :
        Extensible provenance / research metadata.
    """

    name: LabelName
    label_type: LabelType
    description: Optional[str] = None
    horizon_bars: int = 1
    prediction_timestamp_lag: int = 0
    nullable: bool = True
    dtype: str = "float64"
    classes: tuple[Any, ...] = field(default_factory=tuple)
    barrier_config: MetadataDict = field(default_factory=dict)
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalized_name = str(self.name).strip()
        if not normalized_name:
            raise ValidationError("LabelSpec.name must be a non-empty string.")

        if " " in normalized_name:
            raise ValidationError(
                "LabelSpec.name must not contain spaces.",
                label_name=normalized_name,
            )

        allowed_prefixes = (LABEL_PREFIX, "target_", "ret_target_", "meta_target_")
        if not normalized_name.startswith(allowed_prefixes):
            raise ValidationError(
                f"LabelSpec.name must start with '{LABEL_PREFIX}' or a supported target prefix.",
                label_name=normalized_name,
                allowed_prefixes=allowed_prefixes,
            )
        object.__setattr__(self, "name", normalized_name)

        if not isinstance(self.label_type, LabelType):
            object.__setattr__(self, "label_type", LabelType(str(self.label_type).lower()))

        if self.horizon_bars <= 0:
            raise ValidationError(
                "LabelSpec.horizon_bars must be strictly positive.",
                label_name=self.name,
                horizon_bars=self.horizon_bars,
            )

        if self.prediction_timestamp_lag < 0:
            raise ValidationError(
                "LabelSpec.prediction_timestamp_lag must be >= 0.",
                label_name=self.name,
                prediction_timestamp_lag=self.prediction_timestamp_lag,
            )

        dtype_value = str(self.dtype).strip()
        if not dtype_value:
            raise ValidationError(
                "LabelSpec.dtype must be non-empty.",
                label_name=self.name,
            )
        object.__setattr__(self, "dtype", dtype_value)

        classes_tuple = tuple(self.classes)
        object.__setattr__(self, "classes", classes_tuple)

    @property
    def warmup_bars(self) -> int:
        """
        Structural horizon cost of the label.

        For future-looking labels, the tail region of size `horizon_bars`
        is typically not fully observable.
        """
        return int(self.horizon_bars + self.prediction_timestamp_lag)

    @property
    def is_classification(self) -> bool:
        return self.label_type == LabelType.CLASSIFICATION

    @property
    def is_regression(self) -> bool:
        return self.label_type == LabelType.FORWARD_RETURN

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "name": self.name,
            "label_type": self.label_type.value,
            **filter_none_values(
                {
                    "description": self.description,
                }
            ),
            "horizon_bars": self.horizon_bars,
            "prediction_timestamp_lag": self.prediction_timestamp_lag,
            "warmup_bars": self.warmup_bars,
            "nullable": self.nullable,
            "dtype": self.dtype,
            "classes": list(self.classes),
            "barrier_config": dict(self.barrier_config),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class LabelSetMetadata:
    """
    Metadata describing a label matrix.

    Parameters
    ----------
    symbol :
        Canonical traded symbol.
    asset :
        Logical asset name.
    quote_currency :
        Quote currency.
    timeframe :
        Dataset frequency.
    exchange :
        Data venue / source exchange.
    asset_class :
        Instrument asset class.
    timezone :
        Timezone used by timestamps. Canonically UTC.
    dataset_name :
        Optional logical dataset name.
    source :
        Optional upstream source identifier.
    generated_by :
        Optional pipeline or module that produced the labels.
    label_set_version :
        Optional version tag for reproducibility.
    metadata :
        Extensible provenance metadata.
    """

    symbol: str = DEFAULT_SYMBOL
    asset: str = DEFAULT_ASSET
    quote_currency: str = DEFAULT_QUOTE_CURRENCY
    timeframe: str = DEFAULT_TIMEFRAME.lower()
    exchange: Exchange = Exchange(DEFAULT_EXCHANGE)
    asset_class: AssetClass = AssetClass.CRYPTO
    timezone: str = DEFAULT_TIMEZONE
    dataset_name: Optional[str] = None
    source: Optional[str] = None
    generated_by: Optional[str] = None
    label_set_version: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.symbol or not str(self.symbol).strip():
            raise ValidationError("LabelSetMetadata.symbol must be non-empty.")

        if not self.asset or not str(self.asset).strip():
            raise ValidationError("LabelSetMetadata.asset must be non-empty.")

        if not self.quote_currency or not str(self.quote_currency).strip():
            raise ValidationError("LabelSetMetadata.quote_currency must be non-empty.")

        timeframe_value = str(self.timeframe).strip().lower()
        if not timeframe_value:
            raise ValidationError("LabelSetMetadata.timeframe must be non-empty.")
        object.__setattr__(self, "timeframe", timeframe_value)

        if not isinstance(self.exchange, Exchange):
            object.__setattr__(self, "exchange", Exchange(str(self.exchange).lower()))

        if not isinstance(self.asset_class, AssetClass):
            object.__setattr__(self, "asset_class", AssetClass(str(self.asset_class).lower()))

        if not self.timezone or not str(self.timezone).strip():
            raise ValidationError("LabelSetMetadata.timezone must be non-empty.")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "symbol": self.symbol,
            "asset": self.asset,
            "quote_currency": self.quote_currency,
            "timeframe": self.timeframe,
            "exchange": self.exchange.value,
            "asset_class": self.asset_class.value,
            "timezone": self.timezone,
            **filter_none_values(
                {
                    "dataset_name": self.dataset_name,
                    "source": self.source,
                    "generated_by": self.generated_by,
                    "label_set_version": self.label_set_version,
                }
            ),
            "metadata": dict(self.metadata),
        }


# ============================================================================
# LABEL DATASET
# ============================================================================


@dataclass(frozen=True)
class LabelFrame:
    """
    Canonical label dataset domain object.

    Structure
    ---------
    Required columns:
    - timestamp
    - one or more declared label columns

    Optional metadata columns:
    - symbol
    - timeframe
    - exchange

    Notes
    -----
    - labels are stored in explicit columns, not hidden in indices
    - timestamps are normalized and sorted
    - label names must be declared in `label_specs`
    - `label_specs` is the structural truth for label columns
    """

    data: pd.DataFrame
    label_specs: tuple[LabelSpec, ...]
    metadata: LabelSetMetadata
    validate_strict: bool = True

    def __post_init__(self) -> None:
        normalized_data, normalized_specs = self._validate_and_normalize(
            data=self.data,
            label_specs=self.label_specs,
            metadata=self.metadata,
            validate_strict=self.validate_strict,
        )
        object.__setattr__(self, "data", normalized_data)
        object.__setattr__(self, "label_specs", normalized_specs)

    @staticmethod
    def _validate_and_normalize(
        *,
        data: pd.DataFrame,
        label_specs: Iterable[LabelSpec],
        metadata: LabelSetMetadata,
        validate_strict: bool,
    ) -> tuple[pd.DataFrame, tuple[LabelSpec, ...]]:
        if not isinstance(data, pd.DataFrame):
            raise ValidationError("LabelFrame.data must be a pandas DataFrame.")

        df = safe_copy_df(data)
        if df is None or df.empty:
            raise ValidationError("LabelFrame.data must not be empty.")

        if COL_TIMESTAMP not in df.columns and df.index.name == COL_TIMESTAMP:
            df = df.reset_index()

        if COL_TIMESTAMP not in df.columns:
            raise SchemaError("LabelFrame.data must contain a 'timestamp' column.")

        specs = tuple(label_specs)
        if not specs:
            raise ValidationError("LabelFrame.label_specs must not be empty.")

        label_names = [spec.name for spec in specs]
        if len(set(label_names)) != len(label_names):
            duplicates = sorted({name for name in label_names if label_names.count(name) > 1})
            raise ValidationError(
                "LabelFrame.label_specs contains duplicate label names.",
                duplicate_label_names=duplicates,
            )

        missing_columns = [name for name in label_names if name not in df.columns]
        if missing_columns:
            raise SchemaError(
                "LabelFrame.data is missing declared label columns.",
                missing_label_columns=missing_columns,
            )

        unknown_label_like_columns = [
            col
            for col in df.columns
            if str(col).startswith(LABEL_PREFIX) and col not in set(label_names)
        ]
        if validate_strict and unknown_label_like_columns:
            raise SchemaError(
                "LabelFrame.data contains label-like columns absent from label_specs.",
                unknown_label_columns=sorted(unknown_label_like_columns),
            )

        df = df.copy()
        df[COL_TIMESTAMP] = pd.to_datetime(df[COL_TIMESTAMP], utc=True, errors="coerce")
        if df[COL_TIMESTAMP].isna().any():
            invalid_count = int(df[COL_TIMESTAMP].isna().sum())
            raise SchemaError(
                "LabelFrame contains invalid timestamps.",
                invalid_timestamp_count=invalid_count,
            )

        df = df.sort_values(COL_TIMESTAMP, kind="mergesort").reset_index(drop=True)

        if df[COL_TIMESTAMP].duplicated().any():
            duplicate_count = int(df[COL_TIMESTAMP].duplicated().sum())
            raise SchemaError(
                "LabelFrame contains duplicated timestamps.",
                duplicate_timestamp_count=duplicate_count,
            )

        for spec in specs:
            if spec.is_classification:
                if df[spec.name].notna().any():
                    observed = set(df.loc[df[spec.name].notna(), spec.name].tolist())
                    if spec.classes and not observed.issubset(set(spec.classes)):
                        raise SchemaError(
                            "Classification label contains values outside declared classes.",
                            label_name=spec.name,
                            observed_values=sorted(observed),
                            declared_classes=list(spec.classes),
                        )
            else:
                df[spec.name] = pd.to_numeric(df[spec.name], errors="coerce")

            if not spec.nullable and df[spec.name].isna().any():
                invalid_count = int(df[spec.name].isna().sum())
                raise SchemaError(
                    "LabelFrame contains NaNs in a non-nullable label column.",
                    label_name=spec.name,
                    invalid_count=invalid_count,
                )

        if COL_SYMBOL in df.columns:
            seen_symbols = df[COL_SYMBOL].dropna().astype(str).str.strip().unique().tolist()
            if validate_strict and seen_symbols and seen_symbols != [metadata.symbol]:
                raise SchemaError(
                    "LabelFrame symbol column is inconsistent with metadata.",
                    dataframe_symbols=seen_symbols,
                    metadata_symbol=metadata.symbol,
                )
            df[COL_SYMBOL] = metadata.symbol
        else:
            df[COL_SYMBOL] = metadata.symbol

        if COL_TIMEFRAME in df.columns:
            seen_timeframes = (
                df[COL_TIMEFRAME].dropna().astype(str).str.strip().str.lower().unique().tolist()
            )
            if validate_strict and seen_timeframes and seen_timeframes != [metadata.timeframe]:
                raise SchemaError(
                    "LabelFrame timeframe column is inconsistent with metadata.",
                    dataframe_timeframes=seen_timeframes,
                    metadata_timeframe=metadata.timeframe,
                )
            df[COL_TIMEFRAME] = metadata.timeframe
        else:
            df[COL_TIMEFRAME] = metadata.timeframe

        exchange_value = metadata.exchange.value
        if COL_EXCHANGE in df.columns:
            seen_exchanges = (
                df[COL_EXCHANGE].dropna().astype(str).str.strip().str.lower().unique().tolist()
            )
            if validate_strict and seen_exchanges and seen_exchanges != [exchange_value]:
                raise SchemaError(
                    "LabelFrame exchange column is inconsistent with metadata.",
                    dataframe_exchanges=seen_exchanges,
                    metadata_exchange=exchange_value,
                )
            df[COL_EXCHANGE] = exchange_value
        else:
            df[COL_EXCHANGE] = exchange_value

        ordered_columns = [
            COL_TIMESTAMP,
            *label_names,
            COL_SYMBOL,
            COL_TIMEFRAME,
            COL_EXCHANGE,
        ]
        df = df[ordered_columns]

        df = ensure_monotonic_increasing_index(df.set_index(COL_TIMESTAMP)).reset_index()

        return df, specs

    @classmethod
    def from_dataframe(
        cls,
        data: pd.DataFrame,
        *,
        label_specs: Iterable[LabelSpec],
        symbol: str = DEFAULT_SYMBOL,
        asset: str = DEFAULT_ASSET,
        quote_currency: str = DEFAULT_QUOTE_CURRENCY,
        timeframe: str = DEFAULT_TIMEFRAME.lower(),
        exchange: Exchange | str = Exchange(DEFAULT_EXCHANGE),
        asset_class: AssetClass | str = AssetClass.CRYPTO,
        timezone: str = DEFAULT_TIMEZONE,
        dataset_name: Optional[str] = None,
        source: Optional[str] = None,
        generated_by: Optional[str] = None,
        label_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
    ) -> "LabelFrame":
        """
        Build a validated LabelFrame from a pandas DataFrame.
        """
        metadata_obj = LabelSetMetadata(
            symbol=symbol,
            asset=asset,
            quote_currency=quote_currency,
            timeframe=timeframe,
            exchange=exchange if isinstance(exchange, Exchange) else Exchange(str(exchange).lower()),
            asset_class=(
                asset_class
                if isinstance(asset_class, AssetClass)
                else AssetClass(str(asset_class).lower())
            ),
            timezone=timezone,
            dataset_name=dataset_name,
            source=source,
            generated_by=generated_by,
            label_set_version=label_set_version,
            metadata=metadata or {},
        )
        return cls(
            data=data,
            label_specs=tuple(label_specs),
            metadata=metadata_obj,
            validate_strict=validate_strict,
        )

    @classmethod
    def from_market_data(
        cls,
        market_data: MarketDataFrame,
        data: pd.DataFrame,
        *,
        label_specs: Iterable[LabelSpec],
        generated_by: Optional[str] = None,
        label_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
        require_exact_timestamp_match: bool = True,
    ) -> "LabelFrame":
        """
        Build a LabelFrame aligned to an existing MarketDataFrame.
        """
        instance = cls.from_dataframe(
            data=data,
            label_specs=label_specs,
            symbol=market_data.metadata.symbol,
            asset=market_data.metadata.asset,
            quote_currency=market_data.metadata.quote_currency,
            timeframe=market_data.metadata.timeframe,
            exchange=market_data.metadata.exchange,
            asset_class=market_data.metadata.asset_class,
            timezone=market_data.metadata.timezone,
            dataset_name=market_data.metadata.dataset_name,
            source=market_data.metadata.source,
            generated_by=generated_by,
            label_set_version=label_set_version,
            metadata=metadata,
            validate_strict=validate_strict,
        )

        if require_exact_timestamp_match:
            source_ts = market_data.data[COL_TIMESTAMP].reset_index(drop=True)
            label_ts = instance.data[COL_TIMESTAMP].reset_index(drop=True)

            if len(source_ts) != len(label_ts):
                raise LabelLeakageError(
                    "LabelFrame timestamps length differs from source MarketDataFrame.",
                    market_data_rows=len(source_ts),
                    label_rows=len(label_ts),
                )

            if not source_ts.equals(label_ts):
                raise LabelLeakageError(
                    "LabelFrame timestamps are not perfectly aligned with MarketDataFrame."
                )

        return instance

    @classmethod
    def from_feature_frame(
        cls,
        feature_frame: FeatureFrame,
        data: pd.DataFrame,
        *,
        label_specs: Iterable[LabelSpec],
        generated_by: Optional[str] = None,
        label_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
        require_exact_timestamp_match: bool = True,
    ) -> "LabelFrame":
        """
        Build a LabelFrame aligned to an existing FeatureFrame.
        """
        instance = cls.from_dataframe(
            data=data,
            label_specs=label_specs,
            symbol=feature_frame.metadata.symbol,
            asset=feature_frame.metadata.asset,
            quote_currency=feature_frame.metadata.quote_currency,
            timeframe=feature_frame.metadata.timeframe,
            exchange=feature_frame.metadata.exchange,
            asset_class=feature_frame.metadata.asset_class,
            timezone=feature_frame.metadata.timezone,
            dataset_name=feature_frame.metadata.dataset_name,
            source=feature_frame.metadata.source,
            generated_by=generated_by,
            label_set_version=label_set_version,
            metadata=metadata,
            validate_strict=validate_strict,
        )

        if require_exact_timestamp_match:
            feature_ts = feature_frame.data[COL_TIMESTAMP].reset_index(drop=True)
            label_ts = instance.data[COL_TIMESTAMP].reset_index(drop=True)

            if len(feature_ts) != len(label_ts):
                raise LabelLeakageError(
                    "LabelFrame timestamps length differs from source FeatureFrame.",
                    feature_rows=len(feature_ts),
                    label_rows=len(label_ts),
                )

            if not feature_ts.equals(label_ts):
                raise LabelLeakageError(
                    "LabelFrame timestamps are not perfectly aligned with FeatureFrame."
                )

        return instance

    @property
    def symbol(self) -> str:
        return self.metadata.symbol

    @property
    def timeframe(self) -> str:
        return self.metadata.timeframe

    @property
    def exchange(self) -> Exchange:
        return self.metadata.exchange

    @property
    def label_names(self) -> list[str]:
        return [spec.name for spec in self.label_specs]

    @property
    def n_rows(self) -> int:
        return int(len(self.data))

    @property
    def n_labels(self) -> int:
        return int(len(self.label_specs))

    @property
    def start_timestamp(self) -> pd.Timestamp:
        return self.data[COL_TIMESTAMP].iloc[0]

    @property
    def end_timestamp(self) -> pd.Timestamp:
        return self.data[COL_TIMESTAMP].iloc[-1]

    @property
    def max_horizon_bars(self) -> int:
        """
        Maximum effective horizon across all declared labels.
        """
        return max(spec.warmup_bars for spec in self.label_specs)

    def to_dataframe(self, *, copy: bool = True, set_index: bool = False) -> pd.DataFrame:
        """
        Export the canonical label dataframe.
        """
        df = self.data.copy(deep=True) if copy else self.data
        if set_index:
            return df.set_index(COL_TIMESTAMP)
        return df

    def get_label_spec(self, name: str) -> LabelSpec:
        """
        Return the LabelSpec associated with a label name.
        """
        for spec in self.label_specs:
            if spec.name == name:
                return spec
        raise ValidationError("Unknown label name.", label_name=name)

    def get_label_columns(self) -> pd.DataFrame:
        """
        Return a dataframe containing only declared label columns.
        """
        return self.data[self.label_names].copy()

    def get_nullable_label_names(self) -> list[str]:
        """
        Return label names whose specs allow NaNs.
        """
        return [spec.name for spec in self.label_specs if spec.nullable]

    def get_non_nullable_label_names(self) -> list[str]:
        """
        Return label names whose specs do not allow NaNs.
        """
        return [spec.name for spec in self.label_specs if not spec.nullable]

    def get_classification_label_names(self) -> list[str]:
        """
        Return label names declared as classification labels.
        """
        return [spec.name for spec in self.label_specs if spec.is_classification]

    def get_regression_label_names(self) -> list[str]:
        """
        Return label names declared as regression labels.
        """
        return [spec.name for spec in self.label_specs if spec.is_regression]

    def slice(
        self,
        start: Optional[TimestampLike] = None,
        end: Optional[TimestampLike] = None,
    ) -> "LabelFrame":
        """
        Return a time-sliced LabelFrame preserving metadata and specs.
        """
        df = self.data

        if start is not None:
            start_ts = to_timestamp(start, utc=True)
            df = df.loc[df[COL_TIMESTAMP] >= start_ts]

        if end is not None:
            end_ts = to_timestamp(end, utc=True)
            df = df.loc[df[COL_TIMESTAMP] <= end_ts]

        if df.empty:
            raise ValidationError(
                "LabelFrame.slice produced an empty dataset.",
                start=start,
                end=end,
            )

        return LabelFrame(
            data=df.reset_index(drop=True),
            label_specs=self.label_specs,
            metadata=self.metadata,
            validate_strict=self.validate_strict,
        )

    def drop_tail_horizon_rows(self) -> "LabelFrame":
        """
        Drop the tail region made structurally unusable by future label horizons.

        Example
        -------
        A forward-return label with horizon 24 bars usually cannot be fully
        defined on the last 24 rows of a dataset.
        """
        tail = self.max_horizon_bars
        if tail <= 0:
            return self

        if tail >= len(self.data):
            raise ValidationError(
                "Cannot drop tail horizon rows: horizon exceeds dataset length.",
                horizon_bars=tail,
                n_rows=len(self.data),
            )

        return LabelFrame(
            data=self.data.iloc[:-tail].reset_index(drop=True),
            label_specs=self.label_specs,
            metadata=self.metadata,
            validate_strict=self.validate_strict,
        )

    def validate_alignment_with_market_data(
        self,
        market_data: MarketDataFrame,
        *,
        require_exact_timestamp_match: bool = True,
    ) -> None:
        """
        Validate structural alignment with a MarketDataFrame.
        """
        if self.symbol != market_data.symbol:
            raise LabelLeakageError(
                "LabelFrame symbol differs from MarketDataFrame symbol.",
                label_symbol=self.symbol,
                market_symbol=market_data.symbol,
            )

        if self.timeframe != market_data.timeframe:
            raise LabelLeakageError(
                "LabelFrame timeframe differs from MarketDataFrame timeframe.",
                label_timeframe=self.timeframe,
                market_timeframe=market_data.timeframe,
            )

        if self.exchange != market_data.exchange:
            raise LabelLeakageError(
                "LabelFrame exchange differs from MarketDataFrame exchange.",
                label_exchange=self.exchange.value,
                market_exchange=market_data.exchange.value,
            )

        if require_exact_timestamp_match:
            source_ts = market_data.data[COL_TIMESTAMP].reset_index(drop=True)
            label_ts = self.data[COL_TIMESTAMP].reset_index(drop=True)

            if len(source_ts) != len(label_ts):
                raise LabelLeakageError(
                    "LabelFrame and MarketDataFrame have different numbers of rows.",
                    market_data_rows=len(source_ts),
                    label_rows=len(label_ts),
                )

            if not source_ts.equals(label_ts):
                raise LabelLeakageError(
                    "LabelFrame timestamps are not aligned with MarketDataFrame."
                )

    def validate_alignment_with_feature_frame(
        self,
        feature_frame: FeatureFrame,
        *,
        require_exact_timestamp_match: bool = True,
    ) -> None:
        """
        Validate structural alignment with a FeatureFrame.
        """
        if self.symbol != feature_frame.symbol:
            raise LabelLeakageError(
                "LabelFrame symbol differs from FeatureFrame symbol.",
                label_symbol=self.symbol,
                feature_symbol=feature_frame.symbol,
            )

        if self.timeframe != feature_frame.timeframe:
            raise LabelLeakageError(
                "LabelFrame timeframe differs from FeatureFrame timeframe.",
                label_timeframe=self.timeframe,
                feature_timeframe=feature_frame.timeframe,
            )

        if self.exchange != feature_frame.exchange:
            raise LabelLeakageError(
                "LabelFrame exchange differs from FeatureFrame exchange.",
                label_exchange=self.exchange.value,
                feature_exchange=feature_frame.exchange.value,
            )

        if require_exact_timestamp_match:
            feature_ts = feature_frame.data[COL_TIMESTAMP].reset_index(drop=True)
            label_ts = self.data[COL_TIMESTAMP].reset_index(drop=True)

            if len(feature_ts) != len(label_ts):
                raise LabelLeakageError(
                    "LabelFrame and FeatureFrame have different numbers of rows.",
                    feature_rows=len(feature_ts),
                    label_rows=len(label_ts),
                )

            if not feature_ts.equals(label_ts):
                raise LabelLeakageError(
                    "LabelFrame timestamps are not aligned with FeatureFrame."
                )

    def null_report(self) -> dict[str, int]:
        """
        Return the per-label null count report.
        """
        return {
            spec.name: int(self.data[spec.name].isna().sum())
            for spec in self.label_specs
        }

    def coverage_report(self) -> dict[str, float]:
        """
        Return non-null coverage ratio by label.
        """
        total = float(len(self.data))
        if total <= 0:
            raise ValidationError("LabelFrame is empty; coverage report is undefined.")

        return {
            spec.name: float(self.data[spec.name].notna().sum()) / total
            for spec in self.label_specs
        }

    def class_distribution(self, label_name: str, *, normalize: bool = True) -> dict[Any, float]:
        """
        Return the class distribution for a classification label.

        Raises
        ------
        ValidationError
            If the requested label is not declared as classification.
        """
        spec = self.get_label_spec(label_name)
        if not spec.is_classification:
            raise ValidationError(
                "class_distribution is only valid for classification labels.",
                label_name=label_name,
                label_type=spec.label_type.value,
            )

        series = self.data[label_name].dropna()
        if series.empty:
            return {}

        counts = series.value_counts(normalize=normalize, dropna=True)
        return counts.to_dict()

    def to_dict(self) -> dict[str, Any]:
        """
        Compact domain representation for logging / reporting.
        """
        return {
            "metadata": self.metadata.to_dict(),
            "n_rows": self.n_rows,
            "n_labels": self.n_labels,
            "label_names": self.label_names,
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
            "max_horizon_bars": self.max_horizon_bars,
        }