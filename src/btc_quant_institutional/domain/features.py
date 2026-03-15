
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
    FEATURE_PREFIX,
)
from btc_quant_institutional.core.enums import AssetClass, Exchange, FeatureGroup
from btc_quant_institutional.core.exceptions import SchemaError, ValidationError
from btc_quant_institutional.core.types import FeatureName, MetadataDict, TimestampLike
from btc_quant_institutional.core.utils import (
    ensure_monotonic_increasing_index,
    filter_none_values,
    safe_copy_df,
    to_timestamp,
)

from btc_quant_institutional.domain.market_data import MarketDataFrame


# ============================================================================
# FEATURE SPECIFICATIONS
# ============================================================================


@dataclass(frozen=True)
class FeatureSpec:
    """
    Specification for a single engineered feature.

    Parameters
    ----------
    name :
        Canonical feature column name.
    group :
        Logical feature family.
    description :
        Human-readable description of the feature.
    source_columns :
        Raw columns used to construct the feature.
    lookback :
        Historical lookback in bars, if relevant.
    lag :
        Explicit lag between information availability and usable feature value.
        For most non-leaky features this should be >= 0.
    is_normalized :
        Whether the feature is already normalized / standardized.
    nullable :
        Whether NaNs are expected/allowed for warm-up zones.
    dtype :
        Expected pandas dtype family as descriptive text.
    metadata :
        Extensible metadata for provenance, research notes, etc.
    """

    name: FeatureName
    group: FeatureGroup
    description: Optional[str] = None
    source_columns: tuple[str, ...] = field(default_factory=tuple)
    lookback: Optional[int] = None
    lag: int = 0
    is_normalized: bool = False
    nullable: bool = True
    dtype: str = "float64"
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalized_name = str(self.name).strip()
        if not normalized_name:
            raise ValidationError("FeatureSpec.name must be a non-empty string.")

        if " " in normalized_name:
            raise ValidationError(
                "FeatureSpec.name must not contain spaces.",
                feature_name=normalized_name,
            )

        if not normalized_name.startswith(FEATURE_PREFIX):
            raise ValidationError(
                f"FeatureSpec.name must start with '{FEATURE_PREFIX}'.",
                feature_name=normalized_name,
            )

        object.__setattr__(self, "name", normalized_name)

        if not isinstance(self.group, FeatureGroup):
            object.__setattr__(self, "group", FeatureGroup(str(self.group).lower()))

        normalized_sources = tuple(str(col).strip() for col in self.source_columns if str(col).strip())
        object.__setattr__(self, "source_columns", normalized_sources)

        if self.lookback is not None and self.lookback <= 0:
            raise ValidationError(
                "FeatureSpec.lookback must be strictly positive when provided.",
                feature_name=self.name,
                lookback=self.lookback,
            )

        if self.lag < 0:
            raise ValidationError(
                "FeatureSpec.lag must be >= 0.",
                feature_name=self.name,
                lag=self.lag,
            )

        dtype_value = str(self.dtype).strip()
        if not dtype_value:
            raise ValidationError("FeatureSpec.dtype must be non-empty.", feature_name=self.name)
        object.__setattr__(self, "dtype", dtype_value)

    @property
    def warmup_bars(self) -> int:
        """
        Minimum number of bars before this feature is expected to be usable.
        """
        return int((self.lookback or 0) + self.lag)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "name": self.name,
            "group": self.group.value,
            **filter_none_values(
                {
                    "description": self.description,
                    "lookback": self.lookback,
                }
            ),
            "source_columns": list(self.source_columns),
            "lag": self.lag,
            "warmup_bars": self.warmup_bars,
            "is_normalized": self.is_normalized,
            "nullable": self.nullable,
            "dtype": self.dtype,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class FeatureSetMetadata:
    """
    Metadata describing a feature matrix.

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
        Optional pipeline or module name that produced the features.
    feature_set_version :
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
    feature_set_version: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.symbol or not str(self.symbol).strip():
            raise ValidationError("FeatureSetMetadata.symbol must be non-empty.")

        if not self.asset or not str(self.asset).strip():
            raise ValidationError("FeatureSetMetadata.asset must be non-empty.")

        if not self.quote_currency or not str(self.quote_currency).strip():
            raise ValidationError("FeatureSetMetadata.quote_currency must be non-empty.")

        timeframe_value = str(self.timeframe).strip().lower()
        if not timeframe_value:
            raise ValidationError("FeatureSetMetadata.timeframe must be non-empty.")
        object.__setattr__(self, "timeframe", timeframe_value)

        if not isinstance(self.exchange, Exchange):
            object.__setattr__(self, "exchange", Exchange(str(self.exchange).lower()))

        if not isinstance(self.asset_class, AssetClass):
            object.__setattr__(self, "asset_class", AssetClass(str(self.asset_class).lower()))

        if not self.timezone or not str(self.timezone).strip():
            raise ValidationError("FeatureSetMetadata.timezone must be non-empty.")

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
                    "feature_set_version": self.feature_set_version,
                }
            ),
            "metadata": dict(self.metadata),
        }


# ============================================================================
# FEATURE DATASET
# ============================================================================


@dataclass(frozen=True)
class FeatureFrame:
    """
    Canonical feature dataset domain object.

    Structure
    ---------
    Required columns:
    - timestamp
    - one or more feature columns

    Optional metadata columns:
    - symbol
    - timeframe
    - exchange

    Notes
    -----
    - features are stored in explicit columns, not hidden in indices
    - timestamps are normalized and sorted
    - feature names must be registered in `feature_specs`
    - `feature_specs` acts as the structural truth for feature columns
    """

    data: pd.DataFrame
    feature_specs: tuple[FeatureSpec, ...]
    metadata: FeatureSetMetadata
    validate_strict: bool = True

    def __post_init__(self) -> None:
        normalized_data, normalized_specs = self._validate_and_normalize(
            data=self.data,
            feature_specs=self.feature_specs,
            metadata=self.metadata,
            validate_strict=self.validate_strict,
        )
        object.__setattr__(self, "data", normalized_data)
        object.__setattr__(self, "feature_specs", normalized_specs)

    @staticmethod
    def _validate_and_normalize(
        *,
        data: pd.DataFrame,
        feature_specs: Iterable[FeatureSpec],
        metadata: FeatureSetMetadata,
        validate_strict: bool,
    ) -> tuple[pd.DataFrame, tuple[FeatureSpec, ...]]:
        if not isinstance(data, pd.DataFrame):
            raise ValidationError("FeatureFrame.data must be a pandas DataFrame.")

        df = safe_copy_df(data)
        if df is None or df.empty:
            raise ValidationError("FeatureFrame.data must not be empty.")

        if COL_TIMESTAMP not in df.columns and df.index.name == COL_TIMESTAMP:
            df = df.reset_index()

        if COL_TIMESTAMP not in df.columns:
            raise SchemaError("FeatureFrame.data must contain a 'timestamp' column.")

        specs = tuple(feature_specs)
        if not specs:
            raise ValidationError("FeatureFrame.feature_specs must not be empty.")

        feature_names = [spec.name for spec in specs]
        if len(set(feature_names)) != len(feature_names):
            duplicates = sorted({name for name in feature_names if feature_names.count(name) > 1})
            raise ValidationError(
                "FeatureFrame.feature_specs contains duplicate feature names.",
                duplicate_feature_names=duplicates,
            )

        missing_columns = [name for name in feature_names if name not in df.columns]
        if missing_columns:
            raise SchemaError(
                "FeatureFrame.data is missing declared feature columns.",
                missing_feature_columns=missing_columns,
            )

        unknown_feature_like_columns = [
            col
            for col in df.columns
            if str(col).startswith(FEATURE_PREFIX) and col not in set(feature_names)
        ]
        if validate_strict and unknown_feature_like_columns:
            raise SchemaError(
                "FeatureFrame.data contains feature-like columns absent from feature_specs.",
                unknown_feature_columns=sorted(unknown_feature_like_columns),
            )

        df = df.copy()
        df[COL_TIMESTAMP] = pd.to_datetime(df[COL_TIMESTAMP], utc=True, errors="coerce")
        if df[COL_TIMESTAMP].isna().any():
            bad_count = int(df[COL_TIMESTAMP].isna().sum())
            raise SchemaError(
                "FeatureFrame contains invalid timestamps.",
                invalid_timestamp_count=bad_count,
            )

        df = df.sort_values(COL_TIMESTAMP, kind="mergesort").reset_index(drop=True)

        if df[COL_TIMESTAMP].duplicated().any():
            duplicate_count = int(df[COL_TIMESTAMP].duplicated().sum())
            raise SchemaError(
                "FeatureFrame contains duplicated timestamps.",
                duplicate_timestamp_count=duplicate_count,
            )

        # Force numeric conversion for declared features.
        for spec in specs:
            df[spec.name] = pd.to_numeric(df[spec.name], errors="coerce")

        invalid_counts = {
            spec.name: int(df[spec.name].isna().sum())
            for spec in specs
            if not spec.nullable and df[spec.name].isna().any()
        }
        if invalid_counts:
            raise SchemaError(
                "FeatureFrame contains NaNs in non-nullable features.",
                invalid_counts=invalid_counts,
            )

        # Add or normalize metadata columns.
        if COL_SYMBOL in df.columns:
            seen_symbols = df[COL_SYMBOL].dropna().astype(str).str.strip().unique().tolist()
            if validate_strict and seen_symbols and seen_symbols != [metadata.symbol]:
                raise SchemaError(
                    "FeatureFrame symbol column is inconsistent with metadata.",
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
                    "FeatureFrame timeframe column is inconsistent with metadata.",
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
                    "FeatureFrame exchange column is inconsistent with metadata.",
                    dataframe_exchanges=seen_exchanges,
                    metadata_exchange=exchange_value,
                )
            df[COL_EXCHANGE] = exchange_value
        else:
            df[COL_EXCHANGE] = exchange_value

        ordered_columns = [
            COL_TIMESTAMP,
            *feature_names,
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
        feature_specs: Iterable[FeatureSpec],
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
        feature_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
    ) -> "FeatureFrame":
        """
        Build a validated FeatureFrame from a pandas DataFrame.
        """
        metadata_obj = FeatureSetMetadata(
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
            feature_set_version=feature_set_version,
            metadata=metadata or {},
        )
        return cls(
            data=data,
            feature_specs=tuple(feature_specs),
            metadata=metadata_obj,
            validate_strict=validate_strict,
        )

    @classmethod
    def from_market_data(
        cls,
        market_data: MarketDataFrame,
        data: pd.DataFrame,
        *,
        feature_specs: Iterable[FeatureSpec],
        generated_by: Optional[str] = None,
        feature_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
        require_exact_timestamp_match: bool = True,
    ) -> "FeatureFrame":
        """
        Build a FeatureFrame aligned to an existing MarketDataFrame.

        This is the safest constructor for most pipelines because it preserves
        the dataset identity from the source market data object.
        """
        instance = cls.from_dataframe(
            data=data,
            feature_specs=feature_specs,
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
            feature_set_version=feature_set_version,
            metadata=metadata,
            validate_strict=validate_strict,
        )

        if require_exact_timestamp_match:
            source_ts = market_data.data[COL_TIMESTAMP].reset_index(drop=True)
            feat_ts = instance.data[COL_TIMESTAMP].reset_index(drop=True)

            if len(source_ts) != len(feat_ts):
                raise ValidationError(
                    "FeatureFrame timestamps length differs from source MarketDataFrame.",
                    market_data_rows=len(source_ts),
                    feature_rows=len(feat_ts),
                )

            if not source_ts.equals(feat_ts):
                raise ValidationError(
                    "FeatureFrame timestamps are not perfectly aligned with MarketDataFrame.",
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
    def feature_names(self) -> list[str]:
        return [spec.name for spec in self.feature_specs]

    @property
    def feature_groups(self) -> list[str]:
        return [spec.group.value for spec in self.feature_specs]

    @property
    def n_rows(self) -> int:
        return int(len(self.data))

    @property
    def n_features(self) -> int:
        return int(len(self.feature_specs))

    @property
    def start_timestamp(self) -> pd.Timestamp:
        return self.data[COL_TIMESTAMP].iloc[0]

    @property
    def end_timestamp(self) -> pd.Timestamp:
        return self.data[COL_TIMESTAMP].iloc[-1]

    @property
    def max_warmup_bars(self) -> int:
        """
        Maximum warm-up horizon across all declared features.
        """
        return max(spec.warmup_bars for spec in self.feature_specs)

    def to_dataframe(self, *, copy: bool = True, set_index: bool = False) -> pd.DataFrame:
        """
        Export the canonical feature dataframe.
        """
        df = self.data.copy(deep=True) if copy else self.data
        if set_index:
            return df.set_index(COL_TIMESTAMP)
        return df

    def get_feature_spec(self, name: str) -> FeatureSpec:
        """
        Return the FeatureSpec associated with a feature name.
        """
        for spec in self.feature_specs:
            if spec.name == name:
                return spec
        raise ValidationError("Unknown feature name.", feature_name=name)

    def get_feature_columns(self) -> pd.DataFrame:
        """
        Return a dataframe containing only declared feature columns.
        """
        return self.data[self.feature_names].copy()

    def get_nullable_feature_names(self) -> list[str]:
        """
        Return feature names whose specs allow NaNs.
        """
        return [spec.name for spec in self.feature_specs if spec.nullable]

    def get_non_nullable_feature_names(self) -> list[str]:
        """
        Return feature names whose specs do not allow NaNs.
        """
        return [spec.name for spec in self.feature_specs if not spec.nullable]

    def get_group_columns(self, group: FeatureGroup | str) -> list[str]:
        """
        Return feature names belonging to a given feature group.
        """
        group_obj = group if isinstance(group, FeatureGroup) else FeatureGroup(str(group).lower())
        return [spec.name for spec in self.feature_specs if spec.group == group_obj]

    def slice(
        self,
        start: Optional[TimestampLike] = None,
        end: Optional[TimestampLike] = None,
    ) -> "FeatureFrame":
        """
        Return a time-sliced FeatureFrame preserving metadata and specs.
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
                "FeatureFrame.slice produced an empty dataset.",
                start=start,
                end=end,
            )

        return FeatureFrame(
            data=df.reset_index(drop=True),
            feature_specs=self.feature_specs,
            metadata=self.metadata,
            validate_strict=self.validate_strict,
        )

    def drop_warmup_rows(self) -> "FeatureFrame":
        """
        Drop the initial warm-up region implied by the feature specifications.

        This is often useful before training / signal generation to remove
        deterministic NaN zones created by rolling windows and lags.
        """
        warmup = self.max_warmup_bars
        if warmup <= 0:
            return self

        if warmup >= len(self.data):
            raise ValidationError(
                "Cannot drop warm-up rows: warm-up exceeds dataset length.",
                warmup_bars=warmup,
                n_rows=len(self.data),
            )

        return FeatureFrame(
            data=self.data.iloc[warmup:].reset_index(drop=True),
            feature_specs=self.feature_specs,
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
            raise ValidationError(
                "FeatureFrame symbol differs from MarketDataFrame symbol.",
                feature_symbol=self.symbol,
                market_symbol=market_data.symbol,
            )

        if self.timeframe != market_data.timeframe:
            raise ValidationError(
                "FeatureFrame timeframe differs from MarketDataFrame timeframe.",
                feature_timeframe=self.timeframe,
                market_timeframe=market_data.timeframe,
            )

        if self.exchange != market_data.exchange:
            raise ValidationError(
                "FeatureFrame exchange differs from MarketDataFrame exchange.",
                feature_exchange=self.exchange.value,
                market_exchange=market_data.exchange.value,
            )

        if require_exact_timestamp_match:
            source_ts = market_data.data[COL_TIMESTAMP].reset_index(drop=True)
            feat_ts = self.data[COL_TIMESTAMP].reset_index(drop=True)

            if len(source_ts) != len(feat_ts):
                raise ValidationError(
                    "FeatureFrame and MarketDataFrame have different numbers of rows.",
                    market_data_rows=len(source_ts),
                    feature_rows=len(feat_ts),
                )

            if not source_ts.equals(feat_ts):
                raise ValidationError(
                    "FeatureFrame timestamps are not aligned with MarketDataFrame."
                )

    def null_report(self) -> dict[str, int]:
        """
        Return the per-feature null count report.
        """
        return {
            spec.name: int(self.data[spec.name].isna().sum())
            for spec in self.feature_specs
        }

    def coverage_report(self) -> dict[str, float]:
        """
        Return non-null coverage ratio by feature.
        """
        total = float(len(self.data))
        if total <= 0:
            raise ValidationError("FeatureFrame is empty; coverage report is undefined.")

        return {
            spec.name: float(self.data[spec.name].notna().sum()) / total
            for spec in self.feature_specs
        }

    def to_dict(self) -> dict[str, Any]:
        """
        Compact domain representation for logging / reporting.
        """
        return {
            "metadata": self.metadata.to_dict(),
            "n_rows": self.n_rows,
            "n_features": self.n_features,
            "feature_names": self.feature_names,
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
            "max_warmup_bars": self.max_warmup_bars,
        }