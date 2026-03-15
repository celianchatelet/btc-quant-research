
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
    SIGNAL_PREFIX,
)
from btc_quant_institutional.core.enums import AssetClass, Exchange, SignalSide, SignalType
from btc_quant_institutional.core.exceptions import SchemaError, ValidationError
from btc_quant_institutional.core.types import MetadataDict, SignalName, TimestampLike
from btc_quant_institutional.core.utils import (
    ensure_monotonic_increasing_index,
    filter_none_values,
    safe_copy_df,
    to_timestamp,
)

from btc_quant_institutional.domain.features import FeatureFrame
from btc_quant_institutional.domain.labels import LabelFrame
from btc_quant_institutional.domain.market_data import MarketDataFrame


# ============================================================================
# SIGNAL SPECIFICATIONS
# ============================================================================


@dataclass(frozen=True)
class SignalSpec:
    """
    Specification for a single signal column.

    Parameters
    ----------
    name :
        Canonical signal column name.
    signal_type :
        Logical signal family.
    description :
        Human-readable signal description.
    side_semantics :
        Side convention used by the signal values.
    horizon_bars :
        Intended holding / signal relevance horizon in bars.
    decision_lag_bars :
        Number of bars between signal timestamp and earliest tradable action.
        For a realistic BTC 1H setup this is often >= 1.
    allows_flat :
        Whether the signal explicitly supports a neutral / flat state.
    nullable :
        Whether NaNs are allowed, typically for warm-up or filtered-out zones.
    dtype :
        Expected dtype family as descriptive text.
    metadata :
        Extensible provenance / research metadata.
    """

    name: SignalName
    signal_type: SignalType
    description: Optional[str] = None
    side_semantics: SignalSide = SignalSide.LONG_FLAT_SHORT
    horizon_bars: int = 1
    decision_lag_bars: int = 1
    allows_flat: bool = True
    nullable: bool = False
    dtype: str = "float64"
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalized_name = str(self.name).strip()
        if not normalized_name:
            raise ValidationError("SignalSpec.name must be a non-empty string.")

        if " " in normalized_name:
            raise ValidationError(
                "SignalSpec.name must not contain spaces.",
                signal_name=normalized_name,
            )

        if not normalized_name.startswith(SIGNAL_PREFIX):
            raise ValidationError(
                f"SignalSpec.name must start with '{SIGNAL_PREFIX}'.",
                signal_name=normalized_name,
            )
        object.__setattr__(self, "name", normalized_name)

        if not isinstance(self.signal_type, SignalType):
            object.__setattr__(self, "signal_type", SignalType(str(self.signal_type).lower()))

        if not isinstance(self.side_semantics, SignalSide):
            object.__setattr__(
                self,
                "side_semantics",
                SignalSide(str(self.side_semantics).lower()),
            )

        if self.horizon_bars <= 0:
            raise ValidationError(
                "SignalSpec.horizon_bars must be strictly positive.",
                signal_name=self.name,
                horizon_bars=self.horizon_bars,
            )

        if self.decision_lag_bars < 0:
            raise ValidationError(
                "SignalSpec.decision_lag_bars must be >= 0.",
                signal_name=self.name,
                decision_lag_bars=self.decision_lag_bars,
            )

        dtype_value = str(self.dtype).strip()
        if not dtype_value:
            raise ValidationError(
                "SignalSpec.dtype must be non-empty.",
                signal_name=self.name,
            )
        object.__setattr__(self, "dtype", dtype_value)

    @property
    def warmup_bars(self) -> int:
        """
        Structural delay cost of the signal.
        """
        return int(self.decision_lag_bars)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "name": self.name,
            "signal_type": self.signal_type.value,
            "side_semantics": self.side_semantics.value,
            **filter_none_values(
                {
                    "description": self.description,
                }
            ),
            "horizon_bars": self.horizon_bars,
            "decision_lag_bars": self.decision_lag_bars,
            "warmup_bars": self.warmup_bars,
            "allows_flat": self.allows_flat,
            "nullable": self.nullable,
            "dtype": self.dtype,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class SignalSetMetadata:
    """
    Metadata describing a signal matrix.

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
        Optional model / module / pipeline that produced the signals.
    signal_set_version :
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
    signal_set_version: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.symbol or not str(self.symbol).strip():
            raise ValidationError("SignalSetMetadata.symbol must be non-empty.")

        if not self.asset or not str(self.asset).strip():
            raise ValidationError("SignalSetMetadata.asset must be non-empty.")

        if not self.quote_currency or not str(self.quote_currency).strip():
            raise ValidationError("SignalSetMetadata.quote_currency must be non-empty.")

        timeframe_value = str(self.timeframe).strip().lower()
        if not timeframe_value:
            raise ValidationError("SignalSetMetadata.timeframe must be non-empty.")
        object.__setattr__(self, "timeframe", timeframe_value)

        if not isinstance(self.exchange, Exchange):
            object.__setattr__(self, "exchange", Exchange(str(self.exchange).lower()))

        if not isinstance(self.asset_class, AssetClass):
            object.__setattr__(self, "asset_class", AssetClass(str(self.asset_class).lower()))

        if not self.timezone or not str(self.timezone).strip():
            raise ValidationError("SignalSetMetadata.timezone must be non-empty.")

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
                    "signal_set_version": self.signal_set_version,
                }
            ),
            "metadata": dict(self.metadata),
        }


# ============================================================================
# POINT-IN-TIME SIGNAL OBJECT
# ============================================================================


@dataclass(frozen=True)
class TradingSignal:
    """
    Immutable point-in-time trading signal.

    Parameters
    ----------
    timestamp :
        Signal timestamp.
    name :
        Canonical signal name.
    value :
        Raw signal value.
    side :
        Interpreted side of the signal.
    symbol :
        Instrument symbol.
    timeframe :
        Dataset frequency.
    exchange :
        Exchange / venue.
    confidence :
        Optional model confidence in [0, 1].
    strength :
        Optional signal strength score.
    horizon_bars :
        Intended signal relevance horizon.
    decision_lag_bars :
        Earliest tradable delay after signal emission.
    metadata :
        Extensible provenance / contextual metadata.
    """

    timestamp: TimestampLike
    name: SignalName
    value: float
    side: SignalSide
    symbol: str = DEFAULT_SYMBOL
    timeframe: str = DEFAULT_TIMEFRAME.lower()
    exchange: Exchange = Exchange(DEFAULT_EXCHANGE)
    confidence: Optional[float] = None
    strength: Optional[float] = None
    horizon_bars: int = 1
    decision_lag_bars: int = 1
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        ts = to_timestamp(self.timestamp, utc=True)
        object.__setattr__(self, "timestamp", ts)

        normalized_name = str(self.name).strip()
        if not normalized_name:
            raise ValidationError("TradingSignal.name must be non-empty.")
        object.__setattr__(self, "name", normalized_name)

        if not isinstance(self.side, SignalSide):
            object.__setattr__(self, "side", SignalSide(str(self.side).lower()))

        timeframe_value = str(self.timeframe).strip().lower()
        if not timeframe_value:
            raise ValidationError("TradingSignal.timeframe must be non-empty.")
        object.__setattr__(self, "timeframe", timeframe_value)

        if not isinstance(self.exchange, Exchange):
            object.__setattr__(self, "exchange", Exchange(str(self.exchange).lower()))

        if not self.symbol or not str(self.symbol).strip():
            raise ValidationError("TradingSignal.symbol must be non-empty.")

        value_float = float(self.value)
        if pd.isna(value_float):
            raise ValidationError("TradingSignal.value must be finite.")
        object.__setattr__(self, "value", value_float)

        if self.confidence is not None:
            confidence_float = float(self.confidence)
            if pd.isna(confidence_float):
                raise ValidationError("TradingSignal.confidence must be finite when provided.")
            if not (0.0 <= confidence_float <= 1.0):
                raise ValidationError(
                    "TradingSignal.confidence must be in [0, 1].",
                    confidence=confidence_float,
                )
            object.__setattr__(self, "confidence", confidence_float)

        if self.strength is not None:
            strength_float = float(self.strength)
            if pd.isna(strength_float):
                raise ValidationError("TradingSignal.strength must be finite when provided.")
            object.__setattr__(self, "strength", strength_float)

        if self.horizon_bars <= 0:
            raise ValidationError(
                "TradingSignal.horizon_bars must be strictly positive.",
                horizon_bars=self.horizon_bars,
            )

        if self.decision_lag_bars < 0:
            raise ValidationError(
                "TradingSignal.decision_lag_bars must be >= 0.",
                decision_lag_bars=self.decision_lag_bars,
            )

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical row representation."""
        return {
            COL_TIMESTAMP: self.timestamp,
            "signal_name": self.name,
            "signal_value": self.value,
            "signal_side": self.side.value,
            "signal_confidence": self.confidence,
            "signal_strength": self.strength,
            "signal_horizon_bars": self.horizon_bars,
            "signal_decision_lag_bars": self.decision_lag_bars,
            COL_SYMBOL: self.symbol,
            COL_TIMEFRAME: self.timeframe,
            COL_EXCHANGE: self.exchange.value,
            "metadata": dict(self.metadata),
        }


# ============================================================================
# SIGNAL DATASET
# ============================================================================


@dataclass(frozen=True)
class SignalFrame:
    """
    Canonical signal dataset domain object.

    Structure
    ---------
    Required columns:
    - timestamp
    - one or more declared signal columns

    Optional standard columns:
    - signal side columns, suffixed with ``_side``
    - signal confidence columns, suffixed with ``_confidence``
    - signal strength columns, suffixed with ``_strength``
    - symbol
    - timeframe
    - exchange

    Notes
    -----
    - timestamps are normalized and sorted
    - signal names must be declared in `signal_specs`
    - `signal_specs` is the structural truth for signal columns
    - auxiliary columns remain optional to support both simple and rich signals
    """

    data: pd.DataFrame
    signal_specs: tuple[SignalSpec, ...]
    metadata: SignalSetMetadata
    validate_strict: bool = True

    def __post_init__(self) -> None:
        normalized_data, normalized_specs = self._validate_and_normalize(
            data=self.data,
            signal_specs=self.signal_specs,
            metadata=self.metadata,
            validate_strict=self.validate_strict,
        )
        object.__setattr__(self, "data", normalized_data)
        object.__setattr__(self, "signal_specs", normalized_specs)

    @staticmethod
    def _side_column(signal_name: str) -> str:
        return f"{signal_name}_side"

    @staticmethod
    def _confidence_column(signal_name: str) -> str:
        return f"{signal_name}_confidence"

    @staticmethod
    def _strength_column(signal_name: str) -> str:
        return f"{signal_name}_strength"

    @classmethod
    def _validate_and_normalize(
        cls,
        *,
        data: pd.DataFrame,
        signal_specs: Iterable[SignalSpec],
        metadata: SignalSetMetadata,
        validate_strict: bool,
    ) -> tuple[pd.DataFrame, tuple[SignalSpec, ...]]:
        if not isinstance(data, pd.DataFrame):
            raise ValidationError("SignalFrame.data must be a pandas DataFrame.")

        df = safe_copy_df(data)
        if df is None or df.empty:
            raise ValidationError("SignalFrame.data must not be empty.")

        if COL_TIMESTAMP not in df.columns and df.index.name == COL_TIMESTAMP:
            df = df.reset_index()

        if COL_TIMESTAMP not in df.columns:
            raise SchemaError("SignalFrame.data must contain a 'timestamp' column.")

        specs = tuple(signal_specs)
        if not specs:
            raise ValidationError("SignalFrame.signal_specs must not be empty.")

        signal_names = [spec.name for spec in specs]
        if len(set(signal_names)) != len(signal_names):
            duplicates = sorted({name for name in signal_names if signal_names.count(name) > 1})
            raise ValidationError(
                "SignalFrame.signal_specs contains duplicate signal names.",
                duplicate_signal_names=duplicates,
            )

        missing_columns = [name for name in signal_names if name not in df.columns]
        if missing_columns:
            raise SchemaError(
                "SignalFrame.data is missing declared signal columns.",
                missing_signal_columns=missing_columns,
            )

        unknown_signal_like_columns = [
            col
            for col in df.columns
            if str(col).startswith(SIGNAL_PREFIX)
            and not (
                str(col).endswith("_side")
                or str(col).endswith("_confidence")
                or str(col).endswith("_strength")
            )
            and col not in set(signal_names)
        ]
        if validate_strict and unknown_signal_like_columns:
            raise SchemaError(
                "SignalFrame.data contains signal-like columns absent from signal_specs.",
                unknown_signal_columns=sorted(unknown_signal_like_columns),
            )

        df = df.copy()
        df[COL_TIMESTAMP] = pd.to_datetime(df[COL_TIMESTAMP], utc=True, errors="coerce")
        if df[COL_TIMESTAMP].isna().any():
            invalid_count = int(df[COL_TIMESTAMP].isna().sum())
            raise SchemaError(
                "SignalFrame contains invalid timestamps.",
                invalid_timestamp_count=invalid_count,
            )

        df = df.sort_values(COL_TIMESTAMP, kind="mergesort").reset_index(drop=True)

        if df[COL_TIMESTAMP].duplicated().any():
            duplicate_count = int(df[COL_TIMESTAMP].duplicated().sum())
            raise SchemaError(
                "SignalFrame contains duplicated timestamps.",
                duplicate_timestamp_count=duplicate_count,
            )

        ordered_columns: list[str] = [COL_TIMESTAMP]

        for spec in specs:
            df[spec.name] = pd.to_numeric(df[spec.name], errors="coerce")
            if not spec.nullable and df[spec.name].isna().any():
                invalid_count = int(df[spec.name].isna().sum())
                raise SchemaError(
                    "SignalFrame contains NaNs in a non-nullable signal column.",
                    signal_name=spec.name,
                    invalid_count=invalid_count,
                )

            ordered_columns.append(spec.name)

            side_col = cls._side_column(spec.name)
            if side_col in df.columns:
                df[side_col] = df[side_col].astype("string")
                valid_values = {side.value for side in SignalSide}
                observed = set(df.loc[df[side_col].notna(), side_col].astype(str).str.lower().tolist())
                invalid_values = sorted(observed - valid_values)
                if invalid_values:
                    raise SchemaError(
                        "SignalFrame contains invalid side values.",
                        signal_name=spec.name,
                        invalid_side_values=invalid_values,
                    )
                df[side_col] = df[side_col].str.lower()
                ordered_columns.append(side_col)

            confidence_col = cls._confidence_column(spec.name)
            if confidence_col in df.columns:
                df[confidence_col] = pd.to_numeric(df[confidence_col], errors="coerce")
                invalid_conf = (
                    df[confidence_col].notna()
                    & ((df[confidence_col] < 0.0) | (df[confidence_col] > 1.0))
                )
                if invalid_conf.any():
                    raise SchemaError(
                        "SignalFrame contains confidence values outside [0, 1].",
                        signal_name=spec.name,
                        invalid_count=int(invalid_conf.sum()),
                    )
                ordered_columns.append(confidence_col)

            strength_col = cls._strength_column(spec.name)
            if strength_col in df.columns:
                df[strength_col] = pd.to_numeric(df[strength_col], errors="coerce")
                ordered_columns.append(strength_col)

        if COL_SYMBOL in df.columns:
            seen_symbols = df[COL_SYMBOL].dropna().astype(str).str.strip().unique().tolist()
            if validate_strict and seen_symbols and seen_symbols != [metadata.symbol]:
                raise SchemaError(
                    "SignalFrame symbol column is inconsistent with metadata.",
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
                    "SignalFrame timeframe column is inconsistent with metadata.",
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
                    "SignalFrame exchange column is inconsistent with metadata.",
                    dataframe_exchanges=seen_exchanges,
                    metadata_exchange=exchange_value,
                )
            df[COL_EXCHANGE] = exchange_value
        else:
            df[COL_EXCHANGE] = exchange_value

        ordered_columns.extend([COL_SYMBOL, COL_TIMEFRAME, COL_EXCHANGE])
        df = df[ordered_columns]

        df = ensure_monotonic_increasing_index(df.set_index(COL_TIMESTAMP)).reset_index()

        return df, specs

    @classmethod
    def from_dataframe(
        cls,
        data: pd.DataFrame,
        *,
        signal_specs: Iterable[SignalSpec],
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
        signal_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
    ) -> "SignalFrame":
        """
        Build a validated SignalFrame from a pandas DataFrame.
        """
        metadata_obj = SignalSetMetadata(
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
            signal_set_version=signal_set_version,
            metadata=metadata or {},
        )
        return cls(
            data=data,
            signal_specs=tuple(signal_specs),
            metadata=metadata_obj,
            validate_strict=validate_strict,
        )

    @classmethod
    def from_market_data(
        cls,
        market_data: MarketDataFrame,
        data: pd.DataFrame,
        *,
        signal_specs: Iterable[SignalSpec],
        generated_by: Optional[str] = None,
        signal_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
        require_exact_timestamp_match: bool = True,
    ) -> "SignalFrame":
        """
        Build a SignalFrame aligned to an existing MarketDataFrame.
        """
        instance = cls.from_dataframe(
            data=data,
            signal_specs=signal_specs,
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
            signal_set_version=signal_set_version,
            metadata=metadata,
            validate_strict=validate_strict,
        )

        if require_exact_timestamp_match:
            source_ts = market_data.data[COL_TIMESTAMP].reset_index(drop=True)
            signal_ts = instance.data[COL_TIMESTAMP].reset_index(drop=True)

            if len(source_ts) != len(signal_ts):
                raise ValidationError(
                    "SignalFrame timestamps length differs from source MarketDataFrame.",
                    market_data_rows=len(source_ts),
                    signal_rows=len(signal_ts),
                )

            if not source_ts.equals(signal_ts):
                raise ValidationError(
                    "SignalFrame timestamps are not perfectly aligned with MarketDataFrame."
                )

        return instance

    @classmethod
    def from_feature_frame(
        cls,
        feature_frame: FeatureFrame,
        data: pd.DataFrame,
        *,
        signal_specs: Iterable[SignalSpec],
        generated_by: Optional[str] = None,
        signal_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
        require_exact_timestamp_match: bool = True,
    ) -> "SignalFrame":
        """
        Build a SignalFrame aligned to an existing FeatureFrame.
        """
        instance = cls.from_dataframe(
            data=data,
            signal_specs=signal_specs,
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
            signal_set_version=signal_set_version,
            metadata=metadata,
            validate_strict=validate_strict,
        )

        if require_exact_timestamp_match:
            feature_ts = feature_frame.data[COL_TIMESTAMP].reset_index(drop=True)
            signal_ts = instance.data[COL_TIMESTAMP].reset_index(drop=True)

            if len(feature_ts) != len(signal_ts):
                raise ValidationError(
                    "SignalFrame timestamps length differs from source FeatureFrame.",
                    feature_rows=len(feature_ts),
                    signal_rows=len(signal_ts),
                )

            if not feature_ts.equals(signal_ts):
                raise ValidationError(
                    "SignalFrame timestamps are not perfectly aligned with FeatureFrame."
                )

        return instance

    @classmethod
    def from_label_frame(
        cls,
        label_frame: LabelFrame,
        data: pd.DataFrame,
        *,
        signal_specs: Iterable[SignalSpec],
        generated_by: Optional[str] = None,
        signal_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
        require_exact_timestamp_match: bool = True,
    ) -> "SignalFrame":
        """
        Build a SignalFrame aligned to an existing LabelFrame.
        """
        instance = cls.from_dataframe(
            data=data,
            signal_specs=signal_specs,
            symbol=label_frame.metadata.symbol,
            asset=label_frame.metadata.asset,
            quote_currency=label_frame.metadata.quote_currency,
            timeframe=label_frame.metadata.timeframe,
            exchange=label_frame.metadata.exchange,
            asset_class=label_frame.metadata.asset_class,
            timezone=label_frame.metadata.timezone,
            dataset_name=label_frame.metadata.dataset_name,
            source=label_frame.metadata.source,
            generated_by=generated_by,
            signal_set_version=signal_set_version,
            metadata=metadata,
            validate_strict=validate_strict,
        )

        if require_exact_timestamp_match:
            label_ts = label_frame.data[COL_TIMESTAMP].reset_index(drop=True)
            signal_ts = instance.data[COL_TIMESTAMP].reset_index(drop=True)

            if len(label_ts) != len(signal_ts):
                raise ValidationError(
                    "SignalFrame timestamps length differs from source LabelFrame.",
                    label_rows=len(label_ts),
                    signal_rows=len(signal_ts),
                )

            if not label_ts.equals(signal_ts):
                raise ValidationError(
                    "SignalFrame timestamps are not perfectly aligned with LabelFrame."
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
    def signal_names(self) -> list[str]:
        return [spec.name for spec in self.signal_specs]

    @property
    def n_rows(self) -> int:
        return int(len(self.data))

    @property
    def n_signals(self) -> int:
        return int(len(self.signal_specs))

    @property
    def start_timestamp(self) -> pd.Timestamp:
        return self.data[COL_TIMESTAMP].iloc[0]

    @property
    def end_timestamp(self) -> pd.Timestamp:
        return self.data[COL_TIMESTAMP].iloc[-1]

    @property
    def max_decision_lag_bars(self) -> int:
        """
        Maximum explicit signal-to-decision lag across all signals.
        """
        return max(spec.decision_lag_bars for spec in self.signal_specs)

    def to_dataframe(self, *, copy: bool = True, set_index: bool = False) -> pd.DataFrame:
        """
        Export the canonical signal dataframe.
        """
        df = self.data.copy(deep=True) if copy else self.data
        if set_index:
            return df.set_index(COL_TIMESTAMP)
        return df

    def get_signal_spec(self, name: str) -> SignalSpec:
        """
        Return the SignalSpec associated with a signal name.
        """
        for spec in self.signal_specs:
            if spec.name == name:
                return spec
        raise ValidationError("Unknown signal name.", signal_name=name)

    def get_signal_columns(self) -> pd.DataFrame:
        """
        Return a dataframe containing only declared signal columns.
        """
        return self.data[self.signal_names].copy()

    def get_signal_side_column(self, signal_name: str) -> Optional[pd.Series]:
        """
        Return the optional side column associated with a signal.
        """
        self.get_signal_spec(signal_name)
        side_col = self._side_column(signal_name)
        if side_col not in self.data.columns:
            return None
        return self.data[side_col].copy()

    def get_signal_confidence_column(self, signal_name: str) -> Optional[pd.Series]:
        """
        Return the optional confidence column associated with a signal.
        """
        self.get_signal_spec(signal_name)
        confidence_col = self._confidence_column(signal_name)
        if confidence_col not in self.data.columns:
            return None
        return self.data[confidence_col].copy()

    def get_signal_strength_column(self, signal_name: str) -> Optional[pd.Series]:
        """
        Return the optional strength column associated with a signal.
        """
        self.get_signal_spec(signal_name)
        strength_col = self._strength_column(signal_name)
        if strength_col not in self.data.columns:
            return None
        return self.data[strength_col].copy()

    def slice(
        self,
        start: Optional[TimestampLike] = None,
        end: Optional[TimestampLike] = None,
    ) -> "SignalFrame":
        """
        Return a time-sliced SignalFrame preserving metadata and specs.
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
                "SignalFrame.slice produced an empty dataset.",
                start=start,
                end=end,
            )

        return SignalFrame(
            data=df.reset_index(drop=True),
            signal_specs=self.signal_specs,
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
                "SignalFrame symbol differs from MarketDataFrame symbol.",
                signal_symbol=self.symbol,
                market_symbol=market_data.symbol,
            )

        if self.timeframe != market_data.timeframe:
            raise ValidationError(
                "SignalFrame timeframe differs from MarketDataFrame timeframe.",
                signal_timeframe=self.timeframe,
                market_timeframe=market_data.timeframe,
            )

        if self.exchange != market_data.exchange:
            raise ValidationError(
                "SignalFrame exchange differs from MarketDataFrame exchange.",
                signal_exchange=self.exchange.value,
                market_exchange=market_data.exchange.value,
            )

        if require_exact_timestamp_match:
            source_ts = market_data.data[COL_TIMESTAMP].reset_index(drop=True)
            signal_ts = self.data[COL_TIMESTAMP].reset_index(drop=True)

            if len(source_ts) != len(signal_ts):
                raise ValidationError(
                    "SignalFrame and MarketDataFrame have different numbers of rows.",
                    market_data_rows=len(source_ts),
                    signal_rows=len(signal_ts),
                )

            if not source_ts.equals(signal_ts):
                raise ValidationError(
                    "SignalFrame timestamps are not aligned with MarketDataFrame."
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
            raise ValidationError(
                "SignalFrame symbol differs from FeatureFrame symbol.",
                signal_symbol=self.symbol,
                feature_symbol=feature_frame.symbol,
            )

        if self.timeframe != feature_frame.timeframe:
            raise ValidationError(
                "SignalFrame timeframe differs from FeatureFrame timeframe.",
                signal_timeframe=self.timeframe,
                feature_timeframe=feature_frame.timeframe,
            )

        if self.exchange != feature_frame.exchange:
            raise ValidationError(
                "SignalFrame exchange differs from FeatureFrame exchange.",
                signal_exchange=self.exchange.value,
                feature_exchange=feature_frame.exchange.value,
            )

        if require_exact_timestamp_match:
            feature_ts = feature_frame.data[COL_TIMESTAMP].reset_index(drop=True)
            signal_ts = self.data[COL_TIMESTAMP].reset_index(drop=True)

            if len(feature_ts) != len(signal_ts):
                raise ValidationError(
                    "SignalFrame and FeatureFrame have different numbers of rows.",
                    feature_rows=len(feature_ts),
                    signal_rows=len(signal_ts),
                )

            if not feature_ts.equals(signal_ts):
                raise ValidationError(
                    "SignalFrame timestamps are not aligned with FeatureFrame."
                )

    def validate_alignment_with_label_frame(
        self,
        label_frame: LabelFrame,
        *,
        require_exact_timestamp_match: bool = True,
    ) -> None:
        """
        Validate structural alignment with a LabelFrame.
        """
        if self.symbol != label_frame.symbol:
            raise ValidationError(
                "SignalFrame symbol differs from LabelFrame symbol.",
                signal_symbol=self.symbol,
                label_symbol=label_frame.symbol,
            )

        if self.timeframe != label_frame.timeframe:
            raise ValidationError(
                "SignalFrame timeframe differs from LabelFrame timeframe.",
                signal_timeframe=self.timeframe,
                label_timeframe=label_frame.timeframe,
            )

        if self.exchange != label_frame.exchange:
            raise ValidationError(
                "SignalFrame exchange differs from LabelFrame exchange.",
                signal_exchange=self.exchange.value,
                label_exchange=label_frame.exchange.value,
            )

        if require_exact_timestamp_match:
            label_ts = label_frame.data[COL_TIMESTAMP].reset_index(drop=True)
            signal_ts = self.data[COL_TIMESTAMP].reset_index(drop=True)

            if len(label_ts) != len(signal_ts):
                raise ValidationError(
                    "SignalFrame and LabelFrame have different numbers of rows.",
                    label_rows=len(label_ts),
                    signal_rows=len(signal_ts),
                )

            if not label_ts.equals(signal_ts):
                raise ValidationError(
                    "SignalFrame timestamps are not aligned with LabelFrame."
                )

    def null_report(self) -> dict[str, int]:
        """
        Return the per-signal null count report.
        """
        return {
            spec.name: int(self.data[spec.name].isna().sum())
            for spec in self.signal_specs
        }

    def coverage_report(self) -> dict[str, float]:
        """
        Return non-null coverage ratio by signal.
        """
        total = float(len(self.data))
        if total <= 0:
            raise ValidationError("SignalFrame is empty; coverage report is undefined.")

        return {
            spec.name: float(self.data[spec.name].notna().sum()) / total
            for spec in self.signal_specs
        }

    def to_trading_signals(self, signal_name: str) -> list[TradingSignal]:
        """
        Convert one declared signal column into point-in-time TradingSignal objects.

        Notes
        -----
        - rows with NaN signal values are skipped
        - optional side/confidence/strength columns are used when present
        - if no side column exists, side is inferred from signal value according
          to a generic signed convention
        """
        spec = self.get_signal_spec(signal_name)
        side_col = self._side_column(signal_name)
        confidence_col = self._confidence_column(signal_name)
        strength_col = self._strength_column(signal_name)

        signals: list[TradingSignal] = []

        for _, row in self.data.iterrows():
            value = row[signal_name]
            if pd.isna(value):
                continue

            if side_col in self.data.columns and pd.notna(row[side_col]):
                side = SignalSide(str(row[side_col]).lower())
            else:
                numeric_value = float(value)
                if numeric_value > 0:
                    side = SignalSide.LONG
                elif numeric_value < 0:
                    side = SignalSide.SHORT
                else:
                    side = SignalSide.FLAT

            signals.append(
                TradingSignal(
                    timestamp=row[COL_TIMESTAMP],
                    name=signal_name,
                    value=float(value),
                    side=side,
                    symbol=self.symbol,
                    timeframe=self.timeframe,
                    exchange=self.exchange,
                    confidence=(
                        None
                        if confidence_col not in self.data.columns or pd.isna(row[confidence_col])
                        else float(row[confidence_col])
                    ),
                    strength=(
                        None
                        if strength_col not in self.data.columns or pd.isna(row[strength_col])
                        else float(row[strength_col])
                    ),
                    horizon_bars=spec.horizon_bars,
                    decision_lag_bars=spec.decision_lag_bars,
                    metadata=dict(spec.metadata),
                )
            )

        return signals

    def to_dict(self) -> dict[str, Any]:
        """
        Compact domain representation for logging / reporting.
        """
        return {
            "metadata": self.metadata.to_dict(),
            "n_rows": self.n_rows,
            "n_signals": self.n_signals,
            "signal_names": self.signal_names,
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
            "max_decision_lag_bars": self.max_decision_lag_bars,
        }