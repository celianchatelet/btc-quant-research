
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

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
    DEFAULT_ASSET,
    DEFAULT_EXCHANGE,
    DEFAULT_QUOTE_CURRENCY,
    DEFAULT_SYMBOL,
    DEFAULT_TIMEFRAME,
    DEFAULT_TIMEZONE,
    OHLCV_COLUMNS,
    OHLCV_COLUMNS_WITH_METADATA,
)
from btc_quant_institutional.core.enums import AssetClass, Exchange, Frequency
from btc_quant_institutional.core.exceptions import SchemaError, ValidationError
from btc_quant_institutional.core.types import MetadataDict, TimestampLike
from btc_quant_institutional.core.utils import (
    ensure_columns,
    ensure_monotonic_increasing_index,
    filter_none_values,
    safe_copy_df,
    to_timestamp,
)


# ============================================================================
# LOW-LEVEL MARKET DATA OBJECTS
# ============================================================================


@dataclass(frozen=True)
class MarketDataMetadata:
    """
    Canonical metadata describing a market-data dataset.

    Parameters
    ----------
    symbol :
        Canonical traded symbol, e.g. BTCUSDT.
    asset :
        Logical asset name, e.g. BTC.
    quote_currency :
        Quote currency, e.g. USDT.
    timeframe :
        Bar frequency identifier, e.g. 1h.
    exchange :
        Data venue / source exchange.
    asset_class :
        Asset class of the instrument.
    timezone :
        Timezone used by timestamps. Canonically UTC.
    source :
        Optional source identifier, file, adapter, or upstream vendor name.
    dataset_name :
        Optional logical dataset identifier.
    metadata :
        Extra extensible metadata for registry / research provenance.
    """

    symbol: str = DEFAULT_SYMBOL
    asset: str = DEFAULT_ASSET
    quote_currency: str = DEFAULT_QUOTE_CURRENCY
    timeframe: str = DEFAULT_TIMEFRAME.lower()
    exchange: Exchange = Exchange(DEFAULT_EXCHANGE)
    asset_class: AssetClass = AssetClass.CRYPTO
    timezone: str = DEFAULT_TIMEZONE
    source: Optional[str] = None
    dataset_name: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.symbol or not str(self.symbol).strip():
            raise ValidationError("MarketDataMetadata.symbol must be a non-empty string.")

        if not self.asset or not str(self.asset).strip():
            raise ValidationError("MarketDataMetadata.asset must be a non-empty string.")

        if not self.quote_currency or not str(self.quote_currency).strip():
            raise ValidationError(
                "MarketDataMetadata.quote_currency must be a non-empty string."
            )

        timeframe_value = str(self.timeframe).strip().lower()
        if not timeframe_value:
            raise ValidationError("MarketDataMetadata.timeframe must be non-empty.")

        object.__setattr__(self, "timeframe", timeframe_value)

        if not isinstance(self.exchange, Exchange):
            object.__setattr__(self, "exchange", Exchange(str(self.exchange).lower()))

        if not isinstance(self.asset_class, AssetClass):
            object.__setattr__(
                self,
                "asset_class",
                AssetClass(str(self.asset_class).lower()),
            )

        if not self.timezone or not str(self.timezone).strip():
            raise ValidationError("MarketDataMetadata.timezone must be non-empty.")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable metadata dictionary."""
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
                    "source": self.source,
                    "dataset_name": self.dataset_name,
                }
            ),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class OHLCVBar:
    """
    Immutable canonical OHLCV bar.

    Validation rules
    ----------------
    - timestamp is normalized
    - prices must be finite and positive
    - volume must be non-negative
    - high >= open, close, low
    - low <= open, close, high
    """

    timestamp: TimestampLike
    open: float
    high: float
    low: float
    close: float
    volume: float
    symbol: str = DEFAULT_SYMBOL
    timeframe: str = DEFAULT_TIMEFRAME.lower()
    exchange: Exchange = Exchange(DEFAULT_EXCHANGE)

    def __post_init__(self) -> None:
        ts = to_timestamp(self.timestamp, utc=True)
        object.__setattr__(self, "timestamp", ts)

        timeframe_value = str(self.timeframe).strip().lower()
        object.__setattr__(self, "timeframe", timeframe_value)

        if not isinstance(self.exchange, Exchange):
            object.__setattr__(self, "exchange", Exchange(str(self.exchange).lower()))

        if not self.symbol or not str(self.symbol).strip():
            raise ValidationError("OHLCVBar.symbol must be a non-empty string.")

        for field_name in ("open", "high", "low", "close"):
            value = float(getattr(self, field_name))
            if not pd.notna(value):
                raise ValidationError(f"OHLCVBar.{field_name} must be finite.")
            if value <= 0:
                raise ValidationError(f"OHLCVBar.{field_name} must be strictly positive.")
            object.__setattr__(self, field_name, value)

        volume_value = float(self.volume)
        if not pd.notna(volume_value):
            raise ValidationError("OHLCVBar.volume must be finite.")
        if volume_value < 0:
            raise ValidationError("OHLCVBar.volume must be non-negative.")
        object.__setattr__(self, "volume", volume_value)

        if self.high < max(self.open, self.close, self.low):
            raise ValidationError(
                "OHLCVBar.high is inconsistent with open/close/low.",
                open=self.open,
                high=self.high,
                low=self.low,
                close=self.close,
            )

        if self.low > min(self.open, self.close, self.high):
            raise ValidationError(
                "OHLCVBar.low is inconsistent with open/close/high.",
                open=self.open,
                high=self.high,
                low=self.low,
                close=self.close,
            )

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical row representation of the bar."""
        return {
            COL_TIMESTAMP: self.timestamp,
            COL_OPEN: self.open,
            COL_HIGH: self.high,
            COL_LOW: self.low,
            COL_CLOSE: self.close,
            COL_VOLUME: self.volume,
            COL_SYMBOL: self.symbol,
            COL_TIMEFRAME: self.timeframe,
            COL_EXCHANGE: self.exchange.value,
        }


# ============================================================================
# DATASET-LEVEL DOMAIN OBJECT
# ============================================================================


@dataclass(frozen=True)
class MarketDataFrame:
    """
    Canonical dataset-level market-data object.

    This wraps a pandas DataFrame plus validated metadata and guarantees:
    - required OHLCV columns exist
    - timestamp integrity is enforced
    - bars are sorted in chronological order
    - optional symbol/timeframe/exchange metadata is consistent

    Notes
    -----
    Internally the dataframe is stored with a RangeIndex and a canonical
    `timestamp` column to keep serialization explicit and avoid hidden index
    semantics across pipelines.
    """

    data: pd.DataFrame
    metadata: MarketDataMetadata
    validate_strict: bool = True

    def __post_init__(self) -> None:
        validated = self._validate_and_normalize(self.data, self.metadata, self.validate_strict)
        object.__setattr__(self, "data", validated)

    @staticmethod
    def _validate_and_normalize(
        data: pd.DataFrame,
        metadata: MarketDataMetadata,
        validate_strict: bool,
    ) -> pd.DataFrame:
        if not isinstance(data, pd.DataFrame):
            raise ValidationError("MarketDataFrame.data must be a pandas DataFrame.")

        df = safe_copy_df(data)
        if df is None or df.empty:
            raise ValidationError("MarketDataFrame.data must not be empty.")

        if COL_TIMESTAMP not in df.columns and df.index.name == COL_TIMESTAMP:
            df = df.reset_index()

        ensure_columns(df, OHLCV_COLUMNS)

        df = df.copy()

        df[COL_TIMESTAMP] = pd.to_datetime(df[COL_TIMESTAMP], utc=True, errors="coerce")
        if df[COL_TIMESTAMP].isna().any():
            bad_count = int(df[COL_TIMESTAMP].isna().sum())
            raise SchemaError(
                "MarketDataFrame contains invalid timestamps.",
                invalid_timestamp_count=bad_count,
            )

        df = df.sort_values(COL_TIMESTAMP, kind="mergesort").reset_index(drop=True)

        if df[COL_TIMESTAMP].duplicated().any():
            duplicates = int(df[COL_TIMESTAMP].duplicated().sum())
            raise SchemaError(
                "MarketDataFrame contains duplicated timestamps.",
                duplicate_timestamp_count=duplicates,
            )

        for column in (COL_OPEN, COL_HIGH, COL_LOW, COL_CLOSE, COL_VOLUME):
            df[column] = pd.to_numeric(df[column], errors="coerce")

        numeric_nulls = {
            column: int(df[column].isna().sum())
            for column in (COL_OPEN, COL_HIGH, COL_LOW, COL_CLOSE, COL_VOLUME)
            if df[column].isna().any()
        }
        if numeric_nulls:
            raise SchemaError(
                "MarketDataFrame contains non-numeric OHLCV values.",
                invalid_counts=numeric_nulls,
            )

        for column in (COL_OPEN, COL_HIGH, COL_LOW, COL_CLOSE):
            if (df[column] <= 0).any():
                count = int((df[column] <= 0).sum())
                raise SchemaError(
                    f"MarketDataFrame contains non-positive prices in '{column}'.",
                    invalid_count=count,
                )

        if (df[COL_VOLUME] < 0).any():
            count = int((df[COL_VOLUME] < 0).sum())
            raise SchemaError(
                "MarketDataFrame contains negative volume values.",
                invalid_count=count,
            )

        high_invalid = (
            (df[COL_HIGH] < df[COL_OPEN])
            | (df[COL_HIGH] < df[COL_CLOSE])
            | (df[COL_HIGH] < df[COL_LOW])
        )
        if high_invalid.any():
            raise SchemaError(
                "MarketDataFrame contains inconsistent 'high' values.",
                invalid_count=int(high_invalid.sum()),
            )

        low_invalid = (
            (df[COL_LOW] > df[COL_OPEN])
            | (df[COL_LOW] > df[COL_CLOSE])
            | (df[COL_LOW] > df[COL_HIGH])
        )
        if low_invalid.any():
            raise SchemaError(
                "MarketDataFrame contains inconsistent 'low' values.",
                invalid_count=int(low_invalid.sum()),
            )

        # Add or validate metadata columns.
        if COL_SYMBOL in df.columns:
            non_null_symbols = df[COL_SYMBOL].dropna().astype(str).str.strip().unique().tolist()
            if validate_strict and non_null_symbols and non_null_symbols != [metadata.symbol]:
                raise SchemaError(
                    "MarketDataFrame symbol column is inconsistent with metadata.",
                    dataframe_symbols=non_null_symbols,
                    metadata_symbol=metadata.symbol,
                )
            df[COL_SYMBOL] = metadata.symbol
        else:
            df[COL_SYMBOL] = metadata.symbol

        if COL_TIMEFRAME in df.columns:
            non_null_timeframes = (
                df[COL_TIMEFRAME].dropna().astype(str).str.strip().str.lower().unique().tolist()
            )
            if validate_strict and non_null_timeframes and non_null_timeframes != [metadata.timeframe]:
                raise SchemaError(
                    "MarketDataFrame timeframe column is inconsistent with metadata.",
                    dataframe_timeframes=non_null_timeframes,
                    metadata_timeframe=metadata.timeframe,
                )
            df[COL_TIMEFRAME] = metadata.timeframe
        else:
            df[COL_TIMEFRAME] = metadata.timeframe

        exchange_value = metadata.exchange.value
        if COL_EXCHANGE in df.columns:
            non_null_exchanges = (
                df[COL_EXCHANGE].dropna().astype(str).str.strip().str.lower().unique().tolist()
            )
            if validate_strict and non_null_exchanges and non_null_exchanges != [exchange_value]:
                raise SchemaError(
                    "MarketDataFrame exchange column is inconsistent with metadata.",
                    dataframe_exchanges=non_null_exchanges,
                    metadata_exchange=exchange_value,
                )
            df[COL_EXCHANGE] = exchange_value
        else:
            df[COL_EXCHANGE] = exchange_value

        base_columns = list(OHLCV_COLUMNS_WITH_METADATA)
        extra_columns = [col for col in df.columns if col not in base_columns]

        df = df[base_columns + extra_columns]

        # Additional monotonicity guard.
        df = ensure_monotonic_increasing_index(df.set_index(COL_TIMESTAMP)).reset_index()

        ordered_columns = [COL_TIMESTAMP] + [col for col in df.columns if col != COL_TIMESTAMP]
        return df[ordered_columns]

    @classmethod
    def from_dataframe(
        cls,
        data: pd.DataFrame,
        *,
        symbol: str = DEFAULT_SYMBOL,
        asset: str = DEFAULT_ASSET,
        quote_currency: str = DEFAULT_QUOTE_CURRENCY,
        timeframe: str = DEFAULT_TIMEFRAME.lower(),
        exchange: Exchange | str = Exchange(DEFAULT_EXCHANGE),
        asset_class: AssetClass | str = AssetClass.CRYPTO,
        timezone: str = DEFAULT_TIMEZONE,
        source: Optional[str] = None,
        dataset_name: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
    ) -> "MarketDataFrame":
        """
        Build a validated MarketDataFrame from a pandas DataFrame.
        """
        metadata_obj = MarketDataMetadata(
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
            source=source,
            dataset_name=dataset_name,
            metadata=metadata or {},
        )
        return cls(data=data, metadata=metadata_obj, validate_strict=validate_strict)

    @classmethod
    def from_bars(
        cls,
        bars: Iterable[OHLCVBar],
        *,
        asset: str = DEFAULT_ASSET,
        quote_currency: str = DEFAULT_QUOTE_CURRENCY,
        timezone: str = DEFAULT_TIMEZONE,
        source: Optional[str] = None,
        dataset_name: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
    ) -> "MarketDataFrame":
        """
        Build a validated MarketDataFrame from an iterable of OHLCVBar objects.
        """
        bars_list = list(bars)
        if not bars_list:
            raise ValidationError("Cannot build MarketDataFrame from an empty bar collection.")

        first_bar = bars_list[0]
        for bar in bars_list[1:]:
            if bar.symbol != first_bar.symbol:
                raise ValidationError(
                    "All bars must share the same symbol.",
                    first_symbol=first_bar.symbol,
                    found_symbol=bar.symbol,
                )
            if bar.timeframe != first_bar.timeframe:
                raise ValidationError(
                    "All bars must share the same timeframe.",
                    first_timeframe=first_bar.timeframe,
                    found_timeframe=bar.timeframe,
                )
            if bar.exchange != first_bar.exchange:
                raise ValidationError(
                    "All bars must share the same exchange.",
                    first_exchange=first_bar.exchange.value,
                    found_exchange=bar.exchange.value,
                )

        df = pd.DataFrame([bar.to_dict() for bar in bars_list])

        return cls.from_dataframe(
            df,
            symbol=first_bar.symbol,
            asset=asset,
            quote_currency=quote_currency,
            timeframe=first_bar.timeframe,
            exchange=first_bar.exchange,
            asset_class=AssetClass.CRYPTO,
            timezone=timezone,
            source=source,
            dataset_name=dataset_name,
            metadata=metadata,
            validate_strict=validate_strict,
        )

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
    def start_timestamp(self) -> pd.Timestamp:
        return self.data[COL_TIMESTAMP].iloc[0]

    @property
    def end_timestamp(self) -> pd.Timestamp:
        return self.data[COL_TIMESTAMP].iloc[-1]

    @property
    def n_rows(self) -> int:
        return int(len(self.data))

    def to_dataframe(self, *, copy: bool = True, set_index: bool = False) -> pd.DataFrame:
        """
        Export the canonical dataframe.

        Parameters
        ----------
        copy :
            If True, return a defensive copy.
        set_index :
            If True, return the dataframe indexed by `timestamp`.
        """
        df = self.data.copy(deep=True) if copy else self.data
        if set_index:
            return df.set_index(COL_TIMESTAMP)
        return df

    def head(self, n: int = 5) -> pd.DataFrame:
        """Convenience preview."""
        return self.data.head(n).copy()

    def tail(self, n: int = 5) -> pd.DataFrame:
        """Convenience preview."""
        return self.data.tail(n).copy()

    def slice(
        self,
        start: Optional[TimestampLike] = None,
        end: Optional[TimestampLike] = None,
    ) -> "MarketDataFrame":
        """
        Return a time-sliced MarketDataFrame preserving metadata.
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
                "MarketDataFrame.slice produced an empty dataset.",
                start=start,
                end=end,
            )

        return MarketDataFrame(
            data=df.reset_index(drop=True),
            metadata=self.metadata,
            validate_strict=self.validate_strict,
        )

    def infer_frequency(self) -> Optional[str]:
        """
        Infer the median timestamp spacing from the data.

        Returns
        -------
        Optional[str]
            A pandas-compatible frequency-like string when inferrable, otherwise None.

        Notes
        -----
        This is diagnostic only. The canonical source of truth remains metadata.timeframe.
        """
        timestamps = self.data[COL_TIMESTAMP]
        if len(timestamps) < 3:
            return None

        diffs = timestamps.diff().dropna()
        if diffs.empty:
            return None

        median_delta = diffs.median()

        mapping = {
            pd.Timedelta(minutes=1): Frequency.M1.value,
            pd.Timedelta(minutes=5): Frequency.M5.value,
            pd.Timedelta(minutes=15): Frequency.M15.value,
            pd.Timedelta(minutes=30): Frequency.M30.value,
            pd.Timedelta(hours=1): Frequency.H1.value,
            pd.Timedelta(hours=4): Frequency.H4.value,
            pd.Timedelta(days=1): Frequency.D1.value,
            pd.Timedelta(weeks=1): Frequency.W1.value,
        }
        return mapping.get(median_delta)

    def validate_frequency_consistency(self) -> None:
        """
        Validate that inferred bar spacing is compatible with metadata.timeframe.

        This is intentionally conservative:
        - if inference is impossible, no error is raised
        - if inference succeeds and differs, a ValidationError is raised
        """
        inferred = self.infer_frequency()
        if inferred is None:
            return

        expected = self.metadata.timeframe.lower()
        if inferred != expected:
            raise ValidationError(
                "MarketDataFrame inferred frequency differs from metadata timeframe.",
                inferred_frequency=inferred,
                metadata_timeframe=expected,
            )

    def to_dict(self) -> dict[str, Any]:
        """
        Compact domain representation suitable for logging / reporting.
        """
        return {
            "metadata": self.metadata.to_dict(),
            "n_rows": self.n_rows,
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
            "columns": list(self.data.columns),
        }