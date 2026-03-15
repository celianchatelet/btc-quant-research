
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
)
from btc_quant_institutional.core.enums import AssetClass, Exchange
from btc_quant_institutional.core.exceptions import PortfolioError, SchemaError, ValidationError
from btc_quant_institutional.core.types import MetadataDict, PriceValue, TimestampLike
from btc_quant_institutional.core.utils import (
    ensure_monotonic_increasing_index,
    filter_none_values,
    safe_copy_df,
    to_timestamp,
)

from btc_quant_institutional.domain.market_data import MarketDataFrame
from btc_quant_institutional.domain.positions import (
    COL_POSITION_FEES_PAID,
    COL_POSITION_ID,
    COL_POSITION_IS_OPEN,
    COL_POSITION_NOTIONAL,
    COL_POSITION_QUANTITY,
    COL_POSITION_REALIZED_PNL,
    COL_POSITION_UNREALIZED_PNL,
    PositionFrame,
    PositionSnapshot,
)

# ============================================================================
# CANONICAL PORTFOLIO COLUMN NAMES
# ============================================================================

COL_PORTFOLIO_ID = "portfolio_id"
COL_PORTFOLIO_CASH = "cash"
COL_PORTFOLIO_EQUITY = "equity"
COL_PORTFOLIO_NAV = "nav"
COL_PORTFOLIO_GROSS_EXPOSURE = "gross_exposure"
COL_PORTFOLIO_NET_EXPOSURE = "net_exposure"
COL_PORTFOLIO_LONG_EXPOSURE = "long_exposure"
COL_PORTFOLIO_SHORT_EXPOSURE = "short_exposure"
COL_PORTFOLIO_LEVERAGE = "leverage"
COL_PORTFOLIO_REALIZED_PNL = "realized_pnl"
COL_PORTFOLIO_UNREALIZED_PNL = "unrealized_pnl"
COL_PORTFOLIO_TOTAL_PNL = "total_pnl"
COL_PORTFOLIO_FEES_PAID = "fees_paid"
COL_PORTFOLIO_TURNOVER = "turnover"
COL_PORTFOLIO_OPEN_POSITIONS = "open_positions"
COL_PORTFOLIO_CLOSED_POSITIONS = "closed_positions"
COL_PORTFOLIO_POSITION_COUNT = "position_count"
COL_PORTFOLIO_MARKED = "is_marked"
COL_PORTFOLIO_REASON = "portfolio_reason"
COL_PORTFOLIO_TAG = "portfolio_tag"
COL_PORTFOLIO_LAST_MARK_PRICE = "last_mark_price"

PORTFOLIO_COLUMNS = (
    COL_TIMESTAMP,
    COL_PORTFOLIO_ID,
    COL_PORTFOLIO_CASH,
    COL_PORTFOLIO_EQUITY,
    COL_PORTFOLIO_NAV,
    COL_PORTFOLIO_GROSS_EXPOSURE,
    COL_PORTFOLIO_NET_EXPOSURE,
    COL_PORTFOLIO_LONG_EXPOSURE,
    COL_PORTFOLIO_SHORT_EXPOSURE,
    COL_PORTFOLIO_LEVERAGE,
    COL_PORTFOLIO_REALIZED_PNL,
    COL_PORTFOLIO_UNREALIZED_PNL,
    COL_PORTFOLIO_TOTAL_PNL,
    COL_PORTFOLIO_FEES_PAID,
    COL_PORTFOLIO_TURNOVER,
    COL_PORTFOLIO_OPEN_POSITIONS,
    COL_PORTFOLIO_CLOSED_POSITIONS,
    COL_PORTFOLIO_POSITION_COUNT,
    COL_PORTFOLIO_MARKED,
    COL_SYMBOL,
    COL_TIMEFRAME,
    COL_EXCHANGE,
)

PORTFOLIO_OPTIONAL_COLUMNS = (
    COL_PORTFOLIO_LAST_MARK_PRICE,
    COL_PORTFOLIO_REASON,
    COL_PORTFOLIO_TAG,
)

# ============================================================================
# METADATA
# ============================================================================


@dataclass(frozen=True)
class PortfolioSetMetadata:
    """
    Metadata describing a portfolio dataset.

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
        Optional portfolio engine / pipeline that produced the snapshots.
    portfolio_set_version :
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
    portfolio_set_version: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.symbol or not str(self.symbol).strip():
            raise ValidationError("PortfolioSetMetadata.symbol must be non-empty.")

        if not self.asset or not str(self.asset).strip():
            raise ValidationError("PortfolioSetMetadata.asset must be non-empty.")

        if not self.quote_currency or not str(self.quote_currency).strip():
            raise ValidationError("PortfolioSetMetadata.quote_currency must be non-empty.")

        timeframe_value = str(self.timeframe).strip().lower()
        if not timeframe_value:
            raise ValidationError("PortfolioSetMetadata.timeframe must be non-empty.")
        object.__setattr__(self, "timeframe", timeframe_value)

        if not isinstance(self.exchange, Exchange):
            object.__setattr__(self, "exchange", Exchange(str(self.exchange).lower()))

        if not isinstance(self.asset_class, AssetClass):
            object.__setattr__(self, "asset_class", AssetClass(str(self.asset_class).lower()))

        if not self.timezone or not str(self.timezone).strip():
            raise ValidationError("PortfolioSetMetadata.timezone must be non-empty.")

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
                    "portfolio_set_version": self.portfolio_set_version,
                }
            ),
            "metadata": dict(self.metadata),
        }


# ============================================================================
# POINT-IN-TIME PORTFOLIO SNAPSHOT
# ============================================================================


@dataclass(frozen=True)
class PortfolioSnapshot:
    """
    Immutable point-in-time portfolio snapshot.

    Parameters
    ----------
    timestamp :
        Snapshot timestamp.
    portfolio_id :
        Unique portfolio identifier within the run / dataset.
    cash :
        Cash balance after all executed transactions and fees.
    equity :
        Current equity = cash + marked inventory value, or equivalent engine definition.
    symbol :
        Instrument symbol.
    timeframe :
        Dataset frequency.
    exchange :
        Exchange / venue.
    gross_exposure :
        Gross notional exposure.
    net_exposure :
        Signed notional exposure.
    long_exposure :
        Long notional exposure.
    short_exposure :
        Short notional exposure as a non-negative magnitude.
    leverage :
        Gross exposure / equity, or engine-specific leverage.
    realized_pnl :
        Cumulative realized PnL.
    unrealized_pnl :
        Mark-to-market unrealized PnL.
    fees_paid :
        Cumulative fees paid.
    turnover :
        Optional cumulative or period turnover at the snapshot.
    open_positions :
        Number of open positions.
    closed_positions :
        Number of closed position lifecycles.
    position_count :
        Number of tracked position ids at the snapshot.
    is_marked :
        Whether the portfolio snapshot reflects a mark-to-market update.
    last_mark_price :
        Optional latest market price used for marking.
    reason :
        Optional human-readable reason.
    tag :
        Optional strategy / portfolio tag.
    metadata :
        Extensible provenance / contextual metadata.
    """

    timestamp: TimestampLike
    portfolio_id: str
    cash: float
    equity: float
    symbol: str = DEFAULT_SYMBOL
    timeframe: str = DEFAULT_TIMEFRAME.lower()
    exchange: Exchange = Exchange(DEFAULT_EXCHANGE)
    gross_exposure: float = 0.0
    net_exposure: float = 0.0
    long_exposure: float = 0.0
    short_exposure: float = 0.0
    leverage: float = 0.0
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    fees_paid: float = 0.0
    turnover: float = 0.0
    open_positions: int = 0
    closed_positions: int = 0
    position_count: int = 0
    is_marked: bool = True
    last_mark_price: Optional[PriceValue] = None
    reason: Optional[str] = None
    tag: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", to_timestamp(self.timestamp, utc=True))

        portfolio_id_value = str(self.portfolio_id).strip()
        if not portfolio_id_value:
            raise PortfolioError("PortfolioSnapshot.portfolio_id must be a non-empty string.")
        object.__setattr__(self, "portfolio_id", portfolio_id_value)

        if not isinstance(self.exchange, Exchange):
            object.__setattr__(self, "exchange", Exchange(str(self.exchange).lower()))

        timeframe_value = str(self.timeframe).strip().lower()
        if not timeframe_value:
            raise PortfolioError("PortfolioSnapshot.timeframe must be non-empty.")
        object.__setattr__(self, "timeframe", timeframe_value)

        if not self.symbol or not str(self.symbol).strip():
            raise PortfolioError("PortfolioSnapshot.symbol must be non-empty.")

        numeric_fields = (
            "cash",
            "equity",
            "gross_exposure",
            "net_exposure",
            "long_exposure",
            "short_exposure",
            "leverage",
            "realized_pnl",
            "unrealized_pnl",
            "fees_paid",
            "turnover",
        )
        for field_name in numeric_fields:
            value = float(getattr(self, field_name))
            if pd.isna(value):
                raise PortfolioError(f"PortfolioSnapshot.{field_name} must be finite.")
            object.__setattr__(self, field_name, value)

        if self.gross_exposure < 0:
            raise PortfolioError("gross_exposure must be non-negative.")

        if self.long_exposure < 0:
            raise PortfolioError("long_exposure must be non-negative.")

        if self.short_exposure < 0:
            raise PortfolioError("short_exposure must be non-negative.")

        if self.leverage < 0:
            raise PortfolioError("leverage must be non-negative.")

        if self.fees_paid < 0:
            raise PortfolioError("fees_paid must be non-negative.")

        if self.turnover < 0:
            raise PortfolioError("turnover must be non-negative.")

        int_fields = ("open_positions", "closed_positions", "position_count")
        for field_name in int_fields:
            value = int(getattr(self, field_name))
            if value < 0:
                raise PortfolioError(f"PortfolioSnapshot.{field_name} must be non-negative.")
            object.__setattr__(self, field_name, value)

        if self.long_exposure + self.short_exposure - self.gross_exposure > 1e-9:
            raise PortfolioError(
                "gross_exposure cannot be smaller than long_exposure + short_exposure.",
                gross_exposure=self.gross_exposure,
                long_exposure=self.long_exposure,
                short_exposure=self.short_exposure,
            )

        if self.last_mark_price is not None:
            last_mark_price_value = float(self.last_mark_price)
            if pd.isna(last_mark_price_value) or last_mark_price_value <= 0:
                raise PortfolioError(
                    "last_mark_price must be strictly positive when provided.",
                    last_mark_price=self.last_mark_price,
                )
            object.__setattr__(self, "last_mark_price", last_mark_price_value)

    @property
    def nav(self) -> float:
        """
        Return net asset value.

        In this single-asset institutional MVP, NAV is treated as equivalent to
        equity for reporting consistency.
        """
        return float(self.equity)

    @property
    def total_pnl(self) -> float:
        """Return realized + unrealized PnL."""
        return float(self.realized_pnl + self.unrealized_pnl)

    @property
    def is_flat(self) -> bool:
        """Return True when gross exposure is zero."""
        return self.gross_exposure == 0.0

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical row representation."""
        return {
            COL_TIMESTAMP: self.timestamp,
            COL_PORTFOLIO_ID: self.portfolio_id,
            COL_PORTFOLIO_CASH: self.cash,
            COL_PORTFOLIO_EQUITY: self.equity,
            COL_PORTFOLIO_NAV: self.nav,
            COL_PORTFOLIO_GROSS_EXPOSURE: self.gross_exposure,
            COL_PORTFOLIO_NET_EXPOSURE: self.net_exposure,
            COL_PORTFOLIO_LONG_EXPOSURE: self.long_exposure,
            COL_PORTFOLIO_SHORT_EXPOSURE: self.short_exposure,
            COL_PORTFOLIO_LEVERAGE: self.leverage,
            COL_PORTFOLIO_REALIZED_PNL: self.realized_pnl,
            COL_PORTFOLIO_UNREALIZED_PNL: self.unrealized_pnl,
            COL_PORTFOLIO_TOTAL_PNL: self.total_pnl,
            COL_PORTFOLIO_FEES_PAID: self.fees_paid,
            COL_PORTFOLIO_TURNOVER: self.turnover,
            COL_PORTFOLIO_OPEN_POSITIONS: self.open_positions,
            COL_PORTFOLIO_CLOSED_POSITIONS: self.closed_positions,
            COL_PORTFOLIO_POSITION_COUNT: self.position_count,
            COL_PORTFOLIO_MARKED: self.is_marked,
            COL_PORTFOLIO_LAST_MARK_PRICE: self.last_mark_price,
            COL_PORTFOLIO_REASON: self.reason,
            COL_PORTFOLIO_TAG: self.tag,
            COL_SYMBOL: self.symbol,
            COL_TIMEFRAME: self.timeframe,
            COL_EXCHANGE: self.exchange.value,
            "metadata": dict(self.metadata),
        }


# ============================================================================
# PORTFOLIO DATASET
# ============================================================================


@dataclass(frozen=True)
class PortfolioFrame:
    """
    Canonical portfolio dataset domain object.

    Structure
    ---------
    Required columns:
    - timestamp
    - portfolio_id
    - cash
    - equity
    - gross_exposure
    - net_exposure
    - realized_pnl
    - unrealized_pnl
    - fees_paid
    - symbol
    - timeframe
    - exchange

    Optional columns:
    - nav
    - long_exposure
    - short_exposure
    - leverage
    - total_pnl
    - turnover
    - open_positions
    - closed_positions
    - position_count
    - is_marked
    - last_mark_price
    - portfolio_reason
    - portfolio_tag

    Notes
    -----
    - timestamps are normalized and sorted
    - numeric aggregation consistency is checked
    - NAV and total PnL are derived when absent
    - leverage remains explicit for analytics / controls
    """

    data: pd.DataFrame
    metadata: PortfolioSetMetadata
    validate_strict: bool = True

    def __post_init__(self) -> None:
        normalized = self._validate_and_normalize(
            data=self.data,
            metadata=self.metadata,
            validate_strict=self.validate_strict,
        )
        object.__setattr__(self, "data", normalized)

    @staticmethod
    def _validate_and_normalize(
        *,
        data: pd.DataFrame,
        metadata: PortfolioSetMetadata,
        validate_strict: bool,
    ) -> pd.DataFrame:
        if not isinstance(data, pd.DataFrame):
            raise ValidationError("PortfolioFrame.data must be a pandas DataFrame.")

        df = safe_copy_df(data)
        if df is None or df.empty:
            raise ValidationError("PortfolioFrame.data must not be empty.")

        if COL_TIMESTAMP not in df.columns and df.index.name == COL_TIMESTAMP:
            df = df.reset_index()

        required_columns = {
            COL_TIMESTAMP,
            COL_PORTFOLIO_ID,
            COL_PORTFOLIO_CASH,
            COL_PORTFOLIO_EQUITY,
            COL_PORTFOLIO_GROSS_EXPOSURE,
            COL_PORTFOLIO_NET_EXPOSURE,
            COL_PORTFOLIO_REALIZED_PNL,
            COL_PORTFOLIO_UNREALIZED_PNL,
            COL_PORTFOLIO_FEES_PAID,
        }
        missing_columns = sorted(required_columns - set(df.columns))
        if missing_columns:
            raise SchemaError(
                "PortfolioFrame.data is missing required columns.",
                missing_columns=missing_columns,
            )

        df = df.copy()

        df[COL_TIMESTAMP] = pd.to_datetime(df[COL_TIMESTAMP], utc=True, errors="coerce")
        if df[COL_TIMESTAMP].isna().any():
            raise SchemaError(
                "PortfolioFrame contains invalid timestamps.",
                invalid_timestamp_count=int(df[COL_TIMESTAMP].isna().sum()),
            )

        df[COL_PORTFOLIO_ID] = df[COL_PORTFOLIO_ID].astype("string").str.strip()
        if df[COL_PORTFOLIO_ID].isna().any() or (df[COL_PORTFOLIO_ID] == "").any():
            raise SchemaError("PortfolioFrame contains empty portfolio_id values.")

        numeric_columns = [
            COL_PORTFOLIO_CASH,
            COL_PORTFOLIO_EQUITY,
            COL_PORTFOLIO_NAV,
            COL_PORTFOLIO_GROSS_EXPOSURE,
            COL_PORTFOLIO_NET_EXPOSURE,
            COL_PORTFOLIO_LONG_EXPOSURE,
            COL_PORTFOLIO_SHORT_EXPOSURE,
            COL_PORTFOLIO_LEVERAGE,
            COL_PORTFOLIO_REALIZED_PNL,
            COL_PORTFOLIO_UNREALIZED_PNL,
            COL_PORTFOLIO_TOTAL_PNL,
            COL_PORTFOLIO_FEES_PAID,
            COL_PORTFOLIO_TURNOVER,
            COL_PORTFOLIO_LAST_MARK_PRICE,
        ]
        for column in numeric_columns:
            if column in df.columns:
                df[column] = pd.to_numeric(df[column], errors="coerce")

        finite_required = [
            COL_PORTFOLIO_CASH,
            COL_PORTFOLIO_EQUITY,
            COL_PORTFOLIO_GROSS_EXPOSURE,
            COL_PORTFOLIO_NET_EXPOSURE,
            COL_PORTFOLIO_REALIZED_PNL,
            COL_PORTFOLIO_UNREALIZED_PNL,
            COL_PORTFOLIO_FEES_PAID,
        ]
        for column in finite_required:
            if df[column].isna().any():
                raise SchemaError(
                    f"PortfolioFrame contains invalid values in '{column}'.",
                    invalid_count=int(df[column].isna().sum()),
                )

        non_negative_columns = [
            COL_PORTFOLIO_GROSS_EXPOSURE,
            COL_PORTFOLIO_FEES_PAID,
            COL_PORTFOLIO_TURNOVER,
            COL_PORTFOLIO_LONG_EXPOSURE,
            COL_PORTFOLIO_SHORT_EXPOSURE,
            COL_PORTFOLIO_LEVERAGE,
        ]
        for column in non_negative_columns:
            if column in df.columns:
                invalid_mask = df[column].notna() & (df[column] < 0)
                if invalid_mask.any():
                    raise SchemaError(
                        f"PortfolioFrame contains negative values in '{column}'.",
                        invalid_count=int(invalid_mask.sum()),
                    )

        if COL_PORTFOLIO_LONG_EXPOSURE not in df.columns:
            df[COL_PORTFOLIO_LONG_EXPOSURE] = df[COL_PORTFOLIO_NET_EXPOSURE].clip(lower=0.0)

        if COL_PORTFOLIO_SHORT_EXPOSURE not in df.columns:
            df[COL_PORTFOLIO_SHORT_EXPOSURE] = (-df[COL_PORTFOLIO_NET_EXPOSURE]).clip(lower=0.0)

        invalid_gross = (
            df[COL_PORTFOLIO_GROSS_EXPOSURE]
            < (df[COL_PORTFOLIO_LONG_EXPOSURE] + df[COL_PORTFOLIO_SHORT_EXPOSURE]) - 1e-9
        )
        if invalid_gross.any():
            raise SchemaError(
                "PortfolioFrame contains gross_exposure smaller than long+short exposure.",
                invalid_count=int(invalid_gross.sum()),
            )

        if COL_PORTFOLIO_NAV not in df.columns:
            df[COL_PORTFOLIO_NAV] = df[COL_PORTFOLIO_EQUITY]
        else:
            if df[COL_PORTFOLIO_NAV].isna().any():
                raise SchemaError(
                    "PortfolioFrame contains invalid nav values.",
                    invalid_count=int(df[COL_PORTFOLIO_NAV].isna().sum()),
                )

        if COL_PORTFOLIO_TOTAL_PNL not in df.columns:
            df[COL_PORTFOLIO_TOTAL_PNL] = (
                df[COL_PORTFOLIO_REALIZED_PNL] + df[COL_PORTFOLIO_UNREALIZED_PNL]
            )
        else:
            if df[COL_PORTFOLIO_TOTAL_PNL].isna().any():
                raise SchemaError(
                    "PortfolioFrame contains invalid total_pnl values.",
                    invalid_count=int(df[COL_PORTFOLIO_TOTAL_PNL].isna().sum()),
                )

        if COL_PORTFOLIO_LEVERAGE not in df.columns:
            df[COL_PORTFOLIO_LEVERAGE] = 0.0
            non_zero_equity = df[COL_PORTFOLIO_EQUITY].abs() > 1e-12
            df.loc[non_zero_equity, COL_PORTFOLIO_LEVERAGE] = (
                df.loc[non_zero_equity, COL_PORTFOLIO_GROSS_EXPOSURE]
                / df.loc[non_zero_equity, COL_PORTFOLIO_EQUITY].abs()
            )

        if COL_PORTFOLIO_TURNOVER not in df.columns:
            df[COL_PORTFOLIO_TURNOVER] = 0.0

        if COL_PORTFOLIO_OPEN_POSITIONS not in df.columns:
            df[COL_PORTFOLIO_OPEN_POSITIONS] = 0

        if COL_PORTFOLIO_CLOSED_POSITIONS not in df.columns:
            df[COL_PORTFOLIO_CLOSED_POSITIONS] = 0

        if COL_PORTFOLIO_POSITION_COUNT not in df.columns:
            df[COL_PORTFOLIO_POSITION_COUNT] = 0

        for column in (
            COL_PORTFOLIO_OPEN_POSITIONS,
            COL_PORTFOLIO_CLOSED_POSITIONS,
            COL_PORTFOLIO_POSITION_COUNT,
        ):
            df[column] = pd.to_numeric(df[column], errors="coerce")
            invalid_mask = df[column].isna() | (df[column] < 0)
            if invalid_mask.any():
                raise SchemaError(
                    f"PortfolioFrame contains invalid values in '{column}'.",
                    invalid_count=int(invalid_mask.sum()),
                )
            df[column] = df[column].astype(int)

        if COL_PORTFOLIO_MARKED not in df.columns:
            df[COL_PORTFOLIO_MARKED] = True
        else:
            df[COL_PORTFOLIO_MARKED] = df[COL_PORTFOLIO_MARKED].fillna(False).astype(bool)

        if COL_PORTFOLIO_LAST_MARK_PRICE in df.columns:
            invalid_mask = df[COL_PORTFOLIO_LAST_MARK_PRICE].notna() & (
                df[COL_PORTFOLIO_LAST_MARK_PRICE] <= 0
            )
            if invalid_mask.any():
                raise SchemaError(
                    "PortfolioFrame contains non-positive last_mark_price values.",
                    invalid_count=int(invalid_mask.sum()),
                )

        # Add or normalize metadata columns.
        if COL_SYMBOL in df.columns:
            seen_symbols = df[COL_SYMBOL].dropna().astype(str).str.strip().unique().tolist()
            if validate_strict and seen_symbols and seen_symbols != [metadata.symbol]:
                raise SchemaError(
                    "PortfolioFrame symbol column is inconsistent with metadata.",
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
                    "PortfolioFrame timeframe column is inconsistent with metadata.",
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
                    "PortfolioFrame exchange column is inconsistent with metadata.",
                    dataframe_exchanges=seen_exchanges,
                    metadata_exchange=exchange_value,
                )
            df[COL_EXCHANGE] = exchange_value
        else:
            df[COL_EXCHANGE] = exchange_value

        df = df.sort_values([COL_TIMESTAMP, COL_PORTFOLIO_ID], kind="mergesort").reset_index(drop=True)
        df = ensure_monotonic_increasing_index(df.set_index(COL_TIMESTAMP)).reset_index()

        ordered_existing_columns = [
            col
            for col in (
                *PORTFOLIO_COLUMNS,
                *PORTFOLIO_OPTIONAL_COLUMNS,
                "metadata",
            )
            if col in df.columns
        ]
        remaining_columns = [col for col in df.columns if col not in ordered_existing_columns]
        return df[ordered_existing_columns + remaining_columns]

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
        dataset_name: Optional[str] = None,
        source: Optional[str] = None,
        generated_by: Optional[str] = None,
        portfolio_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
    ) -> "PortfolioFrame":
        """
        Build a validated PortfolioFrame from a pandas DataFrame.
        """
        metadata_obj = PortfolioSetMetadata(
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
            portfolio_set_version=portfolio_set_version,
            metadata=metadata or {},
        )
        return cls(data=data, metadata=metadata_obj, validate_strict=validate_strict)

    @classmethod
    def from_snapshots(
        cls,
        snapshots: Iterable[PortfolioSnapshot],
        *,
        asset: str = DEFAULT_ASSET,
        quote_currency: str = DEFAULT_QUOTE_CURRENCY,
        timezone: str = DEFAULT_TIMEZONE,
        dataset_name: Optional[str] = None,
        source: Optional[str] = None,
        generated_by: Optional[str] = None,
        portfolio_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
    ) -> "PortfolioFrame":
        """
        Build a validated PortfolioFrame from an iterable of PortfolioSnapshot objects.
        """
        snapshots_list = list(snapshots)
        if not snapshots_list:
            raise ValidationError("Cannot build PortfolioFrame from an empty snapshot collection.")

        first_snapshot = snapshots_list[0]
        for snapshot in snapshots_list[1:]:
            if snapshot.symbol != first_snapshot.symbol:
                raise ValidationError(
                    "All portfolio snapshots must share the same symbol.",
                    first_symbol=first_snapshot.symbol,
                    found_symbol=snapshot.symbol,
                )
            if snapshot.timeframe != first_snapshot.timeframe:
                raise ValidationError(
                    "All portfolio snapshots must share the same timeframe.",
                    first_timeframe=first_snapshot.timeframe,
                    found_timeframe=snapshot.timeframe,
                )
            if snapshot.exchange != first_snapshot.exchange:
                raise ValidationError(
                    "All portfolio snapshots must share the same exchange.",
                    first_exchange=first_snapshot.exchange.value,
                    found_exchange=snapshot.exchange.value,
                )

        df = pd.DataFrame([snapshot.to_dict() for snapshot in snapshots_list])

        return cls.from_dataframe(
            df,
            symbol=first_snapshot.symbol,
            asset=asset,
            quote_currency=quote_currency,
            timeframe=first_snapshot.timeframe,
            exchange=first_snapshot.exchange,
            asset_class=AssetClass.CRYPTO,
            timezone=timezone,
            dataset_name=dataset_name,
            source=source,
            generated_by=generated_by,
            portfolio_set_version=portfolio_set_version,
            metadata=metadata,
            validate_strict=validate_strict,
        )

    @classmethod
    def from_position_frame(
        cls,
        position_frame: PositionFrame,
        data: pd.DataFrame,
        *,
        generated_by: Optional[str] = None,
        portfolio_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
        require_timestamps_subset: bool = True,
    ) -> "PortfolioFrame":
        """
        Build a PortfolioFrame aligned to an existing PositionFrame.

        Portfolio snapshots do not need to be one-for-one with position
        snapshots, so validation is based on timestamp subset compatibility.
        """
        instance = cls.from_dataframe(
            data=data,
            symbol=position_frame.metadata.symbol,
            asset=position_frame.metadata.asset,
            quote_currency=position_frame.metadata.quote_currency,
            timeframe=position_frame.metadata.timeframe,
            exchange=position_frame.metadata.exchange,
            asset_class=position_frame.metadata.asset_class,
            timezone=position_frame.metadata.timezone,
            dataset_name=position_frame.metadata.dataset_name,
            source=position_frame.metadata.source,
            generated_by=generated_by,
            portfolio_set_version=portfolio_set_version,
            metadata=metadata,
            validate_strict=validate_strict,
        )

        if require_timestamps_subset:
            position_timestamps = set(position_frame.data[COL_TIMESTAMP].tolist())
            portfolio_timestamps = set(instance.data[COL_TIMESTAMP].tolist())
            missing = sorted(portfolio_timestamps - position_timestamps)
            if missing:
                raise PortfolioError(
                    "PortfolioFrame contains timestamps absent from the source PositionFrame.",
                    missing_timestamp_count=len(missing),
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
    def n_rows(self) -> int:
        return int(len(self.data))

    @property
    def portfolio_ids(self) -> list[str]:
        return self.data[COL_PORTFOLIO_ID].astype(str).tolist()

    @property
    def start_timestamp(self) -> pd.Timestamp:
        return self.data[COL_TIMESTAMP].iloc[0]

    @property
    def end_timestamp(self) -> pd.Timestamp:
        return self.data[COL_TIMESTAMP].iloc[-1]

    def to_dataframe(self, *, copy: bool = True, set_index: bool = False) -> pd.DataFrame:
        """
        Export the canonical portfolio dataframe.
        """
        df = self.data.copy(deep=True) if copy else self.data
        if set_index:
            return df.set_index(COL_TIMESTAMP)
        return df

    def get_latest_snapshot(self) -> pd.Series:
        """
        Return the latest portfolio snapshot row.
        """
        return self.data.iloc[-1].copy()

    def slice(
        self,
        start: Optional[TimestampLike] = None,
        end: Optional[TimestampLike] = None,
    ) -> "PortfolioFrame":
        """
        Return a time-sliced PortfolioFrame preserving metadata.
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
                "PortfolioFrame.slice produced an empty dataset.",
                start=start,
                end=end,
            )

        return PortfolioFrame(
            data=df.reset_index(drop=True),
            metadata=self.metadata,
            validate_strict=self.validate_strict,
        )

    def validate_alignment_with_position_frame(
        self,
        position_frame: PositionFrame,
        *,
        require_timestamps_subset: bool = True,
    ) -> None:
        """
        Validate structural alignment with a PositionFrame.
        """
        if self.symbol != position_frame.symbol:
            raise PortfolioError(
                "PortfolioFrame symbol differs from PositionFrame symbol.",
                portfolio_symbol=self.symbol,
                position_symbol=position_frame.symbol,
            )

        if self.timeframe != position_frame.timeframe:
            raise PortfolioError(
                "PortfolioFrame timeframe differs from PositionFrame timeframe.",
                portfolio_timeframe=self.timeframe,
                position_timeframe=position_frame.timeframe,
            )

        if self.exchange != position_frame.exchange:
            raise PortfolioError(
                "PortfolioFrame exchange differs from PositionFrame exchange.",
                portfolio_exchange=self.exchange.value,
                position_exchange=position_frame.exchange.value,
            )

        if require_timestamps_subset:
            position_timestamps = set(position_frame.data[COL_TIMESTAMP].tolist())
            portfolio_timestamps = set(self.data[COL_TIMESTAMP].tolist())
            missing = sorted(portfolio_timestamps - position_timestamps)
            if missing:
                raise PortfolioError(
                    "PortfolioFrame contains timestamps absent from PositionFrame.",
                    missing_timestamp_count=len(missing),
                )

    def validate_alignment_with_market_data(
        self,
        market_data: MarketDataFrame,
        *,
        require_timestamps_subset: bool = True,
    ) -> None:
        """
        Validate structural alignment with a MarketDataFrame.
        """
        if self.symbol != market_data.symbol:
            raise PortfolioError(
                "PortfolioFrame symbol differs from MarketDataFrame symbol.",
                portfolio_symbol=self.symbol,
                market_symbol=market_data.symbol,
            )

        if self.timeframe != market_data.timeframe:
            raise PortfolioError(
                "PortfolioFrame timeframe differs from MarketDataFrame timeframe.",
                portfolio_timeframe=self.timeframe,
                market_timeframe=market_data.timeframe,
            )

        if self.exchange != market_data.exchange:
            raise PortfolioError(
                "PortfolioFrame exchange differs from MarketDataFrame exchange.",
                portfolio_exchange=self.exchange.value,
                market_exchange=market_data.exchange.value,
            )

        if require_timestamps_subset:
            market_timestamps = set(market_data.data[COL_TIMESTAMP].tolist())
            portfolio_timestamps = set(self.data[COL_TIMESTAMP].tolist())
            missing = sorted(portfolio_timestamps - market_timestamps)
            if missing:
                raise PortfolioError(
                    "PortfolioFrame contains timestamps absent from MarketDataFrame.",
                    missing_timestamp_count=len(missing),
                )

    def to_snapshots(self) -> list[PortfolioSnapshot]:
        """
        Convert the dataframe into point-in-time PortfolioSnapshot objects.
        """
        snapshots: list[PortfolioSnapshot] = []

        for _, row in self.data.iterrows():
            metadata_value = row.get("metadata") if "metadata" in self.data.columns else {}
            if metadata_value is None or (isinstance(metadata_value, float) and pd.isna(metadata_value)):
                metadata_value = {}

            snapshots.append(
                PortfolioSnapshot(
                    timestamp=row[COL_TIMESTAMP],
                    portfolio_id=str(row[COL_PORTFOLIO_ID]),
                    cash=float(row[COL_PORTFOLIO_CASH]),
                    equity=float(row[COL_PORTFOLIO_EQUITY]),
                    symbol=self.symbol,
                    timeframe=self.timeframe,
                    exchange=self.exchange,
                    gross_exposure=float(row[COL_PORTFOLIO_GROSS_EXPOSURE]),
                    net_exposure=float(row[COL_PORTFOLIO_NET_EXPOSURE]),
                    long_exposure=float(row[COL_PORTFOLIO_LONG_EXPOSURE]),
                    short_exposure=float(row[COL_PORTFOLIO_SHORT_EXPOSURE]),
                    leverage=float(row[COL_PORTFOLIO_LEVERAGE]),
                    realized_pnl=float(row[COL_PORTFOLIO_REALIZED_PNL]),
                    unrealized_pnl=float(row[COL_PORTFOLIO_UNREALIZED_PNL]),
                    fees_paid=float(row[COL_PORTFOLIO_FEES_PAID]),
                    turnover=float(row[COL_PORTFOLIO_TURNOVER]),
                    open_positions=int(row[COL_PORTFOLIO_OPEN_POSITIONS]),
                    closed_positions=int(row[COL_PORTFOLIO_CLOSED_POSITIONS]),
                    position_count=int(row[COL_PORTFOLIO_POSITION_COUNT]),
                    is_marked=bool(row[COL_PORTFOLIO_MARKED]),
                    last_mark_price=(
                        None
                        if COL_PORTFOLIO_LAST_MARK_PRICE not in self.data.columns
                        or pd.isna(row.get(COL_PORTFOLIO_LAST_MARK_PRICE))
                        else float(row[COL_PORTFOLIO_LAST_MARK_PRICE])
                    ),
                    reason=(
                        None
                        if COL_PORTFOLIO_REASON not in self.data.columns
                        or pd.isna(row.get(COL_PORTFOLIO_REASON))
                        else str(row[COL_PORTFOLIO_REASON])
                    ),
                    tag=(
                        None
                        if COL_PORTFOLIO_TAG not in self.data.columns
                        or pd.isna(row.get(COL_PORTFOLIO_TAG))
                        else str(row[COL_PORTFOLIO_TAG])
                    ),
                    metadata=dict(metadata_value),
                )
            )

        return snapshots

    def latest_equity(self) -> float:
        """Return latest equity."""
        return float(self.data[COL_PORTFOLIO_EQUITY].iloc[-1])

    def latest_cash(self) -> float:
        """Return latest cash."""
        return float(self.data[COL_PORTFOLIO_CASH].iloc[-1])

    def latest_gross_exposure(self) -> float:
        """Return latest gross exposure."""
        return float(self.data[COL_PORTFOLIO_GROSS_EXPOSURE].iloc[-1])

    def latest_net_exposure(self) -> float:
        """Return latest net exposure."""
        return float(self.data[COL_PORTFOLIO_NET_EXPOSURE].iloc[-1])

    def latest_total_pnl(self) -> float:
        """Return latest total PnL."""
        return float(self.data[COL_PORTFOLIO_TOTAL_PNL].iloc[-1])

    def max_leverage(self) -> float:
        """Return maximum observed leverage."""
        return float(self.data[COL_PORTFOLIO_LEVERAGE].max())

    def null_report(self) -> dict[str, int]:
        """
        Return per-column null counts.
        """
        return {column: int(self.data[column].isna().sum()) for column in self.data.columns}

    def to_dict(self) -> dict[str, Any]:
        """
        Compact domain representation for logging / reporting.
        """
        return {
            "metadata": self.metadata.to_dict(),
            "n_rows": self.n_rows,
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
            "portfolio_ids": self.portfolio_ids,
            "latest_cash": self.latest_cash(),
            "latest_equity": self.latest_equity(),
            "latest_gross_exposure": self.latest_gross_exposure(),
            "latest_net_exposure": self.latest_net_exposure(),
            "latest_total_pnl": self.latest_total_pnl(),
            "max_leverage": self.max_leverage(),
        }


# ============================================================================
# POSITIONS -> PORTFOLIO HELPER
# ============================================================================


def portfolio_snapshot_from_positions(
    positions: Iterable[PositionSnapshot],
    *,
    timestamp: TimestampLike,
    portfolio_id: str,
    cash: float,
    symbol: str = DEFAULT_SYMBOL,
    timeframe: str = DEFAULT_TIMEFRAME.lower(),
    exchange: Exchange | str = Exchange(DEFAULT_EXCHANGE),
    turnover: float = 0.0,
    closed_positions: int = 0,
    is_marked: bool = True,
    last_mark_price: Optional[PriceValue] = None,
    reason: Optional[str] = None,
    tag: Optional[str] = None,
    metadata: Optional[MetadataDict] = None,
) -> PortfolioSnapshot:
    """
    Build a conservative PortfolioSnapshot from a collection of position snapshots.

    Aggregation convention
    ----------------------
    - gross_exposure = sum(abs(marked notional))
    - net_exposure   = long_exposure - short_exposure
    - realized/unrealized/fees are summed across positions
    - equity         = cash + unrealized_pnl
      assuming realized PnL has already flowed into cash in the upstream engine

    Notes
    -----
    This helper intentionally stays simple and deterministic.
    A more advanced portfolio engine can replace the update logic later while
    keeping the same domain object.
    """
    positions_list = list(positions)

    if isinstance(exchange, Exchange):
        exchange_obj = exchange
    else:
        exchange_obj = Exchange(str(exchange).lower())

    if not positions_list:
        return PortfolioSnapshot(
            timestamp=timestamp,
            portfolio_id=portfolio_id,
            cash=float(cash),
            equity=float(cash),
            symbol=symbol,
            timeframe=timeframe,
            exchange=exchange_obj,
            gross_exposure=0.0,
            net_exposure=0.0,
            long_exposure=0.0,
            short_exposure=0.0,
            leverage=0.0,
            realized_pnl=0.0,
            unrealized_pnl=0.0,
            fees_paid=0.0,
            turnover=float(turnover),
            open_positions=0,
            closed_positions=int(closed_positions),
            position_count=0,
            is_marked=is_marked,
            last_mark_price=last_mark_price,
            reason=reason,
            tag=tag,
            metadata=metadata or {},
        )

    for position in positions_list:
        if position.symbol != symbol:
            raise PortfolioError(
                "All positions must share the same symbol as the portfolio snapshot.",
                portfolio_symbol=symbol,
                position_symbol=position.symbol,
            )
        if position.timeframe != str(timeframe).lower():
            raise PortfolioError(
                "All positions must share the same timeframe as the portfolio snapshot.",
                portfolio_timeframe=str(timeframe).lower(),
                position_timeframe=position.timeframe,
            )
        if position.exchange != exchange_obj:
            raise PortfolioError(
                "All positions must share the same exchange as the portfolio snapshot.",
                portfolio_exchange=exchange_obj.value,
                position_exchange=position.exchange.value,
            )

    long_exposure = float(
        sum(position.notional for position in positions_list if position.quantity > 0)
    )
    short_exposure = float(
        sum(position.notional for position in positions_list if position.quantity < 0)
    )
    gross_exposure = float(long_exposure + short_exposure)
    net_exposure = float(long_exposure - short_exposure)

    realized_pnl = float(sum(position.realized_pnl for position in positions_list))
    unrealized_pnl = float(sum((position.unrealized_pnl or 0.0) for position in positions_list))
    fees_paid = float(sum(position.fees_paid for position in positions_list))
    open_positions = int(sum(1 for position in positions_list if position.is_open))
    position_count = int(len({position.position_id for position in positions_list}))

    cash_value = float(cash)
    if pd.isna(cash_value):
        raise PortfolioError("cash must be finite.")

    turnover_value = float(turnover)
    if pd.isna(turnover_value) or turnover_value < 0:
        raise PortfolioError("turnover must be non-negative and finite.")

    equity = float(cash_value + unrealized_pnl)
    leverage = 0.0 if abs(equity) <= 1e-12 else float(gross_exposure / abs(equity))

    merged_metadata: MetadataDict = {}
    for position in positions_list:
        merged_metadata.update(position.metadata)
    if metadata:
        merged_metadata.update(metadata)

    return PortfolioSnapshot(
        timestamp=timestamp,
        portfolio_id=portfolio_id,
        cash=cash_value,
        equity=equity,
        symbol=symbol,
        timeframe=str(timeframe).lower(),
        exchange=exchange_obj,
        gross_exposure=gross_exposure,
        net_exposure=net_exposure,
        long_exposure=long_exposure,
        short_exposure=short_exposure,
        leverage=leverage,
        realized_pnl=realized_pnl,
        unrealized_pnl=unrealized_pnl,
        fees_paid=fees_paid,
        turnover=turnover_value,
        open_positions=open_positions,
        closed_positions=int(closed_positions),
        position_count=position_count,
        is_marked=is_marked,
        last_mark_price=last_mark_price,
        reason=reason,
        tag=tag,
        metadata=merged_metadata,
    )