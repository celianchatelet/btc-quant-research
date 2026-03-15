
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
from btc_quant_institutional.core.enums import AssetClass, Exchange, PositionSide, Side
from btc_quant_institutional.core.exceptions import PositionError, SchemaError, ValidationError
from btc_quant_institutional.core.types import (
    MetadataDict,
    NotionalValue,
    PriceValue,
    QuantityValue,
    TimestampLike,
)
from btc_quant_institutional.core.utils import (
    ensure_monotonic_increasing_index,
    filter_none_values,
    safe_copy_df,
    to_timestamp,
)

from btc_quant_institutional.domain.fills import (
    COL_FILL_FEE,
    COL_FILL_ID,
    COL_FILL_NOTIONAL,
    COL_FILL_PRICE,
    COL_FILL_QUANTITY,
    COL_FILL_REASON,
    COL_FILL_SIDE,
    Fill,
    FillFrame,
)
from btc_quant_institutional.domain.market_data import MarketDataFrame


# ============================================================================
# CANONICAL POSITION COLUMN NAMES
# ============================================================================

COL_POSITION_ID = "position_id"
COL_POSITION_SIDE = "position_side"
COL_POSITION_QUANTITY = "position_quantity"
COL_POSITION_ABS_QUANTITY = "position_abs_quantity"
COL_POSITION_AVG_ENTRY_PRICE = "avg_entry_price"
COL_POSITION_MARK_PRICE = "mark_price"
COL_POSITION_NOTIONAL = "position_notional"
COL_POSITION_COST_BASIS = "cost_basis"
COL_POSITION_REALIZED_PNL = "realized_pnl"
COL_POSITION_UNREALIZED_PNL = "unrealized_pnl"
COL_POSITION_TOTAL_PNL = "total_pnl"
COL_POSITION_FEES_PAID = "fees_paid"
COL_POSITION_IS_OPEN = "is_open"
COL_POSITION_OPENED_AT = "opened_at"
COL_POSITION_CLOSED_AT = "closed_at"
COL_POSITION_LAST_FILL_AT = "last_fill_at"
COL_POSITION_LAST_FILL_ID = "last_fill_id"
COL_POSITION_REASON = "position_reason"
COL_POSITION_TAG = "position_tag"

POSITION_COLUMNS = (
    COL_TIMESTAMP,
    COL_POSITION_ID,
    COL_POSITION_SIDE,
    COL_POSITION_QUANTITY,
    COL_POSITION_ABS_QUANTITY,
    COL_POSITION_AVG_ENTRY_PRICE,
    COL_POSITION_MARK_PRICE,
    COL_POSITION_NOTIONAL,
    COL_POSITION_COST_BASIS,
    COL_POSITION_REALIZED_PNL,
    COL_POSITION_UNREALIZED_PNL,
    COL_POSITION_TOTAL_PNL,
    COL_POSITION_FEES_PAID,
    COL_POSITION_IS_OPEN,
    COL_SYMBOL,
    COL_TIMEFRAME,
    COL_EXCHANGE,
)

POSITION_OPTIONAL_COLUMNS = (
    COL_POSITION_OPENED_AT,
    COL_POSITION_CLOSED_AT,
    COL_POSITION_LAST_FILL_AT,
    COL_POSITION_LAST_FILL_ID,
    COL_POSITION_REASON,
    COL_POSITION_TAG,
)


# ============================================================================
# METADATA
# ============================================================================


@dataclass(frozen=True)
class PositionSetMetadata:
    """
    Metadata describing a position dataset.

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
        Optional portfolio engine / pipeline that produced the positions.
    position_set_version :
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
    position_set_version: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.symbol or not str(self.symbol).strip():
            raise ValidationError("PositionSetMetadata.symbol must be non-empty.")

        if not self.asset or not str(self.asset).strip():
            raise ValidationError("PositionSetMetadata.asset must be non-empty.")

        if not self.quote_currency or not str(self.quote_currency).strip():
            raise ValidationError("PositionSetMetadata.quote_currency must be non-empty.")

        timeframe_value = str(self.timeframe).strip().lower()
        if not timeframe_value:
            raise ValidationError("PositionSetMetadata.timeframe must be non-empty.")
        object.__setattr__(self, "timeframe", timeframe_value)

        if not isinstance(self.exchange, Exchange):
            object.__setattr__(self, "exchange", Exchange(str(self.exchange).lower()))

        if not isinstance(self.asset_class, AssetClass):
            object.__setattr__(self, "asset_class", AssetClass(str(self.asset_class).lower()))

        if not self.timezone or not str(self.timezone).strip():
            raise ValidationError("PositionSetMetadata.timezone must be non-empty.")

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
                    "position_set_version": self.position_set_version,
                }
            ),
            "metadata": dict(self.metadata),
        }


# ============================================================================
# POINT-IN-TIME POSITION SNAPSHOT
# ============================================================================


@dataclass(frozen=True)
class PositionSnapshot:
    """
    Immutable point-in-time position snapshot.

    Parameters
    ----------
    timestamp :
        Snapshot timestamp.
    position_id :
        Unique position identifier within the run / dataset.
    quantity :
        Signed quantity in asset units. Positive = long, negative = short,
        zero = flat.
    avg_entry_price :
        Average entry price of the currently open inventory. Must be positive
        when quantity != 0.
    symbol :
        Instrument symbol.
    timeframe :
        Dataset frequency.
    exchange :
        Exchange / venue.
    mark_price :
        Optional mark price used to compute unrealized PnL.
    realized_pnl :
        Cumulative realized PnL up to this snapshot.
    unrealized_pnl :
        Optional unrealized PnL at the mark price.
    fees_paid :
        Cumulative fees paid up to this snapshot.
    opened_at :
        Optional first open timestamp for the current lifecycle.
    closed_at :
        Optional close timestamp when the position is flat and closed.
    last_fill_at :
        Optional timestamp of the last fill affecting the position.
    last_fill_id :
        Optional identifier of the last fill affecting the position.
    reason :
        Optional human-readable reason.
    tag :
        Optional strategy / portfolio tag.
    metadata :
        Extensible provenance / contextual metadata.
    """

    timestamp: TimestampLike
    position_id: str
    quantity: QuantityValue
    avg_entry_price: Optional[PriceValue]
    symbol: str = DEFAULT_SYMBOL
    timeframe: str = DEFAULT_TIMEFRAME.lower()
    exchange: Exchange = Exchange(DEFAULT_EXCHANGE)
    mark_price: Optional[PriceValue] = None
    realized_pnl: float = 0.0
    unrealized_pnl: Optional[float] = None
    fees_paid: float = 0.0
    opened_at: Optional[TimestampLike] = None
    closed_at: Optional[TimestampLike] = None
    last_fill_at: Optional[TimestampLike] = None
    last_fill_id: Optional[str] = None
    reason: Optional[str] = None
    tag: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", to_timestamp(self.timestamp, utc=True))

        position_id_value = str(self.position_id).strip()
        if not position_id_value:
            raise PositionError("PositionSnapshot.position_id must be a non-empty string.")
        object.__setattr__(self, "position_id", position_id_value)

        quantity_value = float(self.quantity)
        if pd.isna(quantity_value):
            raise PositionError("PositionSnapshot.quantity must be finite.")
        object.__setattr__(self, "quantity", quantity_value)

        if not isinstance(self.exchange, Exchange):
            object.__setattr__(self, "exchange", Exchange(str(self.exchange).lower()))

        timeframe_value = str(self.timeframe).strip().lower()
        if not timeframe_value:
            raise PositionError("PositionSnapshot.timeframe must be non-empty.")
        object.__setattr__(self, "timeframe", timeframe_value)

        if not self.symbol or not str(self.symbol).strip():
            raise PositionError("PositionSnapshot.symbol must be non-empty.")

        if self.avg_entry_price is not None:
            avg_entry_value = float(self.avg_entry_price)
            if pd.isna(avg_entry_value) or avg_entry_value <= 0:
                raise PositionError(
                    "PositionSnapshot.avg_entry_price must be strictly positive when provided.",
                    avg_entry_price=self.avg_entry_price,
                )
            object.__setattr__(self, "avg_entry_price", avg_entry_value)

        if abs(quantity_value) > 0 and self.avg_entry_price is None:
            raise PositionError(
                "Non-flat positions require avg_entry_price.",
                quantity=quantity_value,
            )

        if abs(quantity_value) == 0 and self.avg_entry_price is not None:
            raise PositionError(
                "Flat positions must not keep avg_entry_price.",
                quantity=quantity_value,
                avg_entry_price=self.avg_entry_price,
            )

        if self.mark_price is not None:
            mark_price_value = float(self.mark_price)
            if pd.isna(mark_price_value) or mark_price_value <= 0:
                raise PositionError(
                    "PositionSnapshot.mark_price must be strictly positive when provided.",
                    mark_price=self.mark_price,
                )
            object.__setattr__(self, "mark_price", mark_price_value)

        realized_value = float(self.realized_pnl)
        if pd.isna(realized_value):
            raise PositionError("PositionSnapshot.realized_pnl must be finite.")
        object.__setattr__(self, "realized_pnl", realized_value)

        if self.unrealized_pnl is not None:
            unrealized_value = float(self.unrealized_pnl)
            if pd.isna(unrealized_value):
                raise PositionError("PositionSnapshot.unrealized_pnl must be finite when provided.")
            object.__setattr__(self, "unrealized_pnl", unrealized_value)

        fees_value = float(self.fees_paid)
        if pd.isna(fees_value) or fees_value < 0:
            raise PositionError(
                "PositionSnapshot.fees_paid must be non-negative.",
                fees_paid=self.fees_paid,
            )
        object.__setattr__(self, "fees_paid", fees_value)

        if self.opened_at is not None:
            object.__setattr__(self, "opened_at", to_timestamp(self.opened_at, utc=True))
            if self.opened_at > self.timestamp:
                raise PositionError(
                    "opened_at cannot be later than snapshot timestamp.",
                    opened_at=self.opened_at,
                    timestamp=self.timestamp,
                )

        if self.closed_at is not None:
            object.__setattr__(self, "closed_at", to_timestamp(self.closed_at, utc=True))
            if self.closed_at > self.timestamp:
                raise PositionError(
                    "closed_at cannot be later than snapshot timestamp.",
                    closed_at=self.closed_at,
                    timestamp=self.timestamp,
                )

        if self.last_fill_at is not None:
            object.__setattr__(self, "last_fill_at", to_timestamp(self.last_fill_at, utc=True))
            if self.last_fill_at > self.timestamp:
                raise PositionError(
                    "last_fill_at cannot be later than snapshot timestamp.",
                    last_fill_at=self.last_fill_at,
                    timestamp=self.timestamp,
                )

        if self.opened_at is not None and self.closed_at is not None and self.closed_at < self.opened_at:
            raise PositionError(
                "closed_at cannot be earlier than opened_at.",
                opened_at=self.opened_at,
                closed_at=self.closed_at,
            )

        if abs(quantity_value) > 0 and self.closed_at is not None:
            raise PositionError(
                "Open positions must not define closed_at.",
                quantity=quantity_value,
                closed_at=self.closed_at,
            )

        if abs(quantity_value) == 0 and self.opened_at is not None and self.closed_at is None:
            raise PositionError(
                "Flat closed positions should define closed_at when opened_at is present.",
                opened_at=self.opened_at,
            )

        if self.last_fill_id is not None:
            last_fill_id_value = str(self.last_fill_id).strip()
            if not last_fill_id_value:
                raise PositionError("last_fill_id cannot be blank when provided.")
            object.__setattr__(self, "last_fill_id", last_fill_id_value)

        if self.unrealized_pnl is not None and self.mark_price is None:
            raise PositionError("unrealized_pnl requires mark_price.")

    @property
    def abs_quantity(self) -> float:
        """Absolute inventory size."""
        return abs(float(self.quantity))

    @property
    def side(self) -> PositionSide:
        """Canonical position side derived from signed quantity."""
        if self.quantity > 0:
            return PositionSide.LONG
        if self.quantity < 0:
            return PositionSide.SHORT
        return PositionSide.FLAT

    @property
    def is_open(self) -> bool:
        """Return True when the position carries non-zero inventory."""
        return self.quantity != 0.0

    @property
    def notional(self) -> float:
        """
        Return current marked notional when possible, otherwise entry notional.
        """
        reference_price = self.mark_price if self.mark_price is not None else self.avg_entry_price
        if reference_price is None:
            return 0.0
        return float(self.abs_quantity * reference_price)

    @property
    def cost_basis(self) -> float:
        """
        Return cost basis of currently open inventory.
        """
        if self.avg_entry_price is None:
            return 0.0
        return float(self.abs_quantity * self.avg_entry_price)

    @property
    def total_pnl(self) -> float:
        """Return realized + unrealized PnL."""
        return float(self.realized_pnl + (self.unrealized_pnl or 0.0))

    def with_mark_price(self, mark_price: PriceValue) -> "PositionSnapshot":
        """
        Return a new snapshot updated with a mark price and recomputed unrealized PnL.

        Unrealized PnL convention
        -------------------------
        - long  : (mark - entry) * quantity
        - short : (entry - mark) * abs(quantity)
        - flat  : 0
        """
        mark_price_value = float(mark_price)
        if pd.isna(mark_price_value) or mark_price_value <= 0:
            raise PositionError("mark_price must be strictly positive.", mark_price=mark_price)

        if self.quantity == 0 or self.avg_entry_price is None:
            unrealized = 0.0
        elif self.quantity > 0:
            unrealized = (mark_price_value - self.avg_entry_price) * self.quantity
        else:
            unrealized = (self.avg_entry_price - mark_price_value) * abs(self.quantity)

        return PositionSnapshot(
            timestamp=self.timestamp,
            position_id=self.position_id,
            quantity=self.quantity,
            avg_entry_price=self.avg_entry_price,
            symbol=self.symbol,
            timeframe=self.timeframe,
            exchange=self.exchange,
            mark_price=mark_price_value,
            realized_pnl=self.realized_pnl,
            unrealized_pnl=unrealized,
            fees_paid=self.fees_paid,
            opened_at=self.opened_at,
            closed_at=self.closed_at,
            last_fill_at=self.last_fill_at,
            last_fill_id=self.last_fill_id,
            reason=self.reason,
            tag=self.tag,
            metadata=dict(self.metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical row representation."""
        return {
            COL_TIMESTAMP: self.timestamp,
            COL_POSITION_ID: self.position_id,
            COL_POSITION_SIDE: self.side.value,
            COL_POSITION_QUANTITY: self.quantity,
            COL_POSITION_ABS_QUANTITY: self.abs_quantity,
            COL_POSITION_AVG_ENTRY_PRICE: self.avg_entry_price,
            COL_POSITION_MARK_PRICE: self.mark_price,
            COL_POSITION_NOTIONAL: self.notional,
            COL_POSITION_COST_BASIS: self.cost_basis,
            COL_POSITION_REALIZED_PNL: self.realized_pnl,
            COL_POSITION_UNREALIZED_PNL: self.unrealized_pnl,
            COL_POSITION_TOTAL_PNL: self.total_pnl,
            COL_POSITION_FEES_PAID: self.fees_paid,
            COL_POSITION_IS_OPEN: self.is_open,
            COL_POSITION_OPENED_AT: self.opened_at,
            COL_POSITION_CLOSED_AT: self.closed_at,
            COL_POSITION_LAST_FILL_AT: self.last_fill_at,
            COL_POSITION_LAST_FILL_ID: self.last_fill_id,
            COL_POSITION_REASON: self.reason,
            COL_POSITION_TAG: self.tag,
            COL_SYMBOL: self.symbol,
            COL_TIMEFRAME: self.timeframe,
            COL_EXCHANGE: self.exchange.value,
            "metadata": dict(self.metadata),
        }


# ============================================================================
# POSITION DATASET
# ============================================================================


@dataclass(frozen=True)
class PositionFrame:
    """
    Canonical position dataset domain object.

    Structure
    ---------
    Required columns:
    - timestamp
    - position_id
    - position_side
    - position_quantity
    - position_abs_quantity
    - realized_pnl
    - fees_paid
    - is_open
    - symbol
    - timeframe
    - exchange

    Optional columns:
    - avg_entry_price
    - mark_price
    - position_notional
    - cost_basis
    - unrealized_pnl
    - total_pnl
    - opened_at
    - closed_at
    - last_fill_at
    - last_fill_id
    - position_reason
    - position_tag

    Notes
    -----
    - timestamps are normalized and sorted
    - side consistency is validated against signed quantity
    - flat/open lifecycle consistency is enforced
    - derived notional and PnL columns remain explicit for analytics
    """

    data: pd.DataFrame
    metadata: PositionSetMetadata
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
        metadata: PositionSetMetadata,
        validate_strict: bool,
    ) -> pd.DataFrame:
        if not isinstance(data, pd.DataFrame):
            raise ValidationError("PositionFrame.data must be a pandas DataFrame.")

        df = safe_copy_df(data)
        if df is None or df.empty:
            raise ValidationError("PositionFrame.data must not be empty.")

        if COL_TIMESTAMP not in df.columns and df.index.name == COL_TIMESTAMP:
            df = df.reset_index()

        required_columns = {
            COL_TIMESTAMP,
            COL_POSITION_ID,
            COL_POSITION_QUANTITY,
            COL_POSITION_REALIZED_PNL,
            COL_POSITION_FEES_PAID,
        }
        missing_columns = sorted(required_columns - set(df.columns))
        if missing_columns:
            raise SchemaError(
                "PositionFrame.data is missing required columns.",
                missing_columns=missing_columns,
            )

        df = df.copy()

        df[COL_TIMESTAMP] = pd.to_datetime(df[COL_TIMESTAMP], utc=True, errors="coerce")
        if df[COL_TIMESTAMP].isna().any():
            raise SchemaError(
                "PositionFrame contains invalid timestamps.",
                invalid_timestamp_count=int(df[COL_TIMESTAMP].isna().sum()),
            )

        df[COL_POSITION_ID] = df[COL_POSITION_ID].astype("string").str.strip()
        if df[COL_POSITION_ID].isna().any() or (df[COL_POSITION_ID] == "").any():
            raise SchemaError("PositionFrame contains empty position_id values.")

        numeric_columns = [
            COL_POSITION_QUANTITY,
            COL_POSITION_ABS_QUANTITY,
            COL_POSITION_AVG_ENTRY_PRICE,
            COL_POSITION_MARK_PRICE,
            COL_POSITION_NOTIONAL,
            COL_POSITION_COST_BASIS,
            COL_POSITION_REALIZED_PNL,
            COL_POSITION_UNREALIZED_PNL,
            COL_POSITION_TOTAL_PNL,
            COL_POSITION_FEES_PAID,
        ]
        for column in numeric_columns:
            if column in df.columns:
                df[column] = pd.to_numeric(df[column], errors="coerce")

        if df[COL_POSITION_QUANTITY].isna().any():
            raise SchemaError(
                "PositionFrame contains invalid position_quantity values.",
                invalid_count=int(df[COL_POSITION_QUANTITY].isna().sum()),
            )

        if COL_POSITION_ABS_QUANTITY not in df.columns:
            df[COL_POSITION_ABS_QUANTITY] = df[COL_POSITION_QUANTITY].abs()
        else:
            invalid_abs = (
                df[COL_POSITION_ABS_QUANTITY].isna()
                | (df[COL_POSITION_ABS_QUANTITY] < 0)
                | (df[COL_POSITION_ABS_QUANTITY] != df[COL_POSITION_QUANTITY].abs())
            )
            if invalid_abs.any():
                raise SchemaError(
                    "PositionFrame contains inconsistent position_abs_quantity values.",
                    invalid_count=int(invalid_abs.sum()),
                )

        if COL_POSITION_SIDE not in df.columns:
            df[COL_POSITION_SIDE] = df[COL_POSITION_QUANTITY].map(
                lambda q: (
                    PositionSide.LONG.value
                    if q > 0
                    else PositionSide.SHORT.value
                    if q < 0
                    else PositionSide.FLAT.value
                )
            )
        else:
            df[COL_POSITION_SIDE] = df[COL_POSITION_SIDE].astype("string").str.strip().str.lower()
            valid_sides = set(PositionSide.values())
            invalid_side_mask = ~df[COL_POSITION_SIDE].isin(valid_sides)
            if invalid_side_mask.any():
                raise SchemaError(
                    "PositionFrame contains invalid position_side values.",
                    invalid_values=sorted(
                        df.loc[invalid_side_mask, COL_POSITION_SIDE].dropna().unique().tolist()
                    ),
                )
            derived_side = df[COL_POSITION_QUANTITY].map(
                lambda q: (
                    PositionSide.LONG.value
                    if q > 0
                    else PositionSide.SHORT.value
                    if q < 0
                    else PositionSide.FLAT.value
                )
            )
            inconsistent_side = df[COL_POSITION_SIDE] != derived_side
            if inconsistent_side.any():
                raise SchemaError(
                    "PositionFrame contains position_side inconsistent with signed quantity.",
                    invalid_count=int(inconsistent_side.sum()),
                )

        for strictly_positive_optional in (COL_POSITION_AVG_ENTRY_PRICE, COL_POSITION_MARK_PRICE):
            if strictly_positive_optional in df.columns:
                invalid_mask = df[strictly_positive_optional].notna() & (
                    df[strictly_positive_optional] <= 0
                )
                if invalid_mask.any():
                    raise SchemaError(
                        f"PositionFrame contains non-positive values in '{strictly_positive_optional}'.",
                        invalid_count=int(invalid_mask.sum()),
                    )

        non_flat_without_entry = (
            df[COL_POSITION_QUANTITY] != 0
        ) & (
            COL_POSITION_AVG_ENTRY_PRICE not in df.columns
            or df[COL_POSITION_AVG_ENTRY_PRICE].isna()
        )
        if non_flat_without_entry.any():
            raise SchemaError(
                "Non-flat positions require avg_entry_price.",
                invalid_count=int(non_flat_without_entry.sum()),
            )

        flat_with_entry = (
            (df[COL_POSITION_QUANTITY] == 0)
            & (COL_POSITION_AVG_ENTRY_PRICE in df.columns)
            & df[COL_POSITION_AVG_ENTRY_PRICE].notna()
        )
        if flat_with_entry.any():
            raise SchemaError(
                "Flat positions must not keep avg_entry_price.",
                invalid_count=int(flat_with_entry.sum()),
            )

        if COL_POSITION_IS_OPEN in df.columns:
            df[COL_POSITION_IS_OPEN] = df[COL_POSITION_IS_OPEN].fillna(False).astype(bool)
            inconsistent_open = df[COL_POSITION_IS_OPEN] != (df[COL_POSITION_QUANTITY] != 0)
            if inconsistent_open.any():
                raise SchemaError(
                    "PositionFrame contains position_is_open inconsistent with signed quantity.",
                    invalid_count=int(inconsistent_open.sum()),
                )
        else:
            df[COL_POSITION_IS_OPEN] = df[COL_POSITION_QUANTITY] != 0

        if COL_POSITION_COST_BASIS not in df.columns:
            df[COL_POSITION_COST_BASIS] = (
                df[COL_POSITION_ABS_QUANTITY]
                * df[COL_POSITION_AVG_ENTRY_PRICE].fillna(0.0)
            )
        else:
            invalid_cost_basis = df[COL_POSITION_COST_BASIS].isna() | (df[COL_POSITION_COST_BASIS] < 0)
            if invalid_cost_basis.any():
                raise SchemaError(
                    "PositionFrame contains invalid cost_basis values.",
                    invalid_count=int(invalid_cost_basis.sum()),
                )

        if COL_POSITION_NOTIONAL not in df.columns:
            reference_price = (
                df[COL_POSITION_MARK_PRICE]
                if COL_POSITION_MARK_PRICE in df.columns
                else df[COL_POSITION_AVG_ENTRY_PRICE].fillna(0.0)
            )
            df[COL_POSITION_NOTIONAL] = df[COL_POSITION_ABS_QUANTITY] * reference_price.fillna(0.0)
        else:
            invalid_notional = df[COL_POSITION_NOTIONAL].isna() | (df[COL_POSITION_NOTIONAL] < 0)
            if invalid_notional.any():
                raise SchemaError(
                    "PositionFrame contains invalid position_notional values.",
                    invalid_count=int(invalid_notional.sum()),
                )

        if df[COL_POSITION_REALIZED_PNL].isna().any():
            raise SchemaError(
                "PositionFrame contains invalid realized_pnl values.",
                invalid_count=int(df[COL_POSITION_REALIZED_PNL].isna().sum()),
            )

        if df[COL_POSITION_FEES_PAID].isna().any() or (df[COL_POSITION_FEES_PAID] < 0).any():
            raise SchemaError(
                "PositionFrame contains invalid fees_paid values.",
                invalid_count=int((df[COL_POSITION_FEES_PAID].isna() | (df[COL_POSITION_FEES_PAID] < 0)).sum()),
            )

        if COL_POSITION_UNREALIZED_PNL in df.columns:
            invalid_unrealized = df[COL_POSITION_UNREALIZED_PNL].isna() & df[COL_POSITION_MARK_PRICE].notna() if COL_POSITION_MARK_PRICE in df.columns else False
            # allow NaN unrealized if user intentionally omitted it, so no hard failure here

        if COL_POSITION_TOTAL_PNL not in df.columns:
            df[COL_POSITION_TOTAL_PNL] = (
                df[COL_POSITION_REALIZED_PNL]
                + df.get(COL_POSITION_UNREALIZED_PNL, pd.Series([0.0] * len(df), index=df.index)).fillna(0.0)
            )
        else:
            invalid_total = df[COL_POSITION_TOTAL_PNL].isna()
            if invalid_total.any():
                raise SchemaError(
                    "PositionFrame contains invalid total_pnl values.",
                    invalid_count=int(invalid_total.sum()),
                )

        for time_col in (
            COL_POSITION_OPENED_AT,
            COL_POSITION_CLOSED_AT,
            COL_POSITION_LAST_FILL_AT,
        ):
            if time_col in df.columns:
                df[time_col] = pd.to_datetime(df[time_col], utc=True, errors="coerce")
                invalid_mask = df[time_col].isna() & data[time_col].notna()
                if invalid_mask.any():
                    raise SchemaError(
                        f"PositionFrame contains invalid timestamps in '{time_col}'.",
                        invalid_count=int(invalid_mask.sum()),
                    )

        if COL_POSITION_OPENED_AT in df.columns:
            invalid_opened = df[COL_POSITION_OPENED_AT].notna() & (df[COL_POSITION_OPENED_AT] > df[COL_TIMESTAMP])
            if invalid_opened.any():
                raise SchemaError(
                    "PositionFrame contains opened_at later than snapshot timestamp.",
                    invalid_count=int(invalid_opened.sum()),
                )

        if COL_POSITION_CLOSED_AT in df.columns:
            invalid_closed = df[COL_POSITION_CLOSED_AT].notna() & (df[COL_POSITION_CLOSED_AT] > df[COL_TIMESTAMP])
            if invalid_closed.any():
                raise SchemaError(
                    "PositionFrame contains closed_at later than snapshot timestamp.",
                    invalid_count=int(invalid_closed.sum()),
                )

        if COL_POSITION_OPENED_AT in df.columns and COL_POSITION_CLOSED_AT in df.columns:
            invalid_order = (
                df[COL_POSITION_OPENED_AT].notna()
                & df[COL_POSITION_CLOSED_AT].notna()
                & (df[COL_POSITION_CLOSED_AT] < df[COL_POSITION_OPENED_AT])
            )
            if invalid_order.any():
                raise SchemaError(
                    "PositionFrame contains closed_at earlier than opened_at.",
                    invalid_count=int(invalid_order.sum()),
                )

        if COL_POSITION_CLOSED_AT in df.columns:
            open_with_closed_at = df[COL_POSITION_IS_OPEN] & df[COL_POSITION_CLOSED_AT].notna()
            if open_with_closed_at.any():
                raise SchemaError(
                    "Open positions must not define closed_at.",
                    invalid_count=int(open_with_closed_at.sum()),
                )

        # Add or normalize metadata columns.
        if COL_SYMBOL in df.columns:
            seen_symbols = df[COL_SYMBOL].dropna().astype(str).str.strip().unique().tolist()
            if validate_strict and seen_symbols and seen_symbols != [metadata.symbol]:
                raise SchemaError(
                    "PositionFrame symbol column is inconsistent with metadata.",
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
                    "PositionFrame timeframe column is inconsistent with metadata.",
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
                    "PositionFrame exchange column is inconsistent with metadata.",
                    dataframe_exchanges=seen_exchanges,
                    metadata_exchange=exchange_value,
                )
            df[COL_EXCHANGE] = exchange_value
        else:
            df[COL_EXCHANGE] = exchange_value

        df = df.sort_values([COL_TIMESTAMP, COL_POSITION_ID], kind="mergesort").reset_index(drop=True)
        df = ensure_monotonic_increasing_index(df.set_index(COL_TIMESTAMP)).reset_index()

        ordered_existing_columns = [
            col
            for col in (
                *POSITION_COLUMNS,
                *POSITION_OPTIONAL_COLUMNS,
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
        position_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
    ) -> "PositionFrame":
        """
        Build a validated PositionFrame from a pandas DataFrame.
        """
        metadata_obj = PositionSetMetadata(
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
            position_set_version=position_set_version,
            metadata=metadata or {},
        )
        return cls(data=data, metadata=metadata_obj, validate_strict=validate_strict)

    @classmethod
    def from_snapshots(
        cls,
        snapshots: Iterable[PositionSnapshot],
        *,
        asset: str = DEFAULT_ASSET,
        quote_currency: str = DEFAULT_QUOTE_CURRENCY,
        timezone: str = DEFAULT_TIMEZONE,
        dataset_name: Optional[str] = None,
        source: Optional[str] = None,
        generated_by: Optional[str] = None,
        position_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
    ) -> "PositionFrame":
        """
        Build a validated PositionFrame from an iterable of PositionSnapshot objects.
        """
        snapshots_list = list(snapshots)
        if not snapshots_list:
            raise ValidationError("Cannot build PositionFrame from an empty snapshot collection.")

        first_snapshot = snapshots_list[0]
        for snapshot in snapshots_list[1:]:
            if snapshot.symbol != first_snapshot.symbol:
                raise ValidationError(
                    "All position snapshots must share the same symbol.",
                    first_symbol=first_snapshot.symbol,
                    found_symbol=snapshot.symbol,
                )
            if snapshot.timeframe != first_snapshot.timeframe:
                raise ValidationError(
                    "All position snapshots must share the same timeframe.",
                    first_timeframe=first_snapshot.timeframe,
                    found_timeframe=snapshot.timeframe,
                )
            if snapshot.exchange != first_snapshot.exchange:
                raise ValidationError(
                    "All position snapshots must share the same exchange.",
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
            position_set_version=position_set_version,
            metadata=metadata,
            validate_strict=validate_strict,
        )

    @classmethod
    def from_fill_frame(
        cls,
        fill_frame: FillFrame,
        data: pd.DataFrame,
        *,
        generated_by: Optional[str] = None,
        position_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
        require_timestamps_subset: bool = True,
    ) -> "PositionFrame":
        """
        Build a PositionFrame aligned to an existing FillFrame.

        Position snapshots do not need to be one-for-one with fills, so the
        validation is based on timestamp subset compatibility rather than exact
        equality.
        """
        instance = cls.from_dataframe(
            data=data,
            symbol=fill_frame.metadata.symbol,
            asset=fill_frame.metadata.asset,
            quote_currency=fill_frame.metadata.quote_currency,
            timeframe=fill_frame.metadata.timeframe,
            exchange=fill_frame.metadata.exchange,
            asset_class=fill_frame.metadata.asset_class,
            timezone=fill_frame.metadata.timezone,
            dataset_name=fill_frame.metadata.dataset_name,
            source=fill_frame.metadata.source,
            generated_by=generated_by,
            position_set_version=position_set_version,
            metadata=metadata,
            validate_strict=validate_strict,
        )

        if require_timestamps_subset:
            fill_timestamps = set(fill_frame.data[COL_TIMESTAMP].tolist())
            position_timestamps = set(instance.data[COL_TIMESTAMP].tolist())
            missing = sorted(position_timestamps - fill_timestamps)
            if missing:
                raise PositionError(
                    "PositionFrame contains timestamps absent from the source FillFrame.",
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
    def position_ids(self) -> list[str]:
        return self.data[COL_POSITION_ID].astype(str).tolist()

    @property
    def start_timestamp(self) -> pd.Timestamp:
        return self.data[COL_TIMESTAMP].iloc[0]

    @property
    def end_timestamp(self) -> pd.Timestamp:
        return self.data[COL_TIMESTAMP].iloc[-1]

    def to_dataframe(self, *, copy: bool = True, set_index: bool = False) -> pd.DataFrame:
        """
        Export the canonical position dataframe.
        """
        df = self.data.copy(deep=True) if copy else self.data
        if set_index:
            return df.set_index(COL_TIMESTAMP)
        return df

    def get_open_positions(self) -> pd.DataFrame:
        """
        Return open position snapshots.
        """
        return self.data.loc[self.data[COL_POSITION_IS_OPEN].astype(bool)].copy()

    def get_closed_positions(self) -> pd.DataFrame:
        """
        Return flat / closed position snapshots.
        """
        return self.data.loc[~self.data[COL_POSITION_IS_OPEN].astype(bool)].copy()

    def get_position_history(self, position_id: str) -> pd.DataFrame:
        """
        Return the full history for a specific position_id.
        """
        position_id_value = str(position_id).strip()
        return self.data.loc[self.data[COL_POSITION_ID].astype(str) == position_id_value].copy()

    def slice(
        self,
        start: Optional[TimestampLike] = None,
        end: Optional[TimestampLike] = None,
    ) -> "PositionFrame":
        """
        Return a time-sliced PositionFrame preserving metadata.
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
                "PositionFrame.slice produced an empty dataset.",
                start=start,
                end=end,
            )

        return PositionFrame(
            data=df.reset_index(drop=True),
            metadata=self.metadata,
            validate_strict=self.validate_strict,
        )

    def validate_alignment_with_fill_frame(
        self,
        fill_frame: FillFrame,
        *,
        require_timestamps_subset: bool = True,
    ) -> None:
        """
        Validate structural alignment with a FillFrame.
        """
        if self.symbol != fill_frame.symbol:
            raise PositionError(
                "PositionFrame symbol differs from FillFrame symbol.",
                position_symbol=self.symbol,
                fill_symbol=fill_frame.symbol,
            )

        if self.timeframe != fill_frame.timeframe:
            raise PositionError(
                "PositionFrame timeframe differs from FillFrame timeframe.",
                position_timeframe=self.timeframe,
                fill_timeframe=fill_frame.timeframe,
            )

        if self.exchange != fill_frame.exchange:
            raise PositionError(
                "PositionFrame exchange differs from FillFrame exchange.",
                position_exchange=self.exchange.value,
                fill_exchange=fill_frame.exchange.value,
            )

        if require_timestamps_subset:
            fill_timestamps = set(fill_frame.data[COL_TIMESTAMP].tolist())
            position_timestamps = set(self.data[COL_TIMESTAMP].tolist())
            missing = sorted(position_timestamps - fill_timestamps)
            if missing:
                raise PositionError(
                    "PositionFrame contains timestamps absent from FillFrame.",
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
            raise PositionError(
                "PositionFrame symbol differs from MarketDataFrame symbol.",
                position_symbol=self.symbol,
                market_symbol=market_data.symbol,
            )

        if self.timeframe != market_data.timeframe:
            raise PositionError(
                "PositionFrame timeframe differs from MarketDataFrame timeframe.",
                position_timeframe=self.timeframe,
                market_timeframe=market_data.timeframe,
            )

        if self.exchange != market_data.exchange:
            raise PositionError(
                "PositionFrame exchange differs from MarketDataFrame exchange.",
                position_exchange=self.exchange.value,
                market_exchange=market_data.exchange.value,
            )

        if require_timestamps_subset:
            market_timestamps = set(market_data.data[COL_TIMESTAMP].tolist())
            position_timestamps = set(self.data[COL_TIMESTAMP].tolist())
            missing = sorted(position_timestamps - market_timestamps)
            if missing:
                raise PositionError(
                    "PositionFrame contains timestamps absent from MarketDataFrame.",
                    missing_timestamp_count=len(missing),
                )

    def to_snapshots(self) -> list[PositionSnapshot]:
        """
        Convert the dataframe into point-in-time PositionSnapshot objects.
        """
        snapshots: list[PositionSnapshot] = []

        for _, row in self.data.iterrows():
            metadata_value = row.get("metadata") if "metadata" in self.data.columns else {}
            if metadata_value is None or (isinstance(metadata_value, float) and pd.isna(metadata_value)):
                metadata_value = {}

            snapshots.append(
                PositionSnapshot(
                    timestamp=row[COL_TIMESTAMP],
                    position_id=str(row[COL_POSITION_ID]),
                    quantity=float(row[COL_POSITION_QUANTITY]),
                    avg_entry_price=(
                        None
                        if COL_POSITION_AVG_ENTRY_PRICE not in self.data.columns or pd.isna(row.get(COL_POSITION_AVG_ENTRY_PRICE))
                        else float(row[COL_POSITION_AVG_ENTRY_PRICE])
                    ),
                    symbol=self.symbol,
                    timeframe=self.timeframe,
                    exchange=self.exchange,
                    mark_price=(
                        None
                        if COL_POSITION_MARK_PRICE not in self.data.columns or pd.isna(row.get(COL_POSITION_MARK_PRICE))
                        else float(row[COL_POSITION_MARK_PRICE])
                    ),
                    realized_pnl=float(row[COL_POSITION_REALIZED_PNL]),
                    unrealized_pnl=(
                        None
                        if COL_POSITION_UNREALIZED_PNL not in self.data.columns or pd.isna(row.get(COL_POSITION_UNREALIZED_PNL))
                        else float(row[COL_POSITION_UNREALIZED_PNL])
                    ),
                    fees_paid=float(row[COL_POSITION_FEES_PAID]),
                    opened_at=(
                        None
                        if COL_POSITION_OPENED_AT not in self.data.columns or pd.isna(row.get(COL_POSITION_OPENED_AT))
                        else row[COL_POSITION_OPENED_AT]
                    ),
                    closed_at=(
                        None
                        if COL_POSITION_CLOSED_AT not in self.data.columns or pd.isna(row.get(COL_POSITION_CLOSED_AT))
                        else row[COL_POSITION_CLOSED_AT]
                    ),
                    last_fill_at=(
                        None
                        if COL_POSITION_LAST_FILL_AT not in self.data.columns or pd.isna(row.get(COL_POSITION_LAST_FILL_AT))
                        else row[COL_POSITION_LAST_FILL_AT]
                    ),
                    last_fill_id=(
                        None
                        if COL_POSITION_LAST_FILL_ID not in self.data.columns or pd.isna(row.get(COL_POSITION_LAST_FILL_ID))
                        else str(row[COL_POSITION_LAST_FILL_ID])
                    ),
                    reason=(
                        None
                        if COL_POSITION_REASON not in self.data.columns or pd.isna(row.get(COL_POSITION_REASON))
                        else str(row[COL_POSITION_REASON])
                    ),
                    tag=(
                        None
                        if COL_POSITION_TAG not in self.data.columns or pd.isna(row.get(COL_POSITION_TAG))
                        else str(row[COL_POSITION_TAG])
                    ),
                    metadata=dict(metadata_value),
                )
            )

        return snapshots

    def net_exposure_units(self) -> float:
        """
        Return the latest signed inventory in asset units.

        If multiple position_ids exist, this returns the sum of the latest
        snapshot for each position_id.
        """
        latest = (
            self.data.sort_values([COL_TIMESTAMP, COL_POSITION_ID], kind="mergesort")
            .groupby(COL_POSITION_ID, as_index=False)
            .tail(1)
        )
        return float(latest[COL_POSITION_QUANTITY].sum())

    def gross_exposure_notional(self) -> float:
        """
        Return gross notional using the latest snapshot of each position_id.
        """
        latest = (
            self.data.sort_values([COL_TIMESTAMP, COL_POSITION_ID], kind="mergesort")
            .groupby(COL_POSITION_ID, as_index=False)
            .tail(1)
        )
        return float(latest[COL_POSITION_NOTIONAL].sum())

    def total_realized_pnl_latest(self) -> float:
        """
        Return total latest realized PnL across position ids.
        """
        latest = (
            self.data.sort_values([COL_TIMESTAMP, COL_POSITION_ID], kind="mergesort")
            .groupby(COL_POSITION_ID, as_index=False)
            .tail(1)
        )
        return float(latest[COL_POSITION_REALIZED_PNL].sum())

    def total_unrealized_pnl_latest(self) -> float:
        """
        Return total latest unrealized PnL across position ids.
        """
        latest = (
            self.data.sort_values([COL_TIMESTAMP, COL_POSITION_ID], kind="mergesort")
            .groupby(COL_POSITION_ID, as_index=False)
            .tail(1)
        )
        return float(latest[COL_POSITION_UNREALIZED_PNL].fillna(0.0).sum())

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
            "position_ids": self.position_ids,
            "net_exposure_units": self.net_exposure_units(),
            "gross_exposure_notional": self.gross_exposure_notional(),
            "total_realized_pnl_latest": self.total_realized_pnl_latest(),
            "total_unrealized_pnl_latest": self.total_unrealized_pnl_latest(),
        }


# ============================================================================
# FILL -> POSITION HELPER
# ============================================================================


def position_snapshot_from_fill(
    fill: Fill,
    *,
    position_id: str,
    previous_snapshot: Optional[PositionSnapshot] = None,
    mark_price: Optional[PriceValue] = None,
    reason: Optional[str] = None,
    tag: Optional[str] = None,
    metadata: Optional[MetadataDict] = None,
) -> PositionSnapshot:
    """
    Build a conservative PositionSnapshot from a Fill and an optional previous snapshot.

    Update convention
    -----------------
    This helper implements a simple average-cost update logic:

    - Buy increases long exposure or reduces short exposure.
    - Sell increases short exposure or reduces long exposure.
    - Realized PnL is recognized only on the quantity that closes prior inventory.
    - Reversals are handled as close + reopen in one step.
    - Fees accumulate in `fees_paid`.

    This helper is intentionally simple and deterministic. More advanced
    portfolio engines can replace it later while keeping the same domain object.
    """
    fill_qty_signed = float(fill.quantity) if fill.side == Side.BUY else -float(fill.quantity)
    fill_price = float(fill.price)
    fill_fee = float(fill.fee or 0.0)

    prev_qty = 0.0 if previous_snapshot is None else float(previous_snapshot.quantity)
    prev_avg = None if previous_snapshot is None else previous_snapshot.avg_entry_price
    prev_realized = 0.0 if previous_snapshot is None else float(previous_snapshot.realized_pnl)
    prev_fees = 0.0 if previous_snapshot is None else float(previous_snapshot.fees_paid)
    prev_opened_at = None if previous_snapshot is None else previous_snapshot.opened_at

    new_qty = prev_qty + fill_qty_signed
    realized_increment = 0.0

    if prev_qty == 0.0:
        new_avg = fill_price
        opened_at = fill.timestamp
        closed_at = None
    elif prev_qty > 0 and fill_qty_signed > 0:
        new_abs = abs(prev_qty) + abs(fill_qty_signed)
        new_avg = ((abs(prev_qty) * float(prev_avg)) + (abs(fill_qty_signed) * fill_price)) / new_abs
        opened_at = prev_opened_at or fill.timestamp
        closed_at = None
    elif prev_qty < 0 and fill_qty_signed < 0:
        new_abs = abs(prev_qty) + abs(fill_qty_signed)
        new_avg = ((abs(prev_qty) * float(prev_avg)) + (abs(fill_qty_signed) * fill_price)) / new_abs
        opened_at = prev_opened_at or fill.timestamp
        closed_at = None
    else:
        closing_qty = min(abs(prev_qty), abs(fill_qty_signed))
        if prev_qty > 0:
            realized_increment = (fill_price - float(prev_avg)) * closing_qty
        else:
            realized_increment = (float(prev_avg) - fill_price) * closing_qty

        if new_qty == 0.0:
            new_avg = None
            opened_at = prev_opened_at
            closed_at = fill.timestamp
        elif prev_qty > 0 and new_qty < 0:
            new_avg = fill_price
            opened_at = fill.timestamp
            closed_at = None
        elif prev_qty < 0 and new_qty > 0:
            new_avg = fill_price
            opened_at = fill.timestamp
            closed_at = None
        else:
            new_avg = prev_avg
            opened_at = prev_opened_at
            closed_at = None

    realized_total = prev_realized + realized_increment
    fees_total = prev_fees + fill_fee

    merged_metadata = {} if previous_snapshot is None else dict(previous_snapshot.metadata)
    merged_metadata.update(fill.metadata)
    if metadata:
        merged_metadata.update(metadata)

    snapshot = PositionSnapshot(
        timestamp=fill.timestamp,
        position_id=position_id,
        quantity=new_qty,
        avg_entry_price=new_avg,
        symbol=fill.symbol,
        timeframe=fill.timeframe,
        exchange=fill.exchange,
        mark_price=None if mark_price is None else float(mark_price),
        realized_pnl=realized_total,
        unrealized_pnl=None,
        fees_paid=fees_total,
        opened_at=opened_at,
        closed_at=closed_at,
        last_fill_at=fill.timestamp,
        last_fill_id=fill.fill_id,
        reason=reason,
        tag=tag,
        metadata=merged_metadata,
    )

    if mark_price is not None:
        return snapshot.with_mark_price(mark_price)

    return snapshot