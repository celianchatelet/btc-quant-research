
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
from btc_quant_institutional.core.enums import (
    AssetClass,
    Exchange,
    OrderStatus,
    OrderType,
    Side,
    TimeInForce,
)
from btc_quant_institutional.core.exceptions import OrderError, SchemaError, ValidationError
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

from btc_quant_institutional.domain.market_data import MarketDataFrame
from btc_quant_institutional.domain.signals import SignalFrame, TradingSignal


# ============================================================================
# CANONICAL ORDER COLUMN NAMES
# ============================================================================

COL_ORDER_ID = "order_id"
COL_SIGNAL_NAME = "signal_name"
COL_ORDER_SIDE = "order_side"
COL_ORDER_TYPE = "order_type"
COL_ORDER_STATUS = "order_status"
COL_ORDER_QUANTITY = "quantity"
COL_ORDER_NOTIONAL = "notional"
COL_ORDER_LIMIT_PRICE = "limit_price"
COL_ORDER_STOP_PRICE = "stop_price"
COL_ORDER_TIME_IN_FORCE = "time_in_force"
COL_ORDER_CREATED_AT = "created_at"
COL_ORDER_SUBMITTED_AT = "submitted_at"
COL_ORDER_EXPIRES_AT = "expires_at"
COL_ORDER_REASON = "reason"
COL_ORDER_TAG = "tag"

ORDER_COLUMNS = (
    COL_TIMESTAMP,
    COL_ORDER_ID,
    COL_ORDER_SIDE,
    COL_ORDER_TYPE,
    COL_ORDER_STATUS,
    COL_ORDER_QUANTITY,
    COL_ORDER_NOTIONAL,
    COL_ORDER_LIMIT_PRICE,
    COL_ORDER_STOP_PRICE,
    COL_ORDER_TIME_IN_FORCE,
    COL_SYMBOL,
    COL_TIMEFRAME,
    COL_EXCHANGE,
)

ORDER_OPTIONAL_COLUMNS = (
    COL_SIGNAL_NAME,
    COL_ORDER_CREATED_AT,
    COL_ORDER_SUBMITTED_AT,
    COL_ORDER_EXPIRES_AT,
    COL_ORDER_REASON,
    COL_ORDER_TAG,
)


# ============================================================================
# METADATA
# ============================================================================


@dataclass(frozen=True)
class OrderSetMetadata:
    """
    Metadata describing an order dataset.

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
        Optional module / policy / pipeline that produced the orders.
    order_set_version :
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
    order_set_version: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.symbol or not str(self.symbol).strip():
            raise ValidationError("OrderSetMetadata.symbol must be non-empty.")

        if not self.asset or not str(self.asset).strip():
            raise ValidationError("OrderSetMetadata.asset must be non-empty.")

        if not self.quote_currency or not str(self.quote_currency).strip():
            raise ValidationError("OrderSetMetadata.quote_currency must be non-empty.")

        timeframe_value = str(self.timeframe).strip().lower()
        if not timeframe_value:
            raise ValidationError("OrderSetMetadata.timeframe must be non-empty.")
        object.__setattr__(self, "timeframe", timeframe_value)

        if not isinstance(self.exchange, Exchange):
            object.__setattr__(self, "exchange", Exchange(str(self.exchange).lower()))

        if not isinstance(self.asset_class, AssetClass):
            object.__setattr__(self, "asset_class", AssetClass(str(self.asset_class).lower()))

        if not self.timezone or not str(self.timezone).strip():
            raise ValidationError("OrderSetMetadata.timezone must be non-empty.")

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
                    "order_set_version": self.order_set_version,
                }
            ),
            "metadata": dict(self.metadata),
        }


# ============================================================================
# POINT-IN-TIME ORDER OBJECT
# ============================================================================


@dataclass(frozen=True)
class Order:
    """
    Immutable point-in-time trading order.

    Parameters
    ----------
    timestamp :
        Decision timestamp associated with the order.
    order_id :
        Unique order identifier within the run / dataset.
    side :
        Buy or sell direction.
    order_type :
        Market / limit / stop / stop-limit style.
    quantity :
        Order quantity in asset units. Must be strictly positive.
    symbol :
        Instrument symbol.
    timeframe :
        Dataset frequency.
    exchange :
        Exchange / venue.
    status :
        Current order lifecycle status.
    notional :
        Optional quoted notional value.
    limit_price :
        Optional limit price, required for limit and stop-limit orders.
    stop_price :
        Optional trigger price, required for stop and stop-limit orders.
    time_in_force :
        Time-in-force instruction.
    signal_name :
        Optional upstream signal identifier.
    created_at :
        Optional order object creation timestamp.
    submitted_at :
        Optional broker submission timestamp.
    expires_at :
        Optional expiration timestamp.
    reason :
        Optional human-readable reason.
    tag :
        Optional strategy or routing tag.
    metadata :
        Extensible provenance / contextual metadata.
    """

    timestamp: TimestampLike
    order_id: str
    side: Side
    order_type: OrderType
    quantity: QuantityValue
    symbol: str = DEFAULT_SYMBOL
    timeframe: str = DEFAULT_TIMEFRAME.lower()
    exchange: Exchange = Exchange(DEFAULT_EXCHANGE)
    status: OrderStatus = OrderStatus.CREATED
    notional: Optional[NotionalValue] = None
    limit_price: Optional[PriceValue] = None
    stop_price: Optional[PriceValue] = None
    time_in_force: TimeInForce = TimeInForce.GTC
    signal_name: Optional[str] = None
    created_at: Optional[TimestampLike] = None
    submitted_at: Optional[TimestampLike] = None
    expires_at: Optional[TimestampLike] = None
    reason: Optional[str] = None
    tag: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", to_timestamp(self.timestamp, utc=True))

        order_id_value = str(self.order_id).strip()
        if not order_id_value:
            raise OrderError("Order.order_id must be a non-empty string.")
        object.__setattr__(self, "order_id", order_id_value)

        if not isinstance(self.side, Side):
            object.__setattr__(self, "side", Side(str(self.side).lower()))

        if not isinstance(self.order_type, OrderType):
            object.__setattr__(self, "order_type", OrderType(str(self.order_type).lower()))

        if not isinstance(self.status, OrderStatus):
            object.__setattr__(self, "status", OrderStatus(str(self.status).lower()))

        if not isinstance(self.time_in_force, TimeInForce):
            object.__setattr__(
                self,
                "time_in_force",
                TimeInForce(str(self.time_in_force).lower()),
            )

        if not isinstance(self.exchange, Exchange):
            object.__setattr__(self, "exchange", Exchange(str(self.exchange).lower()))

        timeframe_value = str(self.timeframe).strip().lower()
        if not timeframe_value:
            raise OrderError("Order.timeframe must be non-empty.")
        object.__setattr__(self, "timeframe", timeframe_value)

        if not self.symbol or not str(self.symbol).strip():
            raise OrderError("Order.symbol must be non-empty.")

        quantity_value = float(self.quantity)
        if pd.isna(quantity_value) or quantity_value <= 0:
            raise OrderError(
                "Order.quantity must be strictly positive.",
                quantity=self.quantity,
            )
        object.__setattr__(self, "quantity", quantity_value)

        if self.notional is not None:
            notional_value = float(self.notional)
            if pd.isna(notional_value) or notional_value <= 0:
                raise OrderError(
                    "Order.notional must be strictly positive when provided.",
                    notional=self.notional,
                )
            object.__setattr__(self, "notional", notional_value)

        if self.limit_price is not None:
            limit_price_value = float(self.limit_price)
            if pd.isna(limit_price_value) or limit_price_value <= 0:
                raise OrderError(
                    "Order.limit_price must be strictly positive when provided.",
                    limit_price=self.limit_price,
                )
            object.__setattr__(self, "limit_price", limit_price_value)

        if self.stop_price is not None:
            stop_price_value = float(self.stop_price)
            if pd.isna(stop_price_value) or stop_price_value <= 0:
                raise OrderError(
                    "Order.stop_price must be strictly positive when provided.",
                    stop_price=self.stop_price,
                )
            object.__setattr__(self, "stop_price", stop_price_value)

        if self.created_at is not None:
            object.__setattr__(self, "created_at", to_timestamp(self.created_at, utc=True))

        if self.submitted_at is not None:
            object.__setattr__(self, "submitted_at", to_timestamp(self.submitted_at, utc=True))

        if self.expires_at is not None:
            object.__setattr__(self, "expires_at", to_timestamp(self.expires_at, utc=True))

        if self.created_at is not None and self.created_at < self.timestamp:
            raise OrderError(
                "Order.created_at cannot be earlier than the order decision timestamp.",
                timestamp=self.timestamp,
                created_at=self.created_at,
            )

        if (
            self.submitted_at is not None
            and self.created_at is not None
            and self.submitted_at < self.created_at
        ):
            raise OrderError(
                "Order.submitted_at cannot be earlier than created_at.",
                created_at=self.created_at,
                submitted_at=self.submitted_at,
            )

        if self.expires_at is not None:
            reference_time = self.submitted_at or self.created_at or self.timestamp
            if self.expires_at < reference_time:
                raise OrderError(
                    "Order.expires_at cannot be earlier than the reference lifecycle timestamp.",
                    expires_at=self.expires_at,
                    reference_time=reference_time,
                )

        if self.order_type == OrderType.MARKET:
            if self.limit_price is not None or self.stop_price is not None:
                raise OrderError(
                    "Market orders must not define limit_price or stop_price.",
                    order_type=self.order_type.value,
                    limit_price=self.limit_price,
                    stop_price=self.stop_price,
                )

        if self.order_type == OrderType.LIMIT and self.limit_price is None:
            raise OrderError(
                "Limit orders require limit_price.",
                order_type=self.order_type.value,
            )

        if self.order_type == OrderType.STOP and self.stop_price is None:
            raise OrderError(
                "Stop orders require stop_price.",
                order_type=self.order_type.value,
            )

        if self.order_type == OrderType.STOP_LIMIT:
            if self.stop_price is None or self.limit_price is None:
                raise OrderError(
                    "Stop-limit orders require both stop_price and limit_price.",
                    order_type=self.order_type.value,
                    limit_price=self.limit_price,
                    stop_price=self.stop_price,
                )

    @property
    def is_active(self) -> bool:
        """
        Return True if the order is still live / actionable.
        """
        return self.status in {
            OrderStatus.CREATED,
            OrderStatus.SUBMITTED,
            OrderStatus.PARTIALLY_FILLED,
        }

    @property
    def is_terminal(self) -> bool:
        """
        Return True if the order reached a terminal lifecycle state.
        """
        return self.status in {
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
            OrderStatus.EXPIRED,
        }

    def with_status(
        self,
        status: OrderStatus | str,
        *,
        submitted_at: Optional[TimestampLike] = None,
        metadata_update: Optional[MetadataDict] = None,
    ) -> "Order":
        """
        Return a copy of the order with an updated status.

        This keeps the object immutable while supporting lifecycle transitions.
        """
        next_status = status if isinstance(status, OrderStatus) else OrderStatus(str(status).lower())
        merged_metadata = dict(self.metadata)
        if metadata_update:
            merged_metadata.update(metadata_update)

        return Order(
            timestamp=self.timestamp,
            order_id=self.order_id,
            side=self.side,
            order_type=self.order_type,
            quantity=self.quantity,
            symbol=self.symbol,
            timeframe=self.timeframe,
            exchange=self.exchange,
            status=next_status,
            notional=self.notional,
            limit_price=self.limit_price,
            stop_price=self.stop_price,
            time_in_force=self.time_in_force,
            signal_name=self.signal_name,
            created_at=self.created_at,
            submitted_at=submitted_at if submitted_at is not None else self.submitted_at,
            expires_at=self.expires_at,
            reason=self.reason,
            tag=self.tag,
            metadata=merged_metadata,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical row representation."""
        return {
            COL_TIMESTAMP: self.timestamp,
            COL_ORDER_ID: self.order_id,
            COL_ORDER_SIDE: self.side.value,
            COL_ORDER_TYPE: self.order_type.value,
            COL_ORDER_STATUS: self.status.value,
            COL_ORDER_QUANTITY: self.quantity,
            COL_ORDER_NOTIONAL: self.notional,
            COL_ORDER_LIMIT_PRICE: self.limit_price,
            COL_ORDER_STOP_PRICE: self.stop_price,
            COL_ORDER_TIME_IN_FORCE: self.time_in_force.value,
            COL_SIGNAL_NAME: self.signal_name,
            COL_ORDER_CREATED_AT: self.created_at,
            COL_ORDER_SUBMITTED_AT: self.submitted_at,
            COL_ORDER_EXPIRES_AT: self.expires_at,
            COL_ORDER_REASON: self.reason,
            COL_ORDER_TAG: self.tag,
            COL_SYMBOL: self.symbol,
            COL_TIMEFRAME: self.timeframe,
            COL_EXCHANGE: self.exchange.value,
            "metadata": dict(self.metadata),
        }


# ============================================================================
# ORDER DATASET
# ============================================================================


@dataclass(frozen=True)
class OrderFrame:
    """
    Canonical order dataset domain object.

    Structure
    ---------
    Required columns:
    - timestamp
    - order_id
    - order_side
    - order_type
    - order_status
    - quantity
    - time_in_force
    - symbol
    - timeframe
    - exchange

    Optional columns:
    - signal_name
    - notional
    - limit_price
    - stop_price
    - created_at
    - submitted_at
    - expires_at
    - reason
    - tag

    Notes
    -----
    - timestamps are normalized and sorted
    - order identifiers must be unique
    - lifecycle timestamps are validated
    - market / limit / stop constraints are checked row by row
    """

    data: pd.DataFrame
    metadata: OrderSetMetadata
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
        metadata: OrderSetMetadata,
        validate_strict: bool,
    ) -> pd.DataFrame:
        if not isinstance(data, pd.DataFrame):
            raise ValidationError("OrderFrame.data must be a pandas DataFrame.")

        df = safe_copy_df(data)
        if df is None or df.empty:
            raise ValidationError("OrderFrame.data must not be empty.")

        if COL_TIMESTAMP not in df.columns and df.index.name == COL_TIMESTAMP:
            df = df.reset_index()

        required_columns = {
            COL_TIMESTAMP,
            COL_ORDER_ID,
            COL_ORDER_SIDE,
            COL_ORDER_TYPE,
            COL_ORDER_STATUS,
            COL_ORDER_QUANTITY,
            COL_ORDER_TIME_IN_FORCE,
        }
        missing_columns = sorted(required_columns - set(df.columns))
        if missing_columns:
            raise SchemaError(
                "OrderFrame.data is missing required columns.",
                missing_columns=missing_columns,
            )

        df = df.copy()

        df[COL_TIMESTAMP] = pd.to_datetime(df[COL_TIMESTAMP], utc=True, errors="coerce")
        if df[COL_TIMESTAMP].isna().any():
            raise SchemaError(
                "OrderFrame contains invalid timestamps.",
                invalid_timestamp_count=int(df[COL_TIMESTAMP].isna().sum()),
            )

        df[COL_ORDER_ID] = df[COL_ORDER_ID].astype("string").str.strip()
        if df[COL_ORDER_ID].isna().any() or (df[COL_ORDER_ID] == "").any():
            raise SchemaError("OrderFrame contains empty order_id values.")

        if df[COL_ORDER_ID].duplicated().any():
            raise SchemaError(
                "OrderFrame contains duplicate order_id values.",
                duplicate_order_id_count=int(df[COL_ORDER_ID].duplicated().sum()),
            )

        enum_columns = {
            COL_ORDER_SIDE: Side,
            COL_ORDER_TYPE: OrderType,
            COL_ORDER_STATUS: OrderStatus,
            COL_ORDER_TIME_IN_FORCE: TimeInForce,
        }
        for column, enum_cls in enum_columns.items():
            df[column] = df[column].astype("string").str.strip().str.lower()
            invalid_mask = ~df[column].isin(enum_cls.values())
            if invalid_mask.any():
                raise SchemaError(
                    f"OrderFrame contains invalid values for '{column}'.",
                    invalid_values=sorted(df.loc[invalid_mask, column].dropna().unique().tolist()),
                )

        numeric_columns = [
            COL_ORDER_QUANTITY,
            COL_ORDER_NOTIONAL,
            COL_ORDER_LIMIT_PRICE,
            COL_ORDER_STOP_PRICE,
        ]
        for column in numeric_columns:
            if column in df.columns:
                df[column] = pd.to_numeric(df[column], errors="coerce")

        if (df[COL_ORDER_QUANTITY].isna() | (df[COL_ORDER_QUANTITY] <= 0)).any():
            raise SchemaError(
                "OrderFrame contains invalid quantity values.",
                invalid_count=int((df[COL_ORDER_QUANTITY].isna() | (df[COL_ORDER_QUANTITY] <= 0)).sum()),
            )

        for optional_positive_column in (
            COL_ORDER_NOTIONAL,
            COL_ORDER_LIMIT_PRICE,
            COL_ORDER_STOP_PRICE,
        ):
            if optional_positive_column in df.columns:
                invalid_mask = df[optional_positive_column].notna() & (df[optional_positive_column] <= 0)
                if invalid_mask.any():
                    raise SchemaError(
                        f"OrderFrame contains non-positive values in '{optional_positive_column}'.",
                        invalid_count=int(invalid_mask.sum()),
                    )

        for time_col in (COL_ORDER_CREATED_AT, COL_ORDER_SUBMITTED_AT, COL_ORDER_EXPIRES_AT):
            if time_col in df.columns:
                df[time_col] = pd.to_datetime(df[time_col], utc=True, errors="coerce")
                invalid_mask = df[time_col].isna() & data[time_col].notna()
                if invalid_mask.any():
                    raise SchemaError(
                        f"OrderFrame contains invalid timestamps in '{time_col}'.",
                        invalid_count=int(invalid_mask.sum()),
                    )

        # Validate order-type-specific price constraints.
        market_mask = df[COL_ORDER_TYPE] == OrderType.MARKET.value
        if market_mask.any():
            has_limit_for_market = COL_ORDER_LIMIT_PRICE in df.columns and df.loc[market_mask, COL_ORDER_LIMIT_PRICE].notna().any()
            has_stop_for_market = COL_ORDER_STOP_PRICE in df.columns and df.loc[market_mask, COL_ORDER_STOP_PRICE].notna().any()
            if has_limit_for_market or has_stop_for_market:
                raise SchemaError(
                    "Market orders must not define limit_price or stop_price.",
                    invalid_count=int(
                        (
                            ((df[COL_ORDER_LIMIT_PRICE].notna()) if COL_ORDER_LIMIT_PRICE in df.columns else False)
                            | ((df[COL_ORDER_STOP_PRICE].notna()) if COL_ORDER_STOP_PRICE in df.columns else False)
                        )[market_mask].sum()
                    ),
                )

        limit_mask = df[COL_ORDER_TYPE] == OrderType.LIMIT.value
        if limit_mask.any():
            if COL_ORDER_LIMIT_PRICE not in df.columns or df.loc[limit_mask, COL_ORDER_LIMIT_PRICE].isna().any():
                raise SchemaError("Limit orders require limit_price.")

        stop_mask = df[COL_ORDER_TYPE] == OrderType.STOP.value
        if stop_mask.any():
            if COL_ORDER_STOP_PRICE not in df.columns or df.loc[stop_mask, COL_ORDER_STOP_PRICE].isna().any():
                raise SchemaError("Stop orders require stop_price.")

        stop_limit_mask = df[COL_ORDER_TYPE] == OrderType.STOP_LIMIT.value
        if stop_limit_mask.any():
            if (
                COL_ORDER_LIMIT_PRICE not in df.columns
                or COL_ORDER_STOP_PRICE not in df.columns
                or df.loc[stop_limit_mask, COL_ORDER_LIMIT_PRICE].isna().any()
                or df.loc[stop_limit_mask, COL_ORDER_STOP_PRICE].isna().any()
            ):
                raise SchemaError("Stop-limit orders require both limit_price and stop_price.")

        if COL_ORDER_CREATED_AT in df.columns:
            invalid_mask = df[COL_ORDER_CREATED_AT].notna() & (df[COL_ORDER_CREATED_AT] < df[COL_TIMESTAMP])
            if invalid_mask.any():
                raise SchemaError(
                    "OrderFrame contains created_at earlier than order timestamp.",
                    invalid_count=int(invalid_mask.sum()),
                )

        if COL_ORDER_SUBMITTED_AT in df.columns and COL_ORDER_CREATED_AT in df.columns:
            invalid_mask = (
                df[COL_ORDER_SUBMITTED_AT].notna()
                & df[COL_ORDER_CREATED_AT].notna()
                & (df[COL_ORDER_SUBMITTED_AT] < df[COL_ORDER_CREATED_AT])
            )
            if invalid_mask.any():
                raise SchemaError(
                    "OrderFrame contains submitted_at earlier than created_at.",
                    invalid_count=int(invalid_mask.sum()),
                )

        if COL_ORDER_EXPIRES_AT in df.columns:
            reference_series = (
                df[COL_ORDER_SUBMITTED_AT]
                if COL_ORDER_SUBMITTED_AT in df.columns
                else df[COL_ORDER_CREATED_AT]
                if COL_ORDER_CREATED_AT in df.columns
                else df[COL_TIMESTAMP]
            )
            invalid_mask = df[COL_ORDER_EXPIRES_AT].notna() & (df[COL_ORDER_EXPIRES_AT] < reference_series)
            if invalid_mask.any():
                raise SchemaError(
                    "OrderFrame contains expires_at earlier than its lifecycle reference time.",
                    invalid_count=int(invalid_mask.sum()),
                )

        # Add or normalize metadata columns.
        if COL_SYMBOL in df.columns:
            seen_symbols = df[COL_SYMBOL].dropna().astype(str).str.strip().unique().tolist()
            if validate_strict and seen_symbols and seen_symbols != [metadata.symbol]:
                raise SchemaError(
                    "OrderFrame symbol column is inconsistent with metadata.",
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
                    "OrderFrame timeframe column is inconsistent with metadata.",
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
                    "OrderFrame exchange column is inconsistent with metadata.",
                    dataframe_exchanges=seen_exchanges,
                    metadata_exchange=exchange_value,
                )
            df[COL_EXCHANGE] = exchange_value
        else:
            df[COL_EXCHANGE] = exchange_value

        df = df.sort_values([COL_TIMESTAMP, COL_ORDER_ID], kind="mergesort").reset_index(drop=True)
        df = ensure_monotonic_increasing_index(df.set_index(COL_TIMESTAMP)).reset_index()

        ordered_existing_columns = [
            col
            for col in (
                *ORDER_COLUMNS,
                *ORDER_OPTIONAL_COLUMNS,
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
        order_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
    ) -> "OrderFrame":
        """
        Build a validated OrderFrame from a pandas DataFrame.
        """
        metadata_obj = OrderSetMetadata(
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
            order_set_version=order_set_version,
            metadata=metadata or {},
        )
        return cls(data=data, metadata=metadata_obj, validate_strict=validate_strict)

    @classmethod
    def from_orders(
        cls,
        orders: Iterable[Order],
        *,
        asset: str = DEFAULT_ASSET,
        quote_currency: str = DEFAULT_QUOTE_CURRENCY,
        timezone: str = DEFAULT_TIMEZONE,
        dataset_name: Optional[str] = None,
        source: Optional[str] = None,
        generated_by: Optional[str] = None,
        order_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
    ) -> "OrderFrame":
        """
        Build a validated OrderFrame from an iterable of Order objects.
        """
        orders_list = list(orders)
        if not orders_list:
            raise ValidationError("Cannot build OrderFrame from an empty order collection.")

        first_order = orders_list[0]
        for order in orders_list[1:]:
            if order.symbol != first_order.symbol:
                raise ValidationError(
                    "All orders must share the same symbol.",
                    first_symbol=first_order.symbol,
                    found_symbol=order.symbol,
                )
            if order.timeframe != first_order.timeframe:
                raise ValidationError(
                    "All orders must share the same timeframe.",
                    first_timeframe=first_order.timeframe,
                    found_timeframe=order.timeframe,
                )
            if order.exchange != first_order.exchange:
                raise ValidationError(
                    "All orders must share the same exchange.",
                    first_exchange=first_order.exchange.value,
                    found_exchange=order.exchange.value,
                )

        df = pd.DataFrame([order.to_dict() for order in orders_list])

        return cls.from_dataframe(
            df,
            symbol=first_order.symbol,
            asset=asset,
            quote_currency=quote_currency,
            timeframe=first_order.timeframe,
            exchange=first_order.exchange,
            asset_class=AssetClass.CRYPTO,
            timezone=timezone,
            dataset_name=dataset_name,
            source=source,
            generated_by=generated_by,
            order_set_version=order_set_version,
            metadata=metadata,
            validate_strict=validate_strict,
        )

    @classmethod
    def from_signal_frame(
        cls,
        signal_frame: SignalFrame,
        data: pd.DataFrame,
        *,
        generated_by: Optional[str] = None,
        order_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
        require_timestamps_subset: bool = True,
    ) -> "OrderFrame":
        """
        Build an OrderFrame aligned to an existing SignalFrame.

        Orders do not need to be one-for-one with signals, so the check is a
        timestamp subset check rather than exact equality.
        """
        instance = cls.from_dataframe(
            data=data,
            symbol=signal_frame.metadata.symbol,
            asset=signal_frame.metadata.asset,
            quote_currency=signal_frame.metadata.quote_currency,
            timeframe=signal_frame.metadata.timeframe,
            exchange=signal_frame.metadata.exchange,
            asset_class=signal_frame.metadata.asset_class,
            timezone=signal_frame.metadata.timezone,
            dataset_name=signal_frame.metadata.dataset_name,
            source=signal_frame.metadata.source,
            generated_by=generated_by,
            order_set_version=order_set_version,
            metadata=metadata,
            validate_strict=validate_strict,
        )

        if require_timestamps_subset:
            signal_timestamps = set(signal_frame.data[COL_TIMESTAMP].tolist())
            order_timestamps = set(instance.data[COL_TIMESTAMP].tolist())
            missing = sorted(order_timestamps - signal_timestamps)
            if missing:
                raise OrderError(
                    "OrderFrame contains timestamps absent from the source SignalFrame.",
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
    def order_ids(self) -> list[str]:
        return self.data[COL_ORDER_ID].astype(str).tolist()

    @property
    def start_timestamp(self) -> pd.Timestamp:
        return self.data[COL_TIMESTAMP].iloc[0]

    @property
    def end_timestamp(self) -> pd.Timestamp:
        return self.data[COL_TIMESTAMP].iloc[-1]

    def to_dataframe(self, *, copy: bool = True, set_index: bool = False) -> pd.DataFrame:
        """
        Export the canonical order dataframe.
        """
        df = self.data.copy(deep=True) if copy else self.data
        if set_index:
            return df.set_index(COL_TIMESTAMP)
        return df

    def get_active_orders(self) -> pd.DataFrame:
        """
        Return all currently active orders.
        """
        active_statuses = {
            OrderStatus.CREATED.value,
            OrderStatus.SUBMITTED.value,
            OrderStatus.PARTIALLY_FILLED.value,
        }
        return self.data.loc[self.data[COL_ORDER_STATUS].isin(active_statuses)].copy()

    def get_terminal_orders(self) -> pd.DataFrame:
        """
        Return all terminal-state orders.
        """
        terminal_statuses = {
            OrderStatus.FILLED.value,
            OrderStatus.CANCELLED.value,
            OrderStatus.REJECTED.value,
            OrderStatus.EXPIRED.value,
        }
        return self.data.loc[self.data[COL_ORDER_STATUS].isin(terminal_statuses)].copy()

    def slice(
        self,
        start: Optional[TimestampLike] = None,
        end: Optional[TimestampLike] = None,
    ) -> "OrderFrame":
        """
        Return a time-sliced OrderFrame preserving metadata.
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
                "OrderFrame.slice produced an empty dataset.",
                start=start,
                end=end,
            )

        return OrderFrame(
            data=df.reset_index(drop=True),
            metadata=self.metadata,
            validate_strict=self.validate_strict,
        )

    def validate_alignment_with_signal_frame(
        self,
        signal_frame: SignalFrame,
        *,
        require_timestamps_subset: bool = True,
    ) -> None:
        """
        Validate structural alignment with a SignalFrame.
        """
        if self.symbol != signal_frame.symbol:
            raise OrderError(
                "OrderFrame symbol differs from SignalFrame symbol.",
                order_symbol=self.symbol,
                signal_symbol=signal_frame.symbol,
            )

        if self.timeframe != signal_frame.timeframe:
            raise OrderError(
                "OrderFrame timeframe differs from SignalFrame timeframe.",
                order_timeframe=self.timeframe,
                signal_timeframe=signal_frame.timeframe,
            )

        if self.exchange != signal_frame.exchange:
            raise OrderError(
                "OrderFrame exchange differs from SignalFrame exchange.",
                order_exchange=self.exchange.value,
                signal_exchange=signal_frame.exchange.value,
            )

        if require_timestamps_subset:
            signal_timestamps = set(signal_frame.data[COL_TIMESTAMP].tolist())
            order_timestamps = set(self.data[COL_TIMESTAMP].tolist())
            missing = sorted(order_timestamps - signal_timestamps)
            if missing:
                raise OrderError(
                    "OrderFrame contains timestamps absent from SignalFrame.",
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

        This is weaker than exact alignment because not every bar must generate
        an order.
        """
        if self.symbol != market_data.symbol:
            raise OrderError(
                "OrderFrame symbol differs from MarketDataFrame symbol.",
                order_symbol=self.symbol,
                market_symbol=market_data.symbol,
            )

        if self.timeframe != market_data.timeframe:
            raise OrderError(
                "OrderFrame timeframe differs from MarketDataFrame timeframe.",
                order_timeframe=self.timeframe,
                market_timeframe=market_data.timeframe,
            )

        if self.exchange != market_data.exchange:
            raise OrderError(
                "OrderFrame exchange differs from MarketDataFrame exchange.",
                order_exchange=self.exchange.value,
                market_exchange=market_data.exchange.value,
            )

        if require_timestamps_subset:
            market_timestamps = set(market_data.data[COL_TIMESTAMP].tolist())
            order_timestamps = set(self.data[COL_TIMESTAMP].tolist())
            missing = sorted(order_timestamps - market_timestamps)
            if missing:
                raise OrderError(
                    "OrderFrame contains timestamps absent from MarketDataFrame.",
                    missing_timestamp_count=len(missing),
                )

    def to_orders(self) -> list[Order]:
        """
        Convert the dataframe into point-in-time Order objects.
        """
        orders: list[Order] = []

        for _, row in self.data.iterrows():
            orders.append(
                Order(
                    timestamp=row[COL_TIMESTAMP],
                    order_id=str(row[COL_ORDER_ID]),
                    side=Side(str(row[COL_ORDER_SIDE]).lower()),
                    order_type=OrderType(str(row[COL_ORDER_TYPE]).lower()),
                    quantity=float(row[COL_ORDER_QUANTITY]),
                    symbol=self.symbol,
                    timeframe=self.timeframe,
                    exchange=self.exchange,
                    status=OrderStatus(str(row[COL_ORDER_STATUS]).lower()),
                    notional=(
                        None
                        if COL_ORDER_NOTIONAL not in self.data.columns or pd.isna(row.get(COL_ORDER_NOTIONAL))
                        else float(row[COL_ORDER_NOTIONAL])
                    ),
                    limit_price=(
                        None
                        if COL_ORDER_LIMIT_PRICE not in self.data.columns or pd.isna(row.get(COL_ORDER_LIMIT_PRICE))
                        else float(row[COL_ORDER_LIMIT_PRICE])
                    ),
                    stop_price=(
                        None
                        if COL_ORDER_STOP_PRICE not in self.data.columns or pd.isna(row.get(COL_ORDER_STOP_PRICE))
                        else float(row[COL_ORDER_STOP_PRICE])
                    ),
                    time_in_force=TimeInForce(str(row[COL_ORDER_TIME_IN_FORCE]).lower()),
                    signal_name=(
                        None
                        if COL_SIGNAL_NAME not in self.data.columns or pd.isna(row.get(COL_SIGNAL_NAME))
                        else str(row[COL_SIGNAL_NAME])
                    ),
                    created_at=(
                        None
                        if COL_ORDER_CREATED_AT not in self.data.columns or pd.isna(row.get(COL_ORDER_CREATED_AT))
                        else row[COL_ORDER_CREATED_AT]
                    ),
                    submitted_at=(
                        None
                        if COL_ORDER_SUBMITTED_AT not in self.data.columns or pd.isna(row.get(COL_ORDER_SUBMITTED_AT))
                        else row[COL_ORDER_SUBMITTED_AT]
                    ),
                    expires_at=(
                        None
                        if COL_ORDER_EXPIRES_AT not in self.data.columns or pd.isna(row.get(COL_ORDER_EXPIRES_AT))
                        else row[COL_ORDER_EXPIRES_AT]
                    ),
                    reason=(
                        None
                        if COL_ORDER_REASON not in self.data.columns or pd.isna(row.get(COL_ORDER_REASON))
                        else str(row[COL_ORDER_REASON])
                    ),
                    tag=(
                        None
                        if COL_ORDER_TAG not in self.data.columns or pd.isna(row.get(COL_ORDER_TAG))
                        else str(row[COL_ORDER_TAG])
                    ),
                    metadata=(
                        {}
                        if "metadata" not in self.data.columns or row.get("metadata") is None or (isinstance(row.get("metadata"), float) and pd.isna(row.get("metadata")))
                        else dict(row["metadata"])
                    ),
                )
            )

        return orders

    def null_report(self) -> dict[str, int]:
        """
        Return per-column null counts.
        """
        return {column: int(self.data[column].isna().sum()) for column in self.data.columns}

    def status_distribution(self, *, normalize: bool = True) -> dict[str, float]:
        """
        Return the order status distribution.
        """
        series = self.data[COL_ORDER_STATUS].dropna()
        if series.empty:
            return {}
        return series.value_counts(normalize=normalize).to_dict()

    def side_distribution(self, *, normalize: bool = True) -> dict[str, float]:
        """
        Return the order side distribution.
        """
        series = self.data[COL_ORDER_SIDE].dropna()
        if series.empty:
            return {}
        return series.value_counts(normalize=normalize).to_dict()

    def to_dict(self) -> dict[str, Any]:
        """
        Compact domain representation for logging / reporting.
        """
        return {
            "metadata": self.metadata.to_dict(),
            "n_rows": self.n_rows,
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
            "order_ids": self.order_ids,
            "status_distribution": self.status_distribution(normalize=True),
        }


# ============================================================================
# SIGNAL -> ORDER HELPER
# ============================================================================


def order_from_trading_signal(
    signal: TradingSignal,
    *,
    order_id: str,
    quantity: QuantityValue,
    order_type: OrderType | str = OrderType.MARKET,
    status: OrderStatus | str = OrderStatus.CREATED,
    time_in_force: TimeInForce | str = TimeInForce.GTC,
    limit_price: Optional[PriceValue] = None,
    stop_price: Optional[PriceValue] = None,
    notional: Optional[NotionalValue] = None,
    created_at: Optional[TimestampLike] = None,
    submitted_at: Optional[TimestampLike] = None,
    expires_at: Optional[TimestampLike] = None,
    reason: Optional[str] = None,
    tag: Optional[str] = None,
    metadata: Optional[MetadataDict] = None,
) -> Order:
    """
    Build a canonical Order from a TradingSignal.

    Mapping convention
    ------------------
    - long signal  -> buy order
    - short signal -> sell order
    - flat signal  -> invalid at this layer because a flat signal usually means
      no order, or a portfolio-specific reduce/close instruction

    Notes
    -----
    This helper intentionally stays conservative: it does not invent sizing,
    prices, or portfolio context.
    """
    signal_side_value = getattr(signal.side, "value", str(signal.side)).lower()

    if signal_side_value == "long":
        order_side = Side.BUY
    elif signal_side_value == "short":
        order_side = Side.SELL
    else:
        raise OrderError(
            "Cannot create an executable order from a flat signal.",
            signal_name=signal.name,
            signal_side=signal_side_value,
        )

    merged_metadata = dict(signal.metadata)
    if metadata:
        merged_metadata.update(metadata)

    return Order(
        timestamp=signal.timestamp,
        order_id=order_id,
        side=order_side,
        order_type=order_type if isinstance(order_type, OrderType) else OrderType(str(order_type).lower()),
        quantity=quantity,
        symbol=signal.symbol,
        timeframe=signal.timeframe,
        exchange=signal.exchange,
        status=status if isinstance(status, OrderStatus) else OrderStatus(str(status).lower()),
        notional=notional,
        limit_price=limit_price,
        stop_price=stop_price,
        time_in_force=(
            time_in_force
            if isinstance(time_in_force, TimeInForce)
            else TimeInForce(str(time_in_force).lower())
        ),
        signal_name=signal.name,
        created_at=created_at,
        submitted_at=submitted_at,
        expires_at=expires_at,
        reason=reason,
        tag=tag,
        metadata=merged_metadata,
    )