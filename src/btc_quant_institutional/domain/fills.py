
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
from btc_quant_institutional.core.enums import AssetClass, Exchange, FillType, LiquiditySide, Side
from btc_quant_institutional.core.exceptions import FillError, SchemaError, ValidationError
from btc_quant_institutional.core.types import (
    FeeValue,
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
from btc_quant_institutional.domain.orders import (
    COL_ORDER_CREATED_AT,
    COL_ORDER_ID,
    COL_ORDER_REASON,
    COL_ORDER_SIDE,
    COL_ORDER_STATUS,
    Order,
    OrderFrame,
)


# ============================================================================
# CANONICAL FILL COLUMN NAMES
# ============================================================================

COL_FILL_ID = "fill_id"
COL_FILL_TYPE = "fill_type"
COL_FILL_SIDE = "fill_side"
COL_FILL_PRICE = "fill_price"
COL_FILL_QUANTITY = "fill_quantity"
COL_FILL_NOTIONAL = "fill_notional"
COL_FILL_FEE = "fill_fee"
COL_FILL_FEE_CURRENCY = "fill_fee_currency"
COL_FILL_SLIPPAGE_BPS = "fill_slippage_bps"
COL_FILL_SPREAD_BPS = "fill_spread_bps"
COL_FILL_LATENCY_MS = "fill_latency_ms"
COL_FILL_LIQUIDITY_SIDE = "liquidity_side"
COL_FILL_REMAINING_QUANTITY = "remaining_quantity"
COL_FILL_IS_PARTIAL = "is_partial"
COL_FILL_REFERENCE_PRICE = "reference_price"
COL_FILL_REASON = "fill_reason"

FILL_COLUMNS = (
    COL_TIMESTAMP,
    COL_FILL_ID,
    COL_ORDER_ID,
    COL_FILL_SIDE,
    COL_FILL_TYPE,
    COL_FILL_PRICE,
    COL_FILL_QUANTITY,
    COL_FILL_NOTIONAL,
    COL_FILL_FEE,
    COL_FILL_FEE_CURRENCY,
    COL_FILL_SLIPPAGE_BPS,
    COL_FILL_SPREAD_BPS,
    COL_FILL_LATENCY_MS,
    COL_FILL_LIQUIDITY_SIDE,
    COL_FILL_REMAINING_QUANTITY,
    COL_FILL_IS_PARTIAL,
    COL_FILL_REFERENCE_PRICE,
    COL_SYMBOL,
    COL_TIMEFRAME,
    COL_EXCHANGE,
)

FILL_OPTIONAL_COLUMNS = (
    COL_FILL_REASON,
    COL_ORDER_CREATED_AT,
    COL_ORDER_STATUS,
    COL_ORDER_REASON,
)


# ============================================================================
# METADATA
# ============================================================================


@dataclass(frozen=True)
class FillSetMetadata:
    """
    Metadata describing a fill dataset.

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
        Optional simulator / broker / pipeline that produced the fills.
    fill_set_version :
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
    fill_set_version: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.symbol or not str(self.symbol).strip():
            raise ValidationError("FillSetMetadata.symbol must be non-empty.")

        if not self.asset or not str(self.asset).strip():
            raise ValidationError("FillSetMetadata.asset must be non-empty.")

        if not self.quote_currency or not str(self.quote_currency).strip():
            raise ValidationError("FillSetMetadata.quote_currency must be non-empty.")

        timeframe_value = str(self.timeframe).strip().lower()
        if not timeframe_value:
            raise ValidationError("FillSetMetadata.timeframe must be non-empty.")
        object.__setattr__(self, "timeframe", timeframe_value)

        if not isinstance(self.exchange, Exchange):
            object.__setattr__(self, "exchange", Exchange(str(self.exchange).lower()))

        if not isinstance(self.asset_class, AssetClass):
            object.__setattr__(self, "asset_class", AssetClass(str(self.asset_class).lower()))

        if not self.timezone or not str(self.timezone).strip():
            raise ValidationError("FillSetMetadata.timezone must be non-empty.")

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
                    "fill_set_version": self.fill_set_version,
                }
            ),
            "metadata": dict(self.metadata),
        }


# ============================================================================
# POINT-IN-TIME FILL OBJECT
# ============================================================================


@dataclass(frozen=True)
class Fill:
    """
    Immutable point-in-time execution fill.

    Parameters
    ----------
    timestamp :
        Fill timestamp.
    fill_id :
        Unique fill identifier within the run / dataset.
    order_id :
        Parent order identifier.
    side :
        Buy or sell direction.
    fill_type :
        Execution type semantics.
    price :
        Executed price.
    quantity :
        Executed quantity in asset units.
    symbol :
        Instrument symbol.
    timeframe :
        Dataset frequency.
    exchange :
        Exchange / venue.
    notional :
        Optional quoted notional. If omitted, derived as price * quantity.
    fee :
        Optional fee amount. Must be non-negative when provided.
    fee_currency :
        Optional fee currency.
    slippage_bps :
        Optional signed slippage in basis points.
    spread_bps :
        Optional non-negative spread estimate in basis points.
    latency_ms :
        Optional non-negative latency in milliseconds.
    liquidity_side :
        Optional maker / taker style indicator.
    remaining_quantity :
        Optional order remaining quantity after the fill.
    is_partial :
        Whether the fill is partial.
    reference_price :
        Optional reference price used to compute slippage.
    reason :
        Optional human-readable fill reason.
    metadata :
        Extensible provenance / contextual metadata.
    """

    timestamp: TimestampLike
    fill_id: str
    order_id: str
    side: Side
    fill_type: FillType
    price: PriceValue
    quantity: QuantityValue
    symbol: str = DEFAULT_SYMBOL
    timeframe: str = DEFAULT_TIMEFRAME.lower()
    exchange: Exchange = Exchange(DEFAULT_EXCHANGE)
    notional: Optional[NotionalValue] = None
    fee: Optional[FeeValue] = None
    fee_currency: Optional[str] = None
    slippage_bps: Optional[float] = None
    spread_bps: Optional[float] = None
    latency_ms: Optional[float] = None
    liquidity_side: Optional[LiquiditySide] = None
    remaining_quantity: Optional[QuantityValue] = None
    is_partial: bool = False
    reference_price: Optional[PriceValue] = None
    reason: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", to_timestamp(self.timestamp, utc=True))

        fill_id_value = str(self.fill_id).strip()
        if not fill_id_value:
            raise FillError("Fill.fill_id must be a non-empty string.")
        object.__setattr__(self, "fill_id", fill_id_value)

        order_id_value = str(self.order_id).strip()
        if not order_id_value:
            raise FillError("Fill.order_id must be a non-empty string.")
        object.__setattr__(self, "order_id", order_id_value)

        if not isinstance(self.side, Side):
            object.__setattr__(self, "side", Side(str(self.side).lower()))

        if not isinstance(self.fill_type, FillType):
            object.__setattr__(self, "fill_type", FillType(str(self.fill_type).lower()))

        if self.liquidity_side is not None and not isinstance(self.liquidity_side, LiquiditySide):
            object.__setattr__(
                self,
                "liquidity_side",
                LiquiditySide(str(self.liquidity_side).lower()),
            )

        if not isinstance(self.exchange, Exchange):
            object.__setattr__(self, "exchange", Exchange(str(self.exchange).lower()))

        timeframe_value = str(self.timeframe).strip().lower()
        if not timeframe_value:
            raise FillError("Fill.timeframe must be non-empty.")
        object.__setattr__(self, "timeframe", timeframe_value)

        if not self.symbol or not str(self.symbol).strip():
            raise FillError("Fill.symbol must be non-empty.")

        price_value = float(self.price)
        if pd.isna(price_value) or price_value <= 0:
            raise FillError("Fill.price must be strictly positive.", price=self.price)
        object.__setattr__(self, "price", price_value)

        quantity_value = float(self.quantity)
        if pd.isna(quantity_value) or quantity_value <= 0:
            raise FillError("Fill.quantity must be strictly positive.", quantity=self.quantity)
        object.__setattr__(self, "quantity", quantity_value)

        if self.notional is None:
            object.__setattr__(self, "notional", float(self.price) * float(self.quantity))
        else:
            notional_value = float(self.notional)
            if pd.isna(notional_value) or notional_value <= 0:
                raise FillError("Fill.notional must be strictly positive.", notional=self.notional)
            object.__setattr__(self, "notional", notional_value)

        if self.fee is not None:
            fee_value = float(self.fee)
            if pd.isna(fee_value) or fee_value < 0:
                raise FillError("Fill.fee must be non-negative when provided.", fee=self.fee)
            object.__setattr__(self, "fee", fee_value)

        if self.slippage_bps is not None:
            slippage_value = float(self.slippage_bps)
            if pd.isna(slippage_value):
                raise FillError("Fill.slippage_bps must be finite when provided.")
            object.__setattr__(self, "slippage_bps", slippage_value)

        if self.spread_bps is not None:
            spread_value = float(self.spread_bps)
            if pd.isna(spread_value) or spread_value < 0:
                raise FillError(
                    "Fill.spread_bps must be non-negative when provided.",
                    spread_bps=self.spread_bps,
                )
            object.__setattr__(self, "spread_bps", spread_value)

        if self.latency_ms is not None:
            latency_value = float(self.latency_ms)
            if pd.isna(latency_value) or latency_value < 0:
                raise FillError(
                    "Fill.latency_ms must be non-negative when provided.",
                    latency_ms=self.latency_ms,
                )
            object.__setattr__(self, "latency_ms", latency_value)

        if self.remaining_quantity is not None:
            remaining_value = float(self.remaining_quantity)
            if pd.isna(remaining_value) or remaining_value < 0:
                raise FillError(
                    "Fill.remaining_quantity must be non-negative when provided.",
                    remaining_quantity=self.remaining_quantity,
                )
            object.__setattr__(self, "remaining_quantity", remaining_value)

            if remaining_value > quantity_value and not self.is_partial:
                raise FillError(
                    "remaining_quantity > quantity is inconsistent for a non-partial fill.",
                    remaining_quantity=remaining_value,
                    quantity=quantity_value,
                )

        if self.reference_price is not None:
            reference_value = float(self.reference_price)
            if pd.isna(reference_value) or reference_value <= 0:
                raise FillError(
                    "Fill.reference_price must be strictly positive when provided.",
                    reference_price=self.reference_price,
                )
            object.__setattr__(self, "reference_price", reference_value)

        fee_currency_value = None
        if self.fee_currency is not None:
            fee_currency_value = str(self.fee_currency).strip()
            if not fee_currency_value:
                raise FillError("Fill.fee_currency cannot be blank when provided.")
            object.__setattr__(self, "fee_currency", fee_currency_value)

        if self.fee is not None and fee_currency_value is None:
            raise FillError("Fill.fee_currency is required when fee is provided.")

        if self.is_partial and self.remaining_quantity is None:
            raise FillError("Partial fills should define remaining_quantity.")

    @property
    def net_notional(self) -> float:
        """
        Return notional net of explicit fee.
        """
        return float(self.notional) - float(self.fee or 0.0)

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical row representation."""
        return {
            COL_TIMESTAMP: self.timestamp,
            COL_FILL_ID: self.fill_id,
            COL_ORDER_ID: self.order_id,
            COL_FILL_SIDE: self.side.value,
            COL_FILL_TYPE: self.fill_type.value,
            COL_FILL_PRICE: self.price,
            COL_FILL_QUANTITY: self.quantity,
            COL_FILL_NOTIONAL: self.notional,
            COL_FILL_FEE: self.fee,
            COL_FILL_FEE_CURRENCY: self.fee_currency,
            COL_FILL_SLIPPAGE_BPS: self.slippage_bps,
            COL_FILL_SPREAD_BPS: self.spread_bps,
            COL_FILL_LATENCY_MS: self.latency_ms,
            COL_FILL_LIQUIDITY_SIDE: (
                None if self.liquidity_side is None else self.liquidity_side.value
            ),
            COL_FILL_REMAINING_QUANTITY: self.remaining_quantity,
            COL_FILL_IS_PARTIAL: self.is_partial,
            COL_FILL_REFERENCE_PRICE: self.reference_price,
            COL_FILL_REASON: self.reason,
            COL_SYMBOL: self.symbol,
            COL_TIMEFRAME: self.timeframe,
            COL_EXCHANGE: self.exchange.value,
            "metadata": dict(self.metadata),
        }


# ============================================================================
# FILL DATASET
# ============================================================================


@dataclass(frozen=True)
class FillFrame:
    """
    Canonical fill dataset domain object.

    Structure
    ---------
    Required columns:
    - timestamp
    - fill_id
    - order_id
    - fill_side
    - fill_type
    - fill_price
    - fill_quantity
    - symbol
    - timeframe
    - exchange

    Optional columns:
    - fill_notional
    - fill_fee
    - fill_fee_currency
    - fill_slippage_bps
    - fill_spread_bps
    - fill_latency_ms
    - liquidity_side
    - remaining_quantity
    - is_partial
    - reference_price
    - fill_reason

    Notes
    -----
    - timestamps are normalized and sorted
    - fill identifiers must be unique
    - numeric execution constraints are validated row by row
    - fees, spread, slippage, latency remain explicit rather than hidden
    """

    data: pd.DataFrame
    metadata: FillSetMetadata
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
        metadata: FillSetMetadata,
        validate_strict: bool,
    ) -> pd.DataFrame:
        if not isinstance(data, pd.DataFrame):
            raise ValidationError("FillFrame.data must be a pandas DataFrame.")

        df = safe_copy_df(data)
        if df is None or df.empty:
            raise ValidationError("FillFrame.data must not be empty.")

        if COL_TIMESTAMP not in df.columns and df.index.name == COL_TIMESTAMP:
            df = df.reset_index()

        required_columns = {
            COL_TIMESTAMP,
            COL_FILL_ID,
            COL_ORDER_ID,
            COL_FILL_SIDE,
            COL_FILL_TYPE,
            COL_FILL_PRICE,
            COL_FILL_QUANTITY,
        }
        missing_columns = sorted(required_columns - set(df.columns))
        if missing_columns:
            raise SchemaError(
                "FillFrame.data is missing required columns.",
                missing_columns=missing_columns,
            )

        df = df.copy()

        df[COL_TIMESTAMP] = pd.to_datetime(df[COL_TIMESTAMP], utc=True, errors="coerce")
        if df[COL_TIMESTAMP].isna().any():
            raise SchemaError(
                "FillFrame contains invalid timestamps.",
                invalid_timestamp_count=int(df[COL_TIMESTAMP].isna().sum()),
            )

        for id_col in (COL_FILL_ID, COL_ORDER_ID):
            df[id_col] = df[id_col].astype("string").str.strip()
            if df[id_col].isna().any() or (df[id_col] == "").any():
                raise SchemaError(f"FillFrame contains empty {id_col} values.")

        if df[COL_FILL_ID].duplicated().any():
            raise SchemaError(
                "FillFrame contains duplicate fill_id values.",
                duplicate_fill_id_count=int(df[COL_FILL_ID].duplicated().sum()),
            )

        enum_columns = {
            COL_FILL_SIDE: Side,
            COL_FILL_TYPE: FillType,
        }
        for column, enum_cls in enum_columns.items():
            df[column] = df[column].astype("string").str.strip().str.lower()
            invalid_mask = ~df[column].isin(enum_cls.values())
            if invalid_mask.any():
                raise SchemaError(
                    f"FillFrame contains invalid values for '{column}'.",
                    invalid_values=sorted(df.loc[invalid_mask, column].dropna().unique().tolist()),
                )

        if COL_FILL_LIQUIDITY_SIDE in df.columns:
            df[COL_FILL_LIQUIDITY_SIDE] = (
                df[COL_FILL_LIQUIDITY_SIDE].astype("string").str.strip().str.lower()
            )
            valid_liquidity = set(LiquiditySide.values())
            invalid_mask = df[COL_FILL_LIQUIDITY_SIDE].notna() & (
                ~df[COL_FILL_LIQUIDITY_SIDE].isin(valid_liquidity)
            )
            if invalid_mask.any():
                raise SchemaError(
                    "FillFrame contains invalid liquidity_side values.",
                    invalid_values=sorted(
                        df.loc[invalid_mask, COL_FILL_LIQUIDITY_SIDE].dropna().unique().tolist()
                    ),
                )

        numeric_columns = [
            COL_FILL_PRICE,
            COL_FILL_QUANTITY,
            COL_FILL_NOTIONAL,
            COL_FILL_FEE,
            COL_FILL_SLIPPAGE_BPS,
            COL_FILL_SPREAD_BPS,
            COL_FILL_LATENCY_MS,
            COL_FILL_REMAINING_QUANTITY,
            COL_FILL_REFERENCE_PRICE,
        ]
        for column in numeric_columns:
            if column in df.columns:
                df[column] = pd.to_numeric(df[column], errors="coerce")

        positive_required = [COL_FILL_PRICE, COL_FILL_QUANTITY]
        for column in positive_required:
            invalid_mask = df[column].isna() | (df[column] <= 0)
            if invalid_mask.any():
                raise SchemaError(
                    f"FillFrame contains invalid values in '{column}'.",
                    invalid_count=int(invalid_mask.sum()),
                )

        if COL_FILL_NOTIONAL not in df.columns:
            df[COL_FILL_NOTIONAL] = df[COL_FILL_PRICE] * df[COL_FILL_QUANTITY]
        else:
            invalid_mask = df[COL_FILL_NOTIONAL].isna() | (df[COL_FILL_NOTIONAL] <= 0)
            if invalid_mask.any():
                raise SchemaError(
                    "FillFrame contains invalid fill_notional values.",
                    invalid_count=int(invalid_mask.sum()),
                )

        if COL_FILL_FEE in df.columns:
            invalid_mask = df[COL_FILL_FEE].notna() & (df[COL_FILL_FEE] < 0)
            if invalid_mask.any():
                raise SchemaError(
                    "FillFrame contains negative fill_fee values.",
                    invalid_count=int(invalid_mask.sum()),
                )
            if COL_FILL_FEE_CURRENCY not in df.columns:
                raise SchemaError("fill_fee_currency is required when fill_fee is present.")
            blank_fee_currency = (
                df[COL_FILL_FEE].notna()
                & (
                    df[COL_FILL_FEE_CURRENCY].isna()
                    | (df[COL_FILL_FEE_CURRENCY].astype("string").str.strip() == "")
                )
            )
            if blank_fee_currency.any():
                raise SchemaError(
                    "FillFrame contains non-null fees without fee currency.",
                    invalid_count=int(blank_fee_currency.sum()),
                )

        if COL_FILL_SPREAD_BPS in df.columns:
            invalid_mask = df[COL_FILL_SPREAD_BPS].notna() & (df[COL_FILL_SPREAD_BPS] < 0)
            if invalid_mask.any():
                raise SchemaError(
                    "FillFrame contains negative fill_spread_bps values.",
                    invalid_count=int(invalid_mask.sum()),
                )

        if COL_FILL_LATENCY_MS in df.columns:
            invalid_mask = df[COL_FILL_LATENCY_MS].notna() & (df[COL_FILL_LATENCY_MS] < 0)
            if invalid_mask.any():
                raise SchemaError(
                    "FillFrame contains negative fill_latency_ms values.",
                    invalid_count=int(invalid_mask.sum()),
                )

        if COL_FILL_REMAINING_QUANTITY in df.columns:
            invalid_mask = df[COL_FILL_REMAINING_QUANTITY].notna() & (
                df[COL_FILL_REMAINING_QUANTITY] < 0
            )
            if invalid_mask.any():
                raise SchemaError(
                    "FillFrame contains negative remaining_quantity values.",
                    invalid_count=int(invalid_mask.sum()),
                )

        if COL_FILL_REFERENCE_PRICE in df.columns:
            invalid_mask = df[COL_FILL_REFERENCE_PRICE].notna() & (
                df[COL_FILL_REFERENCE_PRICE] <= 0
            )
            if invalid_mask.any():
                raise SchemaError(
                    "FillFrame contains non-positive reference_price values.",
                    invalid_count=int(invalid_mask.sum()),
                )

        if COL_FILL_IS_PARTIAL in df.columns:
            df[COL_FILL_IS_PARTIAL] = df[COL_FILL_IS_PARTIAL].fillna(False).astype(bool)
        else:
            df[COL_FILL_IS_PARTIAL] = False

        partial_without_remaining = (
            df[COL_FILL_IS_PARTIAL]
            & (
                COL_FILL_REMAINING_QUANTITY not in df.columns
                or df[COL_FILL_REMAINING_QUANTITY].isna()
            )
        )
        if partial_without_remaining.any():
            raise SchemaError(
                "Partial fills require remaining_quantity.",
                invalid_count=int(partial_without_remaining.sum()),
            )

        # Add or normalize metadata columns.
        if COL_SYMBOL in df.columns:
            seen_symbols = df[COL_SYMBOL].dropna().astype(str).str.strip().unique().tolist()
            if validate_strict and seen_symbols and seen_symbols != [metadata.symbol]:
                raise SchemaError(
                    "FillFrame symbol column is inconsistent with metadata.",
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
                    "FillFrame timeframe column is inconsistent with metadata.",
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
                    "FillFrame exchange column is inconsistent with metadata.",
                    dataframe_exchanges=seen_exchanges,
                    metadata_exchange=exchange_value,
                )
            df[COL_EXCHANGE] = exchange_value
        else:
            df[COL_EXCHANGE] = exchange_value

        df = df.sort_values([COL_TIMESTAMP, COL_FILL_ID], kind="mergesort").reset_index(drop=True)
        df = ensure_monotonic_increasing_index(df.set_index(COL_TIMESTAMP)).reset_index()

        ordered_existing_columns = [
            col
            for col in (
                *FILL_COLUMNS,
                *FILL_OPTIONAL_COLUMNS,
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
        fill_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
    ) -> "FillFrame":
        """
        Build a validated FillFrame from a pandas DataFrame.
        """
        metadata_obj = FillSetMetadata(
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
            fill_set_version=fill_set_version,
            metadata=metadata or {},
        )
        return cls(data=data, metadata=metadata_obj, validate_strict=validate_strict)

    @classmethod
    def from_fills(
        cls,
        fills: Iterable[Fill],
        *,
        asset: str = DEFAULT_ASSET,
        quote_currency: str = DEFAULT_QUOTE_CURRENCY,
        timezone: str = DEFAULT_TIMEZONE,
        dataset_name: Optional[str] = None,
        source: Optional[str] = None,
        generated_by: Optional[str] = None,
        fill_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
    ) -> "FillFrame":
        """
        Build a validated FillFrame from an iterable of Fill objects.
        """
        fills_list = list(fills)
        if not fills_list:
            raise ValidationError("Cannot build FillFrame from an empty fill collection.")

        first_fill = fills_list[0]
        for fill in fills_list[1:]:
            if fill.symbol != first_fill.symbol:
                raise ValidationError(
                    "All fills must share the same symbol.",
                    first_symbol=first_fill.symbol,
                    found_symbol=fill.symbol,
                )
            if fill.timeframe != first_fill.timeframe:
                raise ValidationError(
                    "All fills must share the same timeframe.",
                    first_timeframe=first_fill.timeframe,
                    found_timeframe=fill.timeframe,
                )
            if fill.exchange != first_fill.exchange:
                raise ValidationError(
                    "All fills must share the same exchange.",
                    first_exchange=first_fill.exchange.value,
                    found_exchange=fill.exchange.value,
                )

        df = pd.DataFrame([fill.to_dict() for fill in fills_list])

        return cls.from_dataframe(
            df,
            symbol=first_fill.symbol,
            asset=asset,
            quote_currency=quote_currency,
            timeframe=first_fill.timeframe,
            exchange=first_fill.exchange,
            asset_class=AssetClass.CRYPTO,
            timezone=timezone,
            dataset_name=dataset_name,
            source=source,
            generated_by=generated_by,
            fill_set_version=fill_set_version,
            metadata=metadata,
            validate_strict=validate_strict,
        )

    @classmethod
    def from_order_frame(
        cls,
        order_frame: OrderFrame,
        data: pd.DataFrame,
        *,
        generated_by: Optional[str] = None,
        fill_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
        require_order_ids_subset: bool = True,
    ) -> "FillFrame":
        """
        Build a FillFrame aligned to an existing OrderFrame.

        Fills do not need to be one-for-one with orders, so validation is based
        on order_id subset compatibility rather than exact row alignment.
        """
        instance = cls.from_dataframe(
            data=data,
            symbol=order_frame.metadata.symbol,
            asset=order_frame.metadata.asset,
            quote_currency=order_frame.metadata.quote_currency,
            timeframe=order_frame.metadata.timeframe,
            exchange=order_frame.metadata.exchange,
            asset_class=order_frame.metadata.asset_class,
            timezone=order_frame.metadata.timezone,
            dataset_name=order_frame.metadata.dataset_name,
            source=order_frame.metadata.source,
            generated_by=generated_by,
            fill_set_version=fill_set_version,
            metadata=metadata,
            validate_strict=validate_strict,
        )

        if require_order_ids_subset:
            order_ids = set(order_frame.data[COL_ORDER_ID].astype(str).tolist())
            fill_order_ids = set(instance.data[COL_ORDER_ID].astype(str).tolist())
            missing = sorted(fill_order_ids - order_ids)
            if missing:
                raise FillError(
                    "FillFrame contains order_id values absent from the source OrderFrame.",
                    missing_order_id_count=len(missing),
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
    def fill_ids(self) -> list[str]:
        return self.data[COL_FILL_ID].astype(str).tolist()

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
        Export the canonical fill dataframe.
        """
        df = self.data.copy(deep=True) if copy else self.data
        if set_index:
            return df.set_index(COL_TIMESTAMP)
        return df

    def get_partial_fills(self) -> pd.DataFrame:
        """
        Return only partial fills.
        """
        return self.data.loc[self.data[COL_FILL_IS_PARTIAL].astype(bool)].copy()

    def get_full_fills(self) -> pd.DataFrame:
        """
        Return only full fills.
        """
        return self.data.loc[~self.data[COL_FILL_IS_PARTIAL].astype(bool)].copy()

    def get_fills_for_order(self, order_id: str) -> pd.DataFrame:
        """
        Return all fills linked to a given order_id.
        """
        order_id_value = str(order_id).strip()
        return self.data.loc[self.data[COL_ORDER_ID].astype(str) == order_id_value].copy()

    def slice(
        self,
        start: Optional[TimestampLike] = None,
        end: Optional[TimestampLike] = None,
    ) -> "FillFrame":
        """
        Return a time-sliced FillFrame preserving metadata.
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
                "FillFrame.slice produced an empty dataset.",
                start=start,
                end=end,
            )

        return FillFrame(
            data=df.reset_index(drop=True),
            metadata=self.metadata,
            validate_strict=self.validate_strict,
        )

    def validate_alignment_with_order_frame(
        self,
        order_frame: OrderFrame,
        *,
        require_order_ids_subset: bool = True,
    ) -> None:
        """
        Validate structural alignment with an OrderFrame.
        """
        if self.symbol != order_frame.symbol:
            raise FillError(
                "FillFrame symbol differs from OrderFrame symbol.",
                fill_symbol=self.symbol,
                order_symbol=order_frame.symbol,
            )

        if self.timeframe != order_frame.timeframe:
            raise FillError(
                "FillFrame timeframe differs from OrderFrame timeframe.",
                fill_timeframe=self.timeframe,
                order_timeframe=order_frame.timeframe,
            )

        if self.exchange != order_frame.exchange:
            raise FillError(
                "FillFrame exchange differs from OrderFrame exchange.",
                fill_exchange=self.exchange.value,
                order_exchange=order_frame.exchange.value,
            )

        if require_order_ids_subset:
            order_ids = set(order_frame.data[COL_ORDER_ID].astype(str).tolist())
            fill_order_ids = set(self.data[COL_ORDER_ID].astype(str).tolist())
            missing = sorted(fill_order_ids - order_ids)
            if missing:
                raise FillError(
                    "FillFrame contains order_id values absent from OrderFrame.",
                    missing_order_id_count=len(missing),
                )

    def validate_alignment_with_market_data(
        self,
        market_data: MarketDataFrame,
        *,
        require_timestamps_subset: bool = True,
    ) -> None:
        """
        Validate structural alignment with a MarketDataFrame.

        This is weaker than exact alignment because not every bar must contain
        a fill, and multiple fills may occur on the same bar timestamp.
        """
        if self.symbol != market_data.symbol:
            raise FillError(
                "FillFrame symbol differs from MarketDataFrame symbol.",
                fill_symbol=self.symbol,
                market_symbol=market_data.symbol,
            )

        if self.timeframe != market_data.timeframe:
            raise FillError(
                "FillFrame timeframe differs from MarketDataFrame timeframe.",
                fill_timeframe=self.timeframe,
                market_timeframe=market_data.timeframe,
            )

        if self.exchange != market_data.exchange:
            raise FillError(
                "FillFrame exchange differs from MarketDataFrame exchange.",
                fill_exchange=self.exchange.value,
                market_exchange=market_data.exchange.value,
            )

        if require_timestamps_subset:
            market_timestamps = set(market_data.data[COL_TIMESTAMP].tolist())
            fill_timestamps = set(self.data[COL_TIMESTAMP].tolist())
            missing = sorted(fill_timestamps - market_timestamps)
            if missing:
                raise FillError(
                    "FillFrame contains timestamps absent from MarketDataFrame.",
                    missing_timestamp_count=len(missing),
                )

    def to_fills(self) -> list[Fill]:
        """
        Convert the dataframe into point-in-time Fill objects.
        """
        fills: list[Fill] = []

        for _, row in self.data.iterrows():
            metadata_value = row.get("metadata") if "metadata" in self.data.columns else {}
            if metadata_value is None or (isinstance(metadata_value, float) and pd.isna(metadata_value)):
                metadata_value = {}

            fills.append(
                Fill(
                    timestamp=row[COL_TIMESTAMP],
                    fill_id=str(row[COL_FILL_ID]),
                    order_id=str(row[COL_ORDER_ID]),
                    side=Side(str(row[COL_FILL_SIDE]).lower()),
                    fill_type=FillType(str(row[COL_FILL_TYPE]).lower()),
                    price=float(row[COL_FILL_PRICE]),
                    quantity=float(row[COL_FILL_QUANTITY]),
                    symbol=self.symbol,
                    timeframe=self.timeframe,
                    exchange=self.exchange,
                    notional=(
                        None
                        if COL_FILL_NOTIONAL not in self.data.columns or pd.isna(row.get(COL_FILL_NOTIONAL))
                        else float(row[COL_FILL_NOTIONAL])
                    ),
                    fee=(
                        None
                        if COL_FILL_FEE not in self.data.columns or pd.isna(row.get(COL_FILL_FEE))
                        else float(row[COL_FILL_FEE])
                    ),
                    fee_currency=(
                        None
                        if COL_FILL_FEE_CURRENCY not in self.data.columns or pd.isna(row.get(COL_FILL_FEE_CURRENCY))
                        else str(row[COL_FILL_FEE_CURRENCY])
                    ),
                    slippage_bps=(
                        None
                        if COL_FILL_SLIPPAGE_BPS not in self.data.columns or pd.isna(row.get(COL_FILL_SLIPPAGE_BPS))
                        else float(row[COL_FILL_SLIPPAGE_BPS])
                    ),
                    spread_bps=(
                        None
                        if COL_FILL_SPREAD_BPS not in self.data.columns or pd.isna(row.get(COL_FILL_SPREAD_BPS))
                        else float(row[COL_FILL_SPREAD_BPS])
                    ),
                    latency_ms=(
                        None
                        if COL_FILL_LATENCY_MS not in self.data.columns or pd.isna(row.get(COL_FILL_LATENCY_MS))
                        else float(row[COL_FILL_LATENCY_MS])
                    ),
                    liquidity_side=(
                        None
                        if COL_FILL_LIQUIDITY_SIDE not in self.data.columns or pd.isna(row.get(COL_FILL_LIQUIDITY_SIDE))
                        else LiquiditySide(str(row[COL_FILL_LIQUIDITY_SIDE]).lower())
                    ),
                    remaining_quantity=(
                        None
                        if COL_FILL_REMAINING_QUANTITY not in self.data.columns or pd.isna(row.get(COL_FILL_REMAINING_QUANTITY))
                        else float(row[COL_FILL_REMAINING_QUANTITY])
                    ),
                    is_partial=bool(row[COL_FILL_IS_PARTIAL]),
                    reference_price=(
                        None
                        if COL_FILL_REFERENCE_PRICE not in self.data.columns or pd.isna(row.get(COL_FILL_REFERENCE_PRICE))
                        else float(row[COL_FILL_REFERENCE_PRICE])
                    ),
                    reason=(
                        None
                        if COL_FILL_REASON not in self.data.columns or pd.isna(row.get(COL_FILL_REASON))
                        else str(row[COL_FILL_REASON])
                    ),
                    metadata=dict(metadata_value),
                )
            )

        return fills

    def notional_by_side(self) -> dict[str, float]:
        """
        Return gross fill notional aggregated by side.
        """
        grouped = self.data.groupby(COL_FILL_SIDE, dropna=True)[COL_FILL_NOTIONAL].sum()
        return {str(key): float(value) for key, value in grouped.items()}

    def total_fees(self) -> float:
        """
        Return total explicit fees across all fills.
        """
        if COL_FILL_FEE not in self.data.columns:
            return 0.0
        return float(self.data[COL_FILL_FEE].fillna(0.0).sum())

    def avg_slippage_bps(self) -> Optional[float]:
        """
        Return average slippage in basis points when available.
        """
        if COL_FILL_SLIPPAGE_BPS not in self.data.columns:
            return None
        series = self.data[COL_FILL_SLIPPAGE_BPS].dropna()
        if series.empty:
            return None
        return float(series.mean())

    def avg_latency_ms(self) -> Optional[float]:
        """
        Return average latency in milliseconds when available.
        """
        if COL_FILL_LATENCY_MS not in self.data.columns:
            return None
        series = self.data[COL_FILL_LATENCY_MS].dropna()
        if series.empty:
            return None
        return float(series.mean())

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
            "fill_ids": self.fill_ids,
            "order_ids": self.order_ids,
            "total_fees": self.total_fees(),
            "avg_slippage_bps": self.avg_slippage_bps(),
            "avg_latency_ms": self.avg_latency_ms(),
        }


# ============================================================================
# ORDER -> FILL HELPER
# ============================================================================


def fill_from_order(
    order: Order,
    *,
    fill_id: str,
    timestamp: TimestampLike,
    price: PriceValue,
    quantity: QuantityValue,
    fill_type: FillType | str = FillType.EXECUTION,
    fee: Optional[FeeValue] = None,
    fee_currency: Optional[str] = None,
    slippage_bps: Optional[float] = None,
    spread_bps: Optional[float] = None,
    latency_ms: Optional[float] = None,
    liquidity_side: Optional[LiquiditySide | str] = None,
    remaining_quantity: Optional[QuantityValue] = None,
    is_partial: bool = False,
    reference_price: Optional[PriceValue] = None,
    reason: Optional[str] = None,
    metadata: Optional[MetadataDict] = None,
) -> Fill:
    """
    Build a canonical Fill from an Order.

    Notes
    -----
    This helper intentionally does not modify the order state. It only creates
    the fill object that an execution simulator / broker could emit.
    """
    fill_timestamp = to_timestamp(timestamp, utc=True)
    if fill_timestamp < order.timestamp:
        raise FillError(
            "Fill timestamp cannot be earlier than the parent order timestamp.",
            fill_timestamp=fill_timestamp,
            order_timestamp=order.timestamp,
        )

    merged_metadata = dict(order.metadata)
    if metadata:
        merged_metadata.update(metadata)

    return Fill(
        timestamp=fill_timestamp,
        fill_id=fill_id,
        order_id=order.order_id,
        side=order.side,
        fill_type=fill_type if isinstance(fill_type, FillType) else FillType(str(fill_type).lower()),
        price=price,
        quantity=quantity,
        symbol=order.symbol,
        timeframe=order.timeframe,
        exchange=order.exchange,
        fee=fee,
        fee_currency=fee_currency,
        slippage_bps=slippage_bps,
        spread_bps=spread_bps,
        latency_ms=latency_ms,
        liquidity_side=(
            liquidity_side
            if liquidity_side is None or isinstance(liquidity_side, LiquiditySide)
            else LiquiditySide(str(liquidity_side).lower())
        ),
        remaining_quantity=remaining_quantity,
        is_partial=is_partial,
        reference_price=reference_price,
        reason=reason,
        metadata=merged_metadata,
    )