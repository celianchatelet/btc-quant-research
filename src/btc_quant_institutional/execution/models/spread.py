
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from btc_quant_institutional.core.constants import BPS_DENOMINATOR
from btc_quant_institutional.core.enums import Side
from btc_quant_institutional.core.exceptions import ValidationError
from btc_quant_institutional.core.types import BpsValue, PriceValue, SpreadValue


# ============================================================================
# LOW-LEVEL VALIDATION HELPERS
# ============================================================================


def _validate_positive_price(value: PriceValue, *, field_name: str) -> float:
    price = float(value)
    if pd.isna(price) or price <= 0.0:
        raise ValidationError(
            f"{field_name} must be strictly positive.",
            **{field_name: value},
        )
    return price


def _validate_non_negative_bps(value: BpsValue, *, field_name: str) -> float:
    bps = float(value)
    if pd.isna(bps) or bps < 0.0:
        raise ValidationError(
            f"{field_name} must be non-negative.",
            **{field_name: value},
        )
    return bps


def _validate_non_negative_spread(value: SpreadValue, *, field_name: str) -> float:
    spread = float(value)
    if pd.isna(spread) or spread < 0.0:
        raise ValidationError(
            f"{field_name} must be non-negative.",
            **{field_name: value},
        )
    return spread


def _normalize_side(side: Side | str) -> Side:
    if isinstance(side, Side):
        return side
    return Side(str(side).lower())


# ============================================================================
# CANONICAL SPREAD QUOTE OBJECT
# ============================================================================


@dataclass(frozen=True)
class SpreadQuote:
    """
    Canonical bid/ask quote with derived spread metrics.

    Parameters
    ----------
    bid :
        Best bid price.
    ask :
        Best ask price.

    Notes
    -----
    Derived properties use the standard conventions:
    - mid = (bid + ask) / 2
    - spread_abs = ask - bid
    - spread_bps = spread_abs / mid * 10_000
    """

    bid: PriceValue
    ask: PriceValue

    def __post_init__(self) -> None:
        bid = _validate_positive_price(self.bid, field_name="bid")
        ask = _validate_positive_price(self.ask, field_name="ask")

        if ask < bid:
            raise ValidationError(
                "SpreadQuote requires ask >= bid.",
                bid=bid,
                ask=ask,
            )

        object.__setattr__(self, "bid", bid)
        object.__setattr__(self, "ask", ask)

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask)

    @property
    def spread_abs(self) -> float:
        return self.ask - self.bid

    @property
    def half_spread_abs(self) -> float:
        return 0.5 * self.spread_abs

    @property
    def spread_bps(self) -> float:
        if self.spread_abs == 0.0:
            return 0.0
        return (self.spread_abs / self.mid) * BPS_DENOMINATOR

    @property
    def half_spread_bps(self) -> float:
        return 0.5 * self.spread_bps

    def execution_price(self, side: Side | str) -> float:
        """
        Return the executable price implied by this quote.

        Convention
        ----------
        - buy  -> pay the ask
        - sell -> hit the bid
        """
        normalized_side = _normalize_side(side)
        return self.ask if normalized_side == Side.BUY else self.bid

    def to_dict(self) -> dict[str, float]:
        return {
            "bid": self.bid,
            "ask": self.ask,
            "mid": self.mid,
            "spread_abs": self.spread_abs,
            "half_spread_abs": self.half_spread_abs,
            "spread_bps": self.spread_bps,
            "half_spread_bps": self.half_spread_bps,
        }


# ============================================================================
# PURE HELPER FUNCTIONS
# ============================================================================


def compute_mid_from_bid_ask(bid: PriceValue, ask: PriceValue) -> float:
    """
    Compute the mid price from a bid/ask pair.
    """
    return SpreadQuote(bid=bid, ask=ask).mid


def compute_spread_abs_from_bid_ask(bid: PriceValue, ask: PriceValue) -> float:
    """
    Compute the absolute bid/ask spread.
    """
    return SpreadQuote(bid=bid, ask=ask).spread_abs


def compute_spread_bps_from_bid_ask(bid: PriceValue, ask: PriceValue) -> float:
    """
    Compute the full spread in basis points, normalized by mid price.
    """
    return SpreadQuote(bid=bid, ask=ask).spread_bps


def compute_half_spread_bps_from_bid_ask(bid: PriceValue, ask: PriceValue) -> float:
    """
    Compute the half-spread in basis points, normalized by mid price.
    """
    return SpreadQuote(bid=bid, ask=ask).half_spread_bps


def quote_from_mid_and_spread_bps(
    mid_price: PriceValue,
    spread_bps: BpsValue,
) -> SpreadQuote:
    """
    Build a canonical quote from a mid price and a full spread in bps.

    Conventions
    -----------
    spread_bps is the full bid/ask spread, not the half-spread.
    """
    mid = _validate_positive_price(mid_price, field_name="mid_price")
    spread_bps_value = _validate_non_negative_bps(spread_bps, field_name="spread_bps")

    half_spread_fraction = 0.5 * spread_bps_value / BPS_DENOMINATOR
    half_spread_abs = mid * half_spread_fraction

    bid = mid - half_spread_abs
    ask = mid + half_spread_abs

    if bid <= 0.0:
        raise ValidationError(
            "Spread too large relative to mid_price; implied bid is non-positive.",
            mid_price=mid,
            spread_bps=spread_bps_value,
            implied_bid=bid,
        )

    return SpreadQuote(bid=bid, ask=ask)


def quote_from_mid_and_half_spread_bps(
    mid_price: PriceValue,
    half_spread_bps: BpsValue,
) -> SpreadQuote:
    """
    Build a canonical quote from a mid price and a half-spread in bps.
    """
    half_bps = _validate_non_negative_bps(half_spread_bps, field_name="half_spread_bps")
    return quote_from_mid_and_spread_bps(
        mid_price=mid_price,
        spread_bps=2.0 * half_bps,
    )


def quote_from_reference_and_spread_abs(
    reference_price: PriceValue,
    spread_abs: SpreadValue,
) -> SpreadQuote:
    """
    Build a canonical quote from a reference mid price and an absolute full spread.
    """
    mid = _validate_positive_price(reference_price, field_name="reference_price")
    spread = _validate_non_negative_spread(spread_abs, field_name="spread_abs")

    half_spread = 0.5 * spread
    bid = mid - half_spread
    ask = mid + half_spread

    if bid <= 0.0:
        raise ValidationError(
            "Spread too large relative to reference_price; implied bid is non-positive.",
            reference_price=mid,
            spread_abs=spread,
            implied_bid=bid,
        )

    return SpreadQuote(bid=bid, ask=ask)


def apply_half_spread_to_mid(
    mid_price: PriceValue,
    *,
    side: Side | str,
    half_spread_bps: BpsValue,
) -> float:
    """
    Apply a half-spread adjustment directly to a mid/reference price.

    Convention
    ----------
    - buy  -> mid * (1 + half_spread_bps / 10_000)
    - sell -> mid * (1 - half_spread_bps / 10_000)
    """
    mid = _validate_positive_price(mid_price, field_name="mid_price")
    half_bps = _validate_non_negative_bps(half_spread_bps, field_name="half_spread_bps")
    normalized_side = _normalize_side(side)

    spread_fraction = half_bps / BPS_DENOMINATOR
    if normalized_side == Side.BUY:
        return mid * (1.0 + spread_fraction)
    return mid * (1.0 - spread_fraction)


def execution_price_from_mid_and_spread_bps(
    mid_price: PriceValue,
    *,
    side: Side | str,
    spread_bps: BpsValue,
) -> float:
    """
    Return the executable bid/ask price from a mid price and a full spread in bps.
    """
    quote = quote_from_mid_and_spread_bps(mid_price=mid_price, spread_bps=spread_bps)
    return quote.execution_price(side)


# ============================================================================
# SPREAD MODEL INTERFACES
# ============================================================================


class BaseSpreadModel(ABC):
    """
    Abstract interface for spread models.

    Implementations estimate a bid/ask quote around a reference or mid price.
    """

    @abstractmethod
    def quote(
        self,
        reference_price: PriceValue,
        *,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> SpreadQuote:
        """
        Return a canonical bid/ask quote around the reference price.
        """

    def spread_bps(
        self,
        reference_price: PriceValue,
        *,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> float:
        """
        Return the full spread in basis points implied by the model.
        """
        return self.quote(reference_price, timestamp=timestamp).spread_bps

    def half_spread_bps(
        self,
        reference_price: PriceValue,
        *,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> float:
        """
        Return the half-spread in basis points implied by the model.
        """
        return self.quote(reference_price, timestamp=timestamp).half_spread_bps

    def execution_price(
        self,
        reference_price: PriceValue,
        *,
        side: Side | str,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> float:
        """
        Return the executable price for a buy/sell order.
        """
        return self.quote(reference_price, timestamp=timestamp).execution_price(side)


# ============================================================================
# MVP SPREAD MODELS
# ============================================================================


@dataclass(frozen=True)
class FixedSpreadBpsModel(BaseSpreadModel):
    """
    Constant full-spread model expressed in basis points.

    Parameters
    ----------
    spread_bps :
        Full bid/ask spread in basis points.

    Example
    -------
    If spread_bps = 10:
    - half-spread = 5 bps
    - a buy executes at ask = mid + 5 bps
    - a sell executes at bid = mid - 5 bps
    """

    spread_bps_value: BpsValue

    def __post_init__(self) -> None:
        spread_bps = _validate_non_negative_bps(
            self.spread_bps_value,
            field_name="spread_bps_value",
        )
        object.__setattr__(self, "spread_bps_value", spread_bps)

    def quote(
        self,
        reference_price: PriceValue,
        *,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> SpreadQuote:
        del timestamp
        return quote_from_mid_and_spread_bps(
            mid_price=reference_price,
            spread_bps=self.spread_bps_value,
        )


@dataclass(frozen=True)
class FixedHalfSpreadBpsModel(BaseSpreadModel):
    """
    Constant half-spread model expressed in basis points.
    """

    half_spread_bps_value: BpsValue

    def __post_init__(self) -> None:
        half_bps = _validate_non_negative_bps(
            self.half_spread_bps_value,
            field_name="half_spread_bps_value",
        )
        object.__setattr__(self, "half_spread_bps_value", half_bps)

    def quote(
        self,
        reference_price: PriceValue,
        *,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> SpreadQuote:
        del timestamp
        return quote_from_mid_and_half_spread_bps(
            mid_price=reference_price,
            half_spread_bps=self.half_spread_bps_value,
        )


@dataclass(frozen=True)
class RelativeSpreadModel(BaseSpreadModel):
    """
    Spread model using a fixed relative fraction of price.

    Parameters
    ----------
    spread_fraction :
        Full bid/ask spread as a decimal fraction of mid price.
        Example: 0.001 = 10 bps full spread.
    """

    spread_fraction: float

    def __post_init__(self) -> None:
        value = float(self.spread_fraction)
        if pd.isna(value) or value < 0.0:
            raise ValidationError(
                "RelativeSpreadModel.spread_fraction must be non-negative.",
                spread_fraction=self.spread_fraction,
            )
        object.__setattr__(self, "spread_fraction", value)

    def quote(
        self,
        reference_price: PriceValue,
        *,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> SpreadQuote:
        del timestamp
        mid = _validate_positive_price(reference_price, field_name="reference_price")
        spread_abs = mid * self.spread_fraction
        return quote_from_reference_and_spread_abs(
            reference_price=mid,
            spread_abs=spread_abs,
        )

    @property
    def configured_spread_bps(self) -> float:
        return self.spread_fraction * BPS_DENOMINATOR


@dataclass(frozen=True)
class MinMaxSpreadBpsModel(BaseSpreadModel):
    """
    Spread model that clips a dynamic spread estimate between bounds.

    This is useful when an upstream component provides a time-varying spread
    estimate but we still want execution realism guards.

    Parameters
    ----------
    raw_spread_bps :
        Central full-spread estimate in basis points.
    min_spread_bps :
        Lower bound for the full spread.
    max_spread_bps :
        Upper bound for the full spread.
    """

    raw_spread_bps: BpsValue
    min_spread_bps: BpsValue = 0.0
    max_spread_bps: BpsValue = 1_000.0

    def __post_init__(self) -> None:
        raw_value = _validate_non_negative_bps(self.raw_spread_bps, field_name="raw_spread_bps")
        min_value = _validate_non_negative_bps(self.min_spread_bps, field_name="min_spread_bps")
        max_value = _validate_non_negative_bps(self.max_spread_bps, field_name="max_spread_bps")

        if min_value > max_value:
            raise ValidationError(
                "MinMaxSpreadBpsModel requires min_spread_bps <= max_spread_bps.",
                min_spread_bps=min_value,
                max_spread_bps=max_value,
            )

        object.__setattr__(self, "raw_spread_bps", raw_value)
        object.__setattr__(self, "min_spread_bps", min_value)
        object.__setattr__(self, "max_spread_bps", max_value)

    @property
    def clipped_spread_bps(self) -> float:
        return min(max(self.raw_spread_bps, self.min_spread_bps), self.max_spread_bps)

    def quote(
        self,
        reference_price: PriceValue,
        *,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> SpreadQuote:
        del timestamp
        return quote_from_mid_and_spread_bps(
            mid_price=reference_price,
            spread_bps=self.clipped_spread_bps,
        )


__all__ = [
    "SpreadQuote",
    "BaseSpreadModel",
    "FixedSpreadBpsModel",
    "FixedHalfSpreadBpsModel",
    "RelativeSpreadModel",
    "MinMaxSpreadBpsModel",
    "compute_mid_from_bid_ask",
    "compute_spread_abs_from_bid_ask",
    "compute_spread_bps_from_bid_ask",
    "compute_half_spread_bps_from_bid_ask",
    "quote_from_mid_and_spread_bps",
    "quote_from_mid_and_half_spread_bps",
    "quote_from_reference_and_spread_abs",
    "apply_half_spread_to_mid",
    "execution_price_from_mid_and_spread_bps",
]