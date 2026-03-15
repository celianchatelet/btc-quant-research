from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import pandas as pd

from btc_quant_institutional.core.enums import OrderStatus, OrderType, Side, TimeInForce
from btc_quant_institutional.core.exceptions import OrderError, ValidationError
from btc_quant_institutional.core.types import (
    MetadataDict,
    NotionalValue,
    PriceValue,
    QuantityValue,
    TimestampLike,
)
from btc_quant_institutional.core.utils import to_timestamp
from btc_quant_institutional.domain.orders import (
    Order,
    OrderFrame,
    order_from_trading_signal,
)
from btc_quant_institutional.domain.signals import SignalFrame, TradingSignal


@dataclass(frozen=True)
class ExecutionOrderRequest:
    timestamp: TimestampLike
    side: Side | str
    quantity: QuantityValue
    order_type: OrderType | str = OrderType.MARKET
    time_in_force: TimeInForce | str = TimeInForce.GTC
    limit_price: Optional[PriceValue] = None
    stop_price: Optional[PriceValue] = None
    notional: Optional[NotionalValue] = None
    signal_name: Optional[str] = None
    decision_lag_bars: int = 1
    reason: Optional[str] = None
    tag: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", to_timestamp(self.timestamp, utc=True))

        if not isinstance(self.side, Side):
            object.__setattr__(self, "side", Side(str(self.side).lower()))

        if not isinstance(self.order_type, OrderType):
            object.__setattr__(self, "order_type", OrderType(str(self.order_type).lower()))

        if not isinstance(self.time_in_force, TimeInForce):
            object.__setattr__(self, "time_in_force", TimeInForce(str(self.time_in_force).lower()))

        quantity_value = float(self.quantity)
        if pd.isna(quantity_value) or quantity_value <= 0:
            raise ValidationError(
                "ExecutionOrderRequest.quantity must be strictly positive.",
                quantity=self.quantity,
            )
        object.__setattr__(self, "quantity", quantity_value)

        if self.notional is not None:
            notional_value = float(self.notional)
            if pd.isna(notional_value) or notional_value <= 0:
                raise ValidationError(
                    "ExecutionOrderRequest.notional must be strictly positive when provided.",
                    notional=self.notional,
                )
            object.__setattr__(self, "notional", notional_value)

        if self.limit_price is not None:
            limit_price_value = float(self.limit_price)
            if pd.isna(limit_price_value) or limit_price_value <= 0:
                raise ValidationError(
                    "ExecutionOrderRequest.limit_price must be strictly positive when provided.",
                    limit_price=self.limit_price,
                )
            object.__setattr__(self, "limit_price", limit_price_value)

        if self.stop_price is not None:
            stop_price_value = float(self.stop_price)
            if pd.isna(stop_price_value) or stop_price_value <= 0:
                raise ValidationError(
                    "ExecutionOrderRequest.stop_price must be strictly positive when provided.",
                    stop_price=self.stop_price,
                )
            object.__setattr__(self, "stop_price", stop_price_value)

        if not isinstance(self.decision_lag_bars, int):
            raise ValidationError(
                "ExecutionOrderRequest.decision_lag_bars must be an integer.",
                decision_lag_bars=self.decision_lag_bars,
                received_type=type(self.decision_lag_bars).__name__,
            )
        if self.decision_lag_bars < 0:
            raise ValidationError(
                "ExecutionOrderRequest.decision_lag_bars must be >= 0.",
                decision_lag_bars=self.decision_lag_bars,
            )

        if self.order_type == OrderType.MARKET:
            if self.limit_price is not None or self.stop_price is not None:
                raise ValidationError(
                    "Market execution requests must not define limit_price or stop_price.",
                    limit_price=self.limit_price,
                    stop_price=self.stop_price,
                )

        if self.order_type == OrderType.LIMIT and self.limit_price is None:
            raise ValidationError("Limit execution requests require limit_price.")

        if self.order_type == OrderType.STOP and self.stop_price is None:
            raise ValidationError("Stop execution requests require stop_price.")

        if self.order_type == OrderType.STOP_LIMIT:
            if self.limit_price is None or self.stop_price is None:
                raise ValidationError(
                    "Stop-limit execution requests require both limit_price and stop_price."
                )

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp": self.timestamp,
            "side": self.side.value,
            "quantity": self.quantity,
            "order_type": self.order_type.value,
            "time_in_force": self.time_in_force.value,
            "limit_price": self.limit_price,
            "stop_price": self.stop_price,
            "notional": self.notional,
            "signal_name": self.signal_name,
            "decision_lag_bars": self.decision_lag_bars,
            "reason": self.reason,
            "tag": self.tag,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class OrderTranslationConfig:
    quantity: QuantityValue
    order_type: OrderType | str = OrderType.MARKET
    time_in_force: TimeInForce | str = TimeInForce.GTC
    default_status: OrderStatus | str = OrderStatus.CREATED
    submit_immediately: bool = True
    created_at_mode: str = "timestamp"
    order_id_prefix: str = "ord"
    reason: Optional[str] = None
    tag: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        quantity_value = float(self.quantity)
        if pd.isna(quantity_value) or quantity_value <= 0:
            raise ValidationError(
                "OrderTranslationConfig.quantity must be strictly positive.",
                quantity=self.quantity,
            )
        object.__setattr__(self, "quantity", quantity_value)

        if not isinstance(self.order_type, OrderType):
            object.__setattr__(self, "order_type", OrderType(str(self.order_type).lower()))

        if not isinstance(self.time_in_force, TimeInForce):
            object.__setattr__(self, "time_in_force", TimeInForce(str(self.time_in_force).lower()))

        if not isinstance(self.default_status, OrderStatus):
            object.__setattr__(self, "default_status", OrderStatus(str(self.default_status).lower()))

        created_at_mode_value = str(self.created_at_mode).strip().lower()
        if created_at_mode_value not in {"timestamp", "submission", "none"}:
            raise ValidationError(
                "OrderTranslationConfig.created_at_mode must be one of: "
                "'timestamp', 'submission', 'none'.",
                created_at_mode=self.created_at_mode,
            )
        object.__setattr__(self, "created_at_mode", created_at_mode_value)

        prefix_value = str(self.order_id_prefix).strip()
        if not prefix_value:
            raise ValidationError("OrderTranslationConfig.order_id_prefix must be non-empty.")
        object.__setattr__(self, "order_id_prefix", prefix_value)


class OrderIdGenerator:
    def __init__(self, prefix: str = "ord", start: int = 1) -> None:
        prefix_value = str(prefix).strip()
        if not prefix_value:
            raise ValidationError("OrderIdGenerator.prefix must be non-empty.")
        if start <= 0:
            raise ValidationError("OrderIdGenerator.start must be strictly positive.", start=start)

        self._prefix = prefix_value
        self._next_value = int(start)

    @property
    def prefix(self) -> str:
        return self._prefix

    def next(self) -> str:
        order_id = f"{self._prefix}-{self._next_value:06d}"
        self._next_value += 1
        return order_id

    def peek(self) -> str:
        return f"{self._prefix}-{self._next_value:06d}"


_TIMEFRAME_TO_TIMEDELTA: dict[str, pd.Timedelta] = {
    "1m": pd.Timedelta(minutes=1),
    "5m": pd.Timedelta(minutes=5),
    "15m": pd.Timedelta(minutes=15),
    "30m": pd.Timedelta(minutes=30),
    "1h": pd.Timedelta(hours=1),
    "4h": pd.Timedelta(hours=4),
    "1d": pd.Timedelta(days=1),
    "1w": pd.Timedelta(weeks=1),
}


def timeframe_to_timedelta(timeframe: str) -> pd.Timedelta:
    timeframe_value = str(timeframe).strip().lower()
    if timeframe_value not in _TIMEFRAME_TO_TIMEDELTA:
        raise ValidationError(
            "Unsupported timeframe for execution timing conversion.",
            timeframe=timeframe,
            supported_timeframes=sorted(_TIMEFRAME_TO_TIMEDELTA.keys()),
        )
    return _TIMEFRAME_TO_TIMEDELTA[timeframe_value]


def compute_submission_timestamp(
    timestamp: TimestampLike,
    *,
    timeframe: str,
    decision_lag_bars: int,
) -> pd.Timestamp:
    if not isinstance(decision_lag_bars, int):
        raise ValidationError(
            "decision_lag_bars must be an integer.",
            decision_lag_bars=decision_lag_bars,
            received_type=type(decision_lag_bars).__name__,
        )
    if decision_lag_bars < 0:
        raise ValidationError(
            "decision_lag_bars must be >= 0.",
            decision_lag_bars=decision_lag_bars,
        )

    ts = to_timestamp(timestamp, utc=True)
    return ts + decision_lag_bars * timeframe_to_timedelta(timeframe)


def order_request_from_signal(
    signal: TradingSignal,
    *,
    quantity: QuantityValue,
    order_type: OrderType | str = OrderType.MARKET,
    time_in_force: TimeInForce | str = TimeInForce.GTC,
    limit_price: Optional[PriceValue] = None,
    stop_price: Optional[PriceValue] = None,
    notional: Optional[NotionalValue] = None,
    reason: Optional[str] = None,
    tag: Optional[str] = None,
    metadata: Optional[MetadataDict] = None,
) -> ExecutionOrderRequest:
    signal_side = getattr(signal.side, "value", str(signal.side)).lower()

    if signal_side == "long":
        side = Side.BUY
    elif signal_side == "short":
        side = Side.SELL
    else:
        raise OrderError(
            "Cannot derive an executable order request from a flat signal.",
            signal_name=signal.name,
            signal_side=signal_side,
        )

    merged_metadata = dict(signal.metadata)
    if metadata:
        merged_metadata.update(metadata)

    return ExecutionOrderRequest(
        timestamp=signal.timestamp,
        side=side,
        quantity=quantity,
        order_type=order_type,
        time_in_force=time_in_force,
        limit_price=limit_price,
        stop_price=stop_price,
        notional=notional,
        signal_name=signal.name,
        decision_lag_bars=signal.decision_lag_bars,
        reason=reason,
        tag=tag,
        metadata=merged_metadata,
    )


def order_from_request(
    request: ExecutionOrderRequest,
    *,
    order_id: str,
    symbol: str,
    timeframe: str,
    exchange,
    status: OrderStatus | str = OrderStatus.CREATED,
    created_at_mode: str = "timestamp",
    submit_immediately: bool = True,
) -> Order:
    created_at_mode_value = str(created_at_mode).strip().lower()
    if created_at_mode_value not in {"timestamp", "submission", "none"}:
        raise ValidationError(
            "created_at_mode must be one of: 'timestamp', 'submission', 'none'.",
            created_at_mode=created_at_mode,
        )

    submission_ts = compute_submission_timestamp(
        request.timestamp,
        timeframe=timeframe,
        decision_lag_bars=request.decision_lag_bars,
    )
    created_at: Optional[pd.Timestamp]
    if created_at_mode_value == "timestamp":
        created_at = request.timestamp
    elif created_at_mode_value == "submission":
        created_at = submission_ts
    else:
        created_at = None

    submitted_at = submission_ts if submit_immediately else None

    return Order(
        timestamp=request.timestamp,
        order_id=order_id,
        side=request.side,
        order_type=request.order_type,
        quantity=request.quantity,
        symbol=symbol,
        timeframe=timeframe,
        exchange=exchange,
        status=status,
        notional=request.notional,
        limit_price=request.limit_price,
        stop_price=request.stop_price,
        time_in_force=request.time_in_force,
        signal_name=request.signal_name,
        created_at=created_at,
        submitted_at=submitted_at,
        expires_at=None,
        reason=request.reason,
        tag=request.tag,
        metadata=dict(request.metadata),
    )


def order_from_signal(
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
    created_at_mode: str = "timestamp",
    submit_immediately: bool = True,
    reason: Optional[str] = None,
    tag: Optional[str] = None,
    metadata: Optional[MetadataDict] = None,
) -> Order:
    base_order = order_from_trading_signal(
        signal,
        order_id=order_id,
        quantity=quantity,
        order_type=order_type,
        status=status,
        time_in_force=time_in_force,
        limit_price=limit_price,
        stop_price=stop_price,
        notional=notional,
        created_at=None,
        submitted_at=None,
        expires_at=None,
        reason=reason,
        tag=tag,
        metadata=metadata,
    )

    created_at_mode_value = str(created_at_mode).strip().lower()
    if created_at_mode_value not in {"timestamp", "submission", "none"}:
        raise ValidationError(
            "created_at_mode must be one of: 'timestamp', 'submission', 'none'.",
            created_at_mode=created_at_mode,
        )

    submission_ts = compute_submission_timestamp(
        signal.timestamp,
        timeframe=signal.timeframe,
        decision_lag_bars=signal.decision_lag_bars,
    )

    if created_at_mode_value == "timestamp":
        created_at = signal.timestamp
    elif created_at_mode_value == "submission":
        created_at = submission_ts
    else:
        created_at = None

    return Order(
        timestamp=base_order.timestamp,
        order_id=base_order.order_id,
        side=base_order.side,
        order_type=base_order.order_type,
        quantity=base_order.quantity,
        symbol=base_order.symbol,
        timeframe=base_order.timeframe,
        exchange=base_order.exchange,
        status=base_order.status,
        notional=base_order.notional,
        limit_price=base_order.limit_price,
        stop_price=base_order.stop_price,
        time_in_force=base_order.time_in_force,
        signal_name=base_order.signal_name,
        created_at=created_at,
        submitted_at=submission_ts if submit_immediately else None,
        expires_at=None,
        reason=base_order.reason,
        tag=base_order.tag,
        metadata=dict(base_order.metadata),
    )


def _signal_frame_to_trading_signals(signal_frame: SignalFrame) -> list[TradingSignal]:
    """
    Convert the whole SignalFrame into TradingSignal objects.

    Important
    ---------
    SignalFrame does not expose `to_signals()`.
    The canonical API is `to_trading_signals(signal_name)`.
    """
    signals: list[TradingSignal] = []

    for signal_name in signal_frame.signal_names:
        signals.extend(signal_frame.to_trading_signals(signal_name))

    signals.sort(key=lambda signal: (signal.timestamp, signal.name))
    return signals


def orders_from_signal_frame(
    signal_frame: SignalFrame,
    *,
    quantity: QuantityValue,
    order_type: OrderType | str = OrderType.MARKET,
    status: OrderStatus | str = OrderStatus.CREATED,
    time_in_force: TimeInForce | str = TimeInForce.GTC,
    created_at_mode: str = "timestamp",
    submit_immediately: bool = True,
    order_id_prefix: str = "ord",
    start_sequence: int = 1,
    skip_flat: bool = True,
    skip_zero_values: bool = True,
    reason: Optional[str] = None,
    tag: Optional[str] = None,
    metadata: Optional[MetadataDict] = None,
) -> list[Order]:
    generator = OrderIdGenerator(prefix=order_id_prefix, start=start_sequence)
    orders: list[Order] = []

    for signal in _signal_frame_to_trading_signals(signal_frame):
        signal_side = getattr(signal.side, "value", str(signal.side)).lower()
        if signal_side == "flat":
            if skip_flat:
                continue
            raise OrderError(
                "Encountered flat signal while translating SignalFrame to orders.",
                signal_name=signal.name,
                timestamp=signal.timestamp,
            )

        if skip_zero_values and float(signal.value) == 0.0:
            continue

        orders.append(
            order_from_signal(
                signal,
                order_id=generator.next(),
                quantity=quantity,
                order_type=order_type,
                status=status,
                time_in_force=time_in_force,
                created_at_mode=created_at_mode,
                submit_immediately=submit_immediately,
                reason=reason,
                tag=tag,
                metadata=metadata,
            )
        )

    return orders


def order_frame_from_signal_frame(
    signal_frame: SignalFrame,
    *,
    quantity: QuantityValue,
    order_type: OrderType | str = OrderType.MARKET,
    status: OrderStatus | str = OrderStatus.CREATED,
    time_in_force: TimeInForce | str = TimeInForce.GTC,
    created_at_mode: str = "timestamp",
    submit_immediately: bool = True,
    order_id_prefix: str = "ord",
    start_sequence: int = 1,
    skip_flat: bool = True,
    skip_zero_values: bool = True,
    reason: Optional[str] = None,
    tag: Optional[str] = None,
    metadata: Optional[MetadataDict] = None,
    generated_by: Optional[str] = None,
    order_set_version: Optional[str] = None,
    validate_strict: bool = True,
) -> OrderFrame:
    orders = orders_from_signal_frame(
        signal_frame,
        quantity=quantity,
        order_type=order_type,
        status=status,
        time_in_force=time_in_force,
        created_at_mode=created_at_mode,
        submit_immediately=submit_immediately,
        order_id_prefix=order_id_prefix,
        start_sequence=start_sequence,
        skip_flat=skip_flat,
        skip_zero_values=skip_zero_values,
        reason=reason,
        tag=tag,
        metadata=metadata,
    )

    if not orders:
        raise OrderError(
            "SignalFrame translation produced no executable orders.",
            skip_flat=skip_flat,
            skip_zero_values=skip_zero_values,
        )

    return OrderFrame.from_orders(
        orders,
        asset=signal_frame.metadata.asset,
        quote_currency=signal_frame.metadata.quote_currency,
        timezone=signal_frame.metadata.timezone,
        dataset_name=signal_frame.metadata.dataset_name,
        source=signal_frame.metadata.source,
        generated_by=generated_by,
        order_set_version=order_set_version,
        metadata=metadata,
        validate_strict=validate_strict,
    )


def order_for_target_position_change(
    *,
    timestamp: TimestampLike,
    symbol: str,
    timeframe: str,
    exchange,
    current_quantity: float,
    target_quantity: float,
    order_id: str,
    order_type: OrderType | str = OrderType.MARKET,
    time_in_force: TimeInForce | str = TimeInForce.GTC,
    status: OrderStatus | str = OrderStatus.CREATED,
    created_at_mode: str = "timestamp",
    submit_immediately: bool = True,
    decision_lag_bars: int = 1,
    reason: Optional[str] = None,
    tag: Optional[str] = None,
    metadata: Optional[MetadataDict] = None,
) -> Optional[Order]:
    current_qty = float(current_quantity)
    target_qty = float(target_quantity)
    delta = target_qty - current_qty

    if pd.isna(current_qty) or pd.isna(target_qty):
        raise ValidationError(
            "current_quantity and target_quantity must be finite.",
            current_quantity=current_quantity,
            target_quantity=target_quantity,
        )

    if delta == 0.0:
        return None

    side = Side.BUY if delta > 0 else Side.SELL
    request = ExecutionOrderRequest(
        timestamp=timestamp,
        side=side,
        quantity=abs(delta),
        order_type=order_type,
        time_in_force=time_in_force,
        decision_lag_bars=decision_lag_bars,
        reason=reason,
        tag=tag,
        metadata=metadata or {},
    )
    return order_from_request(
        request,
        order_id=order_id,
        symbol=symbol,
        timeframe=timeframe,
        exchange=exchange,
        status=status,
        created_at_mode=created_at_mode,
        submit_immediately=submit_immediately,
    )


class SignalOrderTranslator:
    def __init__(self, config: OrderTranslationConfig) -> None:
        self.config = config
        self._id_generator = OrderIdGenerator(prefix=config.order_id_prefix)

    def next_order_id(self) -> str:
        return self._id_generator.next()

    def translate_signal(
        self,
        signal: TradingSignal,
        *,
        limit_price: Optional[PriceValue] = None,
        stop_price: Optional[PriceValue] = None,
        notional: Optional[NotionalValue] = None,
        reason: Optional[str] = None,
        tag: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
    ) -> Order:
        merged_metadata = dict(self.config.metadata)
        if metadata:
            merged_metadata.update(metadata)

        return order_from_signal(
            signal,
            order_id=self._id_generator.next(),
            quantity=self.config.quantity,
            order_type=self.config.order_type,
            status=self.config.default_status,
            time_in_force=self.config.time_in_force,
            limit_price=limit_price,
            stop_price=stop_price,
            notional=notional,
            created_at_mode=self.config.created_at_mode,
            submit_immediately=self.config.submit_immediately,
            reason=reason if reason is not None else self.config.reason,
            tag=tag if tag is not None else self.config.tag,
            metadata=merged_metadata,
        )

    def translate_signals(
        self,
        signals: Sequence[TradingSignal] | Iterable[TradingSignal],
        *,
        skip_flat: bool = True,
        skip_zero_values: bool = True,
    ) -> list[Order]:
        orders: list[Order] = []
        for signal in signals:
            signal_side = getattr(signal.side, "value", str(signal.side)).lower()
            if signal_side == "flat":
                if skip_flat:
                    continue
                raise OrderError(
                    "Encountered flat signal while translating signals.",
                    signal_name=signal.name,
                    timestamp=signal.timestamp,
                )
            if skip_zero_values and float(signal.value) == 0.0:
                continue
            orders.append(self.translate_signal(signal))
        return orders

    def translate_signal_frame(
        self,
        signal_frame: SignalFrame,
        *,
        skip_flat: bool = True,
        skip_zero_values: bool = True,
        generated_by: Optional[str] = None,
        order_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
    ) -> OrderFrame:
        orders = self.translate_signals(
            _signal_frame_to_trading_signals(signal_frame),
            skip_flat=skip_flat,
            skip_zero_values=skip_zero_values,
        )
        if not orders:
            raise OrderError(
                "SignalOrderTranslator produced no executable orders from SignalFrame.",
                skip_flat=skip_flat,
                skip_zero_values=skip_zero_values,
            )

        merged_metadata = dict(self.config.metadata)
        if metadata:
            merged_metadata.update(metadata)

        return OrderFrame.from_orders(
            orders,
            asset=signal_frame.metadata.asset,
            quote_currency=signal_frame.metadata.quote_currency,
            timezone=signal_frame.metadata.timezone,
            dataset_name=signal_frame.metadata.dataset_name,
            source=signal_frame.metadata.source,
            generated_by=generated_by,
            order_set_version=order_set_version,
            metadata=merged_metadata,
            validate_strict=validate_strict,
        )


__all__ = [
    "ExecutionOrderRequest",
    "OrderTranslationConfig",
    "OrderIdGenerator",
    "SignalOrderTranslator",
    "compute_submission_timestamp",
    "timeframe_to_timedelta",
    "order_request_from_signal",
    "order_from_request",
    "order_from_signal",
    "orders_from_signal_frame",
    "order_frame_from_signal_frame",
    "order_for_target_position_change",
]