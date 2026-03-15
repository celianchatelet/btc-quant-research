

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd

from btc_quant_institutional.core.constants import (
    DEFAULT_ASSET,
    DEFAULT_EXCHANGE,
    DEFAULT_QUOTE_CURRENCY,
    DEFAULT_SYMBOL,
    DEFAULT_TIMEFRAME,
    DEFAULT_TIMEZONE,
)
from btc_quant_institutional.core.enums import AssetClass, Exchange
from btc_quant_institutional.core.exceptions import BacktestError, ValidationError
from btc_quant_institutional.core.types import MetadataDict, TimestampLike
from btc_quant_institutional.core.utils import filter_none_values, to_timestamp

from btc_quant_institutional.domain.fills import FillFrame
from btc_quant_institutional.domain.orders import OrderFrame
from btc_quant_institutional.domain.portfolio import PortfolioFrame
from btc_quant_institutional.domain.positions import PositionFrame
from btc_quant_institutional.domain.signals import SignalFrame


@dataclass(frozen=True)
class BacktestRunMetadata:
    """
    Metadata describing a backtest run.
    """

    run_id: str
    strategy_name: str
    symbol: str = DEFAULT_SYMBOL
    asset: str = DEFAULT_ASSET
    quote_currency: str = DEFAULT_QUOTE_CURRENCY
    timeframe: str = DEFAULT_TIMEFRAME.lower()
    exchange: Exchange = Exchange(DEFAULT_EXCHANGE)
    asset_class: AssetClass = AssetClass.CRYPTO
    timezone: str = DEFAULT_TIMEZONE
    dataset_name: Optional[str] = None
    config_name: Optional[str] = None
    config_version: Optional[str] = None
    engine_version: Optional[str] = None
    source: Optional[str] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        run_id_value = str(self.run_id).strip()
        if not run_id_value:
            raise ValidationError("BacktestRunMetadata.run_id must be non-empty.")
        object.__setattr__(self, "run_id", run_id_value)

        strategy_name_value = str(self.strategy_name).strip()
        if not strategy_name_value:
            raise ValidationError("BacktestRunMetadata.strategy_name must be non-empty.")
        object.__setattr__(self, "strategy_name", strategy_name_value)

        timeframe_value = str(self.timeframe).strip().lower()
        if not timeframe_value:
            raise ValidationError("BacktestRunMetadata.timeframe must be non-empty.")
        object.__setattr__(self, "timeframe", timeframe_value)

        if not self.symbol or not str(self.symbol).strip():
            raise ValidationError("BacktestRunMetadata.symbol must be non-empty.")

        if not self.asset or not str(self.asset).strip():
            raise ValidationError("BacktestRunMetadata.asset must be non-empty.")

        if not self.quote_currency or not str(self.quote_currency).strip():
            raise ValidationError("BacktestRunMetadata.quote_currency must be non-empty.")

        if not isinstance(self.exchange, Exchange):
            object.__setattr__(self, "exchange", Exchange(str(self.exchange).lower()))

        if not isinstance(self.asset_class, AssetClass):
            object.__setattr__(self, "asset_class", AssetClass(str(self.asset_class).lower()))

        if not self.timezone or not str(self.timezone).strip():
            raise ValidationError("BacktestRunMetadata.timezone must be non-empty.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "strategy_name": self.strategy_name,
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
                    "config_name": self.config_name,
                    "config_version": self.config_version,
                    "engine_version": self.engine_version,
                    "source": self.source,
                }
            ),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class BacktestPeriod:
    """
    Explicit time boundaries for the evaluated backtest period.
    """

    start_timestamp: TimestampLike
    end_timestamp: TimestampLike
    decision_start_timestamp: Optional[TimestampLike] = None
    decision_end_timestamp: Optional[TimestampLike] = None

    def __post_init__(self) -> None:
        start_ts = to_timestamp(self.start_timestamp, utc=True)
        end_ts = to_timestamp(self.end_timestamp, utc=True)

        if end_ts < start_ts:
            raise BacktestError(
                "BacktestPeriod.end_timestamp cannot be earlier than start_timestamp.",
                start_timestamp=start_ts,
                end_timestamp=end_ts,
            )

        object.__setattr__(self, "start_timestamp", start_ts)
        object.__setattr__(self, "end_timestamp", end_ts)

        if self.decision_start_timestamp is not None:
            decision_start_ts = to_timestamp(self.decision_start_timestamp, utc=True)
            if decision_start_ts < start_ts:
                raise BacktestError(
                    "decision_start_timestamp cannot be earlier than start_timestamp.",
                    start_timestamp=start_ts,
                    decision_start_timestamp=decision_start_ts,
                )
            object.__setattr__(self, "decision_start_timestamp", decision_start_ts)

        if self.decision_end_timestamp is not None:
            decision_end_ts = to_timestamp(self.decision_end_timestamp, utc=True)
            if decision_end_ts > end_ts:
                raise BacktestError(
                    "decision_end_timestamp cannot be later than end_timestamp.",
                    end_timestamp=end_ts,
                    decision_end_timestamp=decision_end_ts,
                )
            object.__setattr__(self, "decision_end_timestamp", decision_end_ts)

        if (
            self.decision_start_timestamp is not None
            and self.decision_end_timestamp is not None
            and self.decision_end_timestamp < self.decision_start_timestamp
        ):
            raise BacktestError(
                "decision_end_timestamp cannot be earlier than decision_start_timestamp.",
                decision_start_timestamp=self.decision_start_timestamp,
                decision_end_timestamp=self.decision_end_timestamp,
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
            **filter_none_values(
                {
                    "decision_start_timestamp": self.decision_start_timestamp,
                    "decision_end_timestamp": self.decision_end_timestamp,
                }
            ),
        }


@dataclass(frozen=True)
class BacktestSummary:
    """
    Compact summary metrics for a backtest.

    Notes
    -----
    This object intentionally stays metric-agnostic enough to support
    progressive enrichment later in analytics/performance/metrics.py.
    """

    total_return: Optional[float] = None
    cagr: Optional[float] = None
    volatility: Optional[float] = None
    sharpe: Optional[float] = None
    sortino: Optional[float] = None
    calmar: Optional[float] = None
    max_drawdown: Optional[float] = None
    drawdown_duration: Optional[float] = None
    profit_factor: Optional[float] = None
    expectancy: Optional[float] = None
    hit_rate: Optional[float] = None
    avg_win: Optional[float] = None
    avg_loss: Optional[float] = None
    turnover: Optional[float] = None
    exposure: Optional[float] = None
    skew: Optional[float] = None
    kurtosis: Optional[float] = None
    var_95: Optional[float] = None
    cvar_95: Optional[float] = None
    trade_count: int = 0
    order_count: int = 0
    fill_count: int = 0
    position_count: int = 0
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        for field_name in (
            "total_return",
            "cagr",
            "volatility",
            "sharpe",
            "sortino",
            "calmar",
            "max_drawdown",
            "drawdown_duration",
            "profit_factor",
            "expectancy",
            "hit_rate",
            "avg_win",
            "avg_loss",
            "turnover",
            "exposure",
            "skew",
            "kurtosis",
            "var_95",
            "cvar_95",
        ):
            value = getattr(self, field_name)
            if value is not None:
                value = float(value)
                if pd.isna(value):
                    raise ValidationError(f"BacktestSummary.{field_name} must be finite when provided.")
                object.__setattr__(self, field_name, value)

        for field_name in ("trade_count", "order_count", "fill_count", "position_count"):
            value = int(getattr(self, field_name))
            if value < 0:
                raise ValidationError(f"BacktestSummary.{field_name} must be non-negative.")
            object.__setattr__(self, field_name, value)

    def to_dict(self) -> dict[str, Any]:
        return {
            **filter_none_values(
                {
                    "total_return": self.total_return,
                    "cagr": self.cagr,
                    "volatility": self.volatility,
                    "sharpe": self.sharpe,
                    "sortino": self.sortino,
                    "calmar": self.calmar,
                    "max_drawdown": self.max_drawdown,
                    "drawdown_duration": self.drawdown_duration,
                    "profit_factor": self.profit_factor,
                    "expectancy": self.expectancy,
                    "hit_rate": self.hit_rate,
                    "avg_win": self.avg_win,
                    "avg_loss": self.avg_loss,
                    "turnover": self.turnover,
                    "exposure": self.exposure,
                    "skew": self.skew,
                    "kurtosis": self.kurtosis,
                    "var_95": self.var_95,
                    "cvar_95": self.cvar_95,
                }
            ),
            "trade_count": self.trade_count,
            "order_count": self.order_count,
            "fill_count": self.fill_count,
            "position_count": self.position_count,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class BacktestArtifacts:
    """
    Canonical container for the main time-series artifacts of a backtest.
    """

    signals: Optional[SignalFrame] = None
    orders: Optional[OrderFrame] = None
    fills: Optional[FillFrame] = None
    positions: Optional[PositionFrame] = None
    portfolio: Optional[PortfolioFrame] = None
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        artifacts = [
            ("signals", self.signals),
            ("orders", self.orders),
            ("fills", self.fills),
            ("positions", self.positions),
            ("portfolio", self.portfolio),
        ]
        non_null = [(name, artifact) for name, artifact in artifacts if artifact is not None]

        if not non_null:
            raise ValidationError("BacktestArtifacts must contain at least one artifact.")

        first_artifact = non_null[0][1]
        first_symbol = first_artifact.symbol
        first_timeframe = first_artifact.timeframe
        first_exchange = first_artifact.exchange

        for name, artifact in non_null[1:]:
            if artifact.symbol != first_symbol:
                raise BacktestError(
                    "BacktestArtifacts contains inconsistent symbols.",
                    first_symbol=first_symbol,
                    artifact_name=name,
                    artifact_symbol=artifact.symbol,
                )
            if artifact.timeframe != first_timeframe:
                raise BacktestError(
                    "BacktestArtifacts contains inconsistent timeframes.",
                    first_timeframe=first_timeframe,
                    artifact_name=name,
                    artifact_timeframe=artifact.timeframe,
                )
            if artifact.exchange != first_exchange:
                raise BacktestError(
                    "BacktestArtifacts contains inconsistent exchanges.",
                    first_exchange=first_exchange.value,
                    artifact_name=name,
                    artifact_exchange=artifact.exchange.value,
                )

    @property
    def symbol(self) -> str:
        artifact = self.signals or self.orders or self.fills or self.positions or self.portfolio
        assert artifact is not None
        return artifact.symbol

    @property
    def timeframe(self) -> str:
        artifact = self.signals or self.orders or self.fills or self.positions or self.portfolio
        assert artifact is not None
        return artifact.timeframe

    @property
    def exchange(self) -> Exchange:
        artifact = self.signals or self.orders or self.fills or self.positions or self.portfolio
        assert artifact is not None
        return artifact.exchange

    def to_dict(self) -> dict[str, Any]:
        return {
            "signals_present": self.signals is not None,
            "orders_present": self.orders is not None,
            "fills_present": self.fills is not None,
            "positions_present": self.positions is not None,
            "portfolio_present": self.portfolio is not None,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class BacktestResult:
    """
    Canonical backtest result object.

    This is the main domain object passed from the backtest layer to
    validation, analytics, reporting, and experiment storage.
    """

    metadata: BacktestRunMetadata
    period: BacktestPeriod
    summary: BacktestSummary
    artifacts: BacktestArtifacts
    is_success: bool = True
    warnings: tuple[str, ...] = field(default_factory=tuple)
    notes: tuple[str, ...] = field(default_factory=tuple)
    metadata_extra: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        warnings_tuple = tuple(str(item).strip() for item in self.warnings if str(item).strip())
        notes_tuple = tuple(str(item).strip() for item in self.notes if str(item).strip())
        object.__setattr__(self, "warnings", warnings_tuple)
        object.__setattr__(self, "notes", notes_tuple)

        if self.metadata.symbol != self.artifacts.symbol:
            raise BacktestError(
                "BacktestResult metadata symbol differs from artifacts symbol.",
                metadata_symbol=self.metadata.symbol,
                artifacts_symbol=self.artifacts.symbol,
            )

        if self.metadata.timeframe != self.artifacts.timeframe:
            raise BacktestError(
                "BacktestResult metadata timeframe differs from artifacts timeframe.",
                metadata_timeframe=self.metadata.timeframe,
                artifacts_timeframe=self.artifacts.timeframe,
            )

        if self.metadata.exchange != self.artifacts.exchange:
            raise BacktestError(
                "BacktestResult metadata exchange differs from artifacts exchange.",
                metadata_exchange=self.metadata.exchange.value,
                artifacts_exchange=self.artifacts.exchange.value,
            )

        portfolio = self.artifacts.portfolio
        if portfolio is not None:
            portfolio_start = portfolio.start_timestamp
            portfolio_end = portfolio.end_timestamp
            if portfolio_start < self.period.start_timestamp:
                raise BacktestError(
                    "Portfolio artifact starts before declared backtest period.",
                    portfolio_start=portfolio_start,
                    period_start=self.period.start_timestamp,
                )
            if portfolio_end > self.period.end_timestamp:
                raise BacktestError(
                    "Portfolio artifact ends after declared backtest period.",
                    portfolio_end=portfolio_end,
                    period_end=self.period.end_timestamp,
                )

    @property
    def run_id(self) -> str:
        return self.metadata.run_id

    @property
    def strategy_name(self) -> str:
        return self.metadata.strategy_name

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
    def has_portfolio(self) -> bool:
        return self.artifacts.portfolio is not None

    @property
    def has_fills(self) -> bool:
        return self.artifacts.fills is not None

    @property
    def latest_equity(self) -> Optional[float]:
        if self.artifacts.portfolio is None:
            return None
        return self.artifacts.portfolio.latest_equity()

    @property
    def latest_total_pnl(self) -> Optional[float]:
        if self.artifacts.portfolio is None:
            return None
        return self.artifacts.portfolio.latest_total_pnl()

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata.to_dict(),
            "period": self.period.to_dict(),
            "summary": self.summary.to_dict(),
            "artifacts": self.artifacts.to_dict(),
            "is_success": self.is_success,
            "warnings": list(self.warnings),
            "notes": list(self.notes),
            "metadata_extra": dict(self.metadata_extra),
        }