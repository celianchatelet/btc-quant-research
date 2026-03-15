
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import pandas as pd

from btc_quant_institutional.core.constants import COL_TIMESTAMP
from btc_quant_institutional.core.exceptions import FillError, ValidationError
from btc_quant_institutional.core.types import MetadataDict, TimestampLike
from btc_quant_institutional.core.utils import to_timestamp
from btc_quant_institutional.domain.fills import FillFrame
from btc_quant_institutional.domain.market_data import MarketDataFrame
from btc_quant_institutional.domain.orders import OrderFrame
from btc_quant_institutional.simulation.broker_simulator import (
    BrokerSimulationStep,
    BrokerSimulator,
    BrokerSimulatorConfig,
)


# ============================================================================
# CONFIG / RESULT OBJECTS
# ============================================================================


@dataclass(frozen=True)
class MarketReplayConfig:
    """
    Configuration for sequential market replay.

    Parameters
    ----------
    step_size_bars :
        Number of new bars revealed to the broker at each replay step.
        The institutional default is 1 for strict bar-by-bar replay.
    start_bar :
        Zero-based starting bar index.
    end_bar :
        Optional inclusive final bar index.
    warmup_bars :
        Optional number of initial bars skipped before replay begins.
        This does not feed bars to the broker; it only shifts the replay start.
    include_empty_steps :
        If False, steps with no processed orders and no fills are omitted from
        the returned step list.
    generated_by :
        Optional provenance tag.
    metadata :
        Extensible replay metadata.
    """

    step_size_bars: int = 1
    start_bar: int = 0
    end_bar: Optional[int] = None
    warmup_bars: int = 0
    include_empty_steps: bool = True
    generated_by: Optional[str] = "simulation.market_replay"
    metadata: MetadataDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.step_size_bars, int) or self.step_size_bars <= 0:
            raise ValidationError(
                "MarketReplayConfig.step_size_bars must be a strictly positive integer.",
                step_size_bars=self.step_size_bars,
            )

        if not isinstance(self.start_bar, int) or self.start_bar < 0:
            raise ValidationError(
                "MarketReplayConfig.start_bar must be a non-negative integer.",
                start_bar=self.start_bar,
            )

        if self.end_bar is not None:
            if not isinstance(self.end_bar, int) or self.end_bar < 0:
                raise ValidationError(
                    "MarketReplayConfig.end_bar must be a non-negative integer when provided.",
                    end_bar=self.end_bar,
                )

        if not isinstance(self.warmup_bars, int) or self.warmup_bars < 0:
            raise ValidationError(
                "MarketReplayConfig.warmup_bars must be a non-negative integer.",
                warmup_bars=self.warmup_bars,
            )


@dataclass(frozen=True)
class MarketReplayStep:
    """
    One sequential replay step.

    Parameters
    ----------
    step_index :
        Zero-based replay step index.
    bar_start :
        Inclusive starting bar index of the revealed chunk.
    bar_end :
        Inclusive ending bar index of the revealed chunk.
    revealed_market_data :
        Canonical market-data chunk revealed at this step.
    broker_step :
        Broker processing result for the revealed chunk.
    metadata :
        Extensible metadata.
    """

    step_index: int
    bar_start: int
    bar_end: int
    revealed_market_data: MarketDataFrame
    broker_step: BrokerSimulationStep
    metadata: MetadataDict = field(default_factory=dict)

    @property
    def replay_timestamp(self) -> pd.Timestamp:
        return self.revealed_market_data.end_timestamp

    @property
    def n_revealed_bars(self) -> int:
        return self.revealed_market_data.n_rows

    @property
    def fill_count(self) -> int:
        return self.broker_step.fill_count

    def to_dict(self) -> dict[str, object]:
        return {
            "step_index": self.step_index,
            "bar_start": self.bar_start,
            "bar_end": self.bar_end,
            "replay_timestamp": self.replay_timestamp,
            "n_revealed_bars": self.n_revealed_bars,
            "processed_order_count": self.broker_step.processed_order_count,
            "fill_count": self.broker_step.fill_count,
            "updated_order_count": self.broker_step.updated_order_count,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class MarketReplayResult:
    """
    Final result of a full market replay run.
    """

    broker: BrokerSimulator
    steps: tuple[MarketReplayStep, ...]
    order_frame: OrderFrame
    final_fill_frame: Optional[FillFrame]
    replay_start_bar: int
    replay_end_bar: int
    metadata: MetadataDict = field(default_factory=dict)

    @property
    def step_count(self) -> int:
        return len(self.steps)

    @property
    def total_fill_count(self) -> int:
        return sum(step.fill_count for step in self.steps)

    @property
    def has_fills(self) -> bool:
        return self.final_fill_frame is not None

    @property
    def final_timestamp(self) -> Optional[pd.Timestamp]:
        if not self.steps:
            return None
        return self.steps[-1].replay_timestamp

    def to_dict(self) -> dict[str, object]:
        return {
            "step_count": self.step_count,
            "total_fill_count": self.total_fill_count,
            "has_fills": self.has_fills,
            "replay_start_bar": self.replay_start_bar,
            "replay_end_bar": self.replay_end_bar,
            "final_timestamp": self.final_timestamp,
            "broker_status_counts": self.broker.status_counts(),
            "metadata": dict(self.metadata),
        }


# ============================================================================
# INTERNAL HELPERS
# ============================================================================


def _slice_market_data_by_iloc(
    market_data: MarketDataFrame,
    *,
    start_idx: int,
    end_idx_inclusive: int,
) -> MarketDataFrame:
    if start_idx < 0 or end_idx_inclusive < start_idx:
        raise ValidationError(
            "Invalid market-data iloc slice for replay.",
            start_idx=start_idx,
            end_idx_inclusive=end_idx_inclusive,
        )

    df = market_data.data.iloc[start_idx : end_idx_inclusive + 1].reset_index(drop=True)
    if df.empty:
        raise FillError(
            "Market replay slice produced an empty market-data chunk.",
            start_idx=start_idx,
            end_idx_inclusive=end_idx_inclusive,
        )

    return MarketDataFrame(
        data=df,
        metadata=market_data.metadata,
        validate_strict=market_data.validate_strict,
    )


def _resolve_replay_bounds(
    market_data: MarketDataFrame,
    config: MarketReplayConfig,
) -> tuple[int, int]:
    if market_data.n_rows == 0:
        raise FillError("Cannot replay an empty MarketDataFrame.")

    replay_start = max(config.start_bar, config.warmup_bars)
    replay_end = market_data.n_rows - 1 if config.end_bar is None else min(config.end_bar, market_data.n_rows - 1)

    if replay_start >= market_data.n_rows:
        raise ValidationError(
            "Replay start is outside the available market-data range.",
            replay_start=replay_start,
            n_rows=market_data.n_rows,
        )

    if replay_end < replay_start:
        raise ValidationError(
            "Resolved replay_end is earlier than replay_start.",
            replay_start=replay_start,
            replay_end=replay_end,
        )

    return replay_start, replay_end


# ============================================================================
# CORE ENGINE
# ============================================================================


class MarketReplayEngine:
    """
    Deterministic sequential market replay engine.

    The engine accepts an initial order set, loads it into a broker simulator,
    and then reveals market data chunk by chunk to that broker.
    """

    def __init__(
        self,
        *,
        replay_config: Optional[MarketReplayConfig] = None,
        broker_config: Optional[BrokerSimulatorConfig] = None,
    ) -> None:
        self.replay_config = replay_config or MarketReplayConfig()
        self.broker_config = broker_config or BrokerSimulatorConfig()

    def replay(
        self,
        order_frame: OrderFrame,
        market_data: MarketDataFrame,
        *,
        accepted_at: Optional[TimestampLike] = None,
        fill_set_version: Optional[str] = None,
        metadata: Optional[MetadataDict] = None,
        validate_strict: bool = True,
        require_order_ids_subset: bool = True,
    ) -> MarketReplayResult:
        """
        Run a full sequential market replay.

        Notes
        -----
        The broker only sees the newly revealed chunk at each step, which keeps
        the replay temporally causal and reproducible.
        """
        if order_frame.n_rows == 0:
            raise ValidationError("MarketReplayEngine.replay requires a non-empty OrderFrame.")

        replay_start, replay_end = _resolve_replay_bounds(market_data, self.replay_config)

        broker = BrokerSimulator(config=self.broker_config)
        broker.accept_order_frame(
            order_frame,
            accepted_at=accepted_at or market_data.data.iloc[replay_start][COL_TIMESTAMP],
            metadata={
                "accepted_via_market_replay": True,
                "replay_start_bar": replay_start,
                "replay_end_bar": replay_end,
            },
        )

        steps: list[MarketReplayStep] = []
        step_index = 0
        chunk_start = replay_start

        while chunk_start <= replay_end:
            chunk_end = min(
                chunk_start + self.replay_config.step_size_bars - 1,
                replay_end,
            )
            chunk = _slice_market_data_by_iloc(
                market_data,
                start_idx=chunk_start,
                end_idx_inclusive=chunk_end,
            )

            broker_step = broker.process_market_data(chunk)

            replay_step = MarketReplayStep(
                step_index=step_index,
                bar_start=chunk_start,
                bar_end=chunk_end,
                revealed_market_data=chunk,
                broker_step=broker_step,
                metadata={
                    "generated_by": self.replay_config.generated_by,
                    **dict(self.replay_config.metadata),
                },
            )

            if self.replay_config.include_empty_steps or broker_step.processed_order_count > 0 or broker_step.fill_count > 0:
                steps.append(replay_step)

            step_index += 1
            chunk_start = chunk_end + 1

        final_fill_frame: Optional[FillFrame]
        if broker.fills():
            final_fill_frame = broker.to_fill_frame(
                order_frame=order_frame,
                generated_by=self.replay_config.generated_by,
                fill_set_version=fill_set_version,
                metadata=metadata,
                validate_strict=validate_strict,
                require_order_ids_subset=require_order_ids_subset,
            )
        else:
            final_fill_frame = None

        return MarketReplayResult(
            broker=broker,
            steps=tuple(steps),
            order_frame=order_frame,
            final_fill_frame=final_fill_frame,
            replay_start_bar=replay_start,
            replay_end_bar=replay_end,
            metadata={
                "generated_by": self.replay_config.generated_by,
                "step_size_bars": self.replay_config.step_size_bars,
                "warmup_bars": self.replay_config.warmup_bars,
                **dict(self.replay_config.metadata),
            },
        )


# ============================================================================
# CONVENIENCE HELPERS
# ============================================================================


def replay_market(
    order_frame: OrderFrame,
    market_data: MarketDataFrame,
    *,
    replay_config: Optional[MarketReplayConfig] = None,
    broker_config: Optional[BrokerSimulatorConfig] = None,
    accepted_at: Optional[TimestampLike] = None,
    fill_set_version: Optional[str] = None,
    metadata: Optional[MetadataDict] = None,
    validate_strict: bool = True,
    require_order_ids_subset: bool = True,
) -> MarketReplayResult:
    """
    Convenience wrapper around ``MarketReplayEngine.replay``.
    """
    engine = MarketReplayEngine(
        replay_config=replay_config,
        broker_config=broker_config,
    )
    return engine.replay(
        order_frame,
        market_data,
        accepted_at=accepted_at,
        fill_set_version=fill_set_version,
        metadata=metadata,
        validate_strict=validate_strict,
        require_order_ids_subset=require_order_ids_subset,
    )


__all__ = [
    "MarketReplayConfig",
    "MarketReplayStep",
    "MarketReplayResult",
    "MarketReplayEngine",
    "replay_market",
]