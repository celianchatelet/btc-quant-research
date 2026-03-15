
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Optional

import pandas as pd

from btc_quant_institutional.core.constants import (
    COL_CLOSE,
    COL_HIGH,
    COL_LOW,
    COL_OPEN,
    COL_VOLUME,
    OHLCV_COLUMNS,
)
from btc_quant_institutional.core.exceptions import DataCleaningError, ValidationError
from btc_quant_institutional.core.types import ColumnList, MetadataDict
from btc_quant_institutional.core.utils import ensure_columns, filter_none_values, safe_copy_df


INVALID_POLICY_RAISE = "raise"
INVALID_POLICY_DROP = "drop"
INVALID_POLICY_REPAIR = "repair"
INVALID_POLICY_CLIP_ZERO = "clip_zero"

SUPPORTED_INVALID_POLICIES = {
    INVALID_POLICY_RAISE,
    INVALID_POLICY_DROP,
    INVALID_POLICY_REPAIR,
    INVALID_POLICY_CLIP_ZERO,
}


@dataclass(frozen=True)
class CandleCleaningReport:
    """
    Deterministic summary of the candle-cleaning step.
    """

    input_rows: int
    output_rows: int
    renamed_columns: dict[str, str] = field(default_factory=dict)
    numeric_coercion_null_counts: dict[str, int] = field(default_factory=dict)
    float_cast_columns: list[str] = field(default_factory=list)
    dropped_invalid_price_rows: int = 0
    dropped_invalid_volume_rows: int = 0
    dropped_inconsistent_candle_rows: int = 0
    repaired_inconsistent_candle_rows: int = 0
    clipped_negative_volume_rows: int = 0
    metadata: MetadataDict = field(default_factory=dict)

    @property
    def dropped_rows_total(self) -> int:
        return (
            self.dropped_invalid_price_rows
            + self.dropped_invalid_volume_rows
            + self.dropped_inconsistent_candle_rows
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_rows": self.input_rows,
            "output_rows": self.output_rows,
            "renamed_columns": dict(self.renamed_columns),
            "numeric_coercion_null_counts": dict(self.numeric_coercion_null_counts),
            "float_cast_columns": list(self.float_cast_columns),
            "dropped_invalid_price_rows": self.dropped_invalid_price_rows,
            "dropped_invalid_volume_rows": self.dropped_invalid_volume_rows,
            "dropped_inconsistent_candle_rows": self.dropped_inconsistent_candle_rows,
            "repaired_inconsistent_candle_rows": self.repaired_inconsistent_candle_rows,
            "clipped_negative_volume_rows": self.clipped_negative_volume_rows,
            "dropped_rows_total": self.dropped_rows_total,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class CandleCleaningResult:
    """
    Output container returned by candle cleaning.
    """

    dataframe: pd.DataFrame
    report: CandleCleaningReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_count": int(len(self.dataframe)),
            "column_count": int(len(self.dataframe.columns)),
            "report": self.report.to_dict(),
        }


@dataclass(frozen=True)
class CandleCleaningConfig:
    """
    Configuration for OHLCV candle sanitation.
    """

    column_aliases: Optional[Mapping[str, str]] = None
    coerce_numeric: bool = True
    cast_numeric_to_float: bool = True
    require_positive_prices: bool = True
    invalid_price_policy: Literal["raise", "drop"] = INVALID_POLICY_RAISE
    inconsistent_candle_policy: Literal["raise", "drop", "repair"] = INVALID_POLICY_RAISE
    negative_volume_policy: Literal["raise", "drop", "clip_zero"] = INVALID_POLICY_RAISE
    drop_zero_volume: bool = False
    preserve_column_order: bool = True
    keep_extra_columns: bool = True

    def __post_init__(self) -> None:
        if self.invalid_price_policy not in {INVALID_POLICY_RAISE, INVALID_POLICY_DROP}:
            raise ValidationError(
                "CandleCleaningConfig.invalid_price_policy is invalid.",
                invalid_price_policy=self.invalid_price_policy,
                supported_policies=[INVALID_POLICY_RAISE, INVALID_POLICY_DROP],
            )

        if self.inconsistent_candle_policy not in {
            INVALID_POLICY_RAISE,
            INVALID_POLICY_DROP,
            INVALID_POLICY_REPAIR,
        }:
            raise ValidationError(
                "CandleCleaningConfig.inconsistent_candle_policy is invalid.",
                inconsistent_candle_policy=self.inconsistent_candle_policy,
                supported_policies=[
                    INVALID_POLICY_RAISE,
                    INVALID_POLICY_DROP,
                    INVALID_POLICY_REPAIR,
                ],
            )

        if self.negative_volume_policy not in {
            INVALID_POLICY_RAISE,
            INVALID_POLICY_DROP,
            INVALID_POLICY_CLIP_ZERO,
        }:
            raise ValidationError(
                "CandleCleaningConfig.negative_volume_policy is invalid.",
                negative_volume_policy=self.negative_volume_policy,
                supported_policies=[
                    INVALID_POLICY_RAISE,
                    INVALID_POLICY_DROP,
                    INVALID_POLICY_CLIP_ZERO,
                ],
            )

        if self.column_aliases is None:
            return

        normalized_aliases: dict[str, str] = {}
        for source_name, target_name in self.column_aliases.items():
            source = str(source_name).strip()
            target = str(target_name).strip()

            if not source or not target:
                raise ValidationError(
                    "CandleCleaningConfig.column_aliases contains an empty key/value.",
                    source_name=source_name,
                    target_name=target_name,
                )

            normalized_aliases[source] = target

        object.__setattr__(self, "column_aliases", normalized_aliases)


_PRICE_COLUMNS: tuple[str, ...] = (
    COL_OPEN,
    COL_HIGH,
    COL_LOW,
    COL_CLOSE,
)
_NUMERIC_COLUMNS: tuple[str, ...] = (
    COL_OPEN,
    COL_HIGH,
    COL_LOW,
    COL_CLOSE,
    COL_VOLUME,
)


def _build_rename_map(
    df: pd.DataFrame,
    *,
    column_aliases: Optional[Mapping[str, str]],
) -> dict[str, str]:
    if not column_aliases:
        return {}

    rename_map: dict[str, str] = {}
    for source_name, target_name in column_aliases.items():
        if source_name in df.columns and source_name != target_name:
            rename_map[source_name] = target_name
    return rename_map


def _canonical_column_order(
    df: pd.DataFrame,
    *,
    keep_extra_columns: bool,
) -> ColumnList:
    canonical = [column for column in OHLCV_COLUMNS if column in df.columns]

    if not keep_extra_columns:
        return canonical

    extras = [column for column in df.columns if column not in canonical]
    return canonical + extras


def _coerce_numeric_columns(df: pd.DataFrame) -> dict[str, int]:
    introduced_nulls: dict[str, int] = {}

    for column in _NUMERIC_COLUMNS:
        if column not in df.columns:
            continue

        before_nulls = int(df[column].isna().sum())
        df[column] = pd.to_numeric(df[column], errors="coerce")
        after_nulls = int(df[column].isna().sum())
        introduced_nulls[column] = max(after_nulls - before_nulls, 0)

    return introduced_nulls


def _cast_ohlcv_numeric_to_float(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Force canonical OHLCV numeric columns to float dtype for schema consistency.

    This is important because pandas may infer int64 for clean integer-valued
    CSV samples, while the canonical market-data schema expects float columns.
    """
    casted = safe_copy_df(df)
    if casted is None:
        raise DataCleaningError("Failed to create dataframe copy for float casting.")

    cast_columns: list[str] = []
    for column in _NUMERIC_COLUMNS:
        if column in casted.columns:
            casted[column] = casted[column].astype(float)
            cast_columns.append(column)

    return casted, cast_columns


def _invalid_price_mask(
    df: pd.DataFrame,
    *,
    require_positive_prices: bool,
) -> pd.Series:
    price_frame = df.loc[:, list(_PRICE_COLUMNS)]
    invalid_mask = price_frame.isna().any(axis=1)

    if require_positive_prices:
        for column in _PRICE_COLUMNS:
            invalid_mask |= df[column] <= 0

    return invalid_mask


def _negative_volume_mask(df: pd.DataFrame) -> pd.Series:
    return df[COL_VOLUME].notna() & (df[COL_VOLUME] < 0)


def _zero_volume_mask(df: pd.DataFrame) -> pd.Series:
    return df[COL_VOLUME].notna() & (df[COL_VOLUME] == 0)


def _inconsistent_candle_mask(df: pd.DataFrame) -> pd.Series:
    """
    Return rows where OHLC relationships are internally inconsistent.

    Valid candle rule:
    - high >= open, close, low
    - low <= open, close, high
    """
    row_max = df[[COL_OPEN, COL_HIGH, COL_LOW, COL_CLOSE]].max(axis=1)
    row_min = df[[COL_OPEN, COL_HIGH, COL_LOW, COL_CLOSE]].min(axis=1)

    return (
        df[COL_HIGH].isna()
        | df[COL_LOW].isna()
        | (df[COL_HIGH] != row_max)
        | (df[COL_LOW] != row_min)
        | (df[COL_HIGH] < df[COL_LOW])
    )


def _repair_candle_extremes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Repair inconsistent candle high/low using same-row OHLC information.

    This is deterministic and does not use any future data:
    - high := max(open, high, low, close)
    - low  := min(open, high, low, close)
    """
    repaired = safe_copy_df(df)
    if repaired is None:
        raise DataCleaningError("Cannot repair candle extremes on None dataframe.")

    repaired[COL_HIGH] = repaired[[COL_OPEN, COL_HIGH, COL_LOW, COL_CLOSE]].max(axis=1)
    repaired[COL_LOW] = repaired[[COL_OPEN, COL_HIGH, COL_LOW, COL_CLOSE]].min(axis=1)
    return repaired


class CandleCleaner:
    """
    Deterministic OHLCV candle cleaner.
    """

    def __init__(self, config: Optional[CandleCleaningConfig] = None) -> None:
        self.config = config or CandleCleaningConfig()

    def clean(self, data: pd.DataFrame) -> CandleCleaningResult:
        if data is None:
            raise ValidationError("CandleCleaner.clean received None instead of a DataFrame.")

        if not isinstance(data, pd.DataFrame):
            raise ValidationError(
                "CandleCleaner.clean expects a pandas DataFrame.",
                received_type=type(data).__name__,
            )

        df = safe_copy_df(data)
        if df is None:
            raise DataCleaningError("Failed to create a defensive dataframe copy.")

        input_rows = int(len(df))

        rename_map = _build_rename_map(df, column_aliases=self.config.column_aliases)
        if rename_map:
            df = df.rename(columns=rename_map)

        ensure_columns(df, OHLCV_COLUMNS)

        if self.config.coerce_numeric:
            numeric_coercion_null_counts = _coerce_numeric_columns(df)
        else:
            numeric_coercion_null_counts = {column: 0 for column in _NUMERIC_COLUMNS}

        float_cast_columns: list[str] = []
        if self.config.cast_numeric_to_float:
            df, float_cast_columns = _cast_ohlcv_numeric_to_float(df)

        invalid_price_mask = _invalid_price_mask(
            df,
            require_positive_prices=self.config.require_positive_prices,
        )
        invalid_price_rows = int(invalid_price_mask.sum())

        if invalid_price_rows > 0:
            if self.config.invalid_price_policy == INVALID_POLICY_RAISE:
                bad_index = df.index[invalid_price_mask][:10].tolist()
                raise DataCleaningError(
                    "Invalid OHLC price rows detected during candle cleaning.",
                    invalid_row_count=invalid_price_rows,
                    sample_bad_index=bad_index,
                )

            df = df.loc[~invalid_price_mask].copy()

        dropped_invalid_price_rows = (
            invalid_price_rows if self.config.invalid_price_policy == INVALID_POLICY_DROP else 0
        )

        negative_mask = _negative_volume_mask(df)
        negative_volume_rows = int(negative_mask.sum())
        clipped_negative_volume_rows = 0
        dropped_invalid_volume_rows = 0

        if negative_volume_rows > 0:
            if self.config.negative_volume_policy == INVALID_POLICY_RAISE:
                bad_index = df.index[negative_mask][:10].tolist()
                raise DataCleaningError(
                    "Negative volume rows detected during candle cleaning.",
                    invalid_row_count=negative_volume_rows,
                    sample_bad_index=bad_index,
                )

            if self.config.negative_volume_policy == INVALID_POLICY_DROP:
                df = df.loc[~negative_mask].copy()
                dropped_invalid_volume_rows += negative_volume_rows

            elif self.config.negative_volume_policy == INVALID_POLICY_CLIP_ZERO:
                df.loc[negative_mask, COL_VOLUME] = 0.0
                clipped_negative_volume_rows += negative_volume_rows

        if self.config.drop_zero_volume:
            zero_mask = _zero_volume_mask(df)
            zero_rows = int(zero_mask.sum())
            if zero_rows > 0:
                df = df.loc[~zero_mask].copy()
                dropped_invalid_volume_rows += zero_rows

        inconsistent_mask = _inconsistent_candle_mask(df)
        inconsistent_rows = int(inconsistent_mask.sum())
        repaired_inconsistent_candle_rows = 0
        dropped_inconsistent_candle_rows = 0

        if inconsistent_rows > 0:
            if self.config.inconsistent_candle_policy == INVALID_POLICY_RAISE:
                bad_index = df.index[inconsistent_mask][:10].tolist()
                raise DataCleaningError(
                    "Inconsistent candle high/low relationships detected.",
                    invalid_row_count=inconsistent_rows,
                    sample_bad_index=bad_index,
                )

            if self.config.inconsistent_candle_policy == INVALID_POLICY_DROP:
                df = df.loc[~inconsistent_mask].copy()
                dropped_inconsistent_candle_rows = inconsistent_rows

            elif self.config.inconsistent_candle_policy == INVALID_POLICY_REPAIR:
                df = _repair_candle_extremes(df)
                repaired_inconsistent_candle_rows = inconsistent_rows

        if self.config.preserve_column_order:
            ordered_columns = _canonical_column_order(
                df,
                keep_extra_columns=self.config.keep_extra_columns,
            )
            df = df.loc[:, ordered_columns].copy()
        elif not self.config.keep_extra_columns:
            df = df.loc[:, list(OHLCV_COLUMNS)].copy()

        report = CandleCleaningReport(
            input_rows=input_rows,
            output_rows=int(len(df)),
            renamed_columns=rename_map,
            numeric_coercion_null_counts=numeric_coercion_null_counts,
            float_cast_columns=float_cast_columns,
            dropped_invalid_price_rows=dropped_invalid_price_rows,
            dropped_invalid_volume_rows=dropped_invalid_volume_rows,
            dropped_inconsistent_candle_rows=dropped_inconsistent_candle_rows,
            repaired_inconsistent_candle_rows=repaired_inconsistent_candle_rows,
            clipped_negative_volume_rows=clipped_negative_volume_rows,
            metadata=filter_none_values(
                {
                    "require_positive_prices": self.config.require_positive_prices,
                    "invalid_price_policy": self.config.invalid_price_policy,
                    "inconsistent_candle_policy": self.config.inconsistent_candle_policy,
                    "negative_volume_policy": self.config.negative_volume_policy,
                    "drop_zero_volume": self.config.drop_zero_volume,
                    "cast_numeric_to_float": self.config.cast_numeric_to_float,
                }
            ),
        )
        return CandleCleaningResult(dataframe=df, report=report)


def clean_candles(
    data: pd.DataFrame,
    *,
    config: Optional[CandleCleaningConfig] = None,
) -> CandleCleaningResult:
    """
    Functional wrapper around :class:`CandleCleaner`.
    """
    return CandleCleaner(config=config).clean(data)


__all__ = [
    "CandleCleaningConfig",
    "CandleCleaningReport",
    "CandleCleaningResult",
    "CandleCleaner",
    "clean_candles",
]