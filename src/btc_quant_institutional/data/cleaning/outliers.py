
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Sequence

import numpy as np
import pandas as pd

from btc_quant_institutional.core.constants import (
    COL_CLOSE,
    COL_HIGH,
    COL_LOW,
    COL_OPEN,
    COL_TIMESTAMP,
    COL_VOLUME,
    OHLCV_COLUMNS,
)
from btc_quant_institutional.core.exceptions import DataCleaningError, ValidationError
from btc_quant_institutional.core.types import ColumnList, MetadataDict
from btc_quant_institutional.core.utils import ensure_columns, filter_none_values, safe_copy_df


# ============================================================================
# POLICY CONSTANTS
# ============================================================================

POLICY_IGNORE = "ignore"
POLICY_FLAG = "flag"
POLICY_CLIP = "clip"
POLICY_DROP_ROWS = "drop_rows"
POLICY_RAISE = "raise"

SUPPORTED_POLICIES = {
    POLICY_IGNORE,
    POLICY_FLAG,
    POLICY_CLIP,
    POLICY_DROP_ROWS,
    POLICY_RAISE,
}

SUPPORTED_METHODS = {
    "zscore",
    "mad",
}


# ============================================================================
# DEFAULT COLUMN NAMES FOR FLAGS
# ============================================================================

FLAG_COL_RETURN_OUTLIER = "is_return_outlier"
FLAG_COL_VOLUME_OUTLIER = "is_volume_outlier"
FLAG_COL_ANY_OUTLIER = "is_any_outlier"


# ============================================================================
# REPORT MODELS
# ============================================================================


@dataclass(frozen=True)
class OutlierCleaningReport:
    """
    Deterministic summary of outlier detection and handling.
    """

    input_rows: int
    output_rows: int
    return_outlier_row_count: int = 0
    volume_outlier_row_count: int = 0
    any_outlier_row_count: int = 0
    clipped_return_rows: int = 0
    clipped_volume_rows: int = 0
    dropped_outlier_rows: int = 0
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_rows": self.input_rows,
            "output_rows": self.output_rows,
            "return_outlier_row_count": self.return_outlier_row_count,
            "volume_outlier_row_count": self.volume_outlier_row_count,
            "any_outlier_row_count": self.any_outlier_row_count,
            "clipped_return_rows": self.clipped_return_rows,
            "clipped_volume_rows": self.clipped_volume_rows,
            "dropped_outlier_rows": self.dropped_outlier_rows,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class OutlierCleaningResult:
    """
    Output container returned by outlier cleaning.
    """

    dataframe: pd.DataFrame
    report: OutlierCleaningReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_count": int(len(self.dataframe)),
            "column_count": int(len(self.dataframe.columns)),
            "report": self.report.to_dict(),
        }


# ============================================================================
# CONFIG
# ============================================================================


@dataclass(frozen=True)
class RollingOutlierSpec:
    """
    Rolling outlier detection specification.

    Parameters
    ----------
    enabled :
        Whether this detector is active.
    method :
        Detection method:
        - "zscore": rolling mean/std based
        - "mad": rolling median/MAD based
    policy :
        Handling policy:
        - "ignore"
        - "flag"
        - "clip"
        - "drop_rows"
        - "raise"
    window :
        Rolling backward-looking window size.
    min_periods :
        Minimum observations required to compute rolling stats.
    threshold :
        Threshold on absolute z-score / robust z-score.
    """

    enabled: bool = True
    method: Literal["zscore", "mad"] = "mad"
    policy: Literal["ignore", "flag", "clip", "drop_rows", "raise"] = POLICY_FLAG
    window: int = 48
    min_periods: int = 24
    threshold: float = 8.0

    def __post_init__(self) -> None:
        if self.method not in SUPPORTED_METHODS:
            raise ValidationError(
                "RollingOutlierSpec.method is invalid.",
                method=self.method,
                supported_methods=sorted(SUPPORTED_METHODS),
            )
        if self.policy not in SUPPORTED_POLICIES:
            raise ValidationError(
                "RollingOutlierSpec.policy is invalid.",
                policy=self.policy,
                supported_policies=sorted(SUPPORTED_POLICIES),
            )
        if self.window <= 1:
            raise ValidationError(
                "RollingOutlierSpec.window must be > 1.",
                window=self.window,
            )
        if self.min_periods <= 0 or self.min_periods > self.window:
            raise ValidationError(
                "RollingOutlierSpec.min_periods must satisfy 1 <= min_periods <= window.",
                min_periods=self.min_periods,
                window=self.window,
            )
        if self.threshold <= 0:
            raise ValidationError(
                "RollingOutlierSpec.threshold must be > 0.",
                threshold=self.threshold,
            )


@dataclass(frozen=True)
class OutlierCleaningConfig:
    """
    Configuration for conservative outlier handling.

    Parameters
    ----------
    sort_by_timestamp_if_available :
        Whether to sort by timestamp before rolling calculations.
        Sorting is stable and backward-only.
    return_spec :
        Detector/handler for close-to-close returns.
    volume_spec :
        Detector/handler for volume.
    add_flag_columns :
        Whether to append boolean outlier flags.
    preserve_column_order :
        Keep canonical OHLCV columns first in output.
    keep_extra_columns :
        Preserve non-OHLCV columns.
    """

    sort_by_timestamp_if_available: bool = True
    return_spec: RollingOutlierSpec = field(
        default_factory=lambda: RollingOutlierSpec(
            enabled=True,
            method="mad",
            policy=POLICY_FLAG,
            window=48,
            min_periods=24,
            threshold=8.0,
        )
    )
    volume_spec: RollingOutlierSpec = field(
        default_factory=lambda: RollingOutlierSpec(
            enabled=True,
            method="mad",
            policy=POLICY_FLAG,
            window=72,
            min_periods=24,
            threshold=10.0,
        )
    )
    add_flag_columns: bool = True
    preserve_column_order: bool = True
    keep_extra_columns: bool = True


# ============================================================================
# LOW-LEVEL HELPERS
# ============================================================================


_EPSILON = 1e-12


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


def _stable_sort_if_needed(df: pd.DataFrame, *, enabled: bool) -> pd.DataFrame:
    if not enabled:
        return df
    if COL_TIMESTAMP not in df.columns:
        return df
    return df.sort_values(COL_TIMESTAMP, kind="mergesort").reset_index(drop=True)


def _safe_log_returns(close: pd.Series) -> pd.Series:
    """
    Compute log returns safely from close prices.
    """
    if (close <= 0).any():
        raise DataCleaningError(
            "Close prices must be strictly positive to compute log returns for outlier detection."
        )
    return np.log(close).diff()


def _rolling_mean_std_bounds(
    series: pd.Series,
    *,
    window: int,
    min_periods: int,
    threshold: float,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Backward-only rolling mean/std bounds computed on lagged history.

    Bounds at t use information up to t-1 only.
    """
    lagged = series.shift(1)
    rolling_mean = lagged.rolling(window=window, min_periods=min_periods).mean()
    rolling_std = lagged.rolling(window=window, min_periods=min_periods).std(ddof=0)

    lower = rolling_mean - threshold * rolling_std
    upper = rolling_mean + threshold * rolling_std
    return rolling_mean, lower, upper


def _rolling_mad_bounds(
    series: pd.Series,
    *,
    window: int,
    min_periods: int,
    threshold: float,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Backward-only rolling median/MAD bounds computed on lagged history.

    Bounds at t use information up to t-1 only.
    """
    lagged = series.shift(1)

    rolling_median = lagged.rolling(window=window, min_periods=min_periods).median()

    def _mad(x: pd.Series) -> float:
        med = np.median(x)
        return float(np.median(np.abs(x - med)))

    rolling_mad = lagged.rolling(window=window, min_periods=min_periods).apply(_mad, raw=False)

    # robust sigma approximation
    robust_sigma = 1.4826 * rolling_mad
    lower = rolling_median - threshold * robust_sigma
    upper = rolling_median + threshold * robust_sigma
    return rolling_median, lower, upper


def _compute_bounds(
    series: pd.Series,
    *,
    spec: RollingOutlierSpec,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    if spec.method == "zscore":
        return _rolling_mean_std_bounds(
            series,
            window=spec.window,
            min_periods=spec.min_periods,
            threshold=spec.threshold,
        )
    if spec.method == "mad":
        return _rolling_mad_bounds(
            series,
            window=spec.window,
            min_periods=spec.min_periods,
            threshold=spec.threshold,
        )
    raise ValidationError(
        "Unsupported outlier detection method.",
        method=spec.method,
    )


def _outlier_mask_from_bounds(
    series: pd.Series,
    *,
    lower: pd.Series,
    upper: pd.Series,
) -> pd.Series:
    """
    Outlier mask only where bounds are available.
    """
    valid_bounds = lower.notna() & upper.notna()
    return valid_bounds & ((series < lower) | (series > upper))


def _clip_series_to_bounds(
    series: pd.Series,
    *,
    lower: pd.Series,
    upper: pd.Series,
    mask: pd.Series,
) -> pd.Series:
    clipped = series.copy()
    clipped.loc[mask] = np.minimum(np.maximum(series.loc[mask], lower.loc[mask]), upper.loc[mask])
    return clipped


def _rebuild_prices_from_returns(
    close: pd.Series,
    returns: pd.Series,
) -> pd.Series:
    """
    Rebuild close series using clipped log returns.

    close[t] = close[t-1] * exp(return[t])
    """
    rebuilt = close.copy()
    for idx in range(1, len(rebuilt)):
        if pd.isna(rebuilt.iloc[idx - 1]) or pd.isna(returns.iloc[idx]):
            continue
        rebuilt.iloc[idx] = float(rebuilt.iloc[idx - 1]) * float(np.exp(returns.iloc[idx]))
    return rebuilt


def _adjust_ohl_around_close(
    df: pd.DataFrame,
    *,
    old_close: pd.Series,
    new_close: pd.Series,
) -> pd.DataFrame:
    """
    Conservatively rescale open/high/low around close when close was clipped.

    This keeps same-row relative candle geometry approximately coherent without
    using future information.
    """
    adjusted = safe_copy_df(df)
    if adjusted is None:
        raise DataCleaningError("Failed to defensively copy dataframe during OHLC adjustment.")

    ratio = pd.Series(np.nan, index=adjusted.index, dtype=float)
    valid = old_close.notna() & new_close.notna() & (old_close.abs() > _EPSILON)
    ratio.loc[valid] = new_close.loc[valid] / old_close.loc[valid]
    ratio = ratio.fillna(1.0)

    adjusted[COL_OPEN] = adjusted[COL_OPEN] * ratio
    adjusted[COL_HIGH] = adjusted[COL_HIGH] * ratio
    adjusted[COL_LOW] = adjusted[COL_LOW] * ratio
    adjusted[COL_CLOSE] = new_close

    # ensure semantic consistency after scaling
    adjusted[COL_HIGH] = adjusted[[COL_OPEN, COL_HIGH, COL_LOW, COL_CLOSE]].max(axis=1)
    adjusted[COL_LOW] = adjusted[[COL_OPEN, COL_HIGH, COL_LOW, COL_CLOSE]].min(axis=1)

    return adjusted


def _raise_if_outliers(
    *,
    label: str,
    mask: pd.Series,
    timestamps: Optional[pd.Series] = None,
) -> None:
    count = int(mask.sum())
    if count == 0:
        return

    sample_index = mask.index[mask][:10].tolist()
    payload: dict[str, Any] = {
        "outlier_row_count": count,
        "sample_bad_index": sample_index,
    }

    if timestamps is not None:
        sample_ts = timestamps.loc[mask].head(10).tolist()
        payload["sample_timestamps"] = [
            value.isoformat() if hasattr(value, "isoformat") else str(value)
            for value in sample_ts
        ]

    raise DataCleaningError(f"{label} outliers detected.", **payload)


# ============================================================================
# MAIN CLEANER
# ============================================================================


class OutlierCleaner:
    """
    Conservative outlier cleaner for OHLCV datasets.
    """

    def __init__(self, config: Optional[OutlierCleaningConfig] = None) -> None:
        self.config = config or OutlierCleaningConfig()

    def clean(self, data: pd.DataFrame) -> OutlierCleaningResult:
        """
        Detect and handle return/volume outliers.

        Raises
        ------
        ValidationError
            If input contract is invalid.
        DataCleaningError
            If configured policies require failure.
        """
        if data is None:
            raise ValidationError("OutlierCleaner.clean received None instead of a DataFrame.")

        if not isinstance(data, pd.DataFrame):
            raise ValidationError(
                "OutlierCleaner.clean expects a pandas DataFrame.",
                received_type=type(data).__name__,
            )

        df = safe_copy_df(data)
        if df is None:
            raise DataCleaningError("Failed to create a defensive dataframe copy.")

        ensure_columns(df, OHLCV_COLUMNS)

        df = _stable_sort_if_needed(df, enabled=self.config.sort_by_timestamp_if_available)

        input_rows = int(len(df))
        clipped_return_rows = 0
        clipped_volume_rows = 0
        dropped_outlier_rows = 0

        # ------------------------------------------------------------------
        # RETURN OUTLIERS
        # ------------------------------------------------------------------
        return_outlier_mask = pd.Series(False, index=df.index)
        if self.config.return_spec.enabled:
            log_returns = _safe_log_returns(df[COL_CLOSE].astype(float))
            _, return_lower, return_upper = _compute_bounds(
                log_returns,
                spec=self.config.return_spec,
            )
            return_outlier_mask = _outlier_mask_from_bounds(
                log_returns,
                lower=return_lower,
                upper=return_upper,
            )

            if bool(return_outlier_mask.any()):
                if self.config.return_spec.policy == POLICY_RAISE:
                    _raise_if_outliers(
                        label="Return",
                        mask=return_outlier_mask,
                        timestamps=df[COL_TIMESTAMP] if COL_TIMESTAMP in df.columns else None,
                    )

                elif self.config.return_spec.policy == POLICY_CLIP:
                    clipped_returns = _clip_series_to_bounds(
                        log_returns,
                        lower=return_lower,
                        upper=return_upper,
                        mask=return_outlier_mask,
                    )
                    old_close = df[COL_CLOSE].copy()
                    rebuilt_close = _rebuild_prices_from_returns(df[COL_CLOSE], clipped_returns)
                    df = _adjust_ohl_around_close(
                        df,
                        old_close=old_close,
                        new_close=rebuilt_close,
                    )
                    clipped_return_rows = int(return_outlier_mask.sum())

        # ------------------------------------------------------------------
        # VOLUME OUTLIERS
        # ------------------------------------------------------------------
        volume_outlier_mask = pd.Series(False, index=df.index)
        if self.config.volume_spec.enabled:
            volume_series = df[COL_VOLUME].astype(float)
            _, volume_lower, volume_upper = _compute_bounds(
                volume_series,
                spec=self.config.volume_spec,
            )
            volume_outlier_mask = _outlier_mask_from_bounds(
                volume_series,
                lower=volume_lower,
                upper=volume_upper,
            )

            if bool(volume_outlier_mask.any()):
                if self.config.volume_spec.policy == POLICY_RAISE:
                    _raise_if_outliers(
                        label="Volume",
                        mask=volume_outlier_mask,
                        timestamps=df[COL_TIMESTAMP] if COL_TIMESTAMP in df.columns else None,
                    )

                elif self.config.volume_spec.policy == POLICY_CLIP:
                    df[COL_VOLUME] = _clip_series_to_bounds(
                        volume_series,
                        lower=volume_lower,
                        upper=volume_upper,
                        mask=volume_outlier_mask,
                    )
                    clipped_volume_rows = int(volume_outlier_mask.sum())

        # ------------------------------------------------------------------
        # ROW DROPS
        # ------------------------------------------------------------------
        any_outlier_mask = return_outlier_mask | volume_outlier_mask

        drop_mask = pd.Series(False, index=df.index)
        if self.config.return_spec.enabled and self.config.return_spec.policy == POLICY_DROP_ROWS:
            drop_mask |= return_outlier_mask
        if self.config.volume_spec.enabled and self.config.volume_spec.policy == POLICY_DROP_ROWS:
            drop_mask |= volume_outlier_mask

        if bool(drop_mask.any()):
            dropped_outlier_rows = int(drop_mask.sum())
            df = df.loc[~drop_mask].copy()

            return_outlier_mask = return_outlier_mask.loc[df.index]
            volume_outlier_mask = volume_outlier_mask.loc[df.index]
            any_outlier_mask = return_outlier_mask | volume_outlier_mask

        # ------------------------------------------------------------------
        # FLAG COLUMNS
        # ------------------------------------------------------------------
        if self.config.add_flag_columns:
            aligned_return_mask = pd.Series(False, index=df.index)
            aligned_volume_mask = pd.Series(False, index=df.index)

            common_return_index = aligned_return_mask.index.intersection(return_outlier_mask.index)
            common_volume_index = aligned_volume_mask.index.intersection(volume_outlier_mask.index)

            aligned_return_mask.loc[common_return_index] = return_outlier_mask.loc[common_return_index]
            aligned_volume_mask.loc[common_volume_index] = volume_outlier_mask.loc[common_volume_index]

            df[FLAG_COL_RETURN_OUTLIER] = aligned_return_mask.astype(bool)
            df[FLAG_COL_VOLUME_OUTLIER] = aligned_volume_mask.astype(bool)
            df[FLAG_COL_ANY_OUTLIER] = (aligned_return_mask | aligned_volume_mask).astype(bool)

        # ------------------------------------------------------------------
        # FINAL SHAPE
        # ------------------------------------------------------------------
        if self.config.preserve_column_order:
            ordered_columns = _canonical_column_order(
                df,
                keep_extra_columns=self.config.keep_extra_columns,
            )
            trailing = [
                column
                for column in df.columns
                if column not in ordered_columns
            ]
            df = df.loc[:, ordered_columns + trailing].copy()
        elif not self.config.keep_extra_columns:
            keep_columns = [column for column in OHLCV_COLUMNS if column in df.columns]
            trailing_flags = [
                column
                for column in (FLAG_COL_RETURN_OUTLIER, FLAG_COL_VOLUME_OUTLIER, FLAG_COL_ANY_OUTLIER)
                if column in df.columns
            ]
            df = df.loc[:, keep_columns + trailing_flags].copy()

        final_return_outlier_count = int(df[FLAG_COL_RETURN_OUTLIER].sum()) if FLAG_COL_RETURN_OUTLIER in df.columns else int(return_outlier_mask.sum())
        final_volume_outlier_count = int(df[FLAG_COL_VOLUME_OUTLIER].sum()) if FLAG_COL_VOLUME_OUTLIER in df.columns else int(volume_outlier_mask.sum())
        final_any_outlier_count = int(df[FLAG_COL_ANY_OUTLIER].sum()) if FLAG_COL_ANY_OUTLIER in df.columns else int((return_outlier_mask | volume_outlier_mask).sum())

        report = OutlierCleaningReport(
            input_rows=input_rows,
            output_rows=int(len(df)),
            return_outlier_row_count=final_return_outlier_count,
            volume_outlier_row_count=final_volume_outlier_count,
            any_outlier_row_count=final_any_outlier_count,
            clipped_return_rows=clipped_return_rows,
            clipped_volume_rows=clipped_volume_rows,
            dropped_outlier_rows=dropped_outlier_rows,
            metadata=filter_none_values(
                {
                    "sort_by_timestamp_if_available": self.config.sort_by_timestamp_if_available,
                    "return_enabled": self.config.return_spec.enabled,
                    "return_method": self.config.return_spec.method if self.config.return_spec.enabled else None,
                    "return_policy": self.config.return_spec.policy if self.config.return_spec.enabled else None,
                    "return_window": self.config.return_spec.window if self.config.return_spec.enabled else None,
                    "return_min_periods": self.config.return_spec.min_periods if self.config.return_spec.enabled else None,
                    "return_threshold": self.config.return_spec.threshold if self.config.return_spec.enabled else None,
                    "volume_enabled": self.config.volume_spec.enabled,
                    "volume_method": self.config.volume_spec.method if self.config.volume_spec.enabled else None,
                    "volume_policy": self.config.volume_spec.policy if self.config.volume_spec.enabled else None,
                    "volume_window": self.config.volume_spec.window if self.config.volume_spec.enabled else None,
                    "volume_min_periods": self.config.volume_spec.min_periods if self.config.volume_spec.enabled else None,
                    "volume_threshold": self.config.volume_spec.threshold if self.config.volume_spec.enabled else None,
                    "add_flag_columns": self.config.add_flag_columns,
                }
            ),
        )
        return OutlierCleaningResult(dataframe=df, report=report)


# ============================================================================
# FUNCTIONAL API
# ============================================================================


def clean_outliers(
    data: pd.DataFrame,
    *,
    config: Optional[OutlierCleaningConfig] = None,
) -> OutlierCleaningResult:
    """
    Functional wrapper around :class:`OutlierCleaner`.
    """
    return OutlierCleaner(config=config).clean(data)


__all__ = [
    "FLAG_COL_ANY_OUTLIER",
    "FLAG_COL_RETURN_OUTLIER",
    "FLAG_COL_VOLUME_OUTLIER",
    "RollingOutlierSpec",
    "OutlierCleaningConfig",
    "OutlierCleaningReport",
    "OutlierCleaningResult",
    "OutlierCleaner",
    "clean_outliers",
]