
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Sequence

import numpy as np
import pandas as pd

from btc_quant_institutional.core.exceptions import FeatureComputationError, ValidationError
from btc_quant_institutional.core.types import ConfigDict, DataFrameLike
from btc_quant_institutional.data.features.base import (
    BaseFeature,
    FeatureCollection,
    OHLCVFeatureMixin,
    PriceOnlyFeatureMixin,
    RollingWindowFeature,
    StatelessFeature,
    ensure_columns_exist,
    ensure_positive_window,
)


DEFAULT_PERIODS_PER_YEAR = 24 * 365


def _as_numeric_series(df: pd.DataFrame, column: str, *, feature_name: str) -> pd.Series:
    ensure_columns_exist(df, (column,), feature_name=feature_name)
    series = pd.to_numeric(df[column], errors="coerce")
    if series.isna().all():
        raise FeatureComputationError(
            f"Feature '{feature_name}' could not extract a usable numeric '{column}' series."
        )
    return series.astype(float)


def _validate_windows(values: Sequence[int], *, feature_name: str) -> list[int]:
    if not values:
        raise ValidationError(f"Feature '{feature_name}' requires at least one window.")
    clean = [int(v) for v in values]
    for value in clean:
        ensure_positive_window(value, feature_name=feature_name)
    if len(set(clean)) != len(clean):
        raise ValidationError(
            f"Feature '{feature_name}' requires unique windows. Got {list(values)!r}."
        )
    return clean


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denom = denominator.where(denominator != 0.0)
    return numerator / denom


@dataclass(frozen=True)
class VolatilityNaming:
    """
    Centralized naming helpers for volatility feature columns.
    """

    @staticmethod
    def realized(window: int, return_type: str, annualized: bool) -> str:
        prefix = "rv" if return_type == "simple" else "log_rv"
        suffix = "_ann" if annualized else ""
        return f"{prefix}_{window}{suffix}"

    @staticmethod
    def ewma(span: int, return_type: str, annualized: bool) -> str:
        prefix = "ewma_vol" if return_type == "simple" else "ewma_log_vol"
        suffix = "_ann" if annualized else ""
        return f"{prefix}_{span}{suffix}"

    @staticmethod
    def true_range() -> str:
        return "true_range"

    @staticmethod
    def true_range_pct() -> str:
        return "true_range_pct"

    @staticmethod
    def atr(window: int) -> str:
        return f"atr_{window}"

    @staticmethod
    def atr_pct(window: int) -> str:
        return f"atr_pct_{window}"

    @staticmethod
    def parkinson(window: int, annualized: bool) -> str:
        suffix = "_ann" if annualized else ""
        return f"parkinson_vol_{window}{suffix}"

    @staticmethod
    def garman_klass(window: int, annualized: bool) -> str:
        suffix = "_ann" if annualized else ""
        return f"gk_vol_{window}{suffix}"

    @staticmethod
    def vol_of_vol(window: int, base_window: int) -> str:
        return f"vol_of_vol_{window}_{base_window}"

    @staticmethod
    def regime_percentile(window: int, vol_window: int) -> str:
        return f"vol_regime_pct_{window}_{vol_window}"

    @staticmethod
    def regime_centered(window: int, vol_window: int) -> str:
        return f"vol_regime_centered_{window}_{vol_window}"


class RollingVolatilityFeature(RollingWindowFeature, PriceOnlyFeatureMixin):
    """
    Rolling realized volatility from simple or log returns.

    Produced columns
    ----------------
    - rv_{window} or log_rv_{window}
    - optional annualized version when annualized=True

    Notes
    -----
    This is the canonical trailing realized volatility estimator:
    std(returns over trailing window).
    """

    name = "rolling_volatility"
    group = "volatility"
    description = "Trailing realized volatility of simple or log returns."

    def __init__(
        self,
        window: int,
        *,
        return_type: str = "log",
        annualized: bool = False,
        periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
        min_periods: int | None = None,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(
            window=window,
            min_periods=min_periods,
            validate_dependencies=validate_dependencies,
        )

        if return_type not in {"simple", "log"}:
            raise ValidationError(
                f"Feature '{self.name}' return_type must be 'simple' or 'log'."
            )
        ensure_positive_window(periods_per_year, feature_name=self.name)

        self.return_type = return_type
        self.annualized = bool(annualized)
        self.periods_per_year = int(periods_per_year)
        self.output_columns = (
            VolatilityNaming.realized(self.window, self.return_type, self.annualized),
        )

    def parameter_snapshot(self) -> ConfigDict:
        base = super().parameter_snapshot()
        base.update(
            {
                "return_type": self.return_type,
                "annualized": self.annualized,
                "periods_per_year": self.periods_per_year,
            }
        )
        return base

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)

        if self.return_type == "simple":
            returns = close.pct_change()
        else:
            returns = np.log(close.where(close > 0.0)).diff()

        vol = returns.rolling(window=self.window, min_periods=self.min_periods).std()

        if self.annualized:
            vol = vol * sqrt(self.periods_per_year)

        return pd.DataFrame({self.output_columns[0]: vol}, index=df.index)


class EWMAVolatilityFeature(PriceOnlyFeatureMixin, StatelessFeature):
    """
    Exponentially weighted moving volatility from simple or log returns.

    Produced columns
    ----------------
    - ewma_vol_{span} or ewma_log_vol_{span}
    - optional annualized version when annualized=True

    Notes
    -----
    EWMA volatility reacts faster to recent shocks than a plain rolling std.
    """

    name = "ewma_volatility"
    group = "volatility"
    description = "Exponentially weighted trailing volatility of returns."

    def __init__(
        self,
        span: int = 24,
        *,
        return_type: str = "log",
        annualized: bool = False,
        periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
        min_periods: int | None = None,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)

        ensure_positive_window(span, feature_name=self.name)
        ensure_positive_window(periods_per_year, feature_name=self.name)

        if min_periods is not None and min_periods <= 0:
            raise ValidationError(f"Feature '{self.name}' min_periods must be > 0 when provided.")

        if return_type not in {"simple", "log"}:
            raise ValidationError(
                f"Feature '{self.name}' return_type must be 'simple' or 'log'."
            )

        self.span = int(span)
        self.return_type = return_type
        self.annualized = bool(annualized)
        self.periods_per_year = int(periods_per_year)
        self.min_periods = int(min_periods) if min_periods is not None else int(span)
        self.output_columns = (
            VolatilityNaming.ewma(self.span, self.return_type, self.annualized),
        )

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "span": self.span,
            "return_type": self.return_type,
            "annualized": self.annualized,
            "periods_per_year": self.periods_per_year,
            "min_periods": self.min_periods,
        }

    def warmup_period(self) -> int:
        return max(self.min_periods - 1, 0)

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)

        if self.return_type == "simple":
            returns = close.pct_change()
        else:
            returns = np.log(close.where(close > 0.0)).diff()

        vol = returns.ewm(
            span=self.span,
            adjust=False,
            min_periods=self.min_periods,
        ).std(bias=False)

        if self.annualized:
            vol = vol * sqrt(self.periods_per_year)

        return pd.DataFrame({self.output_columns[0]: vol}, index=df.index)


class TrueRangeFeature(OHLCVFeatureMixin, StatelessFeature):
    """
    True range feature.

    Produced columns
    ----------------
    - true_range
    - true_range_pct

    Formula
    -------
    TR_t = max(
        high_t - low_t,
        abs(high_t - close_{t-1}),
        abs(low_t - close_{t-1})
    )

    Notes
    -----
    Useful as a primitive for ATR and general execution / slippage context.
    """

    name = "true_range"
    group = "volatility"
    description = "True range and close-normalized true range."

    output_columns = (
        VolatilityNaming.true_range(),
        VolatilityNaming.true_range_pct(),
    )

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        high = _as_numeric_series(df, "high", feature_name=self.name)
        low = _as_numeric_series(df, "low", feature_name=self.name)
        close = _as_numeric_series(df, "close", feature_name=self.name)

        prev_close = close.shift(1)

        range_hl = high - low
        range_hc = (high - prev_close).abs()
        range_lc = (low - prev_close).abs()

        true_range = pd.concat([range_hl, range_hc, range_lc], axis=1).max(axis=1)
        true_range_pct = _safe_ratio(true_range, close)

        return pd.DataFrame(
            {
                VolatilityNaming.true_range(): true_range,
                VolatilityNaming.true_range_pct(): true_range_pct,
            },
            index=df.index,
        )


class ATRFeature(OHLCVFeatureMixin, RollingWindowFeature):
    """
    Average True Range (ATR) feature.

    Produced columns
    ----------------
    - atr_{window}
    - atr_pct_{window}

    Notes
    -----
    ATR is implemented as a simple rolling mean of true range for the MVP.
    This keeps the feature transparent and easy to validate.
    """

    name = "atr"
    group = "volatility"
    description = "Average True Range and close-normalized ATR."

    def __init__(
        self,
        window: int = 14,
        *,
        min_periods: int | None = None,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(
            window=window,
            min_periods=min_periods,
            validate_dependencies=validate_dependencies,
        )
        self.output_columns = (
            VolatilityNaming.atr(self.window),
            VolatilityNaming.atr_pct(self.window),
        )

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        high = _as_numeric_series(df, "high", feature_name=self.name)
        low = _as_numeric_series(df, "low", feature_name=self.name)
        close = _as_numeric_series(df, "close", feature_name=self.name)

        prev_close = close.shift(1)

        range_hl = high - low
        range_hc = (high - prev_close).abs()
        range_lc = (low - prev_close).abs()

        true_range = pd.concat([range_hl, range_hc, range_lc], axis=1).max(axis=1)
        atr = true_range.rolling(window=self.window, min_periods=self.min_periods).mean()
        atr_pct = _safe_ratio(atr, close)

        return pd.DataFrame(
            {
                VolatilityNaming.atr(self.window): atr,
                VolatilityNaming.atr_pct(self.window): atr_pct,
            },
            index=df.index,
        )


class ParkinsonVolatilityFeature(OHLCVFeatureMixin, RollingWindowFeature):
    """
    Parkinson range-based volatility estimator.

    Produced columns
    ----------------
    - parkinson_vol_{window}
    - optional annualized version when annualized=True

    Formula
    -------
    sigma^2 = mean( (ln(H/L)^2) / (4 ln 2) )

    Notes
    -----
    Uses only intrabar high/low information and is often more efficient than
    close-to-close volatility under ideal assumptions.
    """

    name = "parkinson_volatility"
    group = "volatility"
    description = "Range-based Parkinson volatility estimator."

    def __init__(
        self,
        window: int,
        *,
        annualized: bool = False,
        periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
        min_periods: int | None = None,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(
            window=window,
            min_periods=min_periods,
            validate_dependencies=validate_dependencies,
        )
        ensure_positive_window(periods_per_year, feature_name=self.name)

        self.annualized = bool(annualized)
        self.periods_per_year = int(periods_per_year)
        self.output_columns = (
            VolatilityNaming.parkinson(self.window, self.annualized),
        )

    def parameter_snapshot(self) -> ConfigDict:
        base = super().parameter_snapshot()
        base.update(
            {
                "annualized": self.annualized,
                "periods_per_year": self.periods_per_year,
            }
        )
        return base

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        high = _as_numeric_series(df, "high", feature_name=self.name)
        low = _as_numeric_series(df, "low", feature_name=self.name)

        high_safe = high.where(high > 0.0)
        low_safe = low.where(low > 0.0)

        hl_log_sq = np.log(high_safe / low_safe) ** 2
        variance = hl_log_sq.rolling(window=self.window, min_periods=self.min_periods).mean()
        variance = variance / (4.0 * np.log(2.0))

        vol = np.sqrt(variance)
        if self.annualized:
            vol = vol * sqrt(self.periods_per_year)

        return pd.DataFrame({self.output_columns[0]: vol}, index=df.index)


class GarmanKlassVolatilityFeature(OHLCVFeatureMixin, RollingWindowFeature):
    """
    Garman-Klass range-based volatility estimator.

    Produced columns
    ----------------
    - gk_vol_{window}
    - optional annualized version when annualized=True

    Formula
    -------
    sigma^2 = mean[
        0.5 * ln(H/L)^2 - (2 ln(2) - 1) * ln(C/O)^2
    ]

    Notes
    -----
    Uses OHLC information and remains fully backward-looking.
    """

    name = "garman_klass_volatility"
    group = "volatility"
    description = "Garman-Klass OHLC-based volatility estimator."

    def __init__(
        self,
        window: int,
        *,
        annualized: bool = False,
        periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
        min_periods: int | None = None,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(
            window=window,
            min_periods=min_periods,
            validate_dependencies=validate_dependencies,
        )
        ensure_positive_window(periods_per_year, feature_name=self.name)

        self.annualized = bool(annualized)
        self.periods_per_year = int(periods_per_year)
        self.output_columns = (
            VolatilityNaming.garman_klass(self.window, self.annualized),
        )

    def parameter_snapshot(self) -> ConfigDict:
        base = super().parameter_snapshot()
        base.update(
            {
                "annualized": self.annualized,
                "periods_per_year": self.periods_per_year,
            }
        )
        return base

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        open_ = _as_numeric_series(df, "open", feature_name=self.name)
        high = _as_numeric_series(df, "high", feature_name=self.name)
        low = _as_numeric_series(df, "low", feature_name=self.name)
        close = _as_numeric_series(df, "close", feature_name=self.name)

        open_safe = open_.where(open_ > 0.0)
        high_safe = high.where(high > 0.0)
        low_safe = low.where(low > 0.0)
        close_safe = close.where(close > 0.0)

        log_hl_sq = np.log(high_safe / low_safe) ** 2
        log_co_sq = np.log(close_safe / open_safe) ** 2

        per_bar_variance = 0.5 * log_hl_sq - (2.0 * np.log(2.0) - 1.0) * log_co_sq
        per_bar_variance = per_bar_variance.clip(lower=0.0)

        variance = per_bar_variance.rolling(window=self.window, min_periods=self.min_periods).mean()
        vol = np.sqrt(variance)

        if self.annualized:
            vol = vol * sqrt(self.periods_per_year)

        return pd.DataFrame({self.output_columns[0]: vol}, index=df.index)


class VolatilityOfVolatilityFeature(PriceOnlyFeatureMixin, StatelessFeature):
    """
    Volatility-of-volatility feature.

    Produced columns
    ----------------
    - vol_of_vol_{window}_{base_window}

    Construction
    ------------
    1. Compute trailing realized volatility on returns over `base_window`
    2. Compute the rolling std of that volatility over `window`

    Notes
    -----
    Useful for identifying transitions from stable to unstable volatility regimes.
    """

    name = "volatility_of_volatility"
    group = "volatility"
    description = "Second-order volatility feature based on realized vol instability."

    def __init__(
        self,
        window: int = 24,
        *,
        base_window: int = 24,
        return_type: str = "log",
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)

        ensure_positive_window(window, feature_name=self.name)
        ensure_positive_window(base_window, feature_name=self.name)

        if return_type not in {"simple", "log"}:
            raise ValidationError(
                f"Feature '{self.name}' return_type must be 'simple' or 'log'."
            )

        self.window = int(window)
        self.base_window = int(base_window)
        self.return_type = return_type
        self.output_columns = (
            VolatilityNaming.vol_of_vol(self.window, self.base_window),
        )

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "window": self.window,
            "base_window": self.base_window,
            "return_type": self.return_type,
        }

    def warmup_period(self) -> int:
        return self.window + self.base_window

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)

        if self.return_type == "simple":
            returns = close.pct_change()
        else:
            returns = np.log(close.where(close > 0.0)).diff()

        realized_vol = returns.rolling(
            window=self.base_window,
            min_periods=self.base_window,
        ).std()

        vol_of_vol = realized_vol.rolling(
            window=self.window,
            min_periods=self.window,
        ).std()

        return pd.DataFrame({self.output_columns[0]: vol_of_vol}, index=df.index)


class VolatilityRegimePercentileFeature(PriceOnlyFeatureMixin, StatelessFeature):
    """
    Trailing volatility regime percentile.

    Produced columns
    ----------------
    - vol_regime_pct_{window}_{vol_window} in [0, 1]
    - vol_regime_centered_{window}_{vol_window} in [-0.5, 0.5]

    Construction
    ------------
    1. Compute trailing realized volatility using `vol_window`
    2. Rank the current volatility level within its trailing `window` history

    Interpretation
    --------------
    - high percentile: current volatility is high relative to recent history
    - low percentile: current volatility is low relative to recent history
    """

    name = "volatility_regime_percentile"
    group = "volatility"
    description = "Trailing percentile rank of current realized volatility."

    def __init__(
        self,
        window: int = 96,
        *,
        vol_window: int = 24,
        return_type: str = "log",
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)

        ensure_positive_window(window, feature_name=self.name)
        ensure_positive_window(vol_window, feature_name=self.name)

        if return_type not in {"simple", "log"}:
            raise ValidationError(
                f"Feature '{self.name}' return_type must be 'simple' or 'log'."
            )

        self.window = int(window)
        self.vol_window = int(vol_window)
        self.return_type = return_type
        self.output_columns = (
            VolatilityNaming.regime_percentile(self.window, self.vol_window),
            VolatilityNaming.regime_centered(self.window, self.vol_window),
        )

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "window": self.window,
            "vol_window": self.vol_window,
            "return_type": self.return_type,
        }

    def warmup_period(self) -> int:
        return self.window + self.vol_window

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)

        if self.return_type == "simple":
            returns = close.pct_change()
        else:
            returns = np.log(close.where(close > 0.0)).diff()

        realized_vol = returns.rolling(
            window=self.vol_window,
            min_periods=self.vol_window,
        ).std()

        def _pct_rank_last(arr: np.ndarray) -> float:
            valid = arr[~np.isnan(arr)]
            if len(valid) == 0:
                return np.nan
            last = valid[-1]
            return float((valid <= last).mean())

        percentile = realized_vol.rolling(
            window=self.window,
            min_periods=self.window,
        ).apply(_pct_rank_last, raw=True)

        centered = percentile - 0.5

        return pd.DataFrame(
            {
                self.output_columns[0]: percentile,
                self.output_columns[1]: centered,
            },
            index=df.index,
        )


class VolatilityFeatureBundle(BaseFeature):
    """
    Convenience composite for common volatility features.

    Intended as a reusable early-research block before the full feature pipeline
    is assembled.
    """

    name = "volatility_feature_bundle"
    group = "volatility"
    description = "Composite bundle of common backward-looking volatility features."
    required_columns = ("open", "high", "low", "close", "volume")

    def __init__(
        self,
        *,
        realized_windows: Sequence[int] = (12, 24, 48),
        atr_windows: Sequence[int] = (14, 24),
        range_windows: Sequence[int] = (12, 24),
        regime_window: int = 96,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)

        self.realized_windows = _validate_windows(realized_windows, feature_name=self.name)
        self.atr_windows = _validate_windows(atr_windows, feature_name=self.name)
        self.range_windows = _validate_windows(range_windows, feature_name=self.name)
        ensure_positive_window(regime_window, feature_name=self.name)
        self.regime_window = int(regime_window)

        features: list[BaseFeature] = []

        for window in self.realized_windows:
            features.append(
                RollingVolatilityFeature(
                    window=window,
                    return_type="log",
                    annualized=False,
                    validate_dependencies=validate_dependencies,
                )
            )

        features.append(
            EWMAVolatilityFeature(
                span=max(self.realized_windows),
                return_type="log",
                annualized=False,
                validate_dependencies=validate_dependencies,
            )
        )

        features.append(TrueRangeFeature(validate_dependencies=validate_dependencies))

        for window in self.atr_windows:
            features.append(
                ATRFeature(
                    window=window,
                    validate_dependencies=validate_dependencies,
                )
            )

        for window in self.range_windows:
            features.append(
                ParkinsonVolatilityFeature(
                    window=window,
                    annualized=False,
                    validate_dependencies=validate_dependencies,
                )
            )
            features.append(
                GarmanKlassVolatilityFeature(
                    window=window,
                    annualized=False,
                    validate_dependencies=validate_dependencies,
                )
            )

        base_window = max(self.realized_windows)
        features.append(
            VolatilityOfVolatilityFeature(
                window=min(24, self.regime_window),
                base_window=base_window,
                return_type="log",
                validate_dependencies=validate_dependencies,
            )
        )
        features.append(
            VolatilityRegimePercentileFeature(
                window=self.regime_window,
                vol_window=base_window,
                return_type="log",
                validate_dependencies=validate_dependencies,
            )
        )

        self.collection = FeatureCollection(features)
        self.output_columns = tuple(
            col for spec in self.collection.specs() for col in spec.output_columns
        )

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "realized_windows": list(self.realized_windows),
            "atr_windows": list(self.atr_windows),
            "range_windows": list(self.range_windows),
            "regime_window": self.regime_window,
        }

    def warmup_period(self) -> int:
        warmups = [feature.warmup_period() for feature in self.collection.features]
        return max(warmups, default=0)

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        return self.collection.transform(df)


__all__ = [
    "DEFAULT_PERIODS_PER_YEAR",
    "VolatilityNaming",
    "RollingVolatilityFeature",
    "EWMAVolatilityFeature",
    "TrueRangeFeature",
    "ATRFeature",
    "ParkinsonVolatilityFeature",
    "GarmanKlassVolatilityFeature",
    "VolatilityOfVolatilityFeature",
    "VolatilityRegimePercentileFeature",
    "VolatilityFeatureBundle",
]