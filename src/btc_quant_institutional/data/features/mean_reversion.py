
from __future__ import annotations

from dataclasses import dataclass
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
class MeanReversionNaming:
    """
    Centralized naming helpers for mean-reversion feature columns.
    """

    @staticmethod
    def zscore(window: int) -> str:
        return f"mr_zscore_{window}"

    @staticmethod
    def abs_zscore(window: int) -> str:
        return f"mr_abs_zscore_{window}"

    @staticmethod
    def deviation(window: int) -> str:
        return f"mr_deviation_{window}"

    @staticmethod
    def bollinger_zscore(window: int, num_std: float) -> str:
        return f"bollinger_zscore_{window}_{str(num_std).replace('.', 'p')}"

    @staticmethod
    def bollinger_position(window: int, num_std: float) -> str:
        return f"bollinger_position_{window}_{str(num_std).replace('.', 'p')}"

    @staticmethod
    def bollinger_bandwidth(window: int, num_std: float) -> str:
        return f"bollinger_bandwidth_{window}_{str(num_std).replace('.', 'p')}"

    @staticmethod
    def rsi(window: int) -> str:
        return f"rsi_{window}"

    @staticmethod
    def rsi_centered(window: int) -> str:
        return f"rsi_centered_{window}"

    @staticmethod
    def percentile(window: int) -> str:
        return f"price_percentile_{window}"

    @staticmethod
    def centered_percentile(window: int) -> str:
        return f"price_percentile_centered_{window}"

    @staticmethod
    def range_position(window: int) -> str:
        return f"range_position_{window}"

    @staticmethod
    def centered_range_position(window: int) -> str:
        return f"range_position_centered_{window}"

    @staticmethod
    def vol_adjusted_stretch(horizon: int, vol_window: int) -> str:
        return f"vol_adj_stretch_{horizon}_{vol_window}"


class PriceZScoreReversionFeature(RollingWindowFeature, PriceOnlyFeatureMixin):
    """
    Rolling z-score of close relative to its trailing mean.

    Produced columns
    ----------------
    - mr_zscore_{window}
    - mr_abs_zscore_{window}
    - mr_deviation_{window}

    Interpretation
    --------------
    - positive z-score: price above trailing mean
    - negative z-score: price below trailing mean
    - large absolute z-score: stretched / overextended market state
    """

    name = "price_zscore_reversion"
    group = "mean_reversion"
    description = "Rolling z-score of close relative to its trailing mean."

    def __init__(
        self,
        window: int,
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
            MeanReversionNaming.zscore(self.window),
            MeanReversionNaming.abs_zscore(self.window),
            MeanReversionNaming.deviation(self.window),
        )

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)

        mean = close.rolling(window=self.window, min_periods=self.min_periods).mean()
        std = close.rolling(window=self.window, min_periods=self.min_periods).std()

        deviation = _safe_ratio(close, mean) - 1.0
        zscore = (close - mean) / std.replace(0.0, np.nan)

        out = {
            MeanReversionNaming.zscore(self.window): zscore,
            MeanReversionNaming.abs_zscore(self.window): zscore.abs(),
            MeanReversionNaming.deviation(self.window): deviation,
        }
        return pd.DataFrame(out, index=df.index)


class BollingerReversionFeature(RollingWindowFeature, PriceOnlyFeatureMixin):
    """
    Bollinger-style mean-reversion context.

    Produced columns
    ----------------
    - bollinger_zscore_{window}_{num_std}
    - bollinger_position_{window}_{num_std}
    - bollinger_bandwidth_{window}_{num_std}

    Interpretation
    --------------
    - z-score captures distance from the trailing mean in volatility units
    - position is roughly centered in [-1, 1] around the rolling mean
    - bandwidth measures relative dispersion / local volatility regime
    """

    name = "bollinger_reversion"
    group = "mean_reversion"
    description = "Bollinger-band style stretch, position, and bandwidth features."

    def __init__(
        self,
        window: int,
        *,
        num_std: float = 2.0,
        min_periods: int | None = None,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(
            window=window,
            min_periods=min_periods,
            validate_dependencies=validate_dependencies,
        )

        if num_std <= 0:
            raise ValidationError(f"Feature '{self.name}' requires num_std > 0.")

        self.num_std = float(num_std)
        self.output_columns = (
            MeanReversionNaming.bollinger_zscore(self.window, self.num_std),
            MeanReversionNaming.bollinger_position(self.window, self.num_std),
            MeanReversionNaming.bollinger_bandwidth(self.window, self.num_std),
        )

    def parameter_snapshot(self) -> ConfigDict:
        base = super().parameter_snapshot()
        base["num_std"] = self.num_std
        return base

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)

        mean = close.rolling(window=self.window, min_periods=self.min_periods).mean()
        std = close.rolling(window=self.window, min_periods=self.min_periods).std()

        upper = mean + self.num_std * std
        lower = mean - self.num_std * std

        zscore = (close - mean) / std.replace(0.0, np.nan)
        half_band = (upper - lower) / 2.0
        centered_position = (close - mean) / half_band.replace(0.0, np.nan)
        bandwidth = (upper - lower) / mean.replace(0.0, np.nan)

        out = {
            MeanReversionNaming.bollinger_zscore(self.window, self.num_std): zscore,
            MeanReversionNaming.bollinger_position(self.window, self.num_std): centered_position,
            MeanReversionNaming.bollinger_bandwidth(self.window, self.num_std): bandwidth,
        }
        return pd.DataFrame(out, index=df.index)


class RSIReversionFeature(RollingWindowFeature, PriceOnlyFeatureMixin):
    """
    Wilder-style RSI as a mean-reversion / exhaustion proxy.

    Produced columns
    ----------------
    - rsi_{window} in [0, 100]
    - rsi_centered_{window} in roughly [-1, 1]

    Interpretation
    --------------
    - high RSI: upside stretch / potential overbought state
    - low RSI: downside stretch / potential oversold state
    """

    name = "rsi_reversion"
    group = "mean_reversion"
    description = "RSI-based overextension proxy for mean-reversion research."

    def __init__(
        self,
        window: int = 14,
        *,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(window=window, validate_dependencies=validate_dependencies)
        self.output_columns = (
            MeanReversionNaming.rsi(self.window),
            MeanReversionNaming.rsi_centered(self.window),
        )

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)

        delta = close.diff()
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)

        avg_gain = gain.ewm(alpha=1 / self.window, adjust=False, min_periods=self.min_periods).mean()
        avg_loss = loss.ewm(alpha=1 / self.window, adjust=False, min_periods=self.min_periods).mean()

        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        rsi = 100.0 - (100.0 / (1.0 + rs))

        # Explicitly handle monotonic windows:
        rsi = rsi.where(~((avg_loss == 0.0) & (avg_gain > 0.0)), 100.0)
        rsi = rsi.where(~((avg_gain == 0.0) & (avg_loss > 0.0)), 0.0)

        centered = (rsi - 50.0) / 50.0

        out = {
            MeanReversionNaming.rsi(self.window): rsi,
            MeanReversionNaming.rsi_centered(self.window): centered,
        }
        return pd.DataFrame(out, index=df.index)


class RollingPercentileReversionFeature(RollingWindowFeature, PriceOnlyFeatureMixin):
    """
    Rolling percentile rank of the current close within a trailing window.

    Produced columns
    ----------------
    - price_percentile_{window} in [0, 1]
    - price_percentile_centered_{window} in [-0.5, 0.5]

    Interpretation
    --------------
    High percentile indicates price is near the top of its trailing distribution,
    low percentile indicates price is near the bottom.
    """

    name = "rolling_percentile_reversion"
    group = "mean_reversion"
    description = "Rolling percentile rank of close within its trailing history."

    def __init__(
        self,
        window: int,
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
            MeanReversionNaming.percentile(self.window),
            MeanReversionNaming.centered_percentile(self.window),
        )

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)

        def _pct_rank_last(arr: np.ndarray) -> float:
            valid = arr[~np.isnan(arr)]
            if len(valid) == 0:
                return np.nan
            last = valid[-1]
            return float((valid <= last).mean())

        percentile = close.rolling(window=self.window, min_periods=self.min_periods).apply(
            _pct_rank_last,
            raw=True,
        )
        centered = percentile - 0.5

        out = {
            MeanReversionNaming.percentile(self.window): percentile,
            MeanReversionNaming.centered_percentile(self.window): centered,
        }
        return pd.DataFrame(out, index=df.index)


class RangePositionReversionFeature(OHLCVFeatureMixin, RollingWindowFeature):
    """
    Position of close inside the trailing high-low range.

    Produced columns
    ----------------
    - range_position_{window} in [0, 1] when inside the trailing range
    - range_position_centered_{window} in [-0.5, 0.5]

    Notes
    -----
    The rolling range is shifted by 1 bar to make the reference range strictly
    pre-current-bar and therefore cleaner for signal construction.
    """

    name = "range_position_reversion"
    group = "mean_reversion"
    description = "Position of close within the shifted trailing high-low range."

    def __init__(
        self,
        window: int,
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
            MeanReversionNaming.range_position(self.window),
            MeanReversionNaming.centered_range_position(self.window),
        )

    def warmup_period(self) -> int:
        return self.window + 1

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        high = _as_numeric_series(df, "high", feature_name=self.name)
        low = _as_numeric_series(df, "low", feature_name=self.name)
        close = _as_numeric_series(df, "close", feature_name=self.name)

        trailing_high = high.rolling(window=self.window, min_periods=self.min_periods).max().shift(1)
        trailing_low = low.rolling(window=self.window, min_periods=self.min_periods).min().shift(1)

        position = (close - trailing_low) / (trailing_high - trailing_low).replace(0.0, np.nan)
        centered = position - 0.5

        out = {
            MeanReversionNaming.range_position(self.window): position,
            MeanReversionNaming.centered_range_position(self.window): centered,
        }
        return pd.DataFrame(out, index=df.index)


class VolatilityAdjustedStretchFeature(PriceOnlyFeatureMixin, StatelessFeature):
    """
    Volatility-adjusted short-term stretch.

    Formula
    -------
    pct_change(horizon) / rolling_std(1-bar returns, vol_window)

    Interpretation
    --------------
    Large positive values indicate an unusually strong short-term upside move
    relative to recent volatility; large negative values indicate an unusually
    strong downside stretch.
    """

    name = "volatility_adjusted_stretch"
    group = "mean_reversion"
    description = "Short-term price stretch normalized by trailing volatility."

    def __init__(
        self,
        horizon: int = 3,
        *,
        vol_window: int = 24,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)
        ensure_positive_window(horizon, feature_name=self.name)
        ensure_positive_window(vol_window, feature_name=self.name)

        self.horizon = int(horizon)
        self.vol_window = int(vol_window)
        self.output_columns = (
            MeanReversionNaming.vol_adjusted_stretch(self.horizon, self.vol_window),
        )

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "horizon": self.horizon,
            "vol_window": self.vol_window,
        }

    def warmup_period(self) -> int:
        return max(self.horizon, self.vol_window)

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)

        stretch = close.pct_change(self.horizon)
        vol = close.pct_change().rolling(self.vol_window, min_periods=self.vol_window).std()
        result = stretch / vol.replace(0.0, np.nan)

        return pd.DataFrame({self.output_columns[0]: result}, index=df.index)


class MeanReversionFeatureBundle(BaseFeature):
    """
    Convenience composite for common mean-reversion features.

    Intended as a reusable early-research block before the full feature pipeline
    is assembled.
    """

    name = "mean_reversion_feature_bundle"
    group = "mean_reversion"
    description = "Composite bundle of common backward-looking mean-reversion features."
    required_columns = ("open", "high", "low", "close", "volume")

    def __init__(
        self,
        *,
        zscore_windows: Sequence[int] = (12, 24, 48),
        bollinger_windows: Sequence[int] = (20,),
        rsi_windows: Sequence[int] = (14,),
        percentile_windows: Sequence[int] = (24, 48),
        range_windows: Sequence[int] = (24, 48),
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)

        self.zscore_windows = _validate_windows(zscore_windows, feature_name=self.name)
        self.bollinger_windows = _validate_windows(bollinger_windows, feature_name=self.name)
        self.rsi_windows = _validate_windows(rsi_windows, feature_name=self.name)
        self.percentile_windows = _validate_windows(percentile_windows, feature_name=self.name)
        self.range_windows = _validate_windows(range_windows, feature_name=self.name)

        features: list[BaseFeature] = []

        for window in self.zscore_windows:
            features.append(
                PriceZScoreReversionFeature(
                    window=window,
                    validate_dependencies=validate_dependencies,
                )
            )

        for window in self.bollinger_windows:
            features.append(
                BollingerReversionFeature(
                    window=window,
                    num_std=2.0,
                    validate_dependencies=validate_dependencies,
                )
            )

        for window in self.rsi_windows:
            features.append(
                RSIReversionFeature(
                    window=window,
                    validate_dependencies=validate_dependencies,
                )
            )

        for window in self.percentile_windows:
            features.append(
                RollingPercentileReversionFeature(
                    window=window,
                    validate_dependencies=validate_dependencies,
                )
            )

        for window in self.range_windows:
            features.append(
                RangePositionReversionFeature(
                    window=window,
                    validate_dependencies=validate_dependencies,
                )
            )

        stretch_horizon = min(3, min(self.zscore_windows))
        stretch_vol_window = max(max(self.zscore_windows), 24)

        features.append(
            VolatilityAdjustedStretchFeature(
                horizon=stretch_horizon,
                vol_window=stretch_vol_window,
                validate_dependencies=validate_dependencies,
            )
        )

        self.collection = FeatureCollection(features)
        self.output_columns = tuple(
            col for spec in self.collection.specs() for col in spec.output_columns
        )

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "zscore_windows": list(self.zscore_windows),
            "bollinger_windows": list(self.bollinger_windows),
            "rsi_windows": list(self.rsi_windows),
            "percentile_windows": list(self.percentile_windows),
            "range_windows": list(self.range_windows),
        }

    def warmup_period(self) -> int:
        warmups = [feature.warmup_period() for feature in self.collection.features]
        return max(warmups, default=0)

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        return self.collection.transform(df)


__all__ = [
    "MeanReversionNaming",
    "PriceZScoreReversionFeature",
    "BollingerReversionFeature",
    "RSIReversionFeature",
    "RollingPercentileReversionFeature",
    "RangePositionReversionFeature",
    "VolatilityAdjustedStretchFeature",
    "MeanReversionFeatureBundle",
]