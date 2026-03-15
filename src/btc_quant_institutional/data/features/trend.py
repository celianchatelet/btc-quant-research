
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from btc_quant_institutional.core.exceptions import FeatureComputationError, ValidationError
from btc_quant_institutional.core.types import ConfigDict, DataFrameLike
from btc_quant_institutional.data.features.base import (
    OHLCVFeatureMixin,
    PriceOnlyFeatureMixin,
    RollingWindowFeature,
    StatelessFeature,
    ensure_positive_window,
)


def _as_numeric_series(
    df: pd.DataFrame,
    column: str,
    *,
    feature_name: str,
) -> pd.Series:
    """
    Extract a numeric pandas Series from the input frame.

    Raises
    ------
    FeatureComputationError
        If the column cannot be converted into a usable numeric series.
    """
    if column not in df.columns:
        raise FeatureComputationError(
            f"Feature '{feature_name}' requires column '{column}', but it was not found."
        )

    series = pd.to_numeric(df[column], errors="coerce")

    if series.isna().all():
        raise FeatureComputationError(
            f"Feature '{feature_name}' could not extract a usable numeric '{column}' series."
        )

    return series.astype(float)


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """
    Compute a safe ratio preserving NaNs where the denominator is zero/invalid.
    """
    denom = denominator.where(denominator != 0.0)
    return numerator / denom


def _rolling_linear_regression_stats(values: np.ndarray) -> tuple[float, float]:
    """
    Compute slope and R² of a simple linear regression over a trailing window.

    Parameters
    ----------
    values:
        1D array of windowed observations.

    Returns
    -------
    tuple[float, float]
        slope, r_squared

    Notes
    -----
    - returns NaNs if the input window is not fully valid
    - x is simply [0, 1, ..., n-1]
    """
    if np.isnan(values).any():
        return np.nan, np.nan

    n = len(values)
    if n < 2:
        return np.nan, np.nan

    x = np.arange(n, dtype=float)
    y = values.astype(float)

    x_mean = x.mean()
    y_mean = y.mean()

    x_centered = x - x_mean
    y_centered = y - y_mean

    denom = np.sum(x_centered**2)
    if denom <= 0.0:
        return np.nan, np.nan

    slope = float(np.sum(x_centered * y_centered) / denom)
    intercept = float(y_mean - slope * x_mean)

    fitted = intercept + slope * x
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - y_mean) ** 2))

    if ss_tot <= 0.0:
        r_squared = np.nan
    else:
        r_squared = float(1.0 - ss_res / ss_tot)

    return slope, r_squared


@dataclass(frozen=True)
class TrendNaming:
    """
    Centralized naming helpers for trend feature columns.
    """

    @staticmethod
    def ma_ratio(window: int) -> str:
        return f"ma_trend_ratio_{window}"

    @staticmethod
    def ema_ratio(window: int) -> str:
        return f"ema_trend_ratio_{window}"

    @staticmethod
    def ma_state(window: int) -> str:
        return f"ma_trend_state_{window}"

    @staticmethod
    def ema_state(window: int) -> str:
        return f"ema_trend_state_{window}"

    @staticmethod
    def dual_spread(short_window: int, long_window: int) -> str:
        return f"dual_ma_spread_{short_window}_{long_window}"

    @staticmethod
    def dual_state(short_window: int, long_window: int) -> str:
        return f"dual_ma_state_{short_window}_{long_window}"

    @staticmethod
    def dual_distance(short_window: int, long_window: int) -> str:
        return f"dual_ma_distance_{short_window}_{long_window}"

    @staticmethod
    def reg_slope(window: int) -> str:
        return f"trend_reg_slope_{window}"

    @staticmethod
    def reg_r2(window: int) -> str:
        return f"trend_reg_r2_{window}"

    @staticmethod
    def reg_strength(window: int) -> str:
        return f"trend_reg_strength_{window}"

    @staticmethod
    def efficiency(window: int) -> str:
        return f"trend_efficiency_{window}"

    @staticmethod
    def channel_position(window: int) -> str:
        return f"channel_position_{window}"

    @staticmethod
    def channel_width(window: int) -> str:
        return f"channel_width_{window}"


class MovingAverageTrendFeature(RollingWindowFeature, PriceOnlyFeatureMixin):
    """
    Single moving-average trend context feature.

    Produced columns
    ----------------
    - *_ratio_{window}: close / moving_average - 1
    - *_state_{window}: sign(close - moving_average) in {-1, 0, 1}

    Notes
    -----
    This is closely related to momentum, but here it is interpreted as a trend
    structure feature: whether price is above/below its trailing baseline and
    by how much.
    """

    name = "moving_average_trend"
    group = "trend"
    description = "Trend context from the relation between close and a trailing moving average."

    def __init__(
        self,
        window: int,
        *,
        average_type: str = "sma",
        min_periods: int | None = None,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(
            window=window,
            min_periods=min_periods,
            validate_dependencies=validate_dependencies,
        )

        if average_type not in {"sma", "ema"}:
            raise ValidationError(
                f"Feature '{self.name}' average_type must be 'sma' or 'ema'."
            )

        self.average_type = average_type
        self.output_columns = (
            (TrendNaming.ma_ratio(self.window), TrendNaming.ma_state(self.window))
            if average_type == "sma"
            else (TrendNaming.ema_ratio(self.window), TrendNaming.ema_state(self.window))
        )

    def parameter_snapshot(self) -> ConfigDict:
        base = super().parameter_snapshot()
        base["average_type"] = self.average_type
        return base

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)

        if self.average_type == "sma":
            avg = close.rolling(window=self.window, min_periods=self.min_periods).mean()
        else:
            avg = close.ewm(
                span=self.window,
                adjust=False,
                min_periods=self.min_periods,
            ).mean()

        ratio = _safe_ratio(close, avg) - 1.0
        state = np.sign(close - avg)

        return pd.DataFrame(
            {
                self.output_columns[0]: ratio,
                self.output_columns[1]: state,
            },
            index=df.index,
        )


class DualMovingAverageTrendFeature(PriceOnlyFeatureMixin, StatelessFeature):
    """
    Dual moving-average trend alignment feature.

    Produced columns
    ----------------
    - dual_ma_spread_{short}_{long}: short_ma / long_ma - 1
    - dual_ma_state_{short}_{long}: sign(short_ma - long_ma) in {-1, 0, 1}
    - dual_ma_distance_{short}_{long}: close / long_ma - 1

    Notes
    -----
    This is a classic and interpretable trend baseline:
    - spread > 0 suggests bullish alignment
    - spread < 0 suggests bearish alignment
    """

    name = "dual_moving_average_trend"
    group = "trend"
    description = "Dual moving-average trend alignment and distance features."

    def __init__(
        self,
        short_window: int = 12,
        *,
        long_window: int = 48,
        average_type: str = "sma",
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)

        ensure_positive_window(short_window, feature_name=self.name)
        ensure_positive_window(long_window, feature_name=self.name)

        if short_window >= long_window:
            raise ValidationError(
                f"Feature '{self.name}' requires short_window < long_window."
            )

        if average_type not in {"sma", "ema"}:
            raise ValidationError(
                f"Feature '{self.name}' average_type must be 'sma' or 'ema'."
            )

        self.short_window = int(short_window)
        self.long_window = int(long_window)
        self.average_type = average_type
        self.output_columns = (
            TrendNaming.dual_spread(self.short_window, self.long_window),
            TrendNaming.dual_state(self.short_window, self.long_window),
            TrendNaming.dual_distance(self.short_window, self.long_window),
        )

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "short_window": self.short_window,
            "long_window": self.long_window,
            "average_type": self.average_type,
        }

    def warmup_period(self) -> int:
        return self.long_window

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)

        if self.average_type == "sma":
            short_ma = close.rolling(window=self.short_window, min_periods=self.short_window).mean()
            long_ma = close.rolling(window=self.long_window, min_periods=self.long_window).mean()
        else:
            short_ma = close.ewm(
                span=self.short_window,
                adjust=False,
                min_periods=self.short_window,
            ).mean()
            long_ma = close.ewm(
                span=self.long_window,
                adjust=False,
                min_periods=self.long_window,
            ).mean()

        spread = _safe_ratio(short_ma, long_ma) - 1.0
        state = np.sign(short_ma - long_ma)
        distance = _safe_ratio(close, long_ma) - 1.0

        return pd.DataFrame(
            {
                self.output_columns[0]: spread,
                self.output_columns[1]: state,
                self.output_columns[2]: distance,
            },
            index=df.index,
        )


class RollingRegressionTrendFeature(RollingWindowFeature, PriceOnlyFeatureMixin):
    """
    Trailing linear-regression trend feature on log prices.

    Produced columns
    ----------------
    - trend_reg_slope_{window}: slope of trailing log-price regression
    - trend_reg_r2_{window}: fit quality / directional coherence
    - trend_reg_strength_{window}: slope * r2

    Interpretation
    --------------
    - positive slope => upward trend
    - negative slope => downward trend
    - higher R² => more coherent / persistent trend
    - strength combines direction and fit quality
    """

    name = "rolling_regression_trend"
    group = "trend"
    description = "Trailing regression-based trend direction and coherence on log prices."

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
            TrendNaming.reg_slope(self.window),
            TrendNaming.reg_r2(self.window),
            TrendNaming.reg_strength(self.window),
        )

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)
        log_close = np.log(close.where(close > 0.0))

        slope = pd.Series(np.nan, index=df.index, dtype=float)
        r2 = pd.Series(np.nan, index=df.index, dtype=float)

        for end_idx in range(len(log_close)):
            start_idx = end_idx - self.window + 1
            if start_idx < 0:
                continue

            window_values = log_close.iloc[start_idx : end_idx + 1].to_numpy(dtype=float)

            if np.count_nonzero(~np.isnan(window_values)) < self.min_periods:
                continue

            beta, r_squared = _rolling_linear_regression_stats(window_values)
            slope.iloc[end_idx] = beta
            r2.iloc[end_idx] = r_squared

        strength = slope * r2

        return pd.DataFrame(
            {
                self.output_columns[0]: slope,
                self.output_columns[1]: r2,
                self.output_columns[2]: strength,
            },
            index=df.index,
        )


class EfficiencyRatioTrendFeature(RollingWindowFeature, PriceOnlyFeatureMixin):
    """
    Kaufman-style directional efficiency ratio.

    Formula
    -------
    efficiency_t =
        abs(close_t - close_{t-window}) /
        sum_{i=t-window+1..t} abs(close_i - close_{i-1})

    Interpretation
    --------------
    - near 1: directional, smooth trend
    - near 0: choppy / noisy path
    """

    name = "efficiency_ratio_trend"
    group = "trend"
    description = "Directional efficiency ratio of trailing price movement."

    def __init__(
        self,
        window: int,
        *,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(window=window, validate_dependencies=validate_dependencies)
        self.output_columns = (TrendNaming.efficiency(self.window),)

    def warmup_period(self) -> int:
        return self.window

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)

        net_move = (close - close.shift(self.window)).abs()
        bar_move = close.diff().abs()
        path_length = bar_move.rolling(window=self.window, min_periods=self.min_periods).sum()

        efficiency = _safe_ratio(net_move, path_length)

        return pd.DataFrame({self.output_columns[0]: efficiency}, index=df.index)


class ChannelPositionTrendFeature(OHLCVFeatureMixin, RollingWindowFeature):
    """
    Position of close inside a trailing Donchian-like channel.

    Produced columns
    ----------------
    - channel_position_{window}
        Normalized position of the current close within the trailing high/low
        range, typically in [0, 1] when inside the channel.
    - channel_width_{window}
        Relative width of the trailing channel: (high / low) - 1

    Leakage note
    ------------
    Trailing high/low boundaries are shifted by 1 bar so that the channel
    represents information fully known before the current bar close is used
    as the numerator.
    """

    name = "channel_position_trend"
    group = "trend"
    description = "Normalized close position within a trailing shifted price channel."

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
            TrendNaming.channel_position(self.window),
            TrendNaming.channel_width(self.window),
        )

    def warmup_period(self) -> int:
        return self.window + 1

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        high = _as_numeric_series(df, "high", feature_name=self.name)
        low = _as_numeric_series(df, "low", feature_name=self.name)
        close = _as_numeric_series(df, "close", feature_name=self.name)

        trailing_high = high.rolling(window=self.window, min_periods=self.min_periods).max().shift(1)
        trailing_low = low.rolling(window=self.window, min_periods=self.min_periods).min().shift(1)

        channel_range = trailing_high - trailing_low
        safe_range = channel_range.where(channel_range != 0.0)

        position = (close - trailing_low) / safe_range
        width = _safe_ratio(trailing_high, trailing_low) - 1.0

        return pd.DataFrame(
            {
                self.output_columns[0]: position,
                self.output_columns[1]: width,
            },
            index=df.index,
        )


__all__ = [
    "TrendNaming",
    "MovingAverageTrendFeature",
    "DualMovingAverageTrendFeature",
    "RollingRegressionTrendFeature",
    "EfficiencyRatioTrendFeature",
    "ChannelPositionTrendFeature",
]