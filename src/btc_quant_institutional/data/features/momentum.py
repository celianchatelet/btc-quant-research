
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
    VolumeAwareFeatureMixin,
    ensure_columns_exist,
    ensure_positive_window,
)
from btc_quant_institutional.data.features.returns import (
    LogReturnFeature,
    MultiHorizonReturnFeature,
    ReturnNaming,
    RollingReturnStatsFeature,
)


def _as_numeric_series(df: pd.DataFrame, column: str, *, feature_name: str) -> pd.Series:
    ensure_columns_exist(df, (column,), feature_name=feature_name)
    series = pd.to_numeric(df[column], errors="coerce")
    if series.isna().all():
        raise FeatureComputationError(
            f"Feature '{feature_name}' could not extract a usable numeric '{column}' series."
        )
    return series.astype(float)


def _validate_horizons(horizons: Sequence[int], *, feature_name: str) -> list[int]:
    if not horizons:
        raise ValidationError(f"Feature '{feature_name}' requires at least one horizon.")
    clean = [int(h) for h in horizons]
    for h in clean:
        ensure_positive_window(h, feature_name=feature_name)
    if len(set(clean)) != len(clean):
        raise ValidationError(
            f"Feature '{feature_name}' requires unique horizons. Got {list(horizons)!r}."
        )
    return clean


@dataclass(frozen=True)
class MomentumNaming:
    """
    Centralized naming helpers for momentum feature columns.
    """

    @staticmethod
    def price(horizon: int) -> str:
        return f"mom_{horizon}"

    @staticmethod
    def log_price(horizon: int) -> str:
        return f"log_mom_{horizon}"

    @staticmethod
    def ma_distance(window: int) -> str:
        return f"ma_dist_{window}"

    @staticmethod
    def ema_distance(window: int) -> str:
        return f"ema_dist_{window}"

    @staticmethod
    def ma_slope(window: int, slope_horizon: int) -> str:
        return f"ma_slope_{window}_{slope_horizon}"

    @staticmethod
    def ema_slope(window: int, slope_horizon: int) -> str:
        return f"ema_slope_{window}_{slope_horizon}"

    @staticmethod
    def breakout_high(window: int) -> str:
        return f"breakout_high_dist_{window}"

    @staticmethod
    def breakout_low(window: int) -> str:
        return f"breakout_low_dist_{window}"

    @staticmethod
    def percentile(window: int) -> str:
        return f"momentum_pct_rank_{window}"

    @staticmethod
    def streak(window: int) -> str:
        return f"up_streak_{window}"

    @staticmethod
    def signed_streak(window: int) -> str:
        return f"signed_streak_{window}"

    @staticmethod
    def vol_adjusted(horizon: int, vol_window: int) -> str:
        return f"vol_adj_mom_{horizon}_{vol_window}"

    @staticmethod
    def acceleration(short_horizon: int, long_horizon: int) -> str:
        return f"mom_accel_{short_horizon}_{long_horizon}"

    @staticmethod
    def volume_confirmed(horizon: int, vol_window: int) -> str:
        return f"vol_confirmed_mom_{horizon}_{vol_window}"


class PriceMomentumFeature(PriceOnlyFeatureMixin, StatelessFeature):
    """
    Backward-looking simple or log price momentum over one or more horizons.

    Notes
    -----
    This is essentially the canonical trailing return / momentum primitive.
    It is intentionally separate from returns.py for semantic clarity.
    """

    name = "price_momentum"
    group = "momentum"
    description = "Backward-looking price momentum over one or more horizons."

    def __init__(
        self,
        horizons: Sequence[int] = (3, 6, 12, 24),
        *,
        return_type: str = "simple",
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)
        self.horizons = _validate_horizons(horizons, feature_name=self.name)

        if return_type not in {"simple", "log"}:
            raise ValidationError(
                f"Feature '{self.name}' return_type must be 'simple' or 'log'."
            )
        self.return_type = return_type
        self.output_columns = tuple(
            MomentumNaming.price(h) if return_type == "simple" else MomentumNaming.log_price(h)
            for h in self.horizons
        )

    def parameter_snapshot(self) -> ConfigDict:
        return {"horizons": list(self.horizons), "return_type": self.return_type}

    def warmup_period(self) -> int:
        return max(self.horizons)

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)
        out: dict[str, pd.Series] = {}

        if self.return_type == "simple":
            for h in self.horizons:
                out[MomentumNaming.price(h)] = close.pct_change(periods=h)
        else:
            positive = close.where(close > 0.0)
            logged = np.log(positive)
            for h in self.horizons:
                out[MomentumNaming.log_price(h)] = logged.diff(h)

        return pd.DataFrame(out, index=df.index)


class MovingAverageDistanceMomentumFeature(RollingWindowFeature, PriceOnlyFeatureMixin):
    """
    Distance of price to SMA / EMA, expressed in relative terms.

    Interpretation
    --------------
    Positive values indicate price above its moving average.
    Negative values indicate price below its moving average.
    """

    name = "moving_average_distance_momentum"
    group = "momentum"
    description = "Relative distance of close price to SMA or EMA."

    def __init__(
        self,
        window: int,
        *,
        average_type: str = "sma",
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(window=window, validate_dependencies=validate_dependencies)

        if average_type not in {"sma", "ema"}:
            raise ValidationError(
                f"Feature '{self.name}' average_type must be 'sma' or 'ema'."
            )

        self.average_type = average_type
        self.output_columns = (
            (MomentumNaming.ma_distance(self.window),)
            if self.average_type == "sma"
            else (MomentumNaming.ema_distance(self.window),)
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
            avg = close.ewm(span=self.window, adjust=False, min_periods=self.min_periods).mean()

        distance = close / avg - 1.0
        return pd.DataFrame({self.output_columns[0]: distance}, index=df.index)


class MovingAverageSlopeMomentumFeature(RollingWindowFeature, PriceOnlyFeatureMixin):
    """
    Trailing slope-like momentum derived from SMA / EMA changes.

    Formula
    -------
    slope_t = MA_t / MA_{t-k} - 1
    """

    name = "moving_average_slope_momentum"
    group = "momentum"
    description = "Slope-like momentum of a moving average over a trailing horizon."

    def __init__(
        self,
        window: int,
        *,
        slope_horizon: int = 3,
        average_type: str = "sma",
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(window=window, validate_dependencies=validate_dependencies)
        ensure_positive_window(slope_horizon, feature_name=self.name)

        if average_type not in {"sma", "ema"}:
            raise ValidationError(
                f"Feature '{self.name}' average_type must be 'sma' or 'ema'."
            )

        self.slope_horizon = int(slope_horizon)
        self.average_type = average_type
        self.output_columns = (
            (MomentumNaming.ma_slope(self.window, self.slope_horizon),)
            if average_type == "sma"
            else (MomentumNaming.ema_slope(self.window, self.slope_horizon),)
        )

    def parameter_snapshot(self) -> ConfigDict:
        base = super().parameter_snapshot()
        base.update(
            {
                "slope_horizon": self.slope_horizon,
                "average_type": self.average_type,
            }
        )
        return base

    def warmup_period(self) -> int:
        return self.window + self.slope_horizon

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)

        if self.average_type == "sma":
            avg = close.rolling(window=self.window, min_periods=self.min_periods).mean()
        else:
            avg = close.ewm(span=self.window, adjust=False, min_periods=self.min_periods).mean()

        slope = avg / avg.shift(self.slope_horizon) - 1.0
        return pd.DataFrame({self.output_columns[0]: slope}, index=df.index)


class BreakoutDistanceMomentumFeature(OHLCVFeatureMixin, RollingWindowFeature):
    """
    Distance of close to trailing rolling high / low.

    Produced columns
    ----------------
    - breakout_high_dist_{window}
    - breakout_low_dist_{window}

    Notes
    -----
    Rolling extrema are shifted by 1 bar to avoid contaminating the trailing
    range with the current bar.
    """

    name = "breakout_distance_momentum"
    group = "momentum"
    description = "Distance of close to trailing breakout levels."

    def __init__(
        self,
        window: int,
        *,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(window=window, validate_dependencies=validate_dependencies)
        self.output_columns = (
            MomentumNaming.breakout_high(self.window),
            MomentumNaming.breakout_low(self.window),
        )

    def warmup_period(self) -> int:
        return self.window + 1

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        high = _as_numeric_series(df, "high", feature_name=self.name)
        low = _as_numeric_series(df, "low", feature_name=self.name)
        close = _as_numeric_series(df, "close", feature_name=self.name)

        trailing_high = high.rolling(self.window, min_periods=self.min_periods).max().shift(1)
        trailing_low = low.rolling(self.window, min_periods=self.min_periods).min().shift(1)

        out = {
            MomentumNaming.breakout_high(self.window): close / trailing_high - 1.0,
            MomentumNaming.breakout_low(self.window): close / trailing_low - 1.0,
        }
        return pd.DataFrame(out, index=df.index)


class RollingPercentileMomentumFeature(RollingWindowFeature, PriceOnlyFeatureMixin):
    """
    Rolling percentile rank of trailing cumulative momentum.

    Interpretation
    --------------
    High values indicate that current trailing momentum is strong relative to
    its recent history. Low values indicate local momentum weakness.
    """

    name = "rolling_percentile_momentum"
    group = "momentum"
    description = "Rolling percentile rank of trailing momentum."

    def __init__(
        self,
        window: int,
        *,
        momentum_horizon: int = 12,
        min_periods: int | None = None,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(
            window=window,
            min_periods=min_periods,
            validate_dependencies=validate_dependencies,
        )
        ensure_positive_window(momentum_horizon, feature_name=self.name)
        self.momentum_horizon = int(momentum_horizon)
        self.output_columns = (MomentumNaming.percentile(self.window),)

    def parameter_snapshot(self) -> ConfigDict:
        base = super().parameter_snapshot()
        base["momentum_horizon"] = self.momentum_horizon
        return base

    def warmup_period(self) -> int:
        return self.window + self.momentum_horizon

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)
        mom = close.pct_change(self.momentum_horizon)

        def _pct_rank_last(arr: np.ndarray) -> float:
            valid = arr[~np.isnan(arr)]
            if len(valid) == 0:
                return np.nan
            last = valid[-1]
            return float((valid <= last).mean())

        ranked = mom.rolling(window=self.window, min_periods=self.min_periods).apply(
            _pct_rank_last,
            raw=True,
        )
        return pd.DataFrame({self.output_columns[0]: ranked}, index=df.index)


class MomentumStreakFeature(RollingWindowFeature, PriceOnlyFeatureMixin):
    """
    Persistence / streak feature based on the sign of 1-bar returns.

    Produced columns
    ----------------
    - up_streak_{window}: trailing fraction of positive returns
    - signed_streak_{window}: trailing mean sign in [-1, 1]
    """

    name = "momentum_streak"
    group = "momentum"
    description = "Trailing persistence of positive/negative returns."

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
            MomentumNaming.streak(self.window),
            MomentumNaming.signed_streak(self.window),
        )

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)
        ret_1 = close.pct_change()

        sign = np.sign(ret_1)
        up = (ret_1 > 0.0).astype(float)

        out = {
            MomentumNaming.streak(self.window): up.rolling(
                window=self.window,
                min_periods=self.min_periods,
            ).mean(),
            MomentumNaming.signed_streak(self.window): sign.rolling(
                window=self.window,
                min_periods=self.min_periods,
            ).mean(),
        }
        return pd.DataFrame(out, index=df.index)


class VolatilityAdjustedMomentumFeature(PriceOnlyFeatureMixin, StatelessFeature):
    """
    Volatility-adjusted momentum.

    Formula
    -------
    trailing momentum / trailing return volatility

    Notes
    -----
    This is a practical and interpretable risk-adjusted momentum proxy.
    """

    name = "volatility_adjusted_momentum"
    group = "momentum"
    description = "Trailing momentum normalized by trailing return volatility."

    def __init__(
        self,
        horizon: int = 12,
        *,
        vol_window: int = 24,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)
        ensure_positive_window(horizon, feature_name=self.name)
        ensure_positive_window(vol_window, feature_name=self.name)
        self.horizon = int(horizon)
        self.vol_window = int(vol_window)
        self.output_columns = (MomentumNaming.vol_adjusted(self.horizon, self.vol_window),)

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "horizon": self.horizon,
            "vol_window": self.vol_window,
        }

    def warmup_period(self) -> int:
        return max(self.horizon, self.vol_window)

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)

        momentum = close.pct_change(self.horizon)
        vol = close.pct_change().rolling(self.vol_window, min_periods=self.vol_window).std()

        result = momentum / vol.replace(0.0, np.nan)
        return pd.DataFrame({self.output_columns[0]: result}, index=df.index)


class MomentumAccelerationFeature(PriceOnlyFeatureMixin, StatelessFeature):
    """
    Momentum acceleration from short-vs-long trailing momentum.

    Formula
    -------
    mom(short) - mom(long)

    Interpretation
    --------------
    Positive values indicate that shorter-term momentum exceeds longer-term
    momentum, which can be read as trend acceleration.
    """

    name = "momentum_acceleration"
    group = "momentum"
    description = "Difference between short-horizon and long-horizon momentum."

    def __init__(
        self,
        short_horizon: int = 6,
        *,
        long_horizon: int = 24,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)
        ensure_positive_window(short_horizon, feature_name=self.name)
        ensure_positive_window(long_horizon, feature_name=self.name)

        if short_horizon >= long_horizon:
            raise ValidationError(
                f"Feature '{self.name}' requires short_horizon < long_horizon."
            )

        self.short_horizon = int(short_horizon)
        self.long_horizon = int(long_horizon)
        self.output_columns = (
            MomentumNaming.acceleration(self.short_horizon, self.long_horizon),
        )

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "short_horizon": self.short_horizon,
            "long_horizon": self.long_horizon,
        }

    def warmup_period(self) -> int:
        return self.long_horizon

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)
        short_mom = close.pct_change(self.short_horizon)
        long_mom = close.pct_change(self.long_horizon)
        accel = short_mom - long_mom
        return pd.DataFrame({self.output_columns[0]: accel}, index=df.index)


class VolumeConfirmedMomentumFeature(VolumeAwareFeatureMixin, StatelessFeature):
    """
    Momentum confirmed by relative volume.

    Formula
    -------
    trailing momentum * (volume / rolling_mean(volume))

    Interpretation
    --------------
    Strengthens momentum when accompanied by stronger-than-usual volume.
    """

    name = "volume_confirmed_momentum"
    group = "momentum"
    description = "Trailing momentum scaled by relative volume confirmation."

    def __init__(
        self,
        horizon: int = 12,
        *,
        volume_window: int = 24,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)
        ensure_positive_window(horizon, feature_name=self.name)
        ensure_positive_window(volume_window, feature_name=self.name)

        self.horizon = int(horizon)
        self.volume_window = int(volume_window)
        self.output_columns = (
            MomentumNaming.volume_confirmed(self.horizon, self.volume_window),
        )

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "horizon": self.horizon,
            "volume_window": self.volume_window,
        }

    def warmup_period(self) -> int:
        return max(self.horizon, self.volume_window)

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)
        volume = _as_numeric_series(df, "volume", feature_name=self.name)

        momentum = close.pct_change(self.horizon)
        rel_volume = volume / volume.rolling(
            self.volume_window,
            min_periods=self.volume_window,
        ).mean()

        result = momentum * rel_volume.replace([np.inf, -np.inf], np.nan)
        return pd.DataFrame({self.output_columns[0]: result}, index=df.index)


class MomentumFeatureBundle(BaseFeature):
    """
    Convenience composite for common momentum features.

    Intended as a reusable early-research block before the full feature pipeline
    is assembled.
    """

    name = "momentum_feature_bundle"
    group = "momentum"
    description = "Composite bundle of common backward-looking momentum features."
    required_columns = ("open", "high", "low", "close", "volume")

    def __init__(
        self,
        *,
        price_horizons: Sequence[int] = (3, 6, 12, 24),
        ma_windows: Sequence[int] = (12, 24, 48),
        breakout_windows: Sequence[int] = (24, 48),
        percentile_windows: Sequence[int] = (48,),
        streak_windows: Sequence[int] = (12, 24),
        include_log_momentum: bool = False,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)

        self.price_horizons = _validate_horizons(price_horizons, feature_name=self.name)
        self.ma_windows = _validate_horizons(ma_windows, feature_name=self.name)
        self.breakout_windows = _validate_horizons(breakout_windows, feature_name=self.name)
        self.percentile_windows = _validate_horizons(
            percentile_windows,
            feature_name=self.name,
        )
        self.streak_windows = _validate_horizons(streak_windows, feature_name=self.name)
        self.include_log_momentum = bool(include_log_momentum)

        features: list[BaseFeature] = [
            PriceMomentumFeature(
                horizons=self.price_horizons,
                return_type="simple",
                validate_dependencies=validate_dependencies,
            )
        ]

        if self.include_log_momentum:
            features.append(
                PriceMomentumFeature(
                    horizons=self.price_horizons,
                    return_type="log",
                    validate_dependencies=validate_dependencies,
                )
            )

        for window in self.ma_windows:
            features.append(
                MovingAverageDistanceMomentumFeature(
                    window=window,
                    average_type="sma",
                    validate_dependencies=validate_dependencies,
                )
            )
            features.append(
                MovingAverageSlopeMomentumFeature(
                    window=window,
                    slope_horizon=max(1, window // 4),
                    average_type="sma",
                    validate_dependencies=validate_dependencies,
                )
            )

        for window in self.breakout_windows:
            features.append(
                BreakoutDistanceMomentumFeature(
                    window=window,
                    validate_dependencies=validate_dependencies,
                )
            )

        for window in self.percentile_windows:
            features.append(
                RollingPercentileMomentumFeature(
                    window=window,
                    momentum_horizon=max(1, window // 4),
                    validate_dependencies=validate_dependencies,
                )
            )

        for window in self.streak_windows:
            features.append(
                MomentumStreakFeature(
                    window=window,
                    validate_dependencies=validate_dependencies,
                )
            )

        if self.price_horizons:
            features.append(
                VolatilityAdjustedMomentumFeature(
                    horizon=max(self.price_horizons[min(len(self.price_horizons) - 1, 2)], 1),
                    vol_window=max(max(self.ma_windows), 24),
                    validate_dependencies=validate_dependencies,
                )
            )

        self.collection = FeatureCollection(features)
        self.output_columns = tuple(
            col for spec in self.collection.specs() for col in spec.output_columns
        )

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "price_horizons": list(self.price_horizons),
            "ma_windows": list(self.ma_windows),
            "breakout_windows": list(self.breakout_windows),
            "percentile_windows": list(self.percentile_windows),
            "streak_windows": list(self.streak_windows),
            "include_log_momentum": self.include_log_momentum,
        }

    def warmup_period(self) -> int:
        candidates = [max(self.price_horizons)]
        if self.ma_windows:
            candidates.append(max(self.ma_windows) + max(1, max(self.ma_windows) // 4))
        if self.breakout_windows:
            candidates.append(max(self.breakout_windows) + 1)
        if self.percentile_windows:
            candidates.append(max(self.percentile_windows) + max(1, max(self.percentile_windows) // 4))
        if self.streak_windows:
            candidates.append(max(self.streak_windows))
        return max(candidates)

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        return self.collection.transform(df)


__all__ = [
    "MomentumNaming",
    "PriceMomentumFeature",
    "MovingAverageDistanceMomentumFeature",
    "MovingAverageSlopeMomentumFeature",
    "BreakoutDistanceMomentumFeature",
    "RollingPercentileMomentumFeature",
    "MomentumStreakFeature",
    "VolatilityAdjustedMomentumFeature",
    "MomentumAccelerationFeature",
    "VolumeConfirmedMomentumFeature",
    "MomentumFeatureBundle",
]