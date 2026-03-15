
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
    RollingWindowFeature,
    StatelessFeature,
    VolumeAwareFeatureMixin,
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


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denom = denominator.where(denominator != 0.0)
    return numerator / denom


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


@dataclass(frozen=True)
class VolumeNaming:
    """
    Centralized naming helpers for volume feature columns.
    """

    @staticmethod
    def relative_volume(window: int) -> str:
        return f"rel_volume_{window}"

    @staticmethod
    def volume_zscore(window: int) -> str:
        return f"volume_zscore_{window}"

    @staticmethod
    def log_volume_zscore(window: int) -> str:
        return f"log_volume_zscore_{window}"

    @staticmethod
    def volume_momentum(horizon: int) -> str:
        return f"volume_mom_{horizon}"

    @staticmethod
    def log_volume_momentum(horizon: int) -> str:
        return f"log_volume_mom_{horizon}"

    @staticmethod
    def obv() -> str:
        return "obv"

    @staticmethod
    def obv_slope(window: int) -> str:
        return f"obv_slope_{window}"

    @staticmethod
    def obv_zscore(window: int) -> str:
        return f"obv_zscore_{window}"

    @staticmethod
    def vpt() -> str:
        return "vpt"

    @staticmethod
    def vpt_slope(window: int) -> str:
        return f"vpt_slope_{window}"

    @staticmethod
    def money_flow_multiplier() -> str:
        return "money_flow_multiplier"

    @staticmethod
    def money_flow_volume() -> str:
        return "money_flow_volume"

    @staticmethod
    def cmf(window: int) -> str:
        return f"cmf_{window}"

    @staticmethod
    def rolling_vwap(window: int) -> str:
        return f"rolling_vwap_{window}"

    @staticmethod
    def rolling_vwap_distance(window: int) -> str:
        return f"rolling_vwap_dist_{window}"

    @staticmethod
    def volume_regime_percentile(window: int, baseline_window: int) -> str:
        return f"volume_regime_pct_{window}_{baseline_window}"

    @staticmethod
    def volume_regime_centered(window: int, baseline_window: int) -> str:
        return f"volume_regime_centered_{window}_{baseline_window}"


class RelativeVolumeFeature(RollingWindowFeature, VolumeAwareFeatureMixin):
    """
    Relative volume versus trailing average volume.

    Produced columns
    ----------------
    - rel_volume_{window}
    - volume_zscore_{window}
    - log_volume_zscore_{window}

    Interpretation
    --------------
    - relative volume > 1: current participation is above recent baseline
    - positive z-score: unusually high volume
    - log-volume z-score is often more robust under heavy-tailed crypto volume
    """

    name = "relative_volume"
    group = "volume"
    description = "Relative and standardized current volume versus trailing history."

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
            VolumeNaming.relative_volume(self.window),
            VolumeNaming.volume_zscore(self.window),
            VolumeNaming.log_volume_zscore(self.window),
        )

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        volume = _as_numeric_series(df, "volume", feature_name=self.name)

        mean = volume.rolling(window=self.window, min_periods=self.min_periods).mean()
        std = volume.rolling(window=self.window, min_periods=self.min_periods).std()

        rel_volume = _safe_ratio(volume, mean)
        volume_zscore = (volume - mean) / std.replace(0.0, np.nan)

        log_volume = np.log1p(volume.clip(lower=0.0))
        log_mean = log_volume.rolling(window=self.window, min_periods=self.min_periods).mean()
        log_std = log_volume.rolling(window=self.window, min_periods=self.min_periods).std()
        log_volume_zscore = (log_volume - log_mean) / log_std.replace(0.0, np.nan)

        return pd.DataFrame(
            {
                VolumeNaming.relative_volume(self.window): rel_volume,
                VolumeNaming.volume_zscore(self.window): volume_zscore,
                VolumeNaming.log_volume_zscore(self.window): log_volume_zscore,
            },
            index=df.index,
        )


class VolumeMomentumFeature(VolumeAwareFeatureMixin, StatelessFeature):
    """
    Backward-looking volume momentum over one or more horizons.

    Produced columns
    ----------------
    - volume_mom_{horizon}       : volume / volume.shift(h) - 1
    - log_volume_mom_{horizon}   : log1p(volume) difference over horizon

    Notes
    -----
    This captures whether participation is expanding or contracting relative to
    its own recent past.
    """

    name = "volume_momentum"
    group = "volume"
    description = "Backward-looking momentum of raw and log volume."

    def __init__(
        self,
        horizons: Sequence[int] = (1, 3, 6, 12, 24),
        *,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)
        self.horizons = _validate_windows(horizons, feature_name=self.name)

        self.output_columns = tuple(
            [VolumeNaming.volume_momentum(h) for h in self.horizons]
            + [VolumeNaming.log_volume_momentum(h) for h in self.horizons]
        )

    def parameter_snapshot(self) -> ConfigDict:
        return {"horizons": list(self.horizons)}

    def warmup_period(self) -> int:
        return max(self.horizons)

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        volume = _as_numeric_series(df, "volume", feature_name=self.name)
        log_volume = np.log1p(volume.clip(lower=0.0))

        out: dict[str, pd.Series] = {}
        for horizon in self.horizons:
            out[VolumeNaming.volume_momentum(horizon)] = volume / volume.shift(horizon) - 1.0
            out[VolumeNaming.log_volume_momentum(horizon)] = log_volume.diff(horizon)

        return pd.DataFrame(out, index=df.index)


class OnBalanceVolumeFeature(OHLCVFeatureMixin, StatelessFeature):
    """
    On-Balance Volume (OBV) and trailing OBV diagnostics.

    Produced columns
    ----------------
    - obv
    - obv_slope_{window}
    - obv_zscore_{window}

    Notes
    -----
    OBV is cumulative and can become large in magnitude. This is expected.
    The slope and z-score variants are usually more directly exploitable in
    research than the raw OBV level alone.
    """

    name = "on_balance_volume"
    group = "volume"
    description = "OBV plus trailing slope and z-score diagnostics."

    def __init__(
        self,
        slope_window: int = 12,
        *,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)
        ensure_positive_window(slope_window, feature_name=self.name)

        self.slope_window = int(slope_window)
        self.output_columns = (
            VolumeNaming.obv(),
            VolumeNaming.obv_slope(self.slope_window),
            VolumeNaming.obv_zscore(self.slope_window),
        )

    def parameter_snapshot(self) -> ConfigDict:
        return {"slope_window": self.slope_window}

    def warmup_period(self) -> int:
        return self.slope_window

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)
        volume = _as_numeric_series(df, "volume", feature_name=self.name)

        direction = np.sign(close.diff()).fillna(0.0)
        obv = (direction * volume).cumsum()

        obv_shifted = obv.shift(self.slope_window)
        obv_slope = _safe_ratio(obv - obv_shifted, obv_shifted.abs().replace(0.0, np.nan))

        obv_mean = obv.rolling(window=self.slope_window, min_periods=self.slope_window).mean()
        obv_std = obv.rolling(window=self.slope_window, min_periods=self.slope_window).std()
        obv_zscore = (obv - obv_mean) / obv_std.replace(0.0, np.nan)

        return pd.DataFrame(
            {
                VolumeNaming.obv(): obv,
                VolumeNaming.obv_slope(self.slope_window): obv_slope,
                VolumeNaming.obv_zscore(self.slope_window): obv_zscore,
            },
            index=df.index,
        )


class VolumePriceTrendFeature(OHLCVFeatureMixin, StatelessFeature):
    """
    Volume Price Trend (VPT) feature.

    Produced columns
    ----------------
    - vpt
    - vpt_slope_{window}

    Formula
    -------
    VPT_t = cumulative sum of volume_t * return_t

    Interpretation
    --------------
    This combines price direction and participation intensity. Positive slope
    can indicate price advances supported by increasing traded volume.
    """

    name = "volume_price_trend"
    group = "volume"
    description = "Volume Price Trend and trailing VPT slope."

    def __init__(
        self,
        slope_window: int = 12,
        *,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)
        ensure_positive_window(slope_window, feature_name=self.name)

        self.slope_window = int(slope_window)
        self.output_columns = (
            VolumeNaming.vpt(),
            VolumeNaming.vpt_slope(self.slope_window),
        )

    def parameter_snapshot(self) -> ConfigDict:
        return {"slope_window": self.slope_window}

    def warmup_period(self) -> int:
        return self.slope_window

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)
        volume = _as_numeric_series(df, "volume", feature_name=self.name)

        returns = close.pct_change().fillna(0.0)
        vpt = (volume * returns).cumsum()

        vpt_shifted = vpt.shift(self.slope_window)
        vpt_slope = _safe_ratio(vpt - vpt_shifted, vpt_shifted.abs().replace(0.0, np.nan))

        return pd.DataFrame(
            {
                VolumeNaming.vpt(): vpt,
                VolumeNaming.vpt_slope(self.slope_window): vpt_slope,
            },
            index=df.index,
        )


class MoneyFlowFeature(OHLCVFeatureMixin, StatelessFeature):
    """
    Money flow multiplier and money flow volume.

    Produced columns
    ----------------
    - money_flow_multiplier
    - money_flow_volume

    Formula
    -------
    multiplier = ((close - low) - (high - close)) / (high - low)
    mf_volume = multiplier * volume

    Notes
    -----
    This is the primitive building block used by CMF.
    """

    name = "money_flow"
    group = "volume"
    description = "Money flow multiplier and money flow volume."

    output_columns = (
        VolumeNaming.money_flow_multiplier(),
        VolumeNaming.money_flow_volume(),
    )

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        high = _as_numeric_series(df, "high", feature_name=self.name)
        low = _as_numeric_series(df, "low", feature_name=self.name)
        close = _as_numeric_series(df, "close", feature_name=self.name)
        volume = _as_numeric_series(df, "volume", feature_name=self.name)

        hl_range = (high - low).replace(0.0, np.nan)
        multiplier = ((close - low) - (high - close)) / hl_range
        multiplier = multiplier.clip(lower=-1.0, upper=1.0)

        money_flow_volume = multiplier * volume

        return pd.DataFrame(
            {
                VolumeNaming.money_flow_multiplier(): multiplier,
                VolumeNaming.money_flow_volume(): money_flow_volume,
            },
            index=df.index,
        )


class ChaikinMoneyFlowFeature(OHLCVFeatureMixin, RollingWindowFeature):
    """
    Chaikin Money Flow (CMF) feature.

    Produced columns
    ----------------
    - cmf_{window}

    Formula
    -------
    CMF = rolling_sum(money_flow_volume) / rolling_sum(volume)

    Interpretation
    --------------
    Positive CMF suggests closes tend to occur in the upper part of the bar
    range with non-trivial volume support; negative CMF suggests the opposite.
    """

    name = "chaikin_money_flow"
    group = "volume"
    description = "Rolling Chaikin Money Flow feature."

    def __init__(
        self,
        window: int = 20,
        *,
        min_periods: int | None = None,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(
            window=window,
            min_periods=min_periods,
            validate_dependencies=validate_dependencies,
        )
        self.output_columns = (VolumeNaming.cmf(self.window),)

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        high = _as_numeric_series(df, "high", feature_name=self.name)
        low = _as_numeric_series(df, "low", feature_name=self.name)
        close = _as_numeric_series(df, "close", feature_name=self.name)
        volume = _as_numeric_series(df, "volume", feature_name=self.name)

        hl_range = (high - low).replace(0.0, np.nan)
        multiplier = ((close - low) - (high - close)) / hl_range
        multiplier = multiplier.clip(lower=-1.0, upper=1.0)
        money_flow_volume = multiplier * volume

        sum_mfv = money_flow_volume.rolling(window=self.window, min_periods=self.min_periods).sum()
        sum_volume = volume.rolling(window=self.window, min_periods=self.min_periods).sum()
        cmf = _safe_ratio(sum_mfv, sum_volume)

        return pd.DataFrame({VolumeNaming.cmf(self.window): cmf}, index=df.index)


class RollingVWAPDistanceFeature(OHLCVFeatureMixin, RollingWindowFeature):
    """
    Rolling VWAP and distance to rolling VWAP.

    Produced columns
    ----------------
    - rolling_vwap_{window}
    - rolling_vwap_dist_{window}

    Construction
    ------------
    Typical price is used:
        tp = (high + low + close) / 3

    rolling_vwap = rolling_sum(tp * volume) / rolling_sum(volume)

    Interpretation
    --------------
    Positive distance indicates price above recent volume-weighted average
    transaction level; negative distance indicates price below it.
    """

    name = "rolling_vwap_distance"
    group = "volume"
    description = "Rolling VWAP and relative distance of close to rolling VWAP."

    def __init__(
        self,
        window: int = 24,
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
            VolumeNaming.rolling_vwap(self.window),
            VolumeNaming.rolling_vwap_distance(self.window),
        )

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        high = _as_numeric_series(df, "high", feature_name=self.name)
        low = _as_numeric_series(df, "low", feature_name=self.name)
        close = _as_numeric_series(df, "close", feature_name=self.name)
        volume = _as_numeric_series(df, "volume", feature_name=self.name)

        typical_price = (high + low + close) / 3.0
        pv = typical_price * volume

        pv_sum = pv.rolling(window=self.window, min_periods=self.min_periods).sum()
        volume_sum = volume.rolling(window=self.window, min_periods=self.min_periods).sum()
        rolling_vwap = _safe_ratio(pv_sum, volume_sum)

        distance = _safe_ratio(close, rolling_vwap) - 1.0

        return pd.DataFrame(
            {
                VolumeNaming.rolling_vwap(self.window): rolling_vwap,
                VolumeNaming.rolling_vwap_distance(self.window): distance,
            },
            index=df.index,
        )


class VolumeRegimePercentileFeature(VolumeAwareFeatureMixin, StatelessFeature):
    """
    Trailing percentile rank of current relative volume.

    Produced columns
    ----------------
    - volume_regime_pct_{window}_{baseline_window}
    - volume_regime_centered_{window}_{baseline_window}

    Construction
    ------------
    1. Compute relative volume against a trailing baseline
    2. Rank the current relative volume within its trailing history

    Interpretation
    --------------
    - high percentile: unusually active participation regime
    - low percentile: unusually quiet market participation regime
    """

    name = "volume_regime_percentile"
    group = "volume"
    description = "Trailing percentile rank of current relative volume."

    def __init__(
        self,
        window: int = 96,
        *,
        baseline_window: int = 24,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)

        ensure_positive_window(window, feature_name=self.name)
        ensure_positive_window(baseline_window, feature_name=self.name)

        self.window = int(window)
        self.baseline_window = int(baseline_window)
        self.output_columns = (
            VolumeNaming.volume_regime_percentile(self.window, self.baseline_window),
            VolumeNaming.volume_regime_centered(self.window, self.baseline_window),
        )

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "window": self.window,
            "baseline_window": self.baseline_window,
        }

    def warmup_period(self) -> int:
        return self.window + self.baseline_window

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        volume = _as_numeric_series(df, "volume", feature_name=self.name)

        baseline = volume.rolling(
            window=self.baseline_window,
            min_periods=self.baseline_window,
        ).mean()
        relative_volume = _safe_ratio(volume, baseline)

        def _pct_rank_last(arr: np.ndarray) -> float:
            valid = arr[~np.isnan(arr)]
            if len(valid) == 0:
                return np.nan
            last = valid[-1]
            return float((valid <= last).mean())

        percentile = relative_volume.rolling(
            window=self.window,
            min_periods=self.window,
        ).apply(_pct_rank_last, raw=True)
        centered = percentile - 0.5

        return pd.DataFrame(
            {
                VolumeNaming.volume_regime_percentile(self.window, self.baseline_window): percentile,
                VolumeNaming.volume_regime_centered(self.window, self.baseline_window): centered,
            },
            index=df.index,
        )


class VolumeFeatureBundle(BaseFeature):
    """
    Convenience composite for common volume features.

    Intended as a reusable early-research block before the full feature pipeline
    is assembled.
    """

    name = "volume_feature_bundle"
    group = "volume"
    description = "Composite bundle of common backward-looking volume features."
    required_columns = ("open", "high", "low", "close", "volume")

    def __init__(
        self,
        *,
        relative_volume_windows: Sequence[int] = (12, 24, 48),
        volume_momentum_horizons: Sequence[int] = (1, 3, 6, 12, 24),
        cmf_windows: Sequence[int] = (20,),
        vwap_windows: Sequence[int] = (12, 24),
        regime_window: int = 96,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)

        self.relative_volume_windows = _validate_windows(
            relative_volume_windows,
            feature_name=self.name,
        )
        self.volume_momentum_horizons = _validate_windows(
            volume_momentum_horizons,
            feature_name=self.name,
        )
        self.cmf_windows = _validate_windows(cmf_windows, feature_name=self.name)
        self.vwap_windows = _validate_windows(vwap_windows, feature_name=self.name)
        ensure_positive_window(regime_window, feature_name=self.name)
        self.regime_window = int(regime_window)

        features: list[BaseFeature] = []

        for window in self.relative_volume_windows:
            features.append(
                RelativeVolumeFeature(
                    window=window,
                    validate_dependencies=validate_dependencies,
                )
            )

        features.append(
            VolumeMomentumFeature(
                horizons=self.volume_momentum_horizons,
                validate_dependencies=validate_dependencies,
            )
        )

        slope_window = min(max(self.relative_volume_windows), 24)

        features.append(
            OnBalanceVolumeFeature(
                slope_window=slope_window,
                validate_dependencies=validate_dependencies,
            )
        )
        features.append(
            VolumePriceTrendFeature(
                slope_window=slope_window,
                validate_dependencies=validate_dependencies,
            )
        )
        features.append(MoneyFlowFeature(validate_dependencies=validate_dependencies))

        for window in self.cmf_windows:
            features.append(
                ChaikinMoneyFlowFeature(
                    window=window,
                    validate_dependencies=validate_dependencies,
                )
            )

        for window in self.vwap_windows:
            features.append(
                RollingVWAPDistanceFeature(
                    window=window,
                    validate_dependencies=validate_dependencies,
                )
            )

        features.append(
            VolumeRegimePercentileFeature(
                window=self.regime_window,
                baseline_window=max(self.relative_volume_windows),
                validate_dependencies=validate_dependencies,
            )
        )

        self.collection = FeatureCollection(features)
        self.output_columns = tuple(
            col for spec in self.collection.specs() for col in spec.output_columns
        )

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "relative_volume_windows": list(self.relative_volume_windows),
            "volume_momentum_horizons": list(self.volume_momentum_horizons),
            "cmf_windows": list(self.cmf_windows),
            "vwap_windows": list(self.vwap_windows),
            "regime_window": self.regime_window,
        }

    def warmup_period(self) -> int:
        warmups = [feature.warmup_period() for feature in self.collection.features]
        return max(warmups, default=0)

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        return self.collection.transform(df)


__all__ = [
    "VolumeNaming",
    "RelativeVolumeFeature",
    "VolumeMomentumFeature",
    "OnBalanceVolumeFeature",
    "VolumePriceTrendFeature",
    "MoneyFlowFeature",
    "ChaikinMoneyFlowFeature",
    "RollingVWAPDistanceFeature",
    "VolumeRegimePercentileFeature",
    "VolumeFeatureBundle",
]