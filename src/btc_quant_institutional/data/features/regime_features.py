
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
class RegimeNaming:
    """
    Centralized naming helpers for regime feature columns.
    """

    @staticmethod
    def realized_vol(window: int) -> str:
        return f"regime_realized_vol_{window}"

    @staticmethod
    def vol_percentile(window: int, baseline_window: int) -> str:
        return f"regime_vol_pct_{window}_{baseline_window}"

    @staticmethod
    def vol_centered(window: int, baseline_window: int) -> str:
        return f"regime_vol_centered_{window}_{baseline_window}"

    @staticmethod
    def atr_pct(window: int) -> str:
        return f"regime_atr_pct_{window}"

    @staticmethod
    def trend_strength(window: int) -> str:
        return f"regime_trend_strength_{window}"

    @staticmethod
    def efficiency(window: int) -> str:
        return f"regime_efficiency_{window}"

    @staticmethod
    def chop(window: int) -> str:
        return f"regime_chop_{window}"

    @staticmethod
    def directional_persistence(window: int) -> str:
        return f"regime_directional_persistence_{window}"

    @staticmethod
    def sign_balance(window: int) -> str:
        return f"regime_sign_balance_{window}"

    @staticmethod
    def return_dispersion(window: int) -> str:
        return f"regime_return_dispersion_{window}"

    @staticmethod
    def range_compression(window: int) -> str:
        return f"regime_range_compression_{window}"

    @staticmethod
    def range_expansion(window: int) -> str:
        return f"regime_range_expansion_{window}"

    @staticmethod
    def participation(window: int) -> str:
        return f"regime_participation_{window}"

    @staticmethod
    def participation_percentile(window: int, baseline_window: int) -> str:
        return f"regime_participation_pct_{window}_{baseline_window}"

    @staticmethod
    def participation_centered(window: int, baseline_window: int) -> str:
        return f"regime_participation_centered_{window}_{baseline_window}"

    @staticmethod
    def observable_state(window: int) -> str:
        return f"observable_regime_state_{window}"


class VolatilityRegimeFeature(PriceOnlyFeatureMixin, StatelessFeature):
    """
    Trailing volatility regime feature.

    Produced columns
    ----------------
    - regime_realized_vol_{baseline_window}
    - regime_vol_pct_{window}_{baseline_window}
    - regime_vol_centered_{window}_{baseline_window}

    Interpretation
    --------------
    - high percentile => current realized volatility is high relative to recent history
    - low percentile => current realized volatility is low relative to recent history
    """

    name = "volatility_regime_feature"
    group = "regime_features"
    description = "Trailing realized volatility and volatility percentile regime."

    def __init__(
        self,
        window: int = 96,
        *,
        baseline_window: int = 24,
        return_type: str = "log",
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)
        ensure_positive_window(window, feature_name=self.name)
        ensure_positive_window(baseline_window, feature_name=self.name)

        if return_type not in {"simple", "log"}:
            raise ValidationError(
                f"Feature '{self.name}' return_type must be 'simple' or 'log'."
            )

        self.window = int(window)
        self.baseline_window = int(baseline_window)
        self.return_type = return_type
        self.output_columns = (
            RegimeNaming.realized_vol(self.baseline_window),
            RegimeNaming.vol_percentile(self.window, self.baseline_window),
            RegimeNaming.vol_centered(self.window, self.baseline_window),
        )

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "window": self.window,
            "baseline_window": self.baseline_window,
            "return_type": self.return_type,
        }

    def warmup_period(self) -> int:
        return self.window + self.baseline_window

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)

        if self.return_type == "simple":
            returns = close.pct_change()
        else:
            returns = np.log(close.where(close > 0.0)).diff()

        realized_vol = returns.rolling(
            window=self.baseline_window,
            min_periods=self.baseline_window,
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
                RegimeNaming.realized_vol(self.baseline_window): realized_vol,
                RegimeNaming.vol_percentile(self.window, self.baseline_window): percentile,
                RegimeNaming.vol_centered(self.window, self.baseline_window): centered,
            },
            index=df.index,
        )


class TrendChopRegimeFeature(OHLCVFeatureMixin, RollingWindowFeature):
    """
    Trend-versus-chop regime descriptors.

    Produced columns
    ----------------
    - regime_atr_pct_{window}
    - regime_trend_strength_{window}
    - regime_efficiency_{window}
    - regime_chop_{window}

    Interpretation
    --------------
    - high efficiency and high trend_strength => directional regime
    - high chop => noisy / sideways regime
    """

    name = "trend_chop_regime_feature"
    group = "regime_features"
    description = "Observable trend/chop regime using ATR, efficiency, and directional drift."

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
            RegimeNaming.atr_pct(self.window),
            RegimeNaming.trend_strength(self.window),
            RegimeNaming.efficiency(self.window),
            RegimeNaming.chop(self.window),
        )

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        high = _as_numeric_series(df, "high", feature_name=self.name)
        low = _as_numeric_series(df, "low", feature_name=self.name)
        close = _as_numeric_series(df, "close", feature_name=self.name)

        prev_close = close.shift(1)

        tr_hl = high - low
        tr_hc = (high - prev_close).abs()
        tr_lc = (low - prev_close).abs()
        true_range = pd.concat([tr_hl, tr_hc, tr_lc], axis=1).max(axis=1)

        atr = true_range.rolling(window=self.window, min_periods=self.min_periods).mean()
        atr_pct = _safe_ratio(atr, close)

        net_move = (close - close.shift(self.window)).abs()
        path_length = close.diff().abs().rolling(
            window=self.window,
            min_periods=self.min_periods,
        ).sum()
        efficiency = _safe_ratio(net_move, path_length)

        trend_strength = _safe_ratio(net_move, atr * self.window)
        chop = 1.0 - efficiency

        return pd.DataFrame(
            {
                RegimeNaming.atr_pct(self.window): atr_pct,
                RegimeNaming.trend_strength(self.window): trend_strength,
                RegimeNaming.efficiency(self.window): efficiency,
                RegimeNaming.chop(self.window): chop,
            },
            index=df.index,
        )


class DirectionalPersistenceRegimeFeature(PriceOnlyFeatureMixin, RollingWindowFeature):
    """
    Return-sign persistence regime feature.

    Produced columns
    ----------------
    - regime_directional_persistence_{window}
    - regime_sign_balance_{window}

    Interpretation
    --------------
    - high persistence => returns tend to keep the same sign
    - sign_balance near 0 => balanced up/down bar signs
    - sign_balance far from 0 => directional dominance
    """

    name = "directional_persistence_regime_feature"
    group = "regime_features"
    description = "Directional sign persistence and sign balance over a trailing window."

    def __init__(
        self,
        window: int = 24,
        *,
        return_type: str = "simple",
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

        self.return_type = return_type
        self.output_columns = (
            RegimeNaming.directional_persistence(self.window),
            RegimeNaming.sign_balance(self.window),
        )

    def parameter_snapshot(self) -> ConfigDict:
        base = super().parameter_snapshot()
        base["return_type"] = self.return_type
        return base

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)

        if self.return_type == "simple":
            returns = close.pct_change()
        else:
            returns = np.log(close.where(close > 0.0)).diff()

        signs = np.sign(returns)
        sign_changes = (signs != signs.shift(1)).astype(float)
        sign_changes = sign_changes.where(signs.notna() & signs.shift(1).notna())

        persistence = 1.0 - sign_changes.rolling(
            window=self.window,
            min_periods=self.min_periods,
        ).mean()

        sign_balance = signs.rolling(
            window=self.window,
            min_periods=self.min_periods,
        ).mean()

        return pd.DataFrame(
            {
                RegimeNaming.directional_persistence(self.window): persistence,
                RegimeNaming.sign_balance(self.window): sign_balance,
            },
            index=df.index,
        )


class ReturnDispersionRegimeFeature(PriceOnlyFeatureMixin, RollingWindowFeature):
    """
    Return dispersion regime feature.

    Produced columns
    ----------------
    - regime_return_dispersion_{window}

    Interpretation
    --------------
    High values indicate uneven / bursty return behavior within the trailing
    window; lower values indicate more homogeneous bar-to-bar activity.
    """

    name = "return_dispersion_regime_feature"
    group = "regime_features"
    description = "Return dispersion proxy using mean absolute deviation over std."

    def __init__(
        self,
        window: int = 24,
        *,
        return_type: str = "simple",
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

        self.return_type = return_type
        self.output_columns = (RegimeNaming.return_dispersion(self.window),)

    def parameter_snapshot(self) -> ConfigDict:
        base = super().parameter_snapshot()
        base["return_type"] = self.return_type
        return base

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_series(df, "close", feature_name=self.name)

        if self.return_type == "simple":
            returns = close.pct_change()
        else:
            returns = np.log(close.where(close > 0.0)).diff()

        rolling_mean = returns.rolling(window=self.window, min_periods=self.min_periods).mean()
        mad = (returns - rolling_mean).abs().rolling(
            window=self.window,
            min_periods=self.min_periods,
        ).mean()
        std = returns.rolling(window=self.window, min_periods=self.min_periods).std()

        dispersion = _safe_ratio(mad, std)

        return pd.DataFrame(
            {RegimeNaming.return_dispersion(self.window): dispersion},
            index=df.index,
        )


class RangeCompressionRegimeFeature(OHLCVFeatureMixin, RollingWindowFeature):
    """
    Range compression / expansion regime feature.

    Produced columns
    ----------------
    - regime_range_compression_{window}
    - regime_range_expansion_{window}

    Interpretation
    --------------
    - high compression => current bar range is small relative to trailing baseline
    - high expansion => current bar range is large relative to trailing baseline
    """

    name = "range_compression_regime_feature"
    group = "regime_features"
    description = "Current range relative to trailing average range."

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
            RegimeNaming.range_compression(self.window),
            RegimeNaming.range_expansion(self.window),
        )

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        high = _as_numeric_series(df, "high", feature_name=self.name)
        low = _as_numeric_series(df, "low", feature_name=self.name)

        current_range = high - low
        avg_range = current_range.rolling(
            window=self.window,
            min_periods=self.min_periods,
        ).mean()

        relative_range = _safe_ratio(current_range, avg_range)
        compression = _safe_ratio(avg_range, current_range)

        return pd.DataFrame(
            {
                RegimeNaming.range_compression(self.window): compression,
                RegimeNaming.range_expansion(self.window): relative_range,
            },
            index=df.index,
        )


class ParticipationRegimeFeature(OHLCVFeatureMixin, StatelessFeature):
    """
    Volume participation regime feature.

    Produced columns
    ----------------
    - regime_participation_{baseline_window}
    - regime_participation_pct_{window}_{baseline_window}
    - regime_participation_centered_{window}_{baseline_window}

    Interpretation
    --------------
    High participation percentile indicates unusually high trading activity
    relative to recent history.
    """

    name = "participation_regime_feature"
    group = "regime_features"
    description = "Relative volume and participation percentile regime."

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
            RegimeNaming.participation(self.baseline_window),
            RegimeNaming.participation_percentile(self.window, self.baseline_window),
            RegimeNaming.participation_centered(self.window, self.baseline_window),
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
        participation = _safe_ratio(volume, baseline)

        def _pct_rank_last(arr: np.ndarray) -> float:
            valid = arr[~np.isnan(arr)]
            if len(valid) == 0:
                return np.nan
            last = valid[-1]
            return float((valid <= last).mean())

        percentile = participation.rolling(
            window=self.window,
            min_periods=self.window,
        ).apply(_pct_rank_last, raw=True)

        centered = percentile - 0.5

        return pd.DataFrame(
            {
                RegimeNaming.participation(self.baseline_window): participation,
                RegimeNaming.participation_percentile(self.window, self.baseline_window): percentile,
                RegimeNaming.participation_centered(self.window, self.baseline_window): centered,
            },
            index=df.index,
        )


class ObservableRegimeStateFeature(OHLCVFeatureMixin, StatelessFeature):
    """
    Simple observable regime state feature.

    Produced columns
    ----------------
    - observable_regime_state_{window}

    State convention
    ----------------
    - +1 : trending / directional
    -  0 : neutral / mixed
    - -1 : choppy / non-directional

    Construction
    ------------
    Based on a simple combination of trailing efficiency and relative ATR.
    This is intentionally heuristic and interpretable.
    """

    name = "observable_regime_state_feature"
    group = "regime_features"
    description = "Simple heuristic regime state from directional efficiency and ATR."

    def __init__(
        self,
        window: int = 24,
        *,
        efficiency_threshold: float = 0.35,
        atr_threshold: float = 0.008,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)
        ensure_positive_window(window, feature_name=self.name)

        if efficiency_threshold <= 0:
            raise ValidationError(
                f"Feature '{self.name}' efficiency_threshold must be > 0."
            )
        if atr_threshold <= 0:
            raise ValidationError(
                f"Feature '{self.name}' atr_threshold must be > 0."
            )

        self.window = int(window)
        self.efficiency_threshold = float(efficiency_threshold)
        self.atr_threshold = float(atr_threshold)
        self.output_columns = (RegimeNaming.observable_state(self.window),)

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "window": self.window,
            "efficiency_threshold": self.efficiency_threshold,
            "atr_threshold": self.atr_threshold,
        }

    def warmup_period(self) -> int:
        return self.window

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        high = _as_numeric_series(df, "high", feature_name=self.name)
        low = _as_numeric_series(df, "low", feature_name=self.name)
        close = _as_numeric_series(df, "close", feature_name=self.name)

        prev_close = close.shift(1)
        tr_hl = high - low
        tr_hc = (high - prev_close).abs()
        tr_lc = (low - prev_close).abs()
        true_range = pd.concat([tr_hl, tr_hc, tr_lc], axis=1).max(axis=1)
        atr = true_range.rolling(window=self.window, min_periods=self.window).mean()
        atr_pct = _safe_ratio(atr, close)

        net_move = (close - close.shift(self.window)).abs()
        path_length = close.diff().abs().rolling(
            window=self.window,
            min_periods=self.window,
        ).sum()
        efficiency = _safe_ratio(net_move, path_length)

        state = pd.Series(0.0, index=df.index, dtype=float)
        trending_mask = (efficiency >= self.efficiency_threshold) & (atr_pct >= self.atr_threshold)
        choppy_mask = efficiency < self.efficiency_threshold

        state.loc[trending_mask] = 1.0
        state.loc[choppy_mask] = -1.0

        return pd.DataFrame(
            {RegimeNaming.observable_state(self.window): state},
            index=df.index,
        )


class RegimeFeatureBundle(BaseFeature):
    """
    Convenience composite for common observable regime features.

    Intended as a reusable early-research block before advanced regime models
    are introduced.
    """

    name = "regime_feature_bundle"
    group = "regime_features"
    description = "Composite bundle of common backward-looking observable regime features."
    required_columns = ("open", "high", "low", "close", "volume")

    def __init__(
        self,
        *,
        regime_window: int = 96,
        baseline_window: int = 24,
        persistence_windows: Sequence[int] = (12, 24, 48),
        range_windows: Sequence[int] = (12, 24),
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)

        ensure_positive_window(regime_window, feature_name=self.name)
        ensure_positive_window(baseline_window, feature_name=self.name)
        self.regime_window = int(regime_window)
        self.baseline_window = int(baseline_window)
        self.persistence_windows = _validate_windows(
            persistence_windows,
            feature_name=self.name,
        )
        self.range_windows = _validate_windows(range_windows, feature_name=self.name)

        features: list[BaseFeature] = [
            VolatilityRegimeFeature(
                window=self.regime_window,
                baseline_window=self.baseline_window,
                return_type="log",
                validate_dependencies=validate_dependencies,
            ),
            TrendChopRegimeFeature(
                window=self.baseline_window,
                validate_dependencies=validate_dependencies,
            ),
            ParticipationRegimeFeature(
                window=self.regime_window,
                baseline_window=self.baseline_window,
                validate_dependencies=validate_dependencies,
            ),
            ObservableRegimeStateFeature(
                window=self.baseline_window,
                validate_dependencies=validate_dependencies,
            ),
        ]

        for window in self.persistence_windows:
            features.append(
                DirectionalPersistenceRegimeFeature(
                    window=window,
                    return_type="simple",
                    validate_dependencies=validate_dependencies,
                )
            )
            features.append(
                ReturnDispersionRegimeFeature(
                    window=window,
                    return_type="simple",
                    validate_dependencies=validate_dependencies,
                )
            )

        for window in self.range_windows:
            features.append(
                RangeCompressionRegimeFeature(
                    window=window,
                    validate_dependencies=validate_dependencies,
                )
            )

        self.collection = FeatureCollection(features)
        self.output_columns = tuple(
            col for spec in self.collection.specs() for col in spec.output_columns
        )

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "regime_window": self.regime_window,
            "baseline_window": self.baseline_window,
            "persistence_windows": list(self.persistence_windows),
            "range_windows": list(self.range_windows),
        }

    def warmup_period(self) -> int:
        warmups = [feature.warmup_period() for feature in self.collection.features]
        return max(warmups, default=0)

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        return self.collection.transform(df)


__all__ = [
    "RegimeNaming",
    "VolatilityRegimeFeature",
    "TrendChopRegimeFeature",
    "DirectionalPersistenceRegimeFeature",
    "ReturnDispersionRegimeFeature",
    "RangeCompressionRegimeFeature",
    "ParticipationRegimeFeature",
    "ObservableRegimeStateFeature",
    "RegimeFeatureBundle",
]