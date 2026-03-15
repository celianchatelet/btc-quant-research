
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Sequence

import numpy as np
import pandas as pd

from btc_quant_institutional.core.exceptions import FeatureComputationError, ValidationError
from btc_quant_institutional.core.types import ConfigDict, DataFrameLike
from btc_quant_institutional.data.features.base import (
    BaseFeature,
    FeatureCollection,
    PriceOnlyFeatureMixin,
    RollingWindowFeature,
    StatelessFeature,
    ensure_columns_exist,
    ensure_no_lookahead_shift,
    ensure_positive_window,
)


def _as_numeric_close(df: pd.DataFrame, *, feature_name: str) -> pd.Series:
    """
    Extract the close series and ensure it is numeric.
    """
    ensure_columns_exist(df, ("close",), feature_name=feature_name)
    close = pd.to_numeric(df["close"], errors="coerce")

    if close.isna().all():
        raise FeatureComputationError(
            f"Feature '{feature_name}' could not extract a usable numeric 'close' series."
        )

    return close.astype(float)


def _validate_horizon(horizon: int, *, feature_name: str) -> int:
    ensure_positive_window(horizon, feature_name=feature_name)
    return int(horizon)


def _validate_horizons(horizons: Sequence[int], *, feature_name: str) -> list[int]:
    if not horizons:
        raise ValidationError(f"Feature '{feature_name}' requires at least one horizon.")

    clean = [_validate_horizon(h, feature_name=feature_name) for h in horizons]

    if len(set(clean)) != len(clean):
        raise ValidationError(
            f"Feature '{feature_name}' requires unique horizons. Got {list(horizons)!r}."
        )

    return list(clean)


@dataclass(frozen=True)
class ReturnNaming:
    """
    Centralized naming helpers for return feature columns.
    """

    @staticmethod
    def simple(horizon: int) -> str:
        return "ret_1" if horizon == 1 else f"ret_{horizon}"

    @staticmethod
    def log(horizon: int) -> str:
        return "log_ret_1" if horizon == 1 else f"log_ret_{horizon}"

    @staticmethod
    def lagged(horizon: int, lag: int) -> str:
        return f"ret_{horizon}_lag_{lag}"

    @staticmethod
    def log_lagged(horizon: int, lag: int) -> str:
        return f"log_ret_{horizon}_lag_{lag}"

    @staticmethod
    def cumulative(window: int) -> str:
        return f"cumret_{window}"

    @staticmethod
    def rolling_mean(window: int) -> str:
        return f"ret_mean_{window}"

    @staticmethod
    def rolling_std(window: int) -> str:
        return f"ret_std_{window}"

    @staticmethod
    def downside(window: int) -> str:
        return f"downside_ret_{window}"

    @staticmethod
    def upside(window: int) -> str:
        return f"upside_ret_{window}"


class SimpleReturnFeature(PriceOnlyFeatureMixin, StatelessFeature):
    """
    Simple arithmetic return over a fixed lookback horizon.

    Formula
    -------
    ret_t(h) = close_t / close_{t-h} - 1

    Notes
    -----
    - horizon=1 gives the standard bar-to-bar simple return
    - this is backward-looking and leakage-safe
    """

    name = "simple_return"
    group = "returns"
    description = "Simple backward-looking arithmetic returns from close prices."

    def __init__(
        self,
        horizon: int = 1,
        *,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)
        self.horizon = _validate_horizon(horizon, feature_name=self.name)
        self.output_columns = (ReturnNaming.simple(self.horizon),)

    def parameter_snapshot(self) -> ConfigDict:
        return {"horizon": self.horizon, "return_type": "simple"}

    def warmup_period(self) -> int:
        return self.horizon

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_close(df, feature_name=self.name)
        ensure_no_lookahead_shift(self.horizon, feature_name=self.name)  # positive = safe
        result = close.pct_change(periods=self.horizon)
        return pd.DataFrame({self.output_columns[0]: result}, index=df.index)


class LogReturnFeature(PriceOnlyFeatureMixin, StatelessFeature):
    """
    Log return over a fixed lookback horizon.

    Formula
    -------
    log_ret_t(h) = ln(close_t / close_{t-h})

    Notes
    -----
    - requires strictly positive close prices where defined
    - NaNs are preserved naturally for warmup / invalid rows
    """

    name = "log_return"
    group = "returns"
    description = "Backward-looking log returns from close prices."

    def __init__(
        self,
        horizon: int = 1,
        *,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)
        self.horizon = _validate_horizon(horizon, feature_name=self.name)
        self.output_columns = (ReturnNaming.log(self.horizon),)

    def parameter_snapshot(self) -> ConfigDict:
        return {"horizon": self.horizon, "return_type": "log"}

    def warmup_period(self) -> int:
        return self.horizon

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_close(df, feature_name=self.name)

        positive = close.where(close > 0.0)
        logged = np.log(positive)
        result = logged.diff(self.horizon)

        return pd.DataFrame({self.output_columns[0]: result}, index=df.index)


class MultiHorizonReturnFeature(PriceOnlyFeatureMixin, StatelessFeature):
    """
    Compute multiple simple or log return horizons at once.

    Parameters
    ----------
    horizons:
        Backward-looking horizons in bars.
    return_type:
        Either "simple" or "log".
    """

    name = "multi_horizon_return"
    group = "returns"
    description = "Multi-horizon backward-looking return features."

    def __init__(
        self,
        horizons: Sequence[int],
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
            ReturnNaming.simple(h) if return_type == "simple" else ReturnNaming.log(h)
            for h in self.horizons
        )

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "horizons": list(self.horizons),
            "return_type": self.return_type,
        }

    def warmup_period(self) -> int:
        return max(self.horizons)

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_close(df, feature_name=self.name)
        out: dict[str, pd.Series] = {}

        if self.return_type == "simple":
            for h in self.horizons:
                out[ReturnNaming.simple(h)] = close.pct_change(periods=h)
        else:
            positive = close.where(close > 0.0)
            logged = np.log(positive)
            for h in self.horizons:
                out[ReturnNaming.log(h)] = logged.diff(h)

        return pd.DataFrame(out, index=df.index)


class LaggedReturnFeature(PriceOnlyFeatureMixin, StatelessFeature):
    """
    Lagged backward-looking return features.

    Example
    -------
    With horizon=1 and lags=[1, 2, 3], produced columns are:
    - ret_1_lag_1 : yesterday's 1-bar return
    - ret_1_lag_2 : 2 bars ago 1-bar return
    - ret_1_lag_3 : 3 bars ago 1-bar return

    This is often useful for mean reversion / autoregressive baselines.
    """

    name = "lagged_return"
    group = "returns"
    description = "Lagged backward-looking simple or log returns."

    def __init__(
        self,
        horizon: int = 1,
        *,
        lags: Sequence[int] = (1, 2, 3),
        return_type: str = "simple",
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)

        self.horizon = _validate_horizon(horizon, feature_name=self.name)
        self.lags = _validate_horizons(lags, feature_name=self.name)

        if return_type not in {"simple", "log"}:
            raise ValidationError(
                f"Feature '{self.name}' return_type must be 'simple' or 'log'."
            )

        self.return_type = return_type
        self.output_columns = tuple(
            ReturnNaming.lagged(self.horizon, lag)
            if self.return_type == "simple"
            else ReturnNaming.log_lagged(self.horizon, lag)
            for lag in self.lags
        )

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "horizon": self.horizon,
            "lags": list(self.lags),
            "return_type": self.return_type,
        }

    def warmup_period(self) -> int:
        return self.horizon + max(self.lags)

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_close(df, feature_name=self.name)

        if self.return_type == "simple":
            base_ret = close.pct_change(periods=self.horizon)
            out = {
                ReturnNaming.lagged(self.horizon, lag): base_ret.shift(lag)
                for lag in self.lags
            }
        else:
            positive = close.where(close > 0.0)
            base_ret = np.log(positive).diff(self.horizon)
            out = {
                ReturnNaming.log_lagged(self.horizon, lag): base_ret.shift(lag)
                for lag in self.lags
            }

        return pd.DataFrame(out, index=df.index)


class RollingCumulativeReturnFeature(RollingWindowFeature, PriceOnlyFeatureMixin):
    """
    Rolling cumulative simple return over a fixed trailing window.

    Formula
    -------
    cumret_t(w) = close_t / close_{t-w} - 1

    Note
    ----
    This is conceptually similar to a multi-period simple return and is useful
    as a momentum primitive.
    """

    name = "rolling_cumulative_return"
    group = "returns"
    description = "Trailing cumulative simple return over a fixed window."

    def __init__(
        self,
        window: int,
        *,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(window=window, validate_dependencies=validate_dependencies)
        self.output_columns = (ReturnNaming.cumulative(self.window),)

    def parameter_snapshot(self) -> ConfigDict:
        base = super().parameter_snapshot()
        base["return_type"] = "simple_cumulative"
        return base

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_close(df, feature_name=self.name)
        result = close / close.shift(self.window) - 1.0
        return pd.DataFrame({self.output_columns[0]: result}, index=df.index)


class RollingReturnStatsFeature(RollingWindowFeature, PriceOnlyFeatureMixin):
    """
    Rolling statistics of 1-bar simple returns.

    Produced columns
    ----------------
    - rolling mean of 1-bar returns
    - rolling std of 1-bar returns

    Notes
    -----
    These are simple but extremely useful primitives for volatility-adaptive
    strategies and mean-reversion normalization.
    """

    name = "rolling_return_stats"
    group = "returns"
    description = "Rolling mean and standard deviation of 1-bar simple returns."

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
            ReturnNaming.rolling_mean(self.window),
            ReturnNaming.rolling_std(self.window),
        )

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_close(df, feature_name=self.name)
        ret_1 = close.pct_change()

        rolling = ret_1.rolling(window=self.window, min_periods=self.min_periods)
        out = {
            ReturnNaming.rolling_mean(self.window): rolling.mean(),
            ReturnNaming.rolling_std(self.window): rolling.std(),
        }
        return pd.DataFrame(out, index=df.index)


class SignedRollingReturnFeature(RollingWindowFeature, PriceOnlyFeatureMixin):
    """
    Rolling upside and downside decomposition of 1-bar returns.

    Produced columns
    ----------------
    - downside_ret_{window}: rolling mean of negative returns only
    - upside_ret_{window}: rolling mean of positive returns only

    Interpretation
    --------------
    Useful for asymmetry-sensitive models, downside risk proxies,
    and skew-aware regime heuristics.
    """

    name = "signed_rolling_return"
    group = "returns"
    description = "Rolling upside and downside decomposition of 1-bar returns."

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
            ReturnNaming.downside(self.window),
            ReturnNaming.upside(self.window),
        )

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        close = _as_numeric_close(df, feature_name=self.name)
        ret_1 = close.pct_change()

        downside = ret_1.where(ret_1 < 0.0)
        upside = ret_1.where(ret_1 > 0.0)

        out = {
            ReturnNaming.downside(self.window): downside.rolling(
                self.window, min_periods=self.min_periods
            ).mean(),
            ReturnNaming.upside(self.window): upside.rolling(
                self.window, min_periods=self.min_periods
            ).mean(),
        }
        return pd.DataFrame(out, index=df.index)


class ReturnFeatureBundle(BaseFeature):
    """
    Convenience composite for common return features.

    This is not meant to replace the future feature pipeline, but it provides
    a compact reusable block for early experimentation.

    Included
    --------
    - multi-horizon simple returns
    - optional multi-horizon log returns
    - optional lagged 1-bar returns
    - optional rolling return stats
    """

    name = "return_feature_bundle"
    group = "returns"
    description = "Composite bundle of common backward-looking return features."
    required_columns = ("close",)

    def __init__(
        self,
        horizons: Sequence[int] = (1, 2, 4, 8, 24),
        *,
        include_log_returns: bool = True,
        lagged_lags: Sequence[int] = (1, 2, 3),
        rolling_stat_windows: Sequence[int] = (24,),
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)

        self.horizons = _validate_horizons(horizons, feature_name=self.name)
        self.include_log_returns = bool(include_log_returns)
        self.lagged_lags = _validate_horizons(lagged_lags, feature_name=self.name)
        self.rolling_stat_windows = _validate_horizons(
            rolling_stat_windows,
            feature_name=self.name,
        )

        features: list[BaseFeature] = [
            MultiHorizonReturnFeature(
                self.horizons,
                return_type="simple",
                validate_dependencies=validate_dependencies,
            )
        ]

        if self.include_log_returns:
            features.append(
                MultiHorizonReturnFeature(
                    self.horizons,
                    return_type="log",
                    validate_dependencies=validate_dependencies,
                )
            )

        if self.lagged_lags:
            features.append(
                LaggedReturnFeature(
                    horizon=1,
                    lags=self.lagged_lags,
                    return_type="simple",
                    validate_dependencies=validate_dependencies,
                )
            )

        for window in self.rolling_stat_windows:
            features.append(
                RollingReturnStatsFeature(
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
            "horizons": list(self.horizons),
            "include_log_returns": self.include_log_returns,
            "lagged_lags": list(self.lagged_lags),
            "rolling_stat_windows": list(self.rolling_stat_windows),
        }

    def warmup_period(self) -> int:
        candidates = [max(self.horizons)]
        if self.lagged_lags:
            candidates.append(1 + max(self.lagged_lags))
        if self.rolling_stat_windows:
            candidates.append(max(self.rolling_stat_windows))
        return max(candidates)

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        return self.collection.transform(df)


__all__ = [
    "ReturnNaming",
    "SimpleReturnFeature",
    "LogReturnFeature",
    "MultiHorizonReturnFeature",
    "LaggedReturnFeature",
    "RollingCumulativeReturnFeature",
    "RollingReturnStatsFeature",
    "SignedRollingReturnFeature",
    "ReturnFeatureBundle",
]