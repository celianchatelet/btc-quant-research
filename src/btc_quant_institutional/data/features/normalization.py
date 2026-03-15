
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
    RollingWindowFeature,
    StatefulFeature,
    StatelessFeature,
    ensure_columns_exist,
    ensure_positive_window,
)


def _validate_columns(
    columns: Sequence[str],
    *,
    feature_name: str,
) -> list[str]:
    if not columns:
        raise ValidationError(f"Feature '{feature_name}' requires at least one column.")
    clean = [str(col) for col in columns]
    if len(set(clean)) != len(clean):
        raise ValidationError(
            f"Feature '{feature_name}' requires unique columns. Got {list(columns)!r}."
        )
    return clean


def _as_numeric_frame(
    df: pd.DataFrame,
    columns: Sequence[str],
    *,
    feature_name: str,
) -> pd.DataFrame:
    ensure_columns_exist(df, columns, feature_name=feature_name)
    subset = df.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")

    bad_columns = [col for col in subset.columns if subset[col].isna().all()]
    if bad_columns:
        raise FeatureComputationError(
            f"Feature '{feature_name}' could not extract usable numeric data for columns: "
            f"{bad_columns!r}."
        )

    return subset.astype(float)


def _safe_std(std: pd.Series | pd.DataFrame, *, eps: float) -> pd.Series | pd.DataFrame:
    return std.where(std.abs() > eps)


def _safe_range(
    denom: pd.Series | pd.DataFrame,
    *,
    eps: float,
) -> pd.Series | pd.DataFrame:
    return denom.where(denom.abs() > eps)


def _percentile_rank_last(arr: np.ndarray) -> float:
    valid = arr[~np.isnan(arr)]
    if len(valid) == 0:
        return np.nan
    last = valid[-1]
    return float((valid <= last).mean())


@dataclass(frozen=True)
class NormalizationNaming:
    """
    Centralized naming helpers for normalized output columns.
    """

    @staticmethod
    def zscore(column: str) -> str:
        return f"{column}_z"

    @staticmethod
    def robust(column: str) -> str:
        return f"{column}_robust"

    @staticmethod
    def minmax(column: str) -> str:
        return f"{column}_minmax"

    @staticmethod
    def rank(column: str) -> str:
        return f"{column}_rank"

    @staticmethod
    def expanding_zscore(column: str) -> str:
        return f"{column}_expanding_z"

    @staticmethod
    def rolling_zscore(column: str, window: int) -> str:
        return f"{column}_rolling_z_{window}"

    @staticmethod
    def rolling_rank(column: str, window: int) -> str:
        return f"{column}_rolling_rank_{window}"


class _ColumnwiseStatefulNormalizer(StatefulFeature):
    """
    Internal base class for train-fitted column-wise normalizers.
    """

    required_columns: tuple[str, ...] = tuple()

    def __init__(
        self,
        columns: Sequence[str],
        *,
        output_suffix: str,
        clip_value: float | None = None,
        eps: float = 1e-12,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)

        self.columns = _validate_columns(columns, feature_name=self.name)
        self.required_columns = tuple(self.columns)
        self.output_suffix = str(output_suffix)
        self.clip_value = float(clip_value) if clip_value is not None else None
        self.eps = float(eps)

        if self.eps <= 0:
            raise ValidationError(f"Feature '{self.name}' requires eps > 0.")
        if self.clip_value is not None and self.clip_value <= 0:
            raise ValidationError(f"Feature '{self.name}' clip_value must be > 0 when provided.")

        self.output_columns = tuple(f"{col}_{self.output_suffix}" for col in self.columns)
        self._fitted_stats: dict[str, pd.Series] = {}

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "columns": list(self.columns),
            "output_suffix": self.output_suffix,
            "clip_value": self.clip_value,
            "eps": self.eps,
        }

    def static_metadata(self) -> dict[str, object]:
        return {
            "normalization_family": "stateful",
            "output_suffix": self.output_suffix,
        }

    def _fit(self, df: DataFrameLike) -> None:
        numeric = _as_numeric_frame(df, self.columns, feature_name=self.name)
        self._fitted_stats = self._compute_fit_statistics(numeric)

    def _compute_fit_statistics(self, df: pd.DataFrame) -> dict[str, pd.Series]:
        raise NotImplementedError

    def _apply_transform(
        self,
        df: pd.DataFrame,
        stats: dict[str, pd.Series],
    ) -> pd.DataFrame:
        raise NotImplementedError

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        if not self._fitted_stats:
            raise FeatureComputationError(
                f"Feature '{self.name}' has no fitted statistics. Call fit() first."
            )

        numeric = _as_numeric_frame(df, self.columns, feature_name=self.name)
        result = self._apply_transform(numeric, self._fitted_stats)

        if self.clip_value is not None:
            result = result.clip(lower=-self.clip_value, upper=self.clip_value)

        result.columns = list(self.output_columns)
        return result


class StandardScoreNormalizer(_ColumnwiseStatefulNormalizer):
    """
    Train-fitted z-score normalizer.

    Formula
    -------
    (x - mean_train) / std_train

    Use case
    --------
    Suitable for train/test-separated research workflows and ML pipelines.
    """

    name = "standard_score_normalizer"
    group = "normalization"
    description = "Train-fitted z-score normalization using training mean and std."

    def __init__(
        self,
        columns: Sequence[str],
        *,
        clip_value: float | None = None,
        eps: float = 1e-12,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(
            columns=columns,
            output_suffix="z",
            clip_value=clip_value,
            eps=eps,
            validate_dependencies=validate_dependencies,
        )

    def _compute_fit_statistics(self, df: pd.DataFrame) -> dict[str, pd.Series]:
        return {
            "mean": df.mean(axis=0),
            "std": df.std(axis=0).where(lambda x: x.abs() > self.eps),
        }

    def _apply_transform(
        self,
        df: pd.DataFrame,
        stats: dict[str, pd.Series],
    ) -> pd.DataFrame:
        return (df - stats["mean"]) / stats["std"]


class RobustNormalizer(_ColumnwiseStatefulNormalizer):
    """
    Train-fitted robust normalizer.

    Formula
    -------
    (x - median_train) / IQR_train

    Notes
    -----
    More robust than standard z-score under heavy tails and outliers.
    """

    name = "robust_normalizer"
    group = "normalization"
    description = "Train-fitted robust scaling using training median and IQR."

    def __init__(
        self,
        columns: Sequence[str],
        *,
        clip_value: float | None = None,
        eps: float = 1e-12,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(
            columns=columns,
            output_suffix="robust",
            clip_value=clip_value,
            eps=eps,
            validate_dependencies=validate_dependencies,
        )

    def _compute_fit_statistics(self, df: pd.DataFrame) -> dict[str, pd.Series]:
        q25 = df.quantile(0.25, axis=0)
        q75 = df.quantile(0.75, axis=0)
        iqr = (q75 - q25).where(lambda x: x.abs() > self.eps)

        return {
            "median": df.median(axis=0),
            "iqr": iqr,
        }

    def _apply_transform(
        self,
        df: pd.DataFrame,
        stats: dict[str, pd.Series],
    ) -> pd.DataFrame:
        return (df - stats["median"]) / stats["iqr"]


class MinMaxNormalizer(_ColumnwiseStatefulNormalizer):
    """
    Train-fitted min-max normalizer.

    Formula
    -------
    (x - min_train) / (max_train - min_train)

    Notes
    -----
    This transform is simple and interpretable, but it is sensitive to extreme
    training outliers.
    """

    name = "minmax_normalizer"
    group = "normalization"
    description = "Train-fitted min-max normalization using training bounds."

    def __init__(
        self,
        columns: Sequence[str],
        *,
        clip_value: float | None = None,
        eps: float = 1e-12,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(
            columns=columns,
            output_suffix="minmax",
            clip_value=clip_value,
            eps=eps,
            validate_dependencies=validate_dependencies,
        )

    def _compute_fit_statistics(self, df: pd.DataFrame) -> dict[str, pd.Series]:
        min_ = df.min(axis=0)
        max_ = df.max(axis=0)
        scale = (max_ - min_).where(lambda x: x.abs() > self.eps)

        return {
            "min": min_,
            "scale": scale,
        }

    def _apply_transform(
        self,
        df: pd.DataFrame,
        stats: dict[str, pd.Series],
    ) -> pd.DataFrame:
        return (df - stats["min"]) / stats["scale"]


class PercentileRankNormalizer(StatefulFeature):
    """
    Train-fitted percentile-rank normalizer.

    Output
    ------
    Each selected column is transformed into its percentile rank relative to the
    empirical training distribution, in [0, 1].

    Notes
    -----
    This is useful when raw feature scales are unstable or highly non-Gaussian.
    """

    name = "percentile_rank_normalizer"
    group = "normalization"
    description = "Train-fitted percentile rank relative to the empirical training distribution."

    def __init__(
        self,
        columns: Sequence[str],
        *,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)

        self.columns = _validate_columns(columns, feature_name=self.name)
        self.required_columns = tuple(self.columns)
        self.output_columns = tuple(NormalizationNaming.rank(col) for col in self.columns)
        self._reference_distributions: dict[str, np.ndarray] = {}

    def parameter_snapshot(self) -> ConfigDict:
        return {"columns": list(self.columns)}

    def static_metadata(self) -> dict[str, object]:
        return {"normalization_family": "stateful"}

    def _fit(self, df: DataFrameLike) -> None:
        numeric = _as_numeric_frame(df, self.columns, feature_name=self.name)
        distributions: dict[str, np.ndarray] = {}

        for col in self.columns:
            values = numeric[col].dropna().to_numpy(dtype=float)
            if len(values) == 0:
                raise FeatureComputationError(
                    f"Feature '{self.name}' cannot fit on all-NaN column '{col}'."
                )
            distributions[col] = np.sort(values)

        self._reference_distributions = distributions

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        if not self._reference_distributions:
            raise FeatureComputationError(
                f"Feature '{self.name}' has no fitted distributions. Call fit() first."
            )

        numeric = _as_numeric_frame(df, self.columns, feature_name=self.name)
        out: dict[str, pd.Series] = {}

        for col in self.columns:
            ref = self._reference_distributions[col]

            def _rank_value(x: float) -> float:
                if pd.isna(x):
                    return np.nan
                pos = np.searchsorted(ref, x, side="right")
                return float(pos / len(ref))

            out[NormalizationNaming.rank(col)] = numeric[col].map(_rank_value)

        return pd.DataFrame(out, index=df.index)


class ExpandingZScoreNormalizer(StatelessFeature):
    """
    Backward-looking expanding z-score normalizer.

    Formula
    -------
    (x_t - expanding_mean_t_or_t-1) / expanding_std_t_or_t-1

    Parameters
    ----------
    shift_statistics:
        If True, use only strictly past observations when normalizing x_t.
        This is the safest setting for online comparability.
    """

    name = "expanding_zscore_normalizer"
    group = "normalization"
    description = "Backward-looking expanding z-score normalization."

    def __init__(
        self,
        columns: Sequence[str],
        *,
        min_periods: int = 20,
        shift_statistics: bool = True,
        clip_value: float | None = None,
        eps: float = 1e-12,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)

        self.columns = _validate_columns(columns, feature_name=self.name)
        self.required_columns = tuple(self.columns)

        ensure_positive_window(min_periods, feature_name=self.name)
        if clip_value is not None and clip_value <= 0:
            raise ValidationError(f"Feature '{self.name}' clip_value must be > 0 when provided.")
        if eps <= 0:
            raise ValidationError(f"Feature '{self.name}' requires eps > 0.")

        self.min_periods = int(min_periods)
        self.shift_statistics = bool(shift_statistics)
        self.clip_value = float(clip_value) if clip_value is not None else None
        self.eps = float(eps)
        self.output_columns = tuple(NormalizationNaming.expanding_zscore(col) for col in self.columns)

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "columns": list(self.columns),
            "min_periods": self.min_periods,
            "shift_statistics": self.shift_statistics,
            "clip_value": self.clip_value,
            "eps": self.eps,
        }

    def warmup_period(self) -> int:
        base = self.min_periods - 1
        return base + 1 if self.shift_statistics else base

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        numeric = _as_numeric_frame(df, self.columns, feature_name=self.name)

        mean = numeric.expanding(min_periods=self.min_periods).mean()
        std = numeric.expanding(min_periods=self.min_periods).std()
        std = _safe_std(std, eps=self.eps)

        if self.shift_statistics:
            mean = mean.shift(1)
            std = std.shift(1)

        result = (numeric - mean) / std

        if self.clip_value is not None:
            result = result.clip(lower=-self.clip_value, upper=self.clip_value)

        result.columns = list(self.output_columns)
        return result


class RollingZScoreNormalizer(RollingWindowFeature):
    """
    Backward-looking rolling z-score normalizer.

    Formula
    -------
    (x_t - rolling_mean_t_or_t-1) / rolling_std_t_or_t-1

    Parameters
    ----------
    shift_statistics:
        If True, compare x_t to a strictly historical rolling distribution.
    """

    name = "rolling_zscore_normalizer"
    group = "normalization"
    description = "Backward-looking rolling z-score normalization."

    required_columns: tuple[str, ...] = tuple()

    def __init__(
        self,
        columns: Sequence[str],
        window: int,
        *,
        min_periods: int | None = None,
        shift_statistics: bool = True,
        clip_value: float | None = None,
        eps: float = 1e-12,
        validate_dependencies: bool = True,
    ) -> None:
        self.columns = _validate_columns(columns, feature_name=self.name)
        self.required_columns = tuple(self.columns)

        if clip_value is not None and clip_value <= 0:
            raise ValidationError(f"Feature '{self.name}' clip_value must be > 0 when provided.")
        if eps <= 0:
            raise ValidationError(f"Feature '{self.name}' requires eps > 0.")

        super().__init__(
            window=window,
            min_periods=min_periods,
            validate_dependencies=validate_dependencies,
        )

        self.shift_statistics = bool(shift_statistics)
        self.clip_value = float(clip_value) if clip_value is not None else None
        self.eps = float(eps)
        self.output_columns = tuple(
            NormalizationNaming.rolling_zscore(col, self.window) for col in self.columns
        )

    def parameter_snapshot(self) -> ConfigDict:
        base = super().parameter_snapshot()
        base.update(
            {
                "columns": list(self.columns),
                "shift_statistics": self.shift_statistics,
                "clip_value": self.clip_value,
                "eps": self.eps,
            }
        )
        return base

    def warmup_period(self) -> int:
        base = super().warmup_period()
        return base + 1 if self.shift_statistics else base

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        numeric = _as_numeric_frame(df, self.columns, feature_name=self.name)

        mean = numeric.rolling(window=self.window, min_periods=self.min_periods).mean()
        std = numeric.rolling(window=self.window, min_periods=self.min_periods).std()
        std = _safe_std(std, eps=self.eps)

        if self.shift_statistics:
            mean = mean.shift(1)
            std = std.shift(1)

        result = (numeric - mean) / std

        if self.clip_value is not None:
            result = result.clip(lower=-self.clip_value, upper=self.clip_value)

        result.columns = list(self.output_columns)
        return result


class RollingPercentileRankNormalizer(RollingWindowFeature):
    """
    Backward-looking rolling percentile-rank normalizer.

    Output
    ------
    Each selected column is converted into its percentile rank within the
    trailing rolling history.

    Parameters
    ----------
    shift_window:
        If True, the rolling window is shifted by 1 so x_t is ranked against a
        strictly past window only.
    """

    name = "rolling_percentile_rank_normalizer"
    group = "normalization"
    description = "Backward-looking rolling percentile-rank normalization."

    required_columns: tuple[str, ...] = tuple()

    def __init__(
        self,
        columns: Sequence[str],
        window: int,
        *,
        min_periods: int | None = None,
        shift_window: bool = True,
        validate_dependencies: bool = True,
    ) -> None:
        self.columns = _validate_columns(columns, feature_name=self.name)
        self.required_columns = tuple(self.columns)

        super().__init__(
            window=window,
            min_periods=min_periods,
            validate_dependencies=validate_dependencies,
        )

        self.shift_window = bool(shift_window)
        self.output_columns = tuple(
            NormalizationNaming.rolling_rank(col, self.window) for col in self.columns
        )

    def parameter_snapshot(self) -> ConfigDict:
        base = super().parameter_snapshot()
        base.update(
            {
                "columns": list(self.columns),
                "shift_window": self.shift_window,
            }
        )
        return base

    def warmup_period(self) -> int:
        base = super().warmup_period()
        return base + 1 if self.shift_window else base

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        numeric = _as_numeric_frame(df, self.columns, feature_name=self.name)
        out: dict[str, pd.Series] = {}

        for col in self.columns:
            series = numeric[col]
            reference = series.shift(1) if self.shift_window else series

            ranked = reference.rolling(
                window=self.window,
                min_periods=self.min_periods,
            ).apply(_percentile_rank_last, raw=True)

            if self.shift_window:
                ranked = ranked.combine(
                    series,
                    lambda pct, x: np.nan if pd.isna(pct) or pd.isna(x) else pct,
                )

            out[NormalizationNaming.rolling_rank(col, self.window)] = ranked

        return pd.DataFrame(out, index=df.index)


class NormalizationFeatureBundle(BaseFeature):
    """
    Convenience composite for common online normalization transforms.

    This bundle intentionally uses backward-looking transforms only, making it
    suitable for rule-based research without train-fit dependencies.
    """

    name = "normalization_feature_bundle"
    group = "normalization"
    description = "Composite bundle of common backward-looking normalization transforms."
    required_columns: tuple[str, ...] = tuple()

    def __init__(
        self,
        columns: Sequence[str],
        *,
        zscore_window: int = 48,
        rank_window: int = 96,
        expanding_min_periods: int = 24,
        clip_value: float | None = 5.0,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)

        self.columns = _validate_columns(columns, feature_name=self.name)
        self.required_columns = tuple(self.columns)

        ensure_positive_window(zscore_window, feature_name=self.name)
        ensure_positive_window(rank_window, feature_name=self.name)
        ensure_positive_window(expanding_min_periods, feature_name=self.name)

        self.zscore_window = int(zscore_window)
        self.rank_window = int(rank_window)
        self.expanding_min_periods = int(expanding_min_periods)
        self.clip_value = float(clip_value) if clip_value is not None else None

        self.collection = FeatureCollection(
            [
                ExpandingZScoreNormalizer(
                    columns=self.columns,
                    min_periods=self.expanding_min_periods,
                    shift_statistics=True,
                    clip_value=self.clip_value,
                    validate_dependencies=validate_dependencies,
                ),
                RollingZScoreNormalizer(
                    columns=self.columns,
                    window=self.zscore_window,
                    shift_statistics=True,
                    clip_value=self.clip_value,
                    validate_dependencies=validate_dependencies,
                ),
                RollingPercentileRankNormalizer(
                    columns=self.columns,
                    window=self.rank_window,
                    shift_window=True,
                    validate_dependencies=validate_dependencies,
                ),
            ]
        )
        self.output_columns = tuple(
            col for spec in self.collection.specs() for col in spec.output_columns
        )

    def parameter_snapshot(self) -> ConfigDict:
        return {
            "columns": list(self.columns),
            "zscore_window": self.zscore_window,
            "rank_window": self.rank_window,
            "expanding_min_periods": self.expanding_min_periods,
            "clip_value": self.clip_value,
        }

    def warmup_period(self) -> int:
        warmups = [feature.warmup_period() for feature in self.collection.features]
        return max(warmups, default=0)

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        return self.collection.transform(df)


__all__ = [
    "NormalizationNaming",
    "StandardScoreNormalizer",
    "RobustNormalizer",
    "MinMaxNormalizer",
    "PercentileRankNormalizer",
    "ExpandingZScoreNormalizer",
    "RollingZScoreNormalizer",
    "RollingPercentileRankNormalizer",
    "NormalizationFeatureBundle",
]