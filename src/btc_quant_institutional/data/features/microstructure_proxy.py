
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
class MicrostructureProxyNaming:
    """
    Centralized naming helpers for microstructure proxy feature columns.
    """

    @staticmethod
    def body_fraction() -> str:
        return "candle_body_frac"

    @staticmethod
    def signed_body_fraction() -> str:
        return "candle_signed_body_frac"

    @staticmethod
    def upper_wick_fraction() -> str:
        return "upper_wick_frac"

    @staticmethod
    def lower_wick_fraction() -> str:
        return "lower_wick_frac"

    @staticmethod
    def wick_imbalance() -> str:
        return "wick_imbalance"

    @staticmethod
    def close_location_value() -> str:
        return "close_location_value"

    @staticmethod
    def range_efficiency() -> str:
        return "range_efficiency"

    @staticmethod
    def price_pressure() -> str:
        return "price_pressure"

    @staticmethod
    def volume_weighted_pressure() -> str:
        return "volume_weighted_pressure"

    @staticmethod
    def pressure_zscore(window: int) -> str:
        return f"pressure_zscore_{window}"

    @staticmethod
    def pressure_percentile(window: int) -> str:
        return f"pressure_pct_{window}"

    @staticmethod
    def pressure_percentile_centered(window: int) -> str:
        return f"pressure_pct_centered_{window}"

    @staticmethod
    def exhaustion_upper() -> str:
        return "upper_exhaustion"

    @staticmethod
    def exhaustion_lower() -> str:
        return "lower_exhaustion"

    @staticmethod
    def exhaustion_net() -> str:
        return "net_exhaustion"

    @staticmethod
    def gap_return() -> str:
        return "gap_return"

    @staticmethod
    def gap_to_range() -> str:
        return "gap_to_range"

    @staticmethod
    def continuation_ratio() -> str:
        return "continuation_ratio"

    @staticmethod
    def signed_range_expansion(window: int) -> str:
        return f"signed_range_expansion_{window}"

    @staticmethod
    def intrabar_vol_efficiency(window: int) -> str:
        return f"intrabar_vol_efficiency_{window}"


class CandlePressureFeature(OHLCVFeatureMixin, StatelessFeature):
    """
    Primitive candle-body and wick structure features.

    Produced columns
    ----------------
    - candle_body_frac
    - candle_signed_body_frac
    - upper_wick_frac
    - lower_wick_frac
    - wick_imbalance

    Interpretation
    --------------
    - signed body fraction > 0: bullish candle body relative to total range
    - signed body fraction < 0: bearish candle body relative to total range
    - wick imbalance > 0: relatively more lower wick than upper wick
    - wick imbalance < 0: relatively more upper wick than lower wick
    """

    name = "candle_pressure"
    group = "microstructure_proxy"
    description = "Candle body and wick structure as directional pressure proxies."

    output_columns = (
        MicrostructureProxyNaming.body_fraction(),
        MicrostructureProxyNaming.signed_body_fraction(),
        MicrostructureProxyNaming.upper_wick_fraction(),
        MicrostructureProxyNaming.lower_wick_fraction(),
        MicrostructureProxyNaming.wick_imbalance(),
    )

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        open_ = _as_numeric_series(df, "open", feature_name=self.name)
        high = _as_numeric_series(df, "high", feature_name=self.name)
        low = _as_numeric_series(df, "low", feature_name=self.name)
        close = _as_numeric_series(df, "close", feature_name=self.name)

        bar_range = (high - low).replace(0.0, np.nan)
        body = (close - open_).abs()
        signed_body = close - open_

        upper_wick = high - np.maximum(open_, close)
        lower_wick = np.minimum(open_, close) - low

        body_frac = body / bar_range
        signed_body_frac = signed_body / bar_range
        upper_wick_frac = upper_wick / bar_range
        lower_wick_frac = lower_wick / bar_range
        wick_imbalance = (lower_wick - upper_wick) / bar_range

        return pd.DataFrame(
            {
                MicrostructureProxyNaming.body_fraction(): body_frac,
                MicrostructureProxyNaming.signed_body_fraction(): signed_body_frac,
                MicrostructureProxyNaming.upper_wick_fraction(): upper_wick_frac,
                MicrostructureProxyNaming.lower_wick_fraction(): lower_wick_frac,
                MicrostructureProxyNaming.wick_imbalance(): wick_imbalance,
            },
            index=df.index,
        )


class CloseLocationEfficiencyFeature(OHLCVFeatureMixin, StatelessFeature):
    """
    Close-location and directional efficiency features.

    Produced columns
    ----------------
    - close_location_value
    - range_efficiency

    Formula intuition
    -----------------
    close_location_value:
        2 * ((close - low) / (high - low)) - 1
        -> in [-1, 1] when inside range

    range_efficiency:
        (close - open) / (high - low)

    Interpretation
    --------------
    - CLV near +1: close near top of bar
    - CLV near -1: close near bottom of bar
    - efficiency magnitude near 1: directional bar with little rejection
    """

    name = "close_location_efficiency"
    group = "microstructure_proxy"
    description = "Close-location and range-efficiency directional candle proxies."

    output_columns = (
        MicrostructureProxyNaming.close_location_value(),
        MicrostructureProxyNaming.range_efficiency(),
    )

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        open_ = _as_numeric_series(df, "open", feature_name=self.name)
        high = _as_numeric_series(df, "high", feature_name=self.name)
        low = _as_numeric_series(df, "low", feature_name=self.name)
        close = _as_numeric_series(df, "close", feature_name=self.name)

        bar_range = (high - low).replace(0.0, np.nan)

        close_location_value = 2.0 * ((close - low) / bar_range) - 1.0
        range_efficiency = (close - open_) / bar_range

        return pd.DataFrame(
            {
                MicrostructureProxyNaming.close_location_value(): close_location_value,
                MicrostructureProxyNaming.range_efficiency(): range_efficiency,
            },
            index=df.index,
        )


class PressureVolumeProxyFeature(OHLCVFeatureMixin, StatelessFeature):
    """
    Price-pressure and volume-confirmed pressure features.

    Produced columns
    ----------------
    - price_pressure
    - volume_weighted_pressure

    Construction
    ------------
    price_pressure:
        signed_body / range

    volume_weighted_pressure:
        price_pressure * relative_volume_ema_like

    Notes
    -----
    The volume-weighted pressure is intentionally simple and self-contained so
    the feature can be used without depending on volume.py outputs.
    """

    name = "pressure_volume_proxy"
    group = "microstructure_proxy"
    description = "Directional candle pressure with volume confirmation proxy."

    output_columns = (
        MicrostructureProxyNaming.price_pressure(),
        MicrostructureProxyNaming.volume_weighted_pressure(),
    )

    def __init__(
        self,
        volume_span: int = 24,
        *,
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)
        ensure_positive_window(volume_span, feature_name=self.name)
        self.volume_span = int(volume_span)

    def parameter_snapshot(self) -> ConfigDict:
        return {"volume_span": self.volume_span}

    def warmup_period(self) -> int:
        return self.volume_span

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        open_ = _as_numeric_series(df, "open", feature_name=self.name)
        high = _as_numeric_series(df, "high", feature_name=self.name)
        low = _as_numeric_series(df, "low", feature_name=self.name)
        close = _as_numeric_series(df, "close", feature_name=self.name)
        volume = _as_numeric_series(df, "volume", feature_name=self.name)

        bar_range = (high - low).replace(0.0, np.nan)
        price_pressure = (close - open_) / bar_range

        volume_baseline = volume.ewm(
            span=self.volume_span,
            adjust=False,
            min_periods=self.volume_span,
        ).mean()
        relative_volume = _safe_ratio(volume, volume_baseline)

        volume_weighted_pressure = price_pressure * relative_volume

        return pd.DataFrame(
            {
                MicrostructureProxyNaming.price_pressure(): price_pressure,
                MicrostructureProxyNaming.volume_weighted_pressure(): volume_weighted_pressure,
            },
            index=df.index,
        )


class PressureRegimeFeature(RollingWindowFeature, OHLCVFeatureMixin):
    """
    Rolling standardization and percentile regime of price pressure.

    Produced columns
    ----------------
    - pressure_zscore_{window}
    - pressure_pct_{window}
    - pressure_pct_centered_{window}

    Notes
    -----
    This transforms raw candle pressure into a relative regime indicator.
    """

    name = "pressure_regime"
    group = "microstructure_proxy"
    description = "Rolling z-score and percentile regime of candle pressure."

    def __init__(
        self,
        window: int = 48,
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
            MicrostructureProxyNaming.pressure_zscore(self.window),
            MicrostructureProxyNaming.pressure_percentile(self.window),
            MicrostructureProxyNaming.pressure_percentile_centered(self.window),
        )

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        open_ = _as_numeric_series(df, "open", feature_name=self.name)
        high = _as_numeric_series(df, "high", feature_name=self.name)
        low = _as_numeric_series(df, "low", feature_name=self.name)
        close = _as_numeric_series(df, "close", feature_name=self.name)

        bar_range = (high - low).replace(0.0, np.nan)
        pressure = (close - open_) / bar_range

        mean = pressure.rolling(window=self.window, min_periods=self.min_periods).mean()
        std = pressure.rolling(window=self.window, min_periods=self.min_periods).std()
        zscore = (pressure - mean) / std.replace(0.0, np.nan)

        def _pct_rank_last(arr: np.ndarray) -> float:
            valid = arr[~np.isnan(arr)]
            if len(valid) == 0:
                return np.nan
            last = valid[-1]
            return float((valid <= last).mean())

        percentile = pressure.rolling(window=self.window, min_periods=self.min_periods).apply(
            _pct_rank_last,
            raw=True,
        )
        centered = percentile - 0.5

        return pd.DataFrame(
            {
                MicrostructureProxyNaming.pressure_zscore(self.window): zscore,
                MicrostructureProxyNaming.pressure_percentile(self.window): percentile,
                MicrostructureProxyNaming.pressure_percentile_centered(self.window): centered,
            },
            index=df.index,
        )


class ExhaustionProxyFeature(OHLCVFeatureMixin, StatelessFeature):
    """
    Intrabar exhaustion proxies derived from wick asymmetry and close position.

    Produced columns
    ----------------
    - upper_exhaustion
    - lower_exhaustion
    - net_exhaustion

    Interpretation
    --------------
    - upper_exhaustion high: bar probed upward but failed to retain gains
    - lower_exhaustion high: bar probed downward but rejected lower prices
    - net_exhaustion > 0: more downside rejection than upside rejection
    - net_exhaustion < 0: more upside rejection than downside rejection
    """

    name = "exhaustion_proxy"
    group = "microstructure_proxy"
    description = "Upper/lower rejection and net exhaustion from candle geometry."

    output_columns = (
        MicrostructureProxyNaming.exhaustion_upper(),
        MicrostructureProxyNaming.exhaustion_lower(),
        MicrostructureProxyNaming.exhaustion_net(),
    )

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        open_ = _as_numeric_series(df, "open", feature_name=self.name)
        high = _as_numeric_series(df, "high", feature_name=self.name)
        low = _as_numeric_series(df, "low", feature_name=self.name)
        close = _as_numeric_series(df, "close", feature_name=self.name)

        bar_range = (high - low).replace(0.0, np.nan)

        upper_wick = high - np.maximum(open_, close)
        lower_wick = np.minimum(open_, close) - low
        body = (close - open_).abs()

        upper_exhaustion = upper_wick / (body + bar_range)
        lower_exhaustion = lower_wick / (body + bar_range)
        net_exhaustion = lower_exhaustion - upper_exhaustion

        return pd.DataFrame(
            {
                MicrostructureProxyNaming.exhaustion_upper(): upper_exhaustion,
                MicrostructureProxyNaming.exhaustion_lower(): lower_exhaustion,
                MicrostructureProxyNaming.exhaustion_net(): net_exhaustion,
            },
            index=df.index,
        )


class GapContinuationProxyFeature(OHLCVFeatureMixin, StatelessFeature):
    """
    Gap and intrabar continuation context.

    Produced columns
    ----------------
    - gap_return
    - gap_to_range
    - continuation_ratio

    Definitions
    -----------
    gap_return:
        open_t / close_{t-1} - 1

    gap_to_range:
        (open_t - close_{t-1}) / (high_t - low_t)

    continuation_ratio:
        (close_t - open_t) / abs(open_t - close_{t-1})

    Interpretation
    --------------
    - large absolute gap_to_range: meaningful session/bar discontinuity
    - continuation_ratio > 0: bar moved in the same direction as the gap
    - continuation_ratio < 0: bar faded the gap
    """

    name = "gap_continuation_proxy"
    group = "microstructure_proxy"
    description = "Gap and continuation/fade proxies from open-prev_close interaction."

    output_columns = (
        MicrostructureProxyNaming.gap_return(),
        MicrostructureProxyNaming.gap_to_range(),
        MicrostructureProxyNaming.continuation_ratio(),
    )

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        open_ = _as_numeric_series(df, "open", feature_name=self.name)
        high = _as_numeric_series(df, "high", feature_name=self.name)
        low = _as_numeric_series(df, "low", feature_name=self.name)
        close = _as_numeric_series(df, "close", feature_name=self.name)

        prev_close = close.shift(1)
        bar_range = (high - low).replace(0.0, np.nan)

        gap_return = _safe_ratio(open_, prev_close) - 1.0
        gap_to_range = (open_ - prev_close) / bar_range

        gap_abs = (open_ - prev_close).abs().replace(0.0, np.nan)
        continuation_ratio = (close - open_) / gap_abs

        return pd.DataFrame(
            {
                MicrostructureProxyNaming.gap_return(): gap_return,
                MicrostructureProxyNaming.gap_to_range(): gap_to_range,
                MicrostructureProxyNaming.continuation_ratio(): continuation_ratio,
            },
            index=df.index,
        )


class SignedRangeExpansionFeature(RollingWindowFeature, OHLCVFeatureMixin):
    """
    Signed range expansion versus trailing average range.

    Produced columns
    ----------------
    - signed_range_expansion_{window}

    Construction
    ------------
    sign(close - open) * (current_range / trailing_avg_range)

    Interpretation
    --------------
    Large positive values indicate bullish bars with unusually large range.
    Large negative values indicate bearish bars with unusually large range.
    """

    name = "signed_range_expansion"
    group = "microstructure_proxy"
    description = "Directionally signed bar-range expansion versus trailing baseline."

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
            MicrostructureProxyNaming.signed_range_expansion(self.window),
        )

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        open_ = _as_numeric_series(df, "open", feature_name=self.name)
        high = _as_numeric_series(df, "high", feature_name=self.name)
        low = _as_numeric_series(df, "low", feature_name=self.name)
        close = _as_numeric_series(df, "close", feature_name=self.name)

        current_range = high - low
        avg_range = current_range.rolling(window=self.window, min_periods=self.min_periods).mean()
        signed_range_expansion = np.sign(close - open_) * _safe_ratio(current_range, avg_range)

        return pd.DataFrame(
            {MicrostructureProxyNaming.signed_range_expansion(self.window): signed_range_expansion},
            index=df.index,
        )


class IntrabarVolumeEfficiencyFeature(RollingWindowFeature, OHLCVFeatureMixin):
    """
    Intrabar directional efficiency normalized by rolling volume.

    Produced columns
    ----------------
    - intrabar_vol_efficiency_{window}

    Construction
    ------------
    ((close - open) / close) / rolling_mean(volume)

    Notes
    -----
    This is intentionally simple and dimensionally imperfect as a proxy:
    it measures directional progress per unit of recent participation scale.
    Useful as a relative diagnostic rather than as an absolute quantity.
    """

    name = "intrabar_volume_efficiency"
    group = "microstructure_proxy"
    description = "Directional intrabar move relative to recent participation scale."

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
            MicrostructureProxyNaming.intrabar_vol_efficiency(self.window),
        )

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        open_ = _as_numeric_series(df, "open", feature_name=self.name)
        close = _as_numeric_series(df, "close", feature_name=self.name)
        volume = _as_numeric_series(df, "volume", feature_name=self.name)

        directional_return = (close - open_) / close.replace(0.0, np.nan)
        avg_volume = volume.rolling(window=self.window, min_periods=self.min_periods).mean()

        efficiency = directional_return / avg_volume.replace(0.0, np.nan)

        return pd.DataFrame(
            {MicrostructureProxyNaming.intrabar_vol_efficiency(self.window): efficiency},
            index=df.index,
        )


class MicrostructureProxyFeatureBundle(BaseFeature):
    """
    Convenience composite for common OHLCV-based microstructure proxies.

    Intended as a reusable early-research block before the full feature pipeline
    is assembled.
    """

    name = "microstructure_proxy_feature_bundle"
    group = "microstructure_proxy"
    description = "Composite bundle of common backward-looking microstructure-inspired proxies."
    required_columns = ("open", "high", "low", "close", "volume")

    def __init__(
        self,
        *,
        pressure_windows: Sequence[int] = (24, 48),
        expansion_windows: Sequence[int] = (12, 24),
        efficiency_windows: Sequence[int] = (12, 24),
        validate_dependencies: bool = True,
    ) -> None:
        super().__init__(validate_dependencies=validate_dependencies)

        self.pressure_windows = _validate_windows(pressure_windows, feature_name=self.name)
        self.expansion_windows = _validate_windows(expansion_windows, feature_name=self.name)
        self.efficiency_windows = _validate_windows(efficiency_windows, feature_name=self.name)

        features: list[BaseFeature] = [
            CandlePressureFeature(validate_dependencies=validate_dependencies),
            CloseLocationEfficiencyFeature(validate_dependencies=validate_dependencies),
            PressureVolumeProxyFeature(validate_dependencies=validate_dependencies),
            ExhaustionProxyFeature(validate_dependencies=validate_dependencies),
            GapContinuationProxyFeature(validate_dependencies=validate_dependencies),
        ]

        for window in self.pressure_windows:
            features.append(
                PressureRegimeFeature(
                    window=window,
                    validate_dependencies=validate_dependencies,
                )
            )

        for window in self.expansion_windows:
            features.append(
                SignedRangeExpansionFeature(
                    window=window,
                    validate_dependencies=validate_dependencies,
                )
            )

        for window in self.efficiency_windows:
            features.append(
                IntrabarVolumeEfficiencyFeature(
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
            "pressure_windows": list(self.pressure_windows),
            "expansion_windows": list(self.expansion_windows),
            "efficiency_windows": list(self.efficiency_windows),
        }

    def warmup_period(self) -> int:
        warmups = [feature.warmup_period() for feature in self.collection.features]
        return max(warmups, default=0)

    def _compute(self, df: DataFrameLike) -> pd.DataFrame:
        return self.collection.transform(df)


__all__ = [
    "MicrostructureProxyNaming",
    "CandlePressureFeature",
    "CloseLocationEfficiencyFeature",
    "PressureVolumeProxyFeature",
    "PressureRegimeFeature",
    "ExhaustionProxyFeature",
    "GapContinuationProxyFeature",
    "SignedRangeExpansionFeature",
    "IntrabarVolumeEfficiencyFeature",
    "MicrostructureProxyFeatureBundle",
]