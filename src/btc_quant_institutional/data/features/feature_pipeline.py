
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from btc_quant_institutional.core.constants import (
    COL_EXCHANGE,
    COL_SYMBOL,
    COL_TIMEFRAME,
    COL_TIMESTAMP,
    FEATURE_PREFIX,
)
from btc_quant_institutional.core.enums import FeatureGroup
from btc_quant_institutional.core.exceptions import (
    FeatureComputationError,
    FeatureDependencyError,
    ValidationError,
)
from btc_quant_institutional.core.types import ConfigDict, DataFrameLike, MetadataDict
from btc_quant_institutional.data.features.base import BaseFeature, FeatureCollection
from btc_quant_institutional.data.features.mean_reversion import MeanReversionFeatureBundle
from btc_quant_institutional.data.features.microstructure_proxy import (
    MicrostructureProxyFeatureBundle,
)
from btc_quant_institutional.data.features.momentum import MomentumFeatureBundle
from btc_quant_institutional.data.features.normalization import NormalizationFeatureBundle
from btc_quant_institutional.data.features.regime_features import RegimeFeatureBundle
from btc_quant_institutional.data.features.returns import ReturnFeatureBundle
from btc_quant_institutional.data.features.trend import (
    ChannelPositionTrendFeature,
    DualMovingAverageTrendFeature,
    EfficiencyRatioTrendFeature,
    MovingAverageTrendFeature,
    RollingRegressionTrendFeature,
)
from btc_quant_institutional.data.features.volatility import VolatilityFeatureBundle
from btc_quant_institutional.data.features.volume import VolumeFeatureBundle
from btc_quant_institutional.domain.features import (
    FeatureFrame,
    FeatureSetMetadata,
    FeatureSpec as DomainFeatureSpec,
)
from btc_quant_institutional.domain.market_data import MarketDataFrame


CANONICAL_MARKET_COLUMNS: tuple[str, ...] = (
    COL_TIMESTAMP,
    "open",
    "high",
    "low",
    "close",
    "volume",
)

OPTIONAL_METADATA_COLUMNS: tuple[str, ...] = (
    COL_SYMBOL,
    COL_TIMEFRAME,
    COL_EXCHANGE,
)


def _normalize_feature_name(name: str) -> str:
    """
    Apply the canonical feature prefix if it is missing.
    """
    clean = str(name).strip()
    if not clean:
        raise ValidationError("Feature column name must be a non-empty string.")
    return clean if clean.startswith(FEATURE_PREFIX) else f"{FEATURE_PREFIX}{clean}"


def _normalize_feature_columns(columns: Sequence[str]) -> list[str]:
    """
    Normalize multiple feature names to canonical prefixed names.
    """
    normalized = [_normalize_feature_name(col) for col in columns]
    if len(set(normalized)) != len(normalized):
        duplicates = sorted({col for col in normalized if normalized.count(col) > 1})
        raise ValidationError(
            "Normalized feature columns must be unique.",
            duplicate_columns=duplicates,
        )
    return normalized


def _infer_domain_feature_group(group: str | None) -> FeatureGroup:
    """
    Map local feature group strings to the domain enum.
    """
    if group is None:
        raise ValidationError("Feature group cannot be None when building domain specs.")

    normalized = str(group).strip().lower()
    mapping = {
        "returns": FeatureGroup.RETURNS,
        "momentum": FeatureGroup.MOMENTUM,
        "trend": FeatureGroup.TREND,
        "mean_reversion": FeatureGroup.MEAN_REVERSION,
        "volatility": FeatureGroup.VOLATILITY,
        "volume": FeatureGroup.VOLUME,
        "microstructure_proxy": FeatureGroup.MICROSTRUCTURE_PROXY,
        "regime": FeatureGroup.REGIME,
        "regime_features": FeatureGroup.REGIME,
        "normalization": FeatureGroup.NORMALIZATION,
    }

    if normalized not in mapping:
        raise ValidationError(
            "Unsupported feature group for domain FeatureSpec conversion.",
            group=normalized,
        )
    return mapping[normalized]


def _extract_market_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract the canonical market slice required by the feature layer.
    """
    missing = [col for col in CANONICAL_MARKET_COLUMNS if col not in df.columns]
    if missing:
        raise FeatureDependencyError(
            "FeaturePipeline input is missing canonical market columns.",
            missing_columns=missing,
            available_columns=list(df.columns),
        )

    market = df.loc[:, list(CANONICAL_MARKET_COLUMNS)].copy()

    market[COL_TIMESTAMP] = pd.to_datetime(market[COL_TIMESTAMP], utc=True, errors="coerce")
    if market[COL_TIMESTAMP].isna().any():
        bad_count = int(market[COL_TIMESTAMP].isna().sum())
        raise ValidationError(
            "FeaturePipeline received invalid timestamps.",
            invalid_timestamp_count=bad_count,
        )

    market = market.sort_values(COL_TIMESTAMP, kind="mergesort").reset_index(drop=True)

    if market[COL_TIMESTAMP].duplicated().any():
        duplicate_count = int(market[COL_TIMESTAMP].duplicated().sum())
        raise ValidationError(
            "FeaturePipeline requires duplicate-free timestamps.",
            duplicate_timestamp_count=duplicate_count,
        )

    for col in ("open", "high", "low", "close", "volume"):
        market[col] = pd.to_numeric(market[col], errors="coerce")

    return market


def _extract_optional_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract optional passthrough metadata columns if present.
    """
    available = [col for col in OPTIONAL_METADATA_COLUMNS if col in df.columns]
    if not available:
        return pd.DataFrame(index=df.index.copy())
    return df.loc[:, available].copy()


@dataclass(frozen=True)
class FeaturePipelineManifest:
    """
    Reproducible pipeline manifest describing the current feature stack.
    """

    pipeline_name: str
    feature_names: tuple[str, ...]
    feature_groups: tuple[str, ...]
    output_columns: tuple[str, ...]
    requires_fit: bool
    max_warmup_period: int
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pipeline_name": self.pipeline_name,
            "feature_names": list(self.feature_names),
            "feature_groups": list(self.feature_groups),
            "output_columns": list(self.output_columns),
            "requires_fit": self.requires_fit,
            "max_warmup_period": self.max_warmup_period,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class FeaturePipelineResult:
    """
    Result container for pipeline execution.
    """

    data: pd.DataFrame
    feature_specs: tuple[DomainFeatureSpec, ...]
    manifest: FeaturePipelineManifest
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows": int(len(self.data)),
            "columns": list(self.data.columns),
            "n_feature_columns": len(self.feature_specs),
            "manifest": self.manifest.to_dict(),
            "metadata": dict(self.metadata),
        }


class FeaturePipeline:
    """
    Ordered feature-engineering pipeline.

    Parameters
    ----------
    features:
        Ordered feature builders. Their outputs are concatenated left to right.
    pipeline_name:
        Human-readable pipeline identifier.
    prefix_output_columns:
        Whether engineered outputs should be normalized to the canonical
        `feat_` prefix.
    include_metadata_columns:
        Whether timestamp / symbol / timeframe / exchange should be preserved in
        the final output.
    include_raw_market_columns:
        Whether raw OHLCV columns should also appear in the final output.
    strict_output:
        If True, reject duplicate columns and malformed outputs aggressively.
    """

    def __init__(
        self,
        features: Sequence[BaseFeature],
        *,
        pipeline_name: str = "feature_pipeline",
        prefix_output_columns: bool = True,
        include_metadata_columns: bool = True,
        include_raw_market_columns: bool = False,
        strict_output: bool = True,
    ) -> None:
        if not features:
            raise ValidationError("FeaturePipeline requires at least one feature builder.")

        self.pipeline_name = str(pipeline_name).strip() or "feature_pipeline"
        self.prefix_output_columns = bool(prefix_output_columns)
        self.include_metadata_columns = bool(include_metadata_columns)
        self.include_raw_market_columns = bool(include_raw_market_columns)
        self.strict_output = bool(strict_output)

        self.collection = FeatureCollection(list(features))
        self._normalized_output_columns = self._compute_normalized_output_columns()

    @property
    def features(self) -> list[BaseFeature]:
        return list(self.collection.features)

    @property
    def requires_fit(self) -> bool:
        return any(feature.requires_fit for feature in self.collection.features)

    @property
    def is_fitted(self) -> bool:
        stateful = [feature for feature in self.collection.features if feature.requires_fit]
        if not stateful:
            return True
        return all(feature.is_fitted for feature in stateful)

    def feature_names(self) -> list[str]:
        return self.collection.names()

    def output_feature_columns(self) -> list[str]:
        return list(self._normalized_output_columns)

    def warmup_period(self) -> int:
        warmups = [feature.warmup_period() for feature in self.collection.features]
        return max(warmups, default=0)

    def manifest(self) -> FeaturePipelineManifest:
        specs = self.collection.specs()
        groups = tuple(str(spec.group or "unknown") for spec in specs)

        return FeaturePipelineManifest(
            pipeline_name=self.pipeline_name,
            feature_names=tuple(self.feature_names()),
            feature_groups=groups,
            output_columns=tuple(self.output_feature_columns()),
            requires_fit=self.requires_fit,
            max_warmup_period=self.warmup_period(),
            metadata={
                "prefix_output_columns": self.prefix_output_columns,
                "include_metadata_columns": self.include_metadata_columns,
                "include_raw_market_columns": self.include_raw_market_columns,
                "strict_output": self.strict_output,
            },
        )

    def fit(self, df: DataFrameLike) -> "FeaturePipeline":
        """
        Fit stateful components on a training dataframe.

        Notes
        -----
        This method should only be called on training data.
        """
        prepared = self._prepare_input(df)
        feature_input = prepared.set_index(COL_TIMESTAMP, drop=True)
        self.collection.fit(feature_input)
        return self

    def transform(self, df: DataFrameLike) -> pd.DataFrame:
        """
        Transform a dataframe into a feature dataframe.
        """
        prepared = self._prepare_input(df)
        metadata = _extract_optional_metadata(prepared)
        market_only = prepared.loc[:, list(CANONICAL_MARKET_COLUMNS)].copy()
        feature_input = market_only.set_index(COL_TIMESTAMP, drop=True)

        raw_features = self.collection.transform(feature_input)
        feature_frame = self._normalize_pipeline_outputs(raw_features)

        out_parts: list[pd.DataFrame] = [
            prepared[[COL_TIMESTAMP]].reset_index(drop=True),
        ]

        if self.include_raw_market_columns:
            out_parts.append(market_only.drop(columns=[COL_TIMESTAMP]).reset_index(drop=True))

        out_parts.append(feature_frame.reset_index(drop=True))

        if self.include_metadata_columns and not metadata.empty:
            out_parts.append(metadata.reset_index(drop=True))

        final = pd.concat(out_parts, axis=1)

        if self.strict_output and not final.columns.is_unique:
            duplicated = final.columns[final.columns.duplicated()].tolist()
            raise FeatureComputationError(
                "FeaturePipeline produced duplicate final columns.",
                duplicate_columns=duplicated,
            )

        return final

    def fit_transform(self, df: DataFrameLike) -> pd.DataFrame:
        """
        Fit on the provided dataframe then transform it.

        Safe for training data only when stateful components are present.
        """
        self.fit(df)
        return self.transform(df)

    def build_feature_frame(
        self,
        df: DataFrameLike,
        *,
        symbol: str | None = None,
        timeframe: str | None = None,
        exchange: str | None = None,
        dataset_name: str | None = None,
        source: str | None = None,
        generated_by: str | None = None,
        feature_set_version: str | None = None,
        metadata: MetadataDict | None = None,
        validate_strict: bool = True,
    ) -> FeatureFrame:
        """
        Transform data then build a validated domain FeatureFrame.
        """
        transformed = self.transform(df)

        specs = self.domain_feature_specs()
        extra_metadata = {
            "pipeline_manifest": self.manifest().to_dict(),
            **dict(metadata or {}),
        }

        return FeatureFrame.from_dataframe(
            data=transformed,
            feature_specs=specs,
            symbol=symbol or self._infer_constant_value(df, COL_SYMBOL, fallback="BTCUSDT"),
            timeframe=timeframe or self._infer_constant_value(df, COL_TIMEFRAME, fallback="1h"),
            exchange=exchange or self._infer_constant_value(df, COL_EXCHANGE, fallback="binance"),
            dataset_name=dataset_name,
            source=source,
            generated_by=generated_by or self.pipeline_name,
            feature_set_version=feature_set_version,
            metadata=extra_metadata,
            validate_strict=validate_strict,
        )

    def build_feature_frame_from_market_data(
        self,
        market_data: MarketDataFrame,
        *,
        generated_by: str | None = None,
        feature_set_version: str | None = None,
        metadata: MetadataDict | None = None,
        validate_strict: bool = True,
        require_exact_timestamp_match: bool = True,
    ) -> FeatureFrame:
        """
        Transform a MarketDataFrame and build a strict aligned FeatureFrame.
        """
        transformed = self.transform(market_data.data)
        specs = self.domain_feature_specs()

        extra_metadata = {
            "pipeline_manifest": self.manifest().to_dict(),
            **dict(metadata or {}),
        }

        return FeatureFrame.from_market_data(
            market_data=market_data,
            data=transformed,
            feature_specs=specs,
            generated_by=generated_by or self.pipeline_name,
            feature_set_version=feature_set_version,
            metadata=extra_metadata,
            validate_strict=validate_strict,
            require_exact_timestamp_match=require_exact_timestamp_match,
        )

    def run(
        self,
        df: DataFrameLike,
        *,
        fit: bool = False,
        build_domain_frame: bool = False,
        metadata: MetadataDict | None = None,
    ) -> FeaturePipelineResult:
        """
        Convenience end-to-end execution wrapper.
        """
        if fit:
            output = self.fit_transform(df)
        else:
            output = self.transform(df)

        specs = self.domain_feature_specs()
        manifest = self.manifest()

        runtime_metadata: MetadataDict = {
            "is_fitted": self.is_fitted,
            "input_rows": int(len(df)),
            "output_rows": int(len(output)),
            "n_feature_columns": len(specs),
            "max_warmup_period": self.warmup_period(),
        }
        if metadata:
            runtime_metadata.update(metadata)

        if build_domain_frame:
            feature_frame = self.build_feature_frame(df, metadata=metadata)
            output = feature_frame.data.copy()

        return FeaturePipelineResult(
            data=output,
            feature_specs=specs,
            manifest=manifest,
            metadata=runtime_metadata,
        )

    def domain_feature_specs(self) -> tuple[DomainFeatureSpec, ...]:
        """
        Convert internal feature builder specs into domain FeatureSpecs.
        """
        domain_specs: list[DomainFeatureSpec] = []

        for feature in self.collection.features:
            spec = feature.get_spec()
            normalized_outputs = self._normalize_columns(list(spec.output_columns))

            if not normalized_outputs:
                raise FeatureComputationError(
                    "Each feature builder in FeaturePipeline must declare output_columns "
                    "to support domain FeatureSpec generation.",
                    feature_name=feature.name,
                )

            group_enum = _infer_domain_feature_group(spec.group)
            lookback = feature.warmup_period() if feature.warmup_period() > 0 else None
            is_normalized = group_enum == FeatureGroup.NORMALIZATION

            for raw_name, normalized_name in zip(spec.output_columns, normalized_outputs):
                domain_specs.append(
                    DomainFeatureSpec(
                        name=normalized_name,
                        group=group_enum,
                        description=spec.description or feature.description,
                        source_columns=tuple(spec.input_columns),
                        lookback=lookback,
                        lag=0,
                        is_normalized=is_normalized,
                        nullable=True,
                        dtype="float64",
                        metadata={
                            "builder_name": feature.name,
                            "builder_group": str(spec.group),
                            "raw_output_name": raw_name,
                            "parameters": dict(spec.parameters),
                            "requires_fit": bool(spec.requires_fit),
                        },
                    )
                )

        names = [spec.name for spec in domain_specs]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise FeatureComputationError(
                "Domain feature specs produced duplicate feature names.",
                duplicate_feature_names=duplicates,
            )

        return tuple(domain_specs)

    def _prepare_input(self, df: DataFrameLike) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame):
            raise ValidationError(
                "FeaturePipeline expects a pandas DataFrame.",
                received_type=type(df).__name__,
            )
        if df.empty:
            raise ValidationError("FeaturePipeline received an empty DataFrame.")

        market = _extract_market_frame(df)

        present_optional = [col for col in OPTIONAL_METADATA_COLUMNS if col in df.columns]
        if present_optional:
            metadata = df.loc[:, [COL_TIMESTAMP, *present_optional]].copy()
            metadata[COL_TIMESTAMP] = pd.to_datetime(metadata[COL_TIMESTAMP], utc=True, errors="coerce")
            metadata = metadata.sort_values(COL_TIMESTAMP, kind="mergesort").reset_index(drop=True)

            if not metadata[COL_TIMESTAMP].equals(market[COL_TIMESTAMP]):
                raise ValidationError(
                    "FeaturePipeline metadata columns are not aligned after timestamp normalization."
                )

            merged = market.merge(metadata, on=COL_TIMESTAMP, how="left", sort=False)
            return merged

        return market

    def _compute_normalized_output_columns(self) -> list[str]:
        columns: list[str] = []
        for feature in self.collection.features:
            columns.extend(self._normalize_columns(feature.get_spec().output_columns))

        if len(set(columns)) != len(columns):
            duplicates = sorted({col for col in columns if columns.count(col) > 1})
            raise ValidationError(
                "FeaturePipeline normalized output columns must be globally unique.",
                duplicate_output_columns=duplicates,
            )
        return columns

    def _normalize_columns(self, columns: Sequence[str]) -> list[str]:
        if not columns:
            return []
        if self.prefix_output_columns:
            return _normalize_feature_columns(columns)
        unique = [str(col).strip() for col in columns]
        if len(set(unique)) != len(unique):
            duplicates = sorted({col for col in unique if unique.count(col) > 1})
            raise ValidationError(
                "FeaturePipeline output columns must be unique.",
                duplicate_columns=duplicates,
            )
        return unique

    def _normalize_pipeline_outputs(self, df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame):
            raise FeatureComputationError("FeaturePipeline expected a DataFrame from FeatureCollection.")

        renamed = df.copy()
        renamed.columns = self._normalize_columns(list(renamed.columns))

        if self.strict_output:
            expected = self.output_feature_columns()
            missing = [col for col in expected if col not in renamed.columns]
            extra = [col for col in renamed.columns if col not in expected]

            if missing:
                raise FeatureComputationError(
                    "FeaturePipeline is missing declared feature outputs.",
                    missing_columns=missing,
                )
            if extra:
                raise FeatureComputationError(
                    "FeaturePipeline produced undeclared extra feature outputs.",
                    extra_columns=extra,
                )

        return renamed

    @staticmethod
    def _infer_constant_value(
        df: DataFrameLike,
        column: str,
        *,
        fallback: str,
    ) -> str:
        if column not in df.columns:
            return fallback

        series = df[column].dropna().astype(str).str.strip()
        if series.empty:
            return fallback

        values = series.unique().tolist()
        if len(values) == 1:
            return values[0]

        return fallback

    def __len__(self) -> int:
        return len(self.collection)

    def __iter__(self) -> Iterable[BaseFeature]:
        return iter(self.collection)

    def __repr__(self) -> str:
        return (
            f"FeaturePipeline(pipeline_name={self.pipeline_name!r}, "
            f"n_features={len(self)}, requires_fit={self.requires_fit})"
        )


def build_default_feature_pipeline(
    *,
    include_returns: bool = True,
    include_momentum: bool = True,
    include_trend: bool = True,
    include_mean_reversion: bool = True,
    include_volatility: bool = True,
    include_volume: bool = True,
    include_microstructure_proxy: bool = True,
    include_regime: bool = True,
    include_normalization: bool = False,
    normalization_columns: Sequence[str] | None = None,
    pipeline_name: str = "default_feature_pipeline",
    prefix_output_columns: bool = True,
    include_metadata_columns: bool = True,
    include_raw_market_columns: bool = False,
    strict_output: bool = True,
) -> FeaturePipeline:
    """
    Build a pragmatic default MVP feature pipeline.

    Notes
    -----
    Trend features are currently composed from concrete trend builders because
    the project does not yet expose a dedicated TrendFeatureBundle in base.py.
    """
    features: list[BaseFeature] = []

    if include_returns:
        features.append(ReturnFeatureBundle())

    if include_momentum:
        features.append(MomentumFeatureBundle())

    if include_trend:
        features.extend(
            [
                MovingAverageTrendFeature(window=24, average_type="sma"),
                MovingAverageTrendFeature(window=48, average_type="ema"),
                DualMovingAverageTrendFeature(short_window=12, long_window=48, average_type="ema"),
                RollingRegressionTrendFeature(window=24),
                EfficiencyRatioTrendFeature(window=24),
                ChannelPositionTrendFeature(window=24),
            ]
        )

    if include_mean_reversion:
        features.append(MeanReversionFeatureBundle())

    if include_volatility:
        features.append(VolatilityFeatureBundle())

    if include_volume:
        features.append(VolumeFeatureBundle())

    if include_microstructure_proxy:
        features.append(MicrostructureProxyFeatureBundle())

    if include_regime:
        features.append(RegimeFeatureBundle())

    if include_normalization:
        if not normalization_columns:
            raise ValidationError(
                "build_default_feature_pipeline requires normalization_columns when "
                "include_normalization=True."
            )
        features.append(
            NormalizationFeatureBundle(
                columns=list(normalization_columns),
            )
        )

    return FeaturePipeline(
        features=features,
        pipeline_name=pipeline_name,
        prefix_output_columns=prefix_output_columns,
        include_metadata_columns=include_metadata_columns,
        include_raw_market_columns=include_raw_market_columns,
        strict_output=strict_output,
    )


def build_feature_pipeline_from_features(
    features: Sequence[BaseFeature],
    *,
    pipeline_name: str = "custom_feature_pipeline",
    prefix_output_columns: bool = True,
    include_metadata_columns: bool = True,
    include_raw_market_columns: bool = False,
    strict_output: bool = True,
) -> FeaturePipeline:
    """
    Small convenience factory for externally assembled feature lists.
    """
    return FeaturePipeline(
        features=features,
        pipeline_name=pipeline_name,
        prefix_output_columns=prefix_output_columns,
        include_metadata_columns=include_metadata_columns,
        include_raw_market_columns=include_raw_market_columns,
        strict_output=strict_output,
    )


__all__ = [
    "CANONICAL_MARKET_COLUMNS",
    "OPTIONAL_METADATA_COLUMNS",
    "FeaturePipelineManifest",
    "FeaturePipelineResult",
    "FeaturePipeline",
    "build_default_feature_pipeline",
    "build_feature_pipeline_from_features",
]