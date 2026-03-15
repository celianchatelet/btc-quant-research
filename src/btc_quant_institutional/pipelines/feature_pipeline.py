
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import pandas as pd

from btc_quant_institutional.core.constants import (
    COL_EXCHANGE,
    COL_SYMBOL,
    COL_TIMEFRAME,
    COL_TIMESTAMP,
)
from btc_quant_institutional.core.exceptions import PipelineError, ValidationError
from btc_quant_institutional.core.types import DataFrameLike, MetadataDict
from btc_quant_institutional.data.features.base import BaseFeature
from btc_quant_institutional.data.features.feature_pipeline import (
    CANONICAL_MARKET_COLUMNS,
    FeaturePipeline as LowLevelFeaturePipeline,
    FeaturePipelineManifest,
    FeaturePipelineResult,
    build_default_feature_pipeline,
    build_feature_pipeline_from_features,
)
from btc_quant_institutional.domain.features import FeatureFrame
from btc_quant_institutional.domain.market_data import MarketDataFrame


def _ensure_dataframe(df: DataFrameLike, *, context: str) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise ValidationError(
            f"{context} expects a pandas DataFrame.",
            received_type=type(df).__name__,
        )
    if df.empty:
        raise ValidationError(f"{context} received an empty DataFrame.")
    return df.copy()


def _infer_constant_value(
    df: pd.DataFrame,
    column: str,
    *,
    fallback: str,
) -> str:
    if column not in df.columns:
        return fallback

    values = df[column].dropna().astype(str).str.strip()
    if values.empty:
        return fallback

    uniques = values.unique().tolist()
    return uniques[0] if len(uniques) == 1 else fallback


def _drop_warmup_rows(
    df: pd.DataFrame,
    *,
    warmup_period: int,
    strict: bool,
) -> pd.DataFrame:
    if warmup_period <= 0:
        return df

    if len(df) <= warmup_period:
        if strict:
            raise PipelineError(
                "Cannot drop warmup rows: dataset is shorter than or equal to the "
                "required feature warmup period.",
                dataset_rows=int(len(df)),
                warmup_period=int(warmup_period),
            )
        return df.iloc[0:0].copy()

    return df.iloc[warmup_period:].reset_index(drop=True)


@dataclass(frozen=True)
class FeaturePipelineConfig:
    """
    High-level configuration for feature dataset production.
    """

    pipeline_name: str = "feature_dataset_pipeline"
    include_returns: bool = True
    include_momentum: bool = True
    include_trend: bool = True
    include_mean_reversion: bool = True
    include_volatility: bool = True
    include_volume: bool = True
    include_microstructure_proxy: bool = True
    include_regime: bool = True
    include_normalization: bool = False
    normalization_columns: tuple[str, ...] = field(default_factory=tuple)

    prefix_output_columns: bool = True
    include_metadata_columns: bool = True
    include_raw_market_columns: bool = False
    strict_output: bool = True

    drop_warmup_rows: bool = True
    strict_warmup_handling: bool = True

    build_domain_frame: bool = False
    validate_domain_frame_strict: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "pipeline_name": self.pipeline_name,
            "include_returns": self.include_returns,
            "include_momentum": self.include_momentum,
            "include_trend": self.include_trend,
            "include_mean_reversion": self.include_mean_reversion,
            "include_volatility": self.include_volatility,
            "include_volume": self.include_volume,
            "include_microstructure_proxy": self.include_microstructure_proxy,
            "include_regime": self.include_regime,
            "include_normalization": self.include_normalization,
            "normalization_columns": list(self.normalization_columns),
            "prefix_output_columns": self.prefix_output_columns,
            "include_metadata_columns": self.include_metadata_columns,
            "include_raw_market_columns": self.include_raw_market_columns,
            "strict_output": self.strict_output,
            "drop_warmup_rows": self.drop_warmup_rows,
            "strict_warmup_handling": self.strict_warmup_handling,
            "build_domain_frame": self.build_domain_frame,
            "validate_domain_frame_strict": self.validate_domain_frame_strict,
        }


@dataclass(frozen=True)
class FeatureDatasetBuildResult:
    """
    Final application-layer result for feature dataset generation.
    """

    data: pd.DataFrame
    manifest: FeaturePipelineManifest
    warmup_period: int
    rows_before_warmup_drop: int
    rows_after_warmup_drop: int
    n_feature_columns: int
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows_before_warmup_drop": self.rows_before_warmup_drop,
            "rows_after_warmup_drop": self.rows_after_warmup_drop,
            "warmup_period": self.warmup_period,
            "n_feature_columns": self.n_feature_columns,
            "columns": list(self.data.columns),
            "manifest": self.manifest.to_dict(),
            "metadata": dict(self.metadata),
        }


class FeatureDatasetPipeline:
    """
    Application-layer feature dataset pipeline.

    This class wraps the lower-level feature pipeline and adds:
    - warmup row handling
    - domain-frame optional construction
    - reproducible run metadata
    - convenience factories for default vs custom feature stacks
    """

    def __init__(
        self,
        feature_pipeline: LowLevelFeaturePipeline,
        *,
        config: FeaturePipelineConfig | None = None,
    ) -> None:
        self.feature_pipeline = feature_pipeline
        self.config = config or FeaturePipelineConfig(
            pipeline_name=feature_pipeline.pipeline_name
        )

    @classmethod
    def from_default_config(
        cls,
        config: FeaturePipelineConfig | None = None,
    ) -> "FeatureDatasetPipeline":
        cfg = config or FeaturePipelineConfig()

        feature_pipeline = build_default_feature_pipeline(
            include_returns=cfg.include_returns,
            include_momentum=cfg.include_momentum,
            include_trend=cfg.include_trend,
            include_mean_reversion=cfg.include_mean_reversion,
            include_volatility=cfg.include_volatility,
            include_volume=cfg.include_volume,
            include_microstructure_proxy=cfg.include_microstructure_proxy,
            include_regime=cfg.include_regime,
            include_normalization=cfg.include_normalization,
            normalization_columns=cfg.normalization_columns or None,
            pipeline_name=cfg.pipeline_name,
            prefix_output_columns=cfg.prefix_output_columns,
            include_metadata_columns=cfg.include_metadata_columns,
            include_raw_market_columns=cfg.include_raw_market_columns,
            strict_output=cfg.strict_output,
        )
        return cls(feature_pipeline=feature_pipeline, config=cfg)

    @classmethod
    def from_features(
        cls,
        features: Sequence[BaseFeature],
        *,
        config: FeaturePipelineConfig | None = None,
        pipeline_name: str = "custom_feature_dataset_pipeline",
    ) -> "FeatureDatasetPipeline":
        cfg = config or FeaturePipelineConfig(pipeline_name=pipeline_name)

        feature_pipeline = build_feature_pipeline_from_features(
            features=features,
            pipeline_name=cfg.pipeline_name,
            prefix_output_columns=cfg.prefix_output_columns,
            include_metadata_columns=cfg.include_metadata_columns,
            include_raw_market_columns=cfg.include_raw_market_columns,
            strict_output=cfg.strict_output,
        )
        return cls(feature_pipeline=feature_pipeline, config=cfg)

    @property
    def requires_fit(self) -> bool:
        return self.feature_pipeline.requires_fit

    @property
    def is_fitted(self) -> bool:
        return self.feature_pipeline.is_fitted

    def manifest(self) -> FeaturePipelineManifest:
        return self.feature_pipeline.manifest()

    def warmup_period(self) -> int:
        return self.feature_pipeline.warmup_period()

    def fit(self, df: DataFrameLike) -> "FeatureDatasetPipeline":
        prepared = _ensure_dataframe(df, context=self.__class__.__name__)
        self.feature_pipeline.fit(prepared)
        return self

    def transform(
        self,
        df: DataFrameLike,
        *,
        drop_warmup_rows: bool | None = None,
        strict_warmup_handling: bool | None = None,
    ) -> pd.DataFrame:
        prepared = _ensure_dataframe(df, context=self.__class__.__name__)
        transformed = self.feature_pipeline.transform(prepared)

        use_drop = self.config.drop_warmup_rows if drop_warmup_rows is None else bool(drop_warmup_rows)
        use_strict = (
            self.config.strict_warmup_handling
            if strict_warmup_handling is None
            else bool(strict_warmup_handling)
        )

        if use_drop:
            transformed = _drop_warmup_rows(
                transformed,
                warmup_period=self.warmup_period(),
                strict=use_strict,
            )

        return transformed

    def fit_transform(
        self,
        df: DataFrameLike,
        *,
        drop_warmup_rows: bool | None = None,
        strict_warmup_handling: bool | None = None,
    ) -> pd.DataFrame:
        prepared = _ensure_dataframe(df, context=self.__class__.__name__)
        transformed = self.feature_pipeline.fit_transform(prepared)

        use_drop = self.config.drop_warmup_rows if drop_warmup_rows is None else bool(drop_warmup_rows)
        use_strict = (
            self.config.strict_warmup_handling
            if strict_warmup_handling is None
            else bool(strict_warmup_handling)
        )

        if use_drop:
            transformed = _drop_warmup_rows(
                transformed,
                warmup_period=self.warmup_period(),
                strict=use_strict,
            )

        return transformed

    def build_feature_frame(
        self,
        df: DataFrameLike,
        *,
        fit: bool = False,
        drop_warmup_rows: bool | None = None,
        strict_warmup_handling: bool | None = None,
        symbol: str | None = None,
        timeframe: str | None = None,
        exchange: str | None = None,
        dataset_name: str | None = None,
        source: str | None = None,
        generated_by: str | None = None,
        feature_set_version: str | None = None,
        metadata: MetadataDict | None = None,
        validate_strict: bool | None = None,
    ) -> FeatureFrame:
        prepared = _ensure_dataframe(df, context=self.__class__.__name__)

        use_validate = (
            self.config.validate_domain_frame_strict
            if validate_strict is None
            else bool(validate_strict)
        )
        use_drop = self.config.drop_warmup_rows if drop_warmup_rows is None else bool(drop_warmup_rows)
        use_strict = (
            self.config.strict_warmup_handling
            if strict_warmup_handling is None
            else bool(strict_warmup_handling)
        )

        if fit:
            transformed = self.feature_pipeline.fit_transform(prepared)
        else:
            transformed = self.feature_pipeline.transform(prepared)

        if use_drop:
            transformed = _drop_warmup_rows(
                transformed,
                warmup_period=self.warmup_period(),
                strict=use_strict,
            )

        specs = self.feature_pipeline.domain_feature_specs()

        extra_metadata = {
            "pipeline_config": self.config.to_dict(),
            "pipeline_manifest": self.manifest().to_dict(),
            **dict(metadata or {}),
        }

        return FeatureFrame.from_dataframe(
            data=transformed,
            feature_specs=specs,
            symbol=symbol or _infer_constant_value(prepared, COL_SYMBOL, fallback="BTCUSDT"),
            timeframe=timeframe or _infer_constant_value(prepared, COL_TIMEFRAME, fallback="1h"),
            exchange=exchange or _infer_constant_value(prepared, COL_EXCHANGE, fallback="binance"),
            dataset_name=dataset_name,
            source=source,
            generated_by=generated_by or self.config.pipeline_name,
            feature_set_version=feature_set_version,
            metadata=extra_metadata,
            validate_strict=use_validate,
        )

    def build_feature_frame_from_market_data(
        self,
        market_data: MarketDataFrame,
        *,
        fit: bool = False,
        drop_warmup_rows: bool | None = None,
        strict_warmup_handling: bool | None = None,
        generated_by: str | None = None,
        feature_set_version: str | None = None,
        metadata: MetadataDict | None = None,
        validate_strict: bool | None = None,
        require_exact_timestamp_match: bool = False,
    ) -> FeatureFrame:
        if fit:
            transformed = self.fit_transform(
                market_data.data,
                drop_warmup_rows=drop_warmup_rows,
                strict_warmup_handling=strict_warmup_handling,
            )
        else:
            transformed = self.transform(
                market_data.data,
                drop_warmup_rows=drop_warmup_rows,
                strict_warmup_handling=strict_warmup_handling,
            )

        specs = self.feature_pipeline.domain_feature_specs()
        use_validate = (
            self.config.validate_domain_frame_strict
            if validate_strict is None
            else bool(validate_strict)
        )

        extra_metadata = {
            "pipeline_config": self.config.to_dict(),
            "pipeline_manifest": self.manifest().to_dict(),
            **dict(metadata or {}),
        }

        return FeatureFrame.from_market_data(
            market_data=market_data,
            data=transformed,
            feature_specs=specs,
            generated_by=generated_by or self.config.pipeline_name,
            feature_set_version=feature_set_version,
            metadata=extra_metadata,
            validate_strict=use_validate,
            require_exact_timestamp_match=require_exact_timestamp_match,
        )

    def run(
        self,
        df: DataFrameLike,
        *,
        fit: bool = False,
        build_domain_frame: bool | None = None,
        metadata: MetadataDict | None = None,
    ) -> FeatureDatasetBuildResult | FeatureFrame:
        prepared = _ensure_dataframe(df, context=self.__class__.__name__)

        build_domain = self.config.build_domain_frame if build_domain_frame is None else bool(build_domain_frame)

        rows_before = int(len(prepared))

        if build_domain:
            return self.build_feature_frame(
                prepared,
                fit=fit,
                metadata=metadata,
            )

        transformed = self.fit_transform(prepared) if fit else self.transform(prepared)

        manifest = self.manifest()
        rows_after = int(len(transformed))

        result_metadata: MetadataDict = {
            "pipeline_config": self.config.to_dict(),
            "requires_fit": self.requires_fit,
            "is_fitted": self.is_fitted,
            "input_rows": rows_before,
            "output_rows": rows_after,
            **dict(metadata or {}),
        }

        return FeatureDatasetBuildResult(
            data=transformed,
            manifest=manifest,
            warmup_period=self.warmup_period(),
            rows_before_warmup_drop=rows_before,
            rows_after_warmup_drop=rows_after,
            n_feature_columns=len(self.feature_pipeline.output_feature_columns()),
            metadata=result_metadata,
        )

    def validate_input_schema(self, df: DataFrameLike) -> None:
        prepared = _ensure_dataframe(df, context=self.__class__.__name__)
        missing = [col for col in CANONICAL_MARKET_COLUMNS if col not in prepared.columns]
        if missing:
            raise ValidationError(
                "FeatureDatasetPipeline input is missing canonical market columns.",
                missing_columns=missing,
                required_columns=list(CANONICAL_MARKET_COLUMNS),
                available_columns=list(prepared.columns),
            )

        timestamp = pd.to_datetime(prepared[COL_TIMESTAMP], utc=True, errors="coerce")
        if timestamp.isna().any():
            raise ValidationError(
                "FeatureDatasetPipeline input contains invalid timestamps.",
                invalid_timestamp_count=int(timestamp.isna().sum()),
            )

    def describe(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "manifest": self.manifest().to_dict(),
            "requires_fit": self.requires_fit,
            "is_fitted": self.is_fitted,
            "warmup_period": self.warmup_period(),
        }

    def __repr__(self) -> str:
        return (
            f"FeatureDatasetPipeline(pipeline_name={self.config.pipeline_name!r}, "
            f"requires_fit={self.requires_fit}, warmup_period={self.warmup_period()})"
        )


def build_default_feature_dataset_pipeline(
    *,
    config: FeaturePipelineConfig | None = None,
) -> FeatureDatasetPipeline:
    """
    Factory for the default feature dataset pipeline.
    """
    return FeatureDatasetPipeline.from_default_config(config=config)


def build_custom_feature_dataset_pipeline(
    features: Sequence[BaseFeature],
    *,
    config: FeaturePipelineConfig | None = None,
    pipeline_name: str = "custom_feature_dataset_pipeline",
) -> FeatureDatasetPipeline:
    """
    Factory for a custom feature dataset pipeline assembled from explicit features.
    """
    return FeatureDatasetPipeline.from_features(
        features=features,
        config=config,
        pipeline_name=pipeline_name,
    )


__all__ = [
    "FeaturePipelineConfig",
    "FeatureDatasetBuildResult",
    "FeatureDatasetPipeline",
    "build_default_feature_dataset_pipeline",
    "build_custom_feature_dataset_pipeline",
]