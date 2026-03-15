#!/usr/bin/env python

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import pandas as pd

from btc_quant_institutional.adapters.storage.json_store import JsonStore, JsonStoreConfig
from btc_quant_institutional.adapters.storage.parquet_store import (
    ParquetStore,
    ParquetStoreConfig,
)
from btc_quant_institutional.core.exceptions import PipelineError, ValidationError
from btc_quant_institutional.core.logging import setup_logger
from btc_quant_institutional.core.paths import (
    DATA_ARTIFACTS_DIR,
    DATA_FEATURES_DIR,
    DATA_PROCESSED_DIR,
    ensure_project_directories,
)
from btc_quant_institutional.data.registry import get_dataset_spec
from btc_quant_institutional.pipelines.feature_pipeline import (
    FeatureDatasetPipeline,
    FeaturePipelineConfig,
    build_default_feature_dataset_pipeline,
)

LOGGER = setup_logger(name="btc_quant_institutional.scripts.build_features")

DEFAULT_INPUT_PATH = DATA_PROCESSED_DIR / "btc_1h_ohlcv_processed.parquet"
DEFAULT_OUTPUT_PATH = DATA_FEATURES_DIR / "btc_1h_features.parquet"
DEFAULT_MANIFEST_PATH = DATA_ARTIFACTS_DIR / "btc_1h_features.build_manifest.json"
DEFAULT_INPUT_DATASET_NAME = "btc_1h_ohlcv_processed"
DEFAULT_OUTPUT_DATASET_NAME = "btc_1h_features"


def _parse_csv_list(raw: Optional[str]) -> list[str]:
    """
    Parse a comma-separated CLI string into a cleaned list.
    """
    if raw is None:
        return []

    items = [item.strip() for item in str(raw).split(",")]
    return [item for item in items if item]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_features",
        description="Build the canonical BTC 1H engineered feature dataset.",
    )

    # ------------------------------------------------------------------
    # Source / output
    # ------------------------------------------------------------------
    parser.add_argument(
        "--input-path",
        default=str(DEFAULT_INPUT_PATH),
        help=f"Path to the processed canonical OHLCV parquet input. Default: {DEFAULT_INPUT_PATH}",
    )
    parser.add_argument(
        "--output-path",
        default=str(DEFAULT_OUTPUT_PATH),
        help=f"Path to the feature parquet output. Default: {DEFAULT_OUTPUT_PATH}",
    )
    parser.add_argument(
        "--manifest-path",
        default=str(DEFAULT_MANIFEST_PATH),
        help=f"Path to the JSON build manifest. Default: {DEFAULT_MANIFEST_PATH}",
    )
    parser.add_argument(
        "--input-dataset-name",
        default=DEFAULT_INPUT_DATASET_NAME,
        help=f"Logical source dataset name. Default: {DEFAULT_INPUT_DATASET_NAME}",
    )
    parser.add_argument(
        "--output-dataset-name",
        default=DEFAULT_OUTPUT_DATASET_NAME,
        help=f"Logical output dataset name. Default: {DEFAULT_OUTPUT_DATASET_NAME}",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Do not overwrite existing feature outputs.",
    )

    # ------------------------------------------------------------------
    # Feature family selection
    # ------------------------------------------------------------------
    parser.add_argument(
        "--disable-returns",
        action="store_true",
        help="Disable return features.",
    )
    parser.add_argument(
        "--disable-momentum",
        action="store_true",
        help="Disable momentum features.",
    )
    parser.add_argument(
        "--disable-trend",
        action="store_true",
        help="Disable trend features.",
    )
    parser.add_argument(
        "--disable-mean-reversion",
        action="store_true",
        help="Disable mean-reversion features.",
    )
    parser.add_argument(
        "--disable-volatility",
        action="store_true",
        help="Disable volatility features.",
    )
    parser.add_argument(
        "--disable-volume",
        action="store_true",
        help="Disable volume features.",
    )
    parser.add_argument(
        "--disable-microstructure-proxy",
        action="store_true",
        help="Disable OHLCV microstructure proxy features.",
    )
    parser.add_argument(
        "--disable-regime",
        action="store_true",
        help="Disable observable regime features.",
    )

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------
    parser.add_argument(
        "--include-normalization",
        action="store_true",
        help=(
            "Append normalization transforms. "
            "Careful: some normalization components may require fit()."
        ),
    )
    parser.add_argument(
        "--normalization-columns",
        default=None,
        help=(
            "Comma-separated feature columns to normalize when --include-normalization is used. "
            "Example: feat_ret_1,feat_log_ret_1,feat_rv_24"
        ),
    )
    parser.add_argument(
        "--allow-fit-stateful-on-full-data",
        action="store_true",
        help=(
            "Explicitly allow fitting stateful normalizers on the full dataset. "
            "This is convenient but can create train/test leakage."
        ),
    )

    # ------------------------------------------------------------------
    # Output behavior
    # ------------------------------------------------------------------
    parser.add_argument(
        "--keep-warmup-rows",
        action="store_true",
        help="Keep initial warmup rows instead of dropping them.",
    )
    parser.add_argument(
        "--allow-short-datasets",
        action="store_true",
        help=(
            "If warmup > dataset length, do not fail. "
            "The resulting feature dataset may be empty."
        ),
    )
    parser.add_argument(
        "--exclude-metadata-columns",
        action="store_true",
        help="Do not include symbol/timeframe/exchange columns in the final dataset.",
    )
    parser.add_argument(
        "--include-raw-market-columns",
        action="store_true",
        help="Include raw OHLCV columns alongside feat_* columns in the final dataset.",
    )
    parser.add_argument(
        "--no-prefix-output-columns",
        action="store_true",
        help="Do not enforce canonical feat_* prefixing on output feature columns.",
    )
    parser.add_argument(
        "--no-strict-output",
        action="store_true",
        help="Disable strict output checks for declared/duplicate feature columns.",
    )

    return parser


def _build_pipeline_config(args: argparse.Namespace) -> FeaturePipelineConfig:
    normalization_columns = tuple(_parse_csv_list(args.normalization_columns))

    if args.include_normalization and not normalization_columns:
        raise ValidationError(
            "--include-normalization requires --normalization-columns.",
        )

    return FeaturePipelineConfig(
        pipeline_name="btc_1h_feature_dataset_pipeline",
        include_returns=not args.disable_returns,
        include_momentum=not args.disable_momentum,
        include_trend=not args.disable_trend,
        include_mean_reversion=not args.disable_mean_reversion,
        include_volatility=not args.disable_volatility,
        include_volume=not args.disable_volume,
        include_microstructure_proxy=not args.disable_microstructure_proxy,
        include_regime=not args.disable_regime,
        include_normalization=bool(args.include_normalization),
        normalization_columns=normalization_columns,
        prefix_output_columns=not args.no_prefix_output_columns,
        include_metadata_columns=not args.exclude_metadata_columns,
        include_raw_market_columns=bool(args.include_raw_market_columns),
        strict_output=not args.no_strict_output,
        drop_warmup_rows=not args.keep_warmup_rows,
        strict_warmup_handling=not args.allow_short_datasets,
        build_domain_frame=False,
        validate_domain_frame_strict=True,
    )


def _load_input_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input parquet file does not exist: {path}")

    LOGGER.info("Loading processed dataset from %s", path)
    df = pd.read_parquet(path)

    if not isinstance(df, pd.DataFrame):
        raise ValidationError(
            "Feature input loader did not return a pandas DataFrame.",
            received_type=type(df).__name__,
        )
    if df.empty:
        raise ValidationError("Processed input dataset is empty.")

    return df


def _build_manifest_payload(
    *,
    input_path: Path,
    output_path: Path,
    output_dataset_name: str,
    input_dataset_name: str,
    pipeline: FeatureDatasetPipeline,
    result_rows_before: int,
    result_rows_after: int,
    feature_df: pd.DataFrame,
    parquet_write_report: Mapping[str, Any],
) -> dict[str, Any]:
    feature_columns = [col for col in feature_df.columns if str(col).startswith("feat_")]
    metadata_columns = [col for col in feature_df.columns if col not in feature_columns]

    return {
        "status": "success",
        "input_dataset_name": input_dataset_name,
        "output_dataset_name": output_dataset_name,
        "input_path": str(input_path),
        "output_path": str(output_path),
        "row_count_before_warmup_drop": int(result_rows_before),
        "row_count_after_warmup_drop": int(result_rows_after),
        "column_count": int(feature_df.shape[1]),
        "feature_column_count": int(len(feature_columns)),
        "metadata_column_count": int(len(metadata_columns)),
        "feature_columns": feature_columns,
        "metadata_columns": metadata_columns,
        "pipeline_manifest": pipeline.manifest().to_dict(),
        "pipeline_config": pipeline.config.to_dict(),
        "warmup_period": int(pipeline.warmup_period()),
        "requires_fit": bool(pipeline.requires_fit),
        "is_fitted": bool(pipeline.is_fitted),
        "parquet_write_report": dict(parquet_write_report),
    }


def _print_summary(summary: Mapping[str, Any]) -> None:
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        ensure_project_directories()

        input_path = Path(args.input_path)
        output_path = Path(args.output_path)
        manifest_path = Path(args.manifest_path)

        pipeline_config = _build_pipeline_config(args)
        pipeline = build_default_feature_dataset_pipeline(config=pipeline_config)

        input_df = _load_input_frame(input_path)
        rows_before = int(len(input_df))

        if pipeline.requires_fit and not args.allow_fit_stateful_on_full_data:
            raise PipelineError(
                "This feature pipeline contains stateful components requiring fit(). "
                "Refusing to fit on the full dataset by default because this can cause "
                "train/test leakage. Re-run with --allow-fit-stateful-on-full-data only "
                "for exploratory workflows."
            )

        LOGGER.info("Starting feature build from %s", input_path)

        feature_df = (
            pipeline.fit_transform(input_df)
            if pipeline.requires_fit
            else pipeline.transform(input_df)
        )

        rows_after = int(len(feature_df))
        output_spec = get_dataset_spec(args.output_dataset_name)

        parquet_store = ParquetStore(
            config=ParquetStoreConfig(
                compression="snappy",
                engine=None,
                index=False,
                write_metadata_sidecar=True,
                validate_before_write=True,
                read_validate=False,
            )
        )

        json_store = JsonStore(
            config=JsonStoreConfig(
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
            )
        )

        extra_metadata = {
            "pipeline_manifest": pipeline.manifest().to_dict(),
            "pipeline_config": pipeline.config.to_dict(),
            "input_dataset_name": args.input_dataset_name,
            "output_dataset_name": args.output_dataset_name,
            "warmup_period": pipeline.warmup_period(),
            "requires_fit": pipeline.requires_fit,
            "is_fitted": pipeline.is_fitted,
        }

        write_result = parquet_store.write(
            data=feature_df,
            path=output_path,
            dataset_spec=output_spec,
            overwrite=not args.no_overwrite,
            metadata=extra_metadata,
        )

        manifest_payload = _build_manifest_payload(
            input_path=input_path,
            output_path=output_path,
            output_dataset_name=args.output_dataset_name,
            input_dataset_name=args.input_dataset_name,
            pipeline=pipeline,
            result_rows_before=rows_before,
            result_rows_after=rows_after,
            feature_df=feature_df,
            parquet_write_report=write_result.to_dict(),
        )

        json_store.write(
            payload=manifest_payload,
            path=manifest_path,
            overwrite=not args.no_overwrite,
        )

        summary = {
            "status": "success",
            "input_dataset_name": args.input_dataset_name,
            "output_dataset_name": args.output_dataset_name,
            "row_count_before_warmup_drop": rows_before,
            "row_count_after_warmup_drop": rows_after,
            "column_count": int(feature_df.shape[1]),
            "feature_column_count": int(
                len([col for col in feature_df.columns if str(col).startswith("feat_")])
            ),
            "warmup_period": int(pipeline.warmup_period()),
            "requires_fit": bool(pipeline.requires_fit),
            "is_fitted": bool(pipeline.is_fitted),
            "output_path": str(output_path),
            "manifest_path": str(manifest_path),
            "parquet_write_report": write_result.to_dict(),
        }

        _print_summary(summary)
        return 0

    except KeyboardInterrupt:
        LOGGER.error("Feature build interrupted by user.")
        return 130

    except Exception as exc:
        LOGGER.exception("Feature build failed: %s", exc)
        error_payload = {
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
        }
        _print_summary(error_payload)
        return 1


if __name__ == "__main__":
    sys.exit(main())