#!/usr/bin/env python

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional

from btc_quant_institutional.core.logging import setup_logger
from btc_quant_institutional.core.paths import ensure_project_directories
from btc_quant_institutional.data.cleaning.candles import CandleCleaningConfig
from btc_quant_institutional.data.cleaning.duplicates import DuplicateCleaningConfig
from btc_quant_institutional.data.cleaning.missing_data import MissingDataCleaningConfig
from btc_quant_institutional.data.cleaning.outliers import OutlierCleaningConfig, RollingOutlierSpec
from btc_quant_institutional.data.cleaning.timestamp import TimestampCleaningConfig
from btc_quant_institutional.pipelines.dataset_pipeline import (
    DEFAULT_INPUT_DATASET_NAME,
    DEFAULT_INTERIM_DATASET_NAME,
    DEFAULT_OUTPUT_DATASET_NAME,
    DatasetBuildPipeline,
    DatasetPipelineConfig,
)

LOGGER = setup_logger(name="btc_quant_institutional.scripts.build_dataset")


def _parse_column_aliases(raw: Optional[str]) -> Optional[dict[str, str]]:
    """
    Parse column aliases from either:
    - JSON string: '{"Date":"timestamp","Open":"open"}'
    - comma form:  'Date=timestamp,Open=open,High=high'
    """
    if raw is None:
        return None

    value = raw.strip()
    if not value:
        return None

    if value.startswith("{"):
        parsed = json.loads(value)
        if not isinstance(parsed, dict):
            raise ValueError("column-aliases JSON must decode to an object/dict.")
        return {str(k): str(v) for k, v in parsed.items()}

    aliases: dict[str, str] = {}
    for part in value.split(","):
        item = part.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                "Invalid --column-aliases format. Use JSON or comma-separated source=target pairs."
            )
        source, target = item.split("=", 1)
        source = source.strip()
        target = target.strip()
        if not source or not target:
            raise ValueError(
                "Invalid --column-aliases entry. Source and target must both be non-empty."
            )
        aliases[source] = target

    return aliases or None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_dataset",
        description="Build the canonical BTC dataset from a raw CSV or Parquet source.",
    )

    # ------------------------------------------------------------------
    # Source / registry / outputs
    # ------------------------------------------------------------------
    parser.add_argument(
        "--source",
        required=True,
        help="Path to the raw source file (CSV or Parquet).",
    )
    parser.add_argument(
        "--source-format",
        choices=["csv", "parquet"],
        default=None,
        help="Optional explicit source format. Otherwise inferred from extension.",
    )
    parser.add_argument(
        "--input-dataset-name",
        default=DEFAULT_INPUT_DATASET_NAME,
        help=f"Registry dataset name used for source loading. Default: {DEFAULT_INPUT_DATASET_NAME}",
    )
    parser.add_argument(
        "--output-dataset-name",
        default=DEFAULT_OUTPUT_DATASET_NAME,
        help=f"Registry dataset name for final output. Default: {DEFAULT_OUTPUT_DATASET_NAME}",
    )
    parser.add_argument(
        "--interim-dataset-name",
        default=DEFAULT_INTERIM_DATASET_NAME,
        help=f"Registry dataset name for interim output. Default: {DEFAULT_INTERIM_DATASET_NAME}",
    )
    parser.add_argument(
        "--output-path",
        default=None,
        help="Optional custom output parquet path.",
    )
    parser.add_argument(
        "--interim-output-path",
        default=None,
        help="Optional custom interim parquet path.",
    )
    parser.add_argument(
        "--manifest-path",
        default=None,
        help="Optional custom JSON manifest path.",
    )
    parser.add_argument(
        "--write-interim",
        action="store_true",
        help="Persist an interim normalized parquet dataset before outlier handling.",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Do not overwrite existing outputs.",
    )
    parser.add_argument(
        "--no-validate-final",
        action="store_true",
        help="Skip final schema validation against the target dataset spec.",
    )
    parser.add_argument(
        "--loader-validate",
        action="store_true",
        help="Validate source at load time. Usually disabled for raw vendor files.",
    )

    # ------------------------------------------------------------------
    # Metadata overrides
    # ------------------------------------------------------------------
    parser.add_argument("--symbol", default=None, help="Optional symbol metadata override.")
    parser.add_argument("--timeframe", default=None, help="Optional timeframe metadata override.")
    parser.add_argument("--exchange", default=None, help="Optional exchange metadata override.")
    parser.add_argument(
        "--column-aliases",
        default=None,
        help=(
            "Optional source-column alias mapping. "
            "Accepted formats: JSON object or comma-separated source=target pairs."
        ),
    )

    # ------------------------------------------------------------------
    # Candle cleaning
    # ------------------------------------------------------------------
    parser.add_argument(
        "--candle-invalid-price-policy",
        choices=["raise", "drop"],
        default="raise",
        help="Policy for invalid OHLC prices.",
    )
    parser.add_argument(
        "--candle-inconsistent-policy",
        choices=["raise", "drop", "repair"],
        default="raise",
        help="Policy for inconsistent candle high/low relationships.",
    )
    parser.add_argument(
        "--negative-volume-policy",
        choices=["raise", "drop", "clip_zero"],
        default="raise",
        help="Policy for negative volume.",
    )
    parser.add_argument(
        "--drop-zero-volume",
        action="store_true",
        help="Drop rows with exactly zero volume.",
    )
    parser.add_argument(
        "--allow-non-positive-prices",
        action="store_true",
        help="Disable strict positive-price requirement. Not recommended for BTC OHLCV.",
    )

    # ------------------------------------------------------------------
    # Timestamp cleaning
    # ------------------------------------------------------------------
    parser.add_argument(
        "--timestamp-parse-policy",
        choices=["raise", "drop_rows"],
        default="raise",
        help="Policy for unparseable timestamps.",
    )
    parser.add_argument(
        "--timestamp-order-policy",
        choices=["raise", "sort", "ignore"],
        default="sort",
        help="Policy when timestamps are not in ascending order.",
    )
    parser.add_argument(
        "--timestamp-uniqueness-policy",
        choices=["raise", "ignore"],
        default="ignore",
        help="Policy for duplicate timestamps.",
    )
    parser.add_argument(
        "--timestamp-frequency-policy",
        choices=["raise", "ignore"],
        default="ignore",
        help="Policy when expected frequency is violated.",
    )
    parser.add_argument(
        "--expected-frequency",
        default="1h",
        help="Expected dataset frequency, e.g. 1h, 4h, 1D.",
    )
    parser.add_argument(
        "--do-not-convert-to-utc-naive",
        action="store_true",
        help="Keep parsed timestamps timezone-aware if possible.",
    )
    parser.add_argument(
        "--do-not-assume-utc-for-naive",
        action="store_true",
        help="Do not assume naive timestamps should be treated as UTC.",
    )

    # ------------------------------------------------------------------
    # Missing-data cleaning
    # ------------------------------------------------------------------
    parser.add_argument(
        "--missing-timestamp-policy",
        choices=["raise", "drop_rows"],
        default="raise",
        help="Policy for missing timestamps.",
    )
    parser.add_argument(
        "--missing-price-policy",
        choices=["raise", "drop_rows", "forward_fill"],
        default="raise",
        help="Policy for missing OHLC values.",
    )
    parser.add_argument(
        "--missing-volume-policy",
        choices=["raise", "drop_rows", "forward_fill", "fill_zero"],
        default="raise",
        help="Policy for missing volume values.",
    )
    parser.add_argument(
        "--missing-extra-policy",
        choices=["ignore", "raise", "drop_rows", "forward_fill"],
        default="ignore",
        help="Policy for missing values in extra columns.",
    )
    parser.add_argument(
        "--forward-fill-limit",
        type=int,
        default=None,
        help="Optional max number of consecutive forward-filled values.",
    )

    # ------------------------------------------------------------------
    # Duplicate cleaning
    # ------------------------------------------------------------------
    parser.add_argument(
        "--exact-duplicate-policy",
        choices=["ignore", "raise", "drop_exact"],
        default="drop_exact",
        help="Policy for fully identical rows.",
    )
    parser.add_argument(
        "--key-duplicate-policy",
        choices=["raise", "keep_first", "keep_last", "drop_all"],
        default="keep_first",
        help="Policy for duplicate business keys.",
    )

    # ------------------------------------------------------------------
    # Outlier cleaning
    # ------------------------------------------------------------------
    parser.add_argument(
        "--disable-return-outliers",
        action="store_true",
        help="Disable return outlier detection.",
    )
    parser.add_argument(
        "--disable-volume-outliers",
        action="store_true",
        help="Disable volume outlier detection.",
    )
    parser.add_argument(
        "--return-outlier-method",
        choices=["zscore", "mad"],
        default="mad",
        help="Method for return outlier detection.",
    )
    parser.add_argument(
        "--return-outlier-policy",
        choices=["ignore", "flag", "clip", "drop_rows", "raise"],
        default="flag",
        help="Policy for return outliers.",
    )
    parser.add_argument(
        "--return-outlier-window",
        type=int,
        default=48,
        help="Backward-looking window for return outliers.",
    )
    parser.add_argument(
        "--return-outlier-min-periods",
        type=int,
        default=24,
        help="Min periods for return outlier rolling stats.",
    )
    parser.add_argument(
        "--return-outlier-threshold",
        type=float,
        default=8.0,
        help="Threshold for return outlier detection.",
    )
    parser.add_argument(
        "--volume-outlier-method",
        choices=["zscore", "mad"],
        default="mad",
        help="Method for volume outlier detection.",
    )
    parser.add_argument(
        "--volume-outlier-policy",
        choices=["ignore", "flag", "clip", "drop_rows", "raise"],
        default="flag",
        help="Policy for volume outliers.",
    )
    parser.add_argument(
        "--volume-outlier-window",
        type=int,
        default=72,
        help="Backward-looking window for volume outliers.",
    )
    parser.add_argument(
        "--volume-outlier-min-periods",
        type=int,
        default=24,
        help="Min periods for volume outlier rolling stats.",
    )
    parser.add_argument(
        "--volume-outlier-threshold",
        type=float,
        default=10.0,
        help="Threshold for volume outlier detection.",
    )
    parser.add_argument(
        "--no-outlier-flags",
        action="store_true",
        help="Do not append boolean outlier flag columns.",
    )

    return parser


def _build_pipeline_config(args: argparse.Namespace) -> DatasetPipelineConfig:
    column_aliases = _parse_column_aliases(args.column_aliases)

    candle_cleaning_config = CandleCleaningConfig(
        column_aliases=column_aliases,
        require_positive_prices=not args.allow_non_positive_prices,
        invalid_price_policy=args.candle_invalid_price_policy,
        inconsistent_candle_policy=args.candle_inconsistent_policy,
        negative_volume_policy=args.negative_volume_policy,
        drop_zero_volume=bool(args.drop_zero_volume),
    )

    timestamp_cleaning_config = TimestampCleaningConfig(
        parse_policy=args.timestamp_parse_policy,
        order_policy=args.timestamp_order_policy,
        uniqueness_policy=args.timestamp_uniqueness_policy,
        frequency_policy=args.timestamp_frequency_policy,
        expected_frequency=args.expected_frequency,
        assume_utc_for_naive=not args.do_not_assume_utc_for_naive,
        convert_to_utc_naive=not args.do_not_convert_to_utc_naive,
    )

    missing_data_cleaning_config = MissingDataCleaningConfig(
        timestamp_policy=args.missing_timestamp_policy,
        price_policy=args.missing_price_policy,
        volume_policy=args.missing_volume_policy,
        extra_columns_policy=args.missing_extra_policy,
        forward_fill_limit=args.forward_fill_limit,
    )

    duplicate_cleaning_config = DuplicateCleaningConfig(
        exact_duplicate_policy=args.exact_duplicate_policy,
        key_duplicate_policy=args.key_duplicate_policy,
    )

    outlier_cleaning_config = OutlierCleaningConfig(
        return_spec=RollingOutlierSpec(
            enabled=not args.disable_return_outliers,
            method=args.return_outlier_method,
            policy=args.return_outlier_policy,
            window=args.return_outlier_window,
            min_periods=args.return_outlier_min_periods,
            threshold=args.return_outlier_threshold,
        ),
        volume_spec=RollingOutlierSpec(
            enabled=not args.disable_volume_outliers,
            method=args.volume_outlier_method,
            policy=args.volume_outlier_policy,
            window=args.volume_outlier_window,
            min_periods=args.volume_outlier_min_periods,
            threshold=args.volume_outlier_threshold,
        ),
        add_flag_columns=not args.no_outlier_flags,
    )

    return DatasetPipelineConfig(
        source_path=Path(args.source),
        input_dataset_name=args.input_dataset_name,
        output_dataset_name=args.output_dataset_name,
        interim_dataset_name=args.interim_dataset_name,
        source_format=args.source_format,
        symbol=args.symbol,
        timeframe=args.timeframe,
        exchange=args.exchange,
        column_aliases=column_aliases,
        loader_validate=bool(args.loader_validate),
        write_interim_dataset=bool(args.write_interim),
        interim_output_path=Path(args.interim_output_path) if args.interim_output_path else None,
        output_path=Path(args.output_path) if args.output_path else None,
        manifest_path=Path(args.manifest_path) if args.manifest_path else None,
        overwrite=not args.no_overwrite,
        validate_final=not args.no_validate_final,
        candle_cleaning_config=candle_cleaning_config,
        timestamp_cleaning_config=timestamp_cleaning_config,
        missing_data_cleaning_config=missing_data_cleaning_config,
        duplicate_cleaning_config=duplicate_cleaning_config,
        outlier_cleaning_config=outlier_cleaning_config,
    )


def _print_summary(summary: Mapping[str, Any]) -> None:
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        ensure_project_directories()

        pipeline_config = _build_pipeline_config(args)
        pipeline = DatasetBuildPipeline()

        LOGGER.info("Starting dataset build from source: %s", args.source)
        result = pipeline.run(pipeline_config)

        summary = {
            "status": "success",
            "input_dataset_name": result.input_dataset_name,
            "output_dataset_name": result.output_dataset_name,
            "row_count": result.row_count,
            "column_count": result.column_count,
            "artifacts": result.artifacts.to_dict(),
            "cleaning_reports": result.cleaning_reports,
        }

        if result.validation_report is not None:
            summary["validation_report"] = result.validation_report

        if result.final_write_report is not None:
            summary["final_write_report"] = result.final_write_report

        _print_summary(summary)
        return 0

    except KeyboardInterrupt:
        LOGGER.error("Dataset build interrupted by user.")
        return 130

    except Exception as exc:
        LOGGER.exception("Dataset build failed: %s", exc)
        error_payload = {
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
        }
        _print_summary(error_payload)
        return 1


if __name__ == "__main__":
    sys.exit(main())