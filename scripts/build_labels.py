#!/usr/bin/env python

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional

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
    DATA_LABELS_DIR,
    DATA_PROCESSED_DIR,
    ensure_project_directories,
)
from btc_quant_institutional.data.registry import get_dataset_spec
from btc_quant_institutional.pipelines.label_pipeline import (
    LABEL_PIPELINE_TASKS,
    LabelPipelineConfig,
    run_label_pipeline,
)

LOGGER = setup_logger(name="btc_quant_institutional.scripts.build_labels")

DEFAULT_INPUT_PATH = DATA_PROCESSED_DIR / "btc_1h_ohlcv_processed.parquet"
DEFAULT_OUTPUT_PATH = DATA_LABELS_DIR / "btc_1h_labels.parquet"
DEFAULT_MANIFEST_PATH = DATA_ARTIFACTS_DIR / "btc_1h_labels.build_manifest.json"
DEFAULT_INPUT_DATASET_NAME = "btc_1h_ohlcv_processed"
DEFAULT_OUTPUT_DATASET_NAME = "btc_1h_labels"
DEFAULT_TASK = "forward_returns"


# ============================================================================
# PARSING HELPERS
# ============================================================================


def _parse_csv_list(raw: Optional[str]) -> list[str]:
    """
    Parse a comma-separated CLI string into a cleaned list.
    """
    if raw is None:
        return []

    items = [item.strip() for item in str(raw).split(",")]
    return [item for item in items if item]


def _parse_key_value_json(raw: Optional[str], *, argument_name: str) -> dict[str, Any]:
    """
    Parse a JSON object passed as CLI string.

    Expected format
    ---------------
    '{"key": "value", "other": 123}'
    """
    if raw is None:
        return {}

    text = str(raw).strip()
    if not text:
        return {}

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValidationError(
            f"{argument_name} must be a valid JSON object string.",
            argument_name=argument_name,
            raw_value=raw,
        ) from exc

    if not isinstance(payload, dict):
        raise ValidationError(
            f"{argument_name} must decode to a JSON object.",
            argument_name=argument_name,
            decoded_type=type(payload).__name__,
        )

    return dict(payload)


def _parse_optional_int(raw: Optional[str], *, argument_name: str) -> Optional[int]:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError as exc:
        raise ValidationError(
            f"{argument_name} must be an integer when provided.",
            argument_name=argument_name,
            raw_value=raw,
        ) from exc


def _parse_optional_float(raw: Optional[str], *, argument_name: str) -> Optional[float]:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError as exc:
        raise ValidationError(
            f"{argument_name} must be numeric when provided.",
            argument_name=argument_name,
            raw_value=raw,
        ) from exc


# ============================================================================
# CLI
# ============================================================================


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_labels",
        description="Build the canonical BTC 1H labels / targets dataset.",
    )

    # ------------------------------------------------------------------
    # Source / output
    # ------------------------------------------------------------------
    parser.add_argument(
        "--input-path",
        default=str(DEFAULT_INPUT_PATH),
        help=(
            "Path to the canonical input parquet dataset. "
            f"Default: {DEFAULT_INPUT_PATH}"
        ),
    )
    parser.add_argument(
        "--output-path",
        default=str(DEFAULT_OUTPUT_PATH),
        help=f"Path to the output label parquet dataset. Default: {DEFAULT_OUTPUT_PATH}",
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
        "--input-kind",
        choices=["market", "features"],
        default="market",
        help=(
            "Interpretation of the input parquet dataset. "
            "'market' is appropriate for processed OHLCV. "
            "'features' is appropriate when labels depend on primary signal columns "
            "or feature-frame data."
        ),
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Do not overwrite existing label outputs.",
    )

    # ------------------------------------------------------------------
    # Task selection
    # ------------------------------------------------------------------
    parser.add_argument(
        "--task",
        choices=sorted(LABEL_PIPELINE_TASKS),
        default=DEFAULT_TASK,
        help=f"Label pipeline task to run. Default: {DEFAULT_TASK}",
    )

    # ------------------------------------------------------------------
    # Common label parameters
    # ------------------------------------------------------------------
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Single forecast horizon in bars.",
    )
    parser.add_argument(
        "--horizons",
        default=None,
        help="Comma-separated forecast horizons in bars, e.g. 1,4,24.",
    )
    parser.add_argument(
        "--return-type",
        choices=["simple", "log"],
        default=None,
        help="Return type for return-based labels.",
    )
    parser.add_argument(
        "--price-column",
        default=None,
        help="Source price column. Usually 'close'.",
    )
    parser.add_argument(
        "--prediction-timestamp-lag",
        type=int,
        default=None,
        help="Explicit structural prediction lag metadata.",
    )

    # ------------------------------------------------------------------
    # Classification / meta parameters
    # ------------------------------------------------------------------
    parser.add_argument(
        "--scheme",
        choices=["binary", "ternary"],
        default=None,
        help="Classification scheme for classification or triple-barrier labels.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Threshold in return space for classification / meta-labeling.",
    )

    # ------------------------------------------------------------------
    # Triple-barrier parameters
    # ------------------------------------------------------------------
    parser.add_argument(
        "--upper-barrier",
        type=float,
        default=None,
        help="Upper return barrier for triple-barrier labels.",
    )
    parser.add_argument(
        "--lower-barrier",
        type=float,
        default=None,
        help="Lower return barrier magnitude for triple-barrier labels.",
    )
    parser.add_argument(
        "--barrier-observation-mode",
        choices=["close", "intrabar"],
        default=None,
        help="Barrier observation mode for triple-barrier labels.",
    )
    parser.add_argument(
        "--include-event-return",
        action="store_true",
        help="Include triple-barrier event return auxiliary column.",
    )
    parser.add_argument(
        "--include-event-step",
        action="store_true",
        help="Include triple-barrier event step auxiliary column.",
    )
    parser.add_argument(
        "--include-hit-type",
        action="store_true",
        help="Include triple-barrier hit-type auxiliary column.",
    )

    # ------------------------------------------------------------------
    # Meta-label parameters
    # ------------------------------------------------------------------
    parser.add_argument(
        "--primary-signal-column",
        default=None,
        help="Primary signal column used for meta-label generation.",
    )
    parser.add_argument(
        "--outcome-column",
        default=None,
        help="Future outcome column used for meta-label generation.",
    )
    parser.add_argument(
        "--mode",
        choices=["side_return", "long_only_return", "event_label"],
        default=None,
        help="Meta-labeling mode.",
    )
    parser.add_argument(
        "--inactive-policy",
        choices=["nan", "zero"],
        default=None,
        help="Handling of inactive primary-signal rows for meta labels.",
    )

    # ------------------------------------------------------------------
    # Research-facing target wrapping
    # ------------------------------------------------------------------
    parser.add_argument(
        "--name",
        default=None,
        help="Optional research-facing target name.",
    )
    parser.add_argument(
        "--rename-output-to-target-name",
        action="store_true",
        help="Rename the main output column to --name for target-style tasks.",
    )
    parser.add_argument(
        "--clip",
        type=float,
        default=None,
        help="Optional symmetric clipping threshold for return targets.",
    )

    # ------------------------------------------------------------------
    # Generic extras
    # ------------------------------------------------------------------
    parser.add_argument(
        "--parameters-json",
        default=None,
        help=(
            "Optional JSON object merged into task parameters after CLI parsing. "
            "Useful for advanced overrides."
        ),
    )
    parser.add_argument(
        "--metadata-json",
        default=None,
        help="Optional JSON object stored as run metadata in the build manifest.",
    )
    parser.add_argument(
        "--generated-by",
        default="build_labels.py",
        help="Metadata tag recorded in the resulting LabelFrame when applicable.",
    )
    parser.add_argument(
        "--label-set-version",
        default=None,
        help="Optional label-set version tag.",
    )
    parser.add_argument(
        "--no-strict-validation",
        action="store_true",
        help="Disable strict LabelFrame validation when frame output is built.",
    )
    parser.add_argument(
        "--dataframe-only",
        action="store_true",
        help="Force plain-DataFrame pipeline output instead of preferred LabelFrame output.",
    )

    return parser


# ============================================================================
# PARAMETER BUILDING
# ============================================================================


def _apply_if_not_none(target: dict[str, Any], key: str, value: Any) -> None:
    if value is not None:
        target[key] = value


def _build_task_parameters(args: argparse.Namespace) -> dict[str, Any]:
    """
    Build task-specific parameters from CLI arguments.

    Rules
    -----
    - explicit CLI flags populate known parameters
    - --parameters-json is merged last and may override prior values
    - for horizon inputs:
        * --horizons takes precedence over --horizon
    """
    params: dict[str, Any] = {}

    # Common parameters
    horizons = _parse_csv_list(args.horizons)
    if horizons:
        try:
            params["horizons"] = tuple(int(value) for value in horizons)
        except ValueError as exc:
            raise ValidationError(
                "--horizons must contain only integers.",
                raw_value=args.horizons,
            ) from exc
    elif args.horizon is not None:
        if args.task in {"forward_returns", "classification", "triple_barrier"}:
            params["horizons"] = (int(args.horizon),)
        else:
            params["horizon"] = int(args.horizon)

    _apply_if_not_none(params, "return_type", args.return_type)
    _apply_if_not_none(params, "price_column", args.price_column)
    _apply_if_not_none(params, "prediction_timestamp_lag", args.prediction_timestamp_lag)
    _apply_if_not_none(params, "scheme", args.scheme)
    _apply_if_not_none(params, "threshold", args.threshold)
    _apply_if_not_none(params, "upper_barrier", args.upper_barrier)
    _apply_if_not_none(params, "lower_barrier", args.lower_barrier)
    _apply_if_not_none(params, "barrier_observation_mode", args.barrier_observation_mode)
    _apply_if_not_none(params, "primary_signal_column", args.primary_signal_column)
    _apply_if_not_none(params, "outcome_column", args.outcome_column)
    _apply_if_not_none(params, "mode", args.mode)
    _apply_if_not_none(params, "inactive_policy", args.inactive_policy)
    _apply_if_not_none(params, "name", args.name)
    _apply_if_not_none(params, "clip", args.clip)

    if args.rename_output_to_target_name:
        params["rename_output_to_target_name"] = True

    if args.include_event_return:
        params["include_event_return"] = True
    if args.include_event_step:
        params["include_event_step"] = True
    if args.include_hit_type:
        params["include_hit_type"] = True

    overrides = _parse_key_value_json(
        args.parameters_json,
        argument_name="--parameters-json",
    )
    params.update(overrides)

    return params


def _validate_task_parameters(task: str, parameters: Mapping[str, Any]) -> None:
    """
    Conservative task-specific parameter validation at the CLI layer.

    This does not replace builder-level validation; it only gives earlier,
    clearer operational errors.
    """
    required_by_task: dict[str, tuple[str, ...]] = {
        "forward_returns": ("horizons",),
        "classification": ("horizons",),
        "triple_barrier": ("horizons", "upper_barrier", "lower_barrier"),
        "meta_labels": ("primary_signal_column", "outcome_column"),
        "returns_target": ("horizon",),
        "direction_target": ("horizon",),
        "barrier_target": ("horizon", "upper_barrier", "lower_barrier"),
    }

    required = required_by_task.get(task, ())
    missing = [key for key in required if key not in parameters]
    if missing:
        raise ValidationError(
            "Missing required task parameters for build_labels.",
            task=task,
            missing_parameters=missing,
        )


# ============================================================================
# I/O
# ============================================================================


def _load_input_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input parquet file does not exist: {path}")

    LOGGER.info("Loading input dataset from %s", path)
    df = pd.read_parquet(path)

    if not isinstance(df, pd.DataFrame):
        raise ValidationError(
            "Label input loader did not return a pandas DataFrame.",
            received_type=type(df).__name__,
        )
    if df.empty:
        raise ValidationError("Input dataset is empty.")

    return df


def _build_manifest_payload(
    *,
    task: str,
    input_path: Path,
    output_path: Path,
    input_dataset_name: str,
    output_dataset_name: str,
    input_kind: str,
    input_df: pd.DataFrame,
    result_df: pd.DataFrame,
    output_columns: list[str],
    pipeline_metadata: Mapping[str, Any],
    parquet_write_report: Mapping[str, Any],
    config_dict: Mapping[str, Any],
) -> dict[str, Any]:
    label_columns = [col for col in result_df.columns if str(col).startswith("label_")]
    metadata_columns = [col for col in result_df.columns if col not in label_columns]

    return {
        "status": "success",
        "task": task,
        "input_kind": input_kind,
        "input_dataset_name": input_dataset_name,
        "output_dataset_name": output_dataset_name,
        "input_path": str(input_path),
        "output_path": str(output_path),
        "row_count_input": int(len(input_df)),
        "row_count_output": int(len(result_df)),
        "column_count": int(result_df.shape[1]),
        "label_column_count": int(len(label_columns)),
        "metadata_column_count": int(len(metadata_columns)),
        "output_columns": list(output_columns),
        "label_columns": label_columns,
        "metadata_columns": metadata_columns,
        "pipeline_metadata": dict(pipeline_metadata),
        "pipeline_config": dict(config_dict),
        "parquet_write_report": dict(parquet_write_report),
    }


def _print_summary(summary: Mapping[str, Any]) -> None:
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))


# ============================================================================
# MAIN
# ============================================================================


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        ensure_project_directories()

        input_path = Path(args.input_path)
        output_path = Path(args.output_path)
        manifest_path = Path(args.manifest_path)

        task_parameters = _build_task_parameters(args)
        _validate_task_parameters(args.task, task_parameters)

        pipeline_config = LabelPipelineConfig(
            task=args.task,
            parameters=task_parameters,
            validate_strict=not args.no_strict_validation,
            prefer_frame_output=not args.dataframe_only,
            generated_by=args.generated_by,
            label_set_version=args.label_set_version,
            metadata=_parse_key_value_json(
                args.metadata_json,
                argument_name="--metadata-json",
            ),
        )

        input_df = _load_input_frame(input_path)

        LOGGER.info(
            "Starting label build from %s with task=%s",
            input_path,
            args.task,
        )

        pipeline_result = run_label_pipeline(
            input_df,
            task=pipeline_config.task,
            parameters=pipeline_config.parameters,
            validate_strict=pipeline_config.validate_strict,
            prefer_frame_output=pipeline_config.prefer_frame_output,
            generated_by=pipeline_config.generated_by,
            label_set_version=pipeline_config.label_set_version,
            metadata=pipeline_config.metadata,
        )

        result_df = pipeline_result.data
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
            "task": args.task,
            "input_kind": args.input_kind,
            "input_dataset_name": args.input_dataset_name,
            "output_dataset_name": args.output_dataset_name,
            "pipeline_metadata": pipeline_result.metadata,
            "pipeline_config": pipeline_config.to_dict(),
            "is_frame_output": pipeline_result.is_frame_output,
        }

        write_result = parquet_store.write(
            data=result_df,
            path=output_path,
            dataset_spec=output_spec,
            overwrite=not args.no_overwrite,
            metadata=extra_metadata,
        )

        manifest_payload = _build_manifest_payload(
            task=args.task,
            input_path=input_path,
            output_path=output_path,
            input_dataset_name=args.input_dataset_name,
            output_dataset_name=args.output_dataset_name,
            input_kind=args.input_kind,
            input_df=input_df,
            result_df=result_df,
            output_columns=list(pipeline_result.output_columns),
            pipeline_metadata=pipeline_result.metadata,
            parquet_write_report=write_result.to_dict(),
            config_dict=pipeline_config.to_dict(),
        )

        json_store.write(
            payload=manifest_payload,
            path=manifest_path,
            overwrite=not args.no_overwrite,
        )

        summary = {
            "status": "success",
            "task": args.task,
            "input_dataset_name": args.input_dataset_name,
            "output_dataset_name": args.output_dataset_name,
            "input_rows": int(len(input_df)),
            "output_rows": int(len(result_df)),
            "column_count": int(result_df.shape[1]),
            "label_column_count": int(
                len([col for col in result_df.columns if str(col).startswith("label_")])
            ),
            "is_frame_output": bool(pipeline_result.is_frame_output),
            "output_columns": list(pipeline_result.output_columns),
            "output_path": str(output_path),
            "manifest_path": str(manifest_path),
            "parquet_write_report": write_result.to_dict(),
        }

        _print_summary(summary)
        return 0

    except KeyboardInterrupt:
        LOGGER.error("Label build interrupted by user.")
        return 130

    except Exception as exc:
        LOGGER.exception("Label build failed: %s", exc)
        error_payload = {
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
        }
        _print_summary(error_payload)
        return 1


if __name__ == "__main__":
    sys.exit(main())