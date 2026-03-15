
from __future__ import annotations

from pathlib import Path


# ============================================================================
# PROJECT ROOT DETECTION
# ============================================================================

# This file lives in:
# src/btc_quant_institutional/core/paths.py
#
# Project root = 3 levels up

PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]


# ============================================================================
# CORE PROJECT DIRECTORIES
# ============================================================================

SRC_DIR: Path = PROJECT_ROOT / "src"

CONFIG_DIR: Path = PROJECT_ROOT / "configs"

DATA_DIR: Path = PROJECT_ROOT / "data"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"

EXPERIMENTS_DIR: Path = PROJECT_ROOT / "experiments"

NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

SCRIPTS_DIR: Path = PROJECT_ROOT / "scripts"


# ============================================================================
# DATA SUBDIRECTORIES
# ============================================================================

DATA_RAW_DIR: Path = DATA_DIR / "raw"

DATA_INTERIM_DIR: Path = DATA_DIR / "interim"

DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"

DATA_FEATURES_DIR: Path = DATA_DIR / "features"

DATA_LABELS_DIR: Path = DATA_DIR / "labels"

DATA_DATASETS_DIR: Path = DATA_DIR / "datasets"

DATA_ARTIFACTS_DIR: Path = DATA_DIR / "artifacts"


# ============================================================================
# REPORT DIRECTORIES
# ============================================================================

REPORTS_RESEARCH_DIR: Path = REPORTS_DIR / "research"

REPORTS_BACKTEST_DIR: Path = REPORTS_DIR / "backtests"

REPORTS_VALIDATION_DIR: Path = REPORTS_DIR / "validation"

REPORTS_DIAGNOSTICS_DIR: Path = REPORTS_DIR / "diagnostics"


# ============================================================================
# EXPERIMENT DIRECTORIES
# ============================================================================

EXPERIMENT_REGISTRY_DIR: Path = EXPERIMENTS_DIR / "registry"

EXPERIMENT_RUNS_DIR: Path = EXPERIMENTS_DIR / "runs"

EXPERIMENT_COMPARISONS_DIR: Path = EXPERIMENTS_DIR / "comparisons"

EXPERIMENT_SNAPSHOTS_DIR: Path = EXPERIMENTS_DIR / "snapshots"


# ============================================================================
# LOG DIRECTORY
# ============================================================================

LOGS_DIR: Path = PROJECT_ROOT / "logs"


# ============================================================================
# DIRECTORY UTILITIES
# ============================================================================


def ensure_directory(path: Path) -> Path:
    """
    Ensure a directory exists.

    Parameters
    ----------
    path : Path

    Returns
    -------
    Path
        The same path after ensuring creation.
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_data_directories() -> None:
    """
    Ensure all data directories exist.
    """
    ensure_directory(DATA_DIR)
    ensure_directory(DATA_RAW_DIR)
    ensure_directory(DATA_INTERIM_DIR)
    ensure_directory(DATA_PROCESSED_DIR)
    ensure_directory(DATA_FEATURES_DIR)
    ensure_directory(DATA_LABELS_DIR)
    ensure_directory(DATA_DATASETS_DIR)
    ensure_directory(DATA_ARTIFACTS_DIR)


def ensure_report_directories() -> None:
    """
    Ensure all report directories exist.
    """
    ensure_directory(REPORTS_DIR)
    ensure_directory(REPORTS_RESEARCH_DIR)
    ensure_directory(REPORTS_BACKTEST_DIR)
    ensure_directory(REPORTS_VALIDATION_DIR)
    ensure_directory(REPORTS_DIAGNOSTICS_DIR)


def ensure_experiment_directories() -> None:
    """
    Ensure experiment tracking directories exist.
    """
    ensure_directory(EXPERIMENTS_DIR)
    ensure_directory(EXPERIMENT_REGISTRY_DIR)
    ensure_directory(EXPERIMENT_RUNS_DIR)
    ensure_directory(EXPERIMENT_COMPARISONS_DIR)
    ensure_directory(EXPERIMENT_SNAPSHOTS_DIR)


def ensure_log_directory() -> None:
    """
    Ensure logging directory exists.
    """
    ensure_directory(LOGS_DIR)


def ensure_project_directories() -> None:
    """
    Ensure all core project directories exist.

    Useful at project initialization or in CLI scripts.
    """
    ensure_data_directories()
    ensure_report_directories()
    ensure_experiment_directories()
    ensure_log_directory()


# ============================================================================
# PATH HELPERS
# ============================================================================


def dataset_path(name: str) -> Path:
    """
    Path to a dataset stored in data/datasets.

    Example
    -------
    data/datasets/btc_1h.parquet
    """
    return DATA_DATASETS_DIR / name


def feature_store_path(name: str) -> Path:
    """
    Path to a feature dataset.
    """
    return DATA_FEATURES_DIR / name


def label_store_path(name: str) -> Path:
    """
    Path to a label dataset.
    """
    return DATA_LABELS_DIR / name


def artifact_path(name: str) -> Path:
    """
    Path to a research artifact.
    """
    return DATA_ARTIFACTS_DIR / name


def experiment_run_path(run_id: str) -> Path:
    """
    Directory for a specific experiment run.
    """
    return EXPERIMENT_RUNS_DIR / run_id


def report_path(name: str) -> Path:
    """
    Path for generated reports.
    """
    return REPORTS_RESEARCH_DIR / name


def log_file_path(name: str = "quant.log") -> Path:
    """
    Default log file path.
    """
    return LOGS_DIR / name