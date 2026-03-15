
from __future__ import annotations

import os
import yaml
from pathlib import Path
from typing import Any, Dict, Optional
from copy import deepcopy

from .paths import PROJECT_ROOT, CONFIG_DIR
from .exceptions import ConfigError


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------


def _deep_merge(base: Dict, override: Dict) -> Dict:
    """
    Recursively merge two dictionaries.

    override values take precedence.
    """
    result = deepcopy(base)

    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)

    return result


def _load_yaml(path: Path) -> Dict[str, Any]:
    """Load YAML configuration file."""
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")

    try:
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"Invalid YAML in {path}") from e

    if not isinstance(data, dict):
        raise ConfigError(f"Config file must contain a dictionary: {path}")

    return data


# ---------------------------------------------------------------------
# Config Object
# ---------------------------------------------------------------------


class Config:
    """
    Immutable configuration object.

    Allows attribute-style and dict-style access.

    Example
    -------
    config.data.symbol
    config["execution"]["commission"]
    """

    def __init__(self, data: Dict[str, Any]):
        self._data = deepcopy(data)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __getattr__(self, key: str) -> Any:
        try:
            value = self._data[key]
        except KeyError:
            raise AttributeError(key)

        if isinstance(value, dict):
            return Config(value)

        return value

    def to_dict(self) -> Dict[str, Any]:
        """Return config as dictionary."""
        return deepcopy(self._data)

    def __repr__(self) -> str:
        return f"Config(keys={list(self._data.keys())})"


# ---------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------


class ConfigLoader:
    """
    Load and assemble project configuration.

    Sources:
    - base config
    - module configs
    - experiment config
    """

    DEFAULT_FILES = [
        "base.yaml",
        "data.yaml",
        "features.yaml",
        "labels.yaml",
        "execution.yaml",
        "portfolio.yaml",
        "validation.yaml",
        "reporting.yaml",
    ]

    def __init__(self, config_dir: Optional[Path] = None):
        self.config_dir = config_dir or CONFIG_DIR

    # -----------------------------------------------------------------

    def load_base_configs(self) -> Dict[str, Any]:
        """
        Load standard project configuration files.
        """
        config: Dict[str, Any] = {}

        for filename in self.DEFAULT_FILES:
            path = self.config_dir / filename
            if not path.exists():
                continue

            data = _load_yaml(path)
            config = _deep_merge(config, data)

        return config

    # -----------------------------------------------------------------

    def load_experiment(self, experiment_name: str) -> Dict[str, Any]:
        """
        Load experiment configuration.

        Example:
        configs/experiments/momentum_baseline.yaml
        """
        path = self.config_dir / "experiments" / f"{experiment_name}.yaml"

        if not path.exists():
            raise ConfigError(f"Experiment config not found: {experiment_name}")

        return _load_yaml(path)

    # -----------------------------------------------------------------

    def load(
        self,
        experiment: Optional[str] = None,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> Config:
        """
        Load full configuration.

        Order of precedence:

        base configs
        < experiment config
        < runtime overrides
        """

        config = self.load_base_configs()

        if experiment:
            exp_config = self.load_experiment(experiment)
            config = _deep_merge(config, exp_config)

        if overrides:
            config = _deep_merge(config, overrides)

        return Config(config)


# ---------------------------------------------------------------------
# Global loader utility
# ---------------------------------------------------------------------


def load_config(
    experiment: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Config:
    """
    Convenience function to load configuration.
    """
    loader = ConfigLoader()
    return loader.load(experiment=experiment, overrides=overrides)