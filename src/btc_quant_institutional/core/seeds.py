
from __future__ import annotations

import importlib
import importlib.util
import os
import random
from typing import Optional

from .constants import DEFAULT_RANDOM_SEED
from .exceptions import SeedError


_CURRENT_SEED: Optional[int] = None


def _module_available(module_name: str) -> bool:
    """
    Return True if a module is available in the current environment.
    """
    return importlib.util.find_spec(module_name) is not None


def _seed_numpy(seed: int) -> None:
    """
    Seed NumPy if installed.
    """
    if not _module_available("numpy"):
        return

    np = importlib.import_module("numpy")
    np.random.seed(seed)


def _seed_torch(seed: int, deterministic: bool) -> None:
    """
    Seed PyTorch if installed.
    """
    if not _module_available("torch"):
        return

    torch = importlib.import_module("torch")
    torch.manual_seed(seed)

    if hasattr(torch, "cuda") and callable(getattr(torch.cuda, "is_available", None)):
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    if deterministic and hasattr(torch, "backends") and hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _seed_tensorflow(seed: int) -> None:
    """
    Seed TensorFlow if installed.
    """
    if not _module_available("tensorflow"):
        return

    tf = importlib.import_module("tensorflow")
    tf.random.set_seed(seed)


def set_seed(seed: int = DEFAULT_RANDOM_SEED, *, deterministic: bool = True) -> int:
    """
    Set global random seed across supported libraries.

    Parameters
    ----------
    seed : int
        Seed value.
    deterministic : bool
        Attempt to enforce deterministic execution when possible.

    Returns
    -------
    int
        The seed that was applied.

    Raises
    ------
    SeedError
        If the seed cannot be applied.
    """
    global _CURRENT_SEED

    try:
        seed = int(seed)

        random.seed(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)

        # Optional libraries
        _seed_numpy(seed)
        _seed_torch(seed, deterministic=deterministic)
        _seed_tensorflow(seed)

        _CURRENT_SEED = seed
        return seed

    except Exception as exc:
        raise SeedError(
            "Failed to initialize global random seed.",
            seed=seed,
        ) from exc


def get_seed() -> Optional[int]:
    """
    Return the currently active seed.
    """
    return _CURRENT_SEED


def ensure_seed(seed: Optional[int] = None) -> int:
    """
    Ensure a seed is initialized.

    If a seed has already been set, it is returned.
    Otherwise the provided seed (or default seed) is applied.
    """
    global _CURRENT_SEED

    if _CURRENT_SEED is not None:
        return _CURRENT_SEED

    return set_seed(seed if seed is not None else DEFAULT_RANDOM_SEED)


def reset_seed() -> None:
    """
    Reset internal seed state.

    Useful in tests.
    """
    global _CURRENT_SEED
    _CURRENT_SEED = None


class SeedContext:
    """
    Context manager for temporary seed control.

    Example
    -------
    with SeedContext(123):
        run_simulation()
    """

    def __init__(self, seed: int):
        self.seed = int(seed)
        self.previous_seed: Optional[int] = None

    def __enter__(self) -> "SeedContext":
        self.previous_seed = get_seed()
        set_seed(self.seed)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.previous_seed is not None:
            set_seed(self.previous_seed)