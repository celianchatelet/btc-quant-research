
import sys
from pathlib import Path


def _add_src_to_path() -> None:
    """
    Add the project's src directory to sys.path if not already present.
    """
    project_root = Path(__file__).resolve().parent
    src_path = project_root / "src"

    if src_path.exists():
        src_str = str(src_path)
        if src_str not in sys.path:
            sys.path.insert(0, src_str)


_add_src_to_path()