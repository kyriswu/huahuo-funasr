"""Strip upstream test fixtures and source-backed bytecode from the runtime venv."""

import shutil
import sysconfig
from importlib.util import source_from_cache
from pathlib import Path


UPSTREAM_TEST_DIRECTORIES = (
    ("joblib", "test"),
    ("joblib", "tests"),
    ("llvmlite", "tests"),
    ("mpmath", "tests"),
    ("numba", "tests"),
    ("regex", "tests"),
    ("sklearn", "tests"),
)


def source_for_bytecode(path: Path) -> Path | None:
    if path.suffix != ".pyc" or path.parent.name != "__pycache__":
        return None
    try:
        return Path(source_from_cache(str(path)))
    except ValueError:
        return None


def prune_runtime_dependencies(site_packages: Path) -> None:
    for name in UPSTREAM_TEST_DIRECTORIES:
        directory = site_packages.joinpath(*name)
        if directory.is_dir() and not directory.is_symlink():
            shutil.rmtree(directory)

    for cache in site_packages.rglob("*.pyc"):
        source = source_for_bytecode(cache)
        if source is not None and source.is_file():
            cache.unlink()


if __name__ == "__main__":
    prune_runtime_dependencies(Path(sysconfig.get_path("purelib")))
