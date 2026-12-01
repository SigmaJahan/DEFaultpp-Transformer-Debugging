"""Package layout checks for the artifact."""

import importlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "src" / "defaultplusplus"

SUBPACKAGES = (
    "extraction",
    "extraction.metrics",
    "processing",
    "diagnosis",
    "deform",
    "deform.operator_impls",
    "benchmark",
)


def test_all_subpackages_are_importable():
    """Every subpackage of the artifact imports."""
    for sub in ("",) + SUBPACKAGES:
        name = "src.defaultplusplus" + (f".{sub}" if sub else "")
        assert importlib.import_module(name) is not None, f"Failed to import {name}"


def test_version_comes_from_the_version_module():
    """``__version__`` is the string defined in ``_version.py``."""
    from src.defaultplusplus import __version__

    text = (PKG / "_version.py").read_text()
    match = re.search(r'__version__\s*=\s*"([^"]+)"', text)
    assert match is not None
    assert __version__ == match.group(1)
    assert re.fullmatch(r"\d+\.\d+\.\d+", __version__)


def test_directory_structure():
    """Directory structure matches the package layout."""
    for sub in SUBPACKAGES:
        d = PKG.joinpath(*sub.split("."))
        assert d.is_dir(), f"Missing directory: {d}"
        assert (d / "__init__.py").is_file(), f"Missing __init__.py in {d}"


def test_pyproject_toml():
    """pyproject.toml is well-formed and ships defaultplusplus.

    The version is read dynamically from ``defaultplusplus._version``, so
    it is not a literal field in ``[project]``.
    """
    try:
        import tomllib  # type: ignore[import-not-found]
    except ImportError:
        import tomli as tomllib  # type: ignore[no-redef]

    toml_path = ROOT / "pyproject.toml"
    assert toml_path.exists()
    with open(toml_path, "rb") as f:
        data = tomllib.load(f)

    project = data["project"]
    assert project["name"] == "defaultplusplus"
    assert "version" in project.get("dynamic", [])

    deps = project["dependencies"]
    dep_names = [d.split(">=")[0].split("[")[0] for d in deps]
    for req in ["torch", "transformers"]:
        assert req in dep_names, f"Missing core dependency: {req}"
    assert project.get("scripts", {}).get("defaultpp-benchmark") == \
        "defaultplusplus.benchmark.cli:main"
