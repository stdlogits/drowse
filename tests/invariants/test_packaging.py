"""The repository ships one version, to PyPI and to npm, and one native core."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import drowse

ROOT = Path(__file__).resolve().parents[2]


def _pyproject_version() -> str:
    with (ROOT / "pyproject.toml").open("rb") as f:
        return tomllib.load(f)["project"]["version"]


def test_installed_version_is_the_pyproject_version() -> None:
    assert drowse.__version__ == _pyproject_version()


def test_npm_package_mirrors_the_pyproject_version() -> None:
    package = json.loads((ROOT / "package.json").read_text())
    assert package["name"] == "@stdlogits/drowse"
    assert package["version"] == _pyproject_version()


def test_native_core_is_built_into_the_package() -> None:
    from drowse import _core

    assert Path(_core.__file__).parent == Path(drowse.__file__).parent
