"""Check what the built PyPI archives carry.

    python scripts/check_package.py DIST_DIR

DIST_DIR holds the sdist and at least one wheel (`maturin sdist` and
`maturin build`). Each wheel must carry the native core, the dashboard bundle,
the bundled data and the typing marker, and nothing from the npm side of the
repository, nor agent references; the sdist must carry the Rust sources a
wheel is rebuilt from and nothing from the npm side either.
"""

from __future__ import annotations

import sys
import tarfile
import zipfile
from pathlib import Path

# The npm side of the repository never ships to PyPI. Agent references stay in
# the sdist, which is source, but not in a wheel.
_NEVER_PREFIXES = ("webui/", "crates/drowse-core-wasm/")
_NEVER_FILES = ("package.json", "package-lock.json")
_NOT_IN_WHEELS = ("AGENTS.md",)
_WHEEL_REQUIRES = (
    "drowse/py.typed",
    "drowse/web/dist/index.html",
    "drowse/data/baseline_prompts.json",
)
_SDIST_REQUIRES = (
    "pyproject.toml",
    "Cargo.toml",
    "Cargo.lock",
    "crates/drowse-core/Cargo.toml",
    "crates/drowse-core-py/Cargo.toml",
    "drowse/__init__.py",
    "drowse/web/dist/index.html",
)


def _forbidden(names: list[str], basenames: tuple[str, ...] = ()) -> list[str]:
    return [
        n for n in names if n.startswith(_NEVER_PREFIXES) or n in _NEVER_FILES or n.rsplit("/", 1)[-1] in basenames
    ]


def _check_wheel(path: Path) -> list[str]:
    names = zipfile.ZipFile(path).namelist()
    errors = [f"{path.name}: missing {need}" for need in _WHEEL_REQUIRES if need not in names]
    if not any(n.startswith("drowse/_core.") for n in names):
        errors.append(f"{path.name}: missing the drowse._core extension")
    errors += [f"{path.name}: ships {n}" for n in _forbidden(names, _NOT_IN_WHEELS)]
    return errors


def _check_sdist(path: Path) -> list[str]:
    with tarfile.open(path) as archive:
        names = [n.split("/", 1)[1] for n in archive.getnames() if "/" in n]
    errors = [f"{path.name}: missing {need}" for need in _SDIST_REQUIRES if need not in names]
    errors += [f"{path.name}: ships {n}" for n in _forbidden(names)]
    return errors


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print((__doc__ or "").strip(), file=sys.stderr)
        return 2
    dist = Path(argv[1])
    wheels = sorted(dist.glob("*.whl"))
    sdists = sorted(dist.glob("*.tar.gz"))
    if not wheels or not sdists:
        print(f"{dist}: need at least one wheel and one sdist", file=sys.stderr)
        return 2
    errors = [e for w in wheels for e in _check_wheel(w)] + [e for s in sdists for e in _check_sdist(s)]
    for error in errors:
        print(error, file=sys.stderr)
    if not errors:
        print(f"{len(wheels)} wheel(s) and {len(sdists)} sdist(s) carry what they should.")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
