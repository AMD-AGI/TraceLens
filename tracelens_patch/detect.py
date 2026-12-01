###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Find the installed framework package and its version without importing it.

Importing vLLM or SGLang pulls in torch and GPU initialisation; finding the
package directory and reading distribution metadata does not.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Sequence

try:
    from importlib import metadata as _metadata
except ImportError:  # pragma: no cover - Python < 3.8
    _metadata = None  # type: ignore[assignment]

_VERSION_ASSIGNMENT = re.compile(
    r"""^\s*(?:__version__|version)\s*(?::\s*str\s*)?=\s*['"]([^'"]+)['"]""",
    re.MULTILINE,
)


@dataclass
class Install:
    framework: str
    package: str
    package_dir: str
    version: Optional[str]
    version_source: str
    python: str

    def to_dict(self):
        return asdict(self)


def find_package_dir(package: str, site: Optional[str] = None) -> Optional[Path]:
    if site:
        candidate = Path(site) / package
        if (candidate / "__init__.py").is_file():
            return candidate
    try:
        spec = importlib.util.find_spec(package)
    except (ImportError, ValueError):
        return None
    if spec is None:
        return None
    locations = list(spec.submodule_search_locations or [])
    if locations:
        return Path(locations[0])
    if spec.origin:
        return Path(spec.origin).parent
    return None


def _metadata_version(dists: Sequence[str]) -> Optional[str]:
    if _metadata is None:
        return None
    for dist in dists:
        try:
            return _metadata.version(dist)
        except Exception:
            continue
    return None


def _source_version(package_dir: Path) -> Optional[str]:
    for name in ("_version.py", "version.py", "__init__.py"):
        path = package_dir / name
        if path.is_file():
            match = _VERSION_ASSIGNMENT.search(path.read_text(errors="ignore"))
            if match:
                return match.group(1)
    return None


def detect(
    framework: str, package: str, dists: Sequence[str], site: Optional[str] = None
) -> Optional[Install]:
    package_dir = find_package_dir(package, site)
    if package_dir is None:
        return None
    version, source = _metadata_version(dists), "metadata"
    if site and package_dir.parent == Path(site):
        # A patched copy has no metadata of its own; prefer its sources.
        version, source = _source_version(package_dir) or version, "source"
    if version is None:
        version, source = _source_version(package_dir), "source"
    return Install(
        framework=framework,
        package=package,
        package_dir=str(package_dir),
        version=version,
        version_source=source if version else "unknown",
        python=sys.executable,
    )
