###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The installed framework, its manifest, and the patch sets for its version.

Patch sets are found by name. Each manifest lists ``patch_sets`` folders under
``examples/custom_workflows/inference_analysis``; every subfolder or ``.patch``
file in them whose name ends in a version is one patch set:

- ``sglang_0_5_18`` or ``config_vllm_v0.14.0.patch``: that version, or that
  minor release when the folder is listed with ``"covers": "minor"``;
- ``sglang_0_5_18_sgldev``: a variant, tried after the plain set;
- ``config_vllm_v0.29.1rc1.dev47+gdc36fcce9.patch``: exactly that version.

Version ranges compare release numbers only, so ``0.5.17.post1`` is 0.5.17.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
PATCH_ROOT = REPO_ROOT / "examples" / "custom_workflows" / "inference_analysis"
MANIFESTS = Path(__file__).resolve().parent / "manifests"

_RELEASE = re.compile(r"^\s*v?(\d+(?:\.\d+)*)")
_NAMED = re.compile(r"^(?P<prefix>.*?)v?(?P<version>\d+(?:[._]\d+)+)(?P<rest>.*)$")
_COVERS = {"patch": 3, "minor": 2}
_VERSION_ASSIGNMENT = re.compile(
    r"""^\s*(?:__version__|version)\s*(?::\s*str\s*)?=\s*['"]([^'"]+)['"]""",
    re.MULTILINE,
)


def names() -> List[str]:
    return sorted(path.stem for path in MANIFESTS.glob("*.json"))


def load(framework: str) -> Dict[str, Any]:
    return json.loads((MANIFESTS / f"{framework}.json").read_text())


def release(version: Optional[str]) -> Optional[Tuple[int, ...]]:
    """The release numbers of ``version``, padded to three; None when it has none."""
    match = _RELEASE.match(version or "")
    if not match:
        return None
    parts = tuple(int(part) for part in match.group(1).split("."))
    return parts + (0,) * (3 - len(parts))


def matches(version: Optional[str], spec: Mapping[str, str]) -> bool:
    """Match ``exact``, ``min`` (inclusive) and ``below`` (exclusive)."""
    if "exact" in spec:
        return version is not None and version.strip() == spec["exact"]
    parsed = release(version)
    if parsed is None:
        return False
    if "min" in spec and parsed < release(spec["min"]):
        return False
    return not ("below" in spec and parsed >= release(spec["below"]))


@dataclass
class PatchSet:
    id: str
    match: Dict[str, str]
    files: List[Path]
    variant: bool
    optional: bool


def _named_match(stem: str, covers: str) -> Optional[Tuple[Dict[str, str], bool]]:
    """(version range, is a variant) from a patch set's name; None if unversioned."""
    named = _NAMED.match(stem)
    if not named:
        return None
    version = named.group("version").replace("_", ".")
    rest = named.group("rest")
    if rest and not rest.startswith("_"):
        return {"exact": version + rest}, False
    width = _COVERS[covers]
    low = release(version)[:width]
    high = low[:-1] + (low[-1] + 1,)
    return (
        {
            "min": ".".join(map(str, low)),
            "below": ".".join(map(str, high)),
        },
        bool(rest),
    )


def patch_sets(manifest: Dict[str, Any]) -> List[PatchSet]:
    """Every patch set the manifest's folders hold; exact matches first."""
    found = []
    for folder in manifest.get("patch_sets", []):
        root = PATCH_ROOT / folder["dir"]
        for path in sorted(root.iterdir()):
            if path.is_dir():
                stem = path.name
            elif path.name.endswith(".patch"):
                stem = path.name[: -len(".patch")]
            else:
                continue
            named = _named_match(stem, folder.get("covers", "patch"))
            if named is None:
                continue
            files = sorted(path.glob("*.patch")) if path.is_dir() else [path]
            found.append(
                PatchSet(
                    id=f"{root.name}/{stem}",
                    match=named[0],
                    files=files,
                    variant=named[1],
                    optional=bool(folder.get("optional")),
                )
            )
    return sorted(found, key=lambda s: ("exact" not in s.match, s.variant, s.id))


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
    return Path(spec.origin).parent if spec.origin else None


def _metadata_version(dists: Sequence[str]) -> Optional[str]:
    for dist in dists:
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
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


def find_install(
    manifest: Dict[str, Any], site: Optional[str] = None
) -> Optional[Install]:
    """The framework importable by this Python, found without importing it."""
    package = manifest["package"]
    package_dir = find_package_dir(package, site)
    if package_dir is None:
        return None
    version, source = _metadata_version(manifest["dists"]), "metadata"
    if site and package_dir.parent == Path(site):
        # A patched copy has no metadata of its own; prefer its sources.
        version, source = _source_version(package_dir) or version, "source"
    if version is None:
        version, source = _source_version(package_dir), "source"
    return Install(
        framework=manifest["framework"],
        package=package,
        package_dir=str(package_dir),
        version=version,
        version_source=source if version else "unknown",
        python=sys.executable,
    )
