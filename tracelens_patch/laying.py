###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Copy mode: patch a symlink mirror of the package, never the shared install."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Iterable


def _within(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def build_mirror(package_dir: Path, site: Path) -> Path:
    """Create ``site/<package>`` mirroring ``package_dir``; replace any old one."""
    package_dir = Path(package_dir).resolve()
    site = Path(site).resolve()
    target = site / package_dir.name
    if _within(target, package_dir) or _within(package_dir, target):
        raise ValueError(f"--site {site} overlaps the installed package {package_dir}")
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.is_dir():
        shutil.rmtree(target)
    for current, directories, files in os.walk(package_dir):
        relative = Path(current).relative_to(package_dir)
        destination = target / relative
        destination.mkdir(parents=True, exist_ok=True)
        linked = [name for name in directories if (Path(current) / name).is_symlink()]
        for name in linked:
            os.symlink((Path(current) / name).resolve(), destination / name)
        directories[:] = [
            name for name in directories if name != "__pycache__" and name not in linked
        ]
        for name in files:
            if name.endswith((".pyc", ".pyo")):
                continue
            os.symlink(Path(current) / name, destination / name)
    return target


def materialize(site: Path, relative_files: Iterable[str]) -> None:
    """Make every parent directory of these files a real directory in the mirror.

    A symlinked directory would send writes to the original installation.
    """
    site = Path(site)
    for rel in relative_files:
        current = site
        for part in Path(rel).parts[:-1]:
            current = current / part
            if current.is_symlink():
                source = current.resolve()
                current.unlink()
                current.mkdir()
                if source.is_dir():
                    for child in source.iterdir():
                        if child.name != "__pycache__":
                            os.symlink(child, current / child.name)
            else:
                current.mkdir(exist_ok=True)
        parent = (site / rel).parent.resolve()
        if not _within(parent, site.resolve()):
            raise ValueError(f"{rel} would be written outside the mirror {site}")
