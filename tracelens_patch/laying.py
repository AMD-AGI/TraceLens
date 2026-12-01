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


def build_mirror(package_dir: Path, site: Path) -> Path:
    """Create ``site/<package>`` mirroring ``package_dir``; replace any old one."""
    package_dir = Path(package_dir).resolve()
    target = Path(site) / package_dir.name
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
