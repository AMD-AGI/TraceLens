###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Patched-copy mode: patch a mirror of the package, never the shared install.

The mirror is a tree of real directories whose files are symlinks to the
installed package. Writing a patched file replaces its symlink with a real
file, so only the files a patch touches are copied. Putting the site
directory first on the server's ``PYTHONPATH`` makes the server import the
mirror.
"""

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
