###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Image fix-ups that are not source patches. Run only in in-place mode."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
from typing import Callable, Dict

ROCM = Path("/opt/rocm")


def _torch_lib() -> Path:
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("torch is not installed")
    return Path(list(spec.submodule_search_locations)[0]).resolve() / "lib"


def rocm_724_torch_hip(dry_run: bool) -> str:
    """Replace torch's vendored ROCm 7.2.0 HIP and roctracer with the image's 7.2.4.

    ``libtorch_hip.so`` has ``DT_RPATH $ORIGIN``, so ``LD_LIBRARY_PATH`` cannot
    redirect them; with 7.2.0, HIP graph replay kernels are missing from traces.
    """
    version_file = ROCM / ".info" / "version"
    version = version_file.read_text().strip() if version_file.is_file() else "unknown"
    if not version.startswith("7.2.4"):
        return f"skipped: ROCm {version}"
    sources = {}
    for name, pattern in (
        ("libamdhip64.so", "libamdhip64.so.*.*"),
        ("libroctracer64.so", "libroctracer64.so.*.*"),
    ):
        found = sorted(
            path
            for path in (ROCM / "lib").glob(pattern)
            if path.is_file() and not path.is_symlink()
        )
        if not found:
            raise RuntimeError(
                f"ROCm {version} base but no {pattern} under {ROCM / 'lib'}"
            )
        sources[name] = found[0]
    if dry_run:
        return "would apply"
    torch_lib = _torch_lib()
    for name, source in sources.items():
        shutil.copy2(source, torch_lib / name)
    return "applied"


FIXUPS: Dict[str, Callable[[bool], str]] = {"rocm-7.2.4-torch-hip": rocm_724_torch_hip}
