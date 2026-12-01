###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Receipt and checkout helpers."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
PATCH_ROOT = REPO_ROOT / "examples" / "custom_workflows" / "inference_analysis"
TOOLS_ROOT = REPO_ROOT / "TraceLens" / "TraceUtils"


def tracelens_commit() -> str:
    """The TraceLens commit the tool runs from, without needing git installed.

    ``TRACELENS_COMMIT`` wins, for build contexts copied without ``.git``.
    """
    override = os.environ.get("TRACELENS_COMMIT", "").strip()
    if override:
        return override
    git = REPO_ROOT / ".git"
    if git.is_file():  # a worktree or submodule: "gitdir: <path>"
        text = git.read_text(errors="ignore").strip()
        if text.startswith("gitdir:"):
            git = (REPO_ROOT / text.split(":", 1)[1].strip()).resolve()
    head = git / "HEAD"
    if not head.is_file():
        return "unknown"
    ref = head.read_text(errors="ignore").strip()
    if not ref.startswith("ref:"):
        return ref
    name = ref.split(":", 1)[1].strip()
    common = git
    commondir = git / "commondir"
    if commondir.is_file():
        common = (git / commondir.read_text().strip()).resolve()
    for root in (git, common):
        loose = root / name
        if loose.is_file():
            return loose.read_text(errors="ignore").strip()
        packed = root / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(errors="ignore").splitlines():
                match = re.match(r"^([0-9a-f]{40}) (.+)$", line)
                if match and match.group(2) == name:
                    return match.group(1)
    return "unknown"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_receipt(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path or not Path(path).is_file():
        return None
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def write_json(path: Path, value: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)
