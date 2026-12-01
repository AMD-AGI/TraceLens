###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Shared pieces of the per-framework launch recipes."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PATCHED = ("applied", "already_applied")


@dataclass
class Context:
    package_dir: Path
    version: Optional[str]
    server_args: List[str]
    receipt: Optional[Dict[str, Any]]
    tools: Dict[str, str]

    @property
    def patch_status(self) -> Optional[str]:
        if not self.receipt:
            return None
        return (self.receipt.get("patch") or {}).get("status")

    def source(self, *relative: str) -> str:
        """Concatenated text of the existing files among ``relative`` (globs allowed)."""
        texts = []
        root = self.package_dir.parent
        for name in relative:
            for path in sorted(root.glob(name)):
                if path.is_file():
                    texts.append(path.read_text(errors="ignore"))
        return "\n".join(texts)

    def has_flag(self, flag: str) -> bool:
        wanted = flag.replace("_", "-")
        return any(
            arg.split("=", 1)[0].replace("_", "-") == wanted for arg in self.server_args
        )


@dataclass
class Layer:
    args: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    env_prepend: Dict[str, List[str]] = field(default_factory=dict)
    profiler_config: Dict[str, Any] = field(default_factory=dict)
    # Fields that take a directory: subdirectory names under the caller's trace dir.
    profiler_config_dirs: Dict[str, str] = field(default_factory=dict)
    profile_request: Dict[str, Any] = field(default_factory=dict)
    degraded: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    ready: bool = False

    def prepend(self, key: str, value: str) -> None:
        entries = self.env_prepend.setdefault(key, [])
        if value not in entries:
            entries.append(value)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "args": list(self.args),
            "env": dict(self.env),
            "env_prepend": {
                key: list(value) for key, value in self.env_prepend.items()
            },
            "profiler_config": dict(self.profiler_config),
            "profiler_config_dirs": dict(self.profiler_config_dirs),
            "profile_request": dict(self.profile_request),
        }


def has_field(source: str, name: str) -> bool:
    """Whether a class body in ``source`` declares ``name`` as an annotated field."""
    return re.search(rf"^\s+{re.escape(name)}\s*:", source, re.MULTILINE) is not None


def first_field(source: str, names: Sequence[str]) -> Optional[str]:
    for name in names:
        if has_field(source, name):
            return name
    return None


def add_shape_profiler(layer: Layer, ctx: Context) -> None:
    """Shapes of JIT kernels (Triton, FlyDSL, TileLang, ...) that bypass the dispatcher."""
    tool = ctx.tools.get("generic_shape_profiler")
    if tool:
        layer.prepend("PYTHONPATH", tool)
        layer.env["TRACELENS_SHAPE_DISCOVERY"] = "1"
    else:
        layer.degraded.append(
            "kernel shapes: generic_shape_profiler is not installed (run prepare first)"
        )
