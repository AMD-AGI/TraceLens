###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which profiling options an install supports; the first option that holds wins."""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Set, Tuple

ENABLE_KEYS = (
    "server_args",
    "env",
    "env_prepend",
    "profiler_config",
    "profiler_config_dirs",
    "profile_request",
)
_TOOL = re.compile(r"\{tool:([\w-]+)\}")


class Source:
    """Framework files under ``root``, with pending patch contents taking precedence."""

    def __init__(
        self, root: Path, pending: Optional[Mapping[str, Optional[str]]] = None
    ):
        self.root = Path(root)
        self.pending = dict(pending or {})

    def files(self, patterns: Iterable[str]) -> Dict[str, str]:
        found: Dict[str, str] = {}
        for pattern in patterns:
            for path in sorted(self.root.glob(pattern)):
                rel = path.relative_to(self.root).as_posix()
                if path.is_file() and rel not in self.pending:
                    found[rel] = path.read_text(errors="ignore")
            for rel, text in self.pending.items():
                if text is not None and fnmatch.fnmatchcase(rel, pattern):
                    found[rel] = text
        return found


def has_field(source: str, name: str) -> bool:
    return re.search(rf"^\s+{re.escape(name)}\s*:", source, re.MULTILINE) is not None


def _check(
    requirement: Dict[str, Any],
    source: Source,
    tools: Mapping[str, str],
    tool_failures: Mapping[str, str],
) -> Tuple[Optional[str], Set[str]]:
    """Return (why it fails or None, the files that satisfied it)."""
    if "tool" in requirement:
        name = requirement["tool"]
        if name in tools:
            return None, set()
        if name in tool_failures:
            return f"{name} failed to install: {tool_failures[name]}", set()
        return f"{name} is not installed", set()
    files = source.files(requirement["files"])
    if "field" in requirement:
        wanted = requirement["field"]
        hits = {rel for rel, text in files.items() if has_field(text, wanted)}
    else:
        wanted = requirement["contains"]
        hits = {rel for rel, text in files.items() if wanted in text}
    if hits:
        return None, hits
    return f"{wanted} not found in {', '.join(requirement['files'])}", set()


def _expand(value: Any, tools: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return _TOOL.sub(lambda match: tools[match.group(1)], value)
    if isinstance(value, list):
        return [_expand(item, tools) for item in value]
    if isinstance(value, dict):
        return {key: _expand(item, tools) for key, item in value.items()}
    return value


def evaluate(
    manifest: Dict[str, Any],
    source: Source,
    tools: Mapping[str, str],
    patched_files: Iterable[str] = (),
    tool_failures: Optional[Mapping[str, str]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    """Return (available name -> how to enable it, unavailable name -> why)."""
    patched = set(patched_files)
    tool_failures = tool_failures or {}
    available: Dict[str, Dict[str, Any]] = {}
    unavailable: Dict[str, str] = {}
    for name, options in manifest.get("capabilities", {}).items():
        reason = None
        for option in options:
            requirements = option.get("requires", [])
            hits: Set[str] = set()
            failure = None
            for requirement in requirements:
                failure, files = _check(requirement, source, tools, tool_failures)
                if failure:
                    break
                hits |= files
            if failure:
                reason = reason or failure
                continue
            if any("tool" in requirement for requirement in requirements):
                origin = "tool"
            else:
                origin = "patch" if hits & patched else "upstream"
            enable = {
                key: option["enable"][key]
                for key in ENABLE_KEYS
                if key in option["enable"]
            }
            available[name] = {"source": origin, **_expand(enable, tools)}
            break
        else:
            unavailable[name] = reason or "not supported"
    return available, unavailable
