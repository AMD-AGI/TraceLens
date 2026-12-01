###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Version range matching for manifest entries.

Ranges compare release numbers only, so ``0.5.17.post1`` matches ``0.5.17``;
use ``exact`` to tell such builds apart.
"""

from __future__ import annotations

import re
from typing import Mapping, Optional, Tuple

_RELEASE = re.compile(r"^\s*v?(\d+(?:\.\d+)*)")


def release(version: Optional[str]) -> Optional[Tuple[int, ...]]:
    """Return the release numbers of ``version``, or None when it has none."""
    if not version:
        return None
    match = _RELEASE.match(version)
    if not match:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def _padded(left: Tuple[int, ...], right: Tuple[int, ...]):
    width = max(len(left), len(right))
    return left + (0,) * (width - len(left)), right + (0,) * (width - len(right))


def compare(left: Tuple[int, ...], right: Tuple[int, ...]) -> int:
    a, b = _padded(left, right)
    return (a > b) - (a < b)


def matches(version: Optional[str], spec: Mapping[str, str]) -> bool:
    """Match ``exact``, ``min`` (inclusive), ``below`` (exclusive) or ``any``."""
    if spec.get("any"):
        return True
    if "exact" in spec:
        return version is not None and version.strip() == spec["exact"]
    parsed = release(version)
    if parsed is None:
        return False
    if "min" in spec and compare(parsed, release(spec["min"])) < 0:
        return False
    if "below" in spec and compare(parsed, release(spec["below"])) >= 0:
        return False
    return True
