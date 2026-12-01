###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Per-framework manifests: patch sets by version, and capabilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

MANIFESTS = Path(__file__).resolve().parent / "manifests"


def names() -> List[str]:
    return sorted(path.stem for path in MANIFESTS.glob("*.json"))


def load(framework: str) -> Dict[str, Any]:
    return json.loads((MANIFESTS / f"{framework}.json").read_text())
