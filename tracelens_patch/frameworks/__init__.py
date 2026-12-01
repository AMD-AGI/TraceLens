###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Per-framework manifests and launch recipes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from . import atom, sglang, vllm, xdit

RECIPES = {"vllm": vllm, "sglang": sglang, "atom": atom, "xdit": xdit}
MANIFESTS = Path(__file__).resolve().parent.parent / "manifests"


def names():
    return sorted(RECIPES)


def manifest(framework: str) -> Dict[str, Any]:
    return json.loads((MANIFESTS / f"{framework}.json").read_text())


def recipe(framework: str):
    return RECIPES[framework]
