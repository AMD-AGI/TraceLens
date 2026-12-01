###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""ATOM: ``--mark-trace`` and ``ATOM_PROFILER_MORE`` are stock; detailed
annotations are upstream from 2026-07-22 builds or come from the patch."""

from __future__ import annotations

from ._common import Context, Layer

_ENVS = "atom/utils/envs.py"


def layer(ctx: Context) -> Layer:
    out = Layer()
    out.args.append("--mark-trace")
    out.env["ATOM_PROFILER_MORE"] = "1"
    if "ATOM_ENABLE_DETAILED_ANNOTATION" in ctx.source(_ENVS):
        out.env["ATOM_ENABLE_DETAILED_ANNOTATION"] = "1"
        out.ready = True
    else:
        out.degraded.append("detailed annotations: not supported by this ATOM")
    return out
