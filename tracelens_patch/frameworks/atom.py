###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""ATOM: ``--mark-trace`` and ``ATOM_PROFILER_MORE`` are stock; detailed
annotations are upstream from 2026-07-22 builds or come from the patch."""

from __future__ import annotations

from ._common import Context, Layer, add_shape_profiler

_ENVS = "atom/utils/envs.py"


def layer(ctx: Context) -> Layer:
    out = Layer()
    out.args.append("--mark-trace")
    out.env["ATOM_PROFILER_MORE"] = "1"
    envs = ctx.source(_ENVS)
    if "ATOM_PROFILER_RECORD_SHAPES" in envs:
        out.env["ATOM_PROFILER_RECORD_SHAPES"] = "1"
    add_shape_profiler(out, ctx)
    if "ATOM_ENABLE_DETAILED_ANNOTATION" in envs:
        out.env["ATOM_ENABLE_DETAILED_ANNOTATION"] = "1"
        out.ready = True
    else:
        out.degraded.append("detailed annotations: not supported by this ATOM")
    return out
