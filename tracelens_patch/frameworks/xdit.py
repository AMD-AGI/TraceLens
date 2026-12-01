###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""xDiT: the patch adds the capture-phase and stack options to its CLI."""

from __future__ import annotations

from ._common import Context, Layer

_ARG_SOURCES = ("xfuser/config/args.py", "xfuser/config/config.py")


def layer(ctx: Context) -> Layer:
    out = Layer()
    source = ctx.source(*_ARG_SOURCES)
    for flag in ("--profile_capture_phase", "--profile_with_stack"):
        if flag in source:
            out.args.append(flag)
        else:
            out.degraded.append(f"{flag}: not supported by this xDiT")
    out.ready = "--profile_capture_phase" in out.args
    return out
