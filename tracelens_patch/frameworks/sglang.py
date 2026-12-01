###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""SGLang: environment variables, one server flag and profile-request fields.

Kernel shapes come from ``kernel_shape_tool``, not from the patch-based
``shape_discovery`` request field or ``--enable-shape-discovery-for-cuda-graph-profile``,
so neither is ever set.
"""

from __future__ import annotations

from ._common import Context, Layer, add_kernel_shape_tool, first_field, has_field

_SERVER_ARGS = ("sglang/srt/server_args.py", "sglang/srt/arg_groups/fields/*.py")
_IO_STRUCT = "sglang/srt/managers/io_struct.py"


def layer(ctx: Context) -> Layer:
    out = Layer()
    out.env.update(
        SGLANG_PROFILE_WITH_STACK="True",
        SGLANG_PROFILE_RECORD_SHAPES="True",
        SGLANG_GRAPH_BATCH_CAPTURE="True",
    )

    server_args = ctx.source(*_SERVER_ARGS)
    if has_field(server_args, "enable_profile_cuda_graph"):
        if ctx.has_flag("--disable-cuda-graph"):
            out.notes.append(
                "graph capture: skipped, the server runs with --disable-cuda-graph"
            )
        else:
            out.args.append("--enable-profile-cuda-graph")
    else:
        out.degraded.append(
            "graph capture: --enable-profile-cuda-graph is not supported"
        )

    io_struct = ctx.source(_IO_STRUCT)
    annotation = first_field(
        io_struct, ("roofline_annotations", "detailed_annotations")
    )
    if annotation:
        out.profile_request[annotation] = True
    else:
        out.degraded.append("detailed annotations: not supported by this SGLang")
    for name in ("with_stack", "record_shapes"):
        if has_field(io_struct, name):
            out.profile_request[name] = True

    add_kernel_shape_tool(out, ctx)
    out.ready = annotation is not None
    return out
