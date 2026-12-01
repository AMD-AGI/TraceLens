###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""vLLM: everything is set through ``ProfilerConfig`` fields."""

from __future__ import annotations

from .. import versions
from ._common import PATCHED, Context, Layer, add_shape_profiler, first_field, has_field

_CONFIG_SOURCES = (
    "vllm/config/profiler.py",
    "vllm/config/__init__.py",
    "vllm/config.py",
)
_DETAIL_FIELDS = (
    "detailed_trace_annotation",
    "torch_profiler_record_shapes",
    "torch_profiler_with_stack",
)


def layer(ctx: Context) -> Layer:
    out = Layer()
    source = ctx.source(*_CONFIG_SOURCES)
    if "class ProfilerConfig" not in source:
        out.degraded.append(
            "vLLM has no ProfilerConfig; no TraceLens detail can be set"
        )
        return out
    for name in _DETAIL_FIELDS:
        if has_field(source, name):
            out.profiler_config[name] = True
        else:
            out.degraded.append(f"{name}: not supported by this vLLM")

    capture = first_field(
        source, ("capture_torch_profiler", "capture_torch_profiler_dir")
    )
    if capture and ctx.has_flag("--enforce-eager"):
        out.notes.append("graph capture: skipped, the server runs with --enforce-eager")
    elif capture == "capture_torch_profiler_dir":
        out.profiler_config_dirs[capture] = "capture_traces"
    elif capture:
        out.profiler_config["capture_torch_profiler"] = True
        release = versions.release(ctx.version)
        if (
            release is not None
            and versions.compare(release, (0, 26)) >= 0
            and ctx.patch_status not in PATCHED
        ):
            out.degraded.append(
                "graph capture: V2 model runner and encoder captures need the "
                "TraceLens patch, which is not applied"
            )
    else:
        out.degraded.append("graph capture: not supported by this vLLM")

    add_shape_profiler(out, ctx)
    out.ready = "detailed_trace_annotation" in out.profiler_config
    return out
