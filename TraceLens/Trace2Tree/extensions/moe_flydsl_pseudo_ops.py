###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import logging

from .pseudo_ops_utils import inject_pseudo_op_above_cpu_op

logger = logging.getLogger(__name__)


STAGE_WRAPPERS = {
    "pseudo_op::moe_flydsl_stage1": "flydsl_moe_stage1",
    "pseudo_op::moe_flydsl_stage2": "flydsl_moe_stage2",
}

FUSED_MOE_PARENT = "aiter::fused_moe_"

# Stage-1 of the MXFP4 flydsl MoE under the shape-profiler run_a4w4 op.
RUN_A4W4_PARENT = "launcher_shapes::run_a4w4"
MFMA_MOE1_KERNEL_PREFIX = "mfma_moe1_silu_mul"
MFMA_MOE1_PSEUDO_OP = "pseudo_op::mfma_moe1_silu_mul"
_PYTHON_FUNC_CATS = {"python_func", "python_function"}


def create_pseudo_ops_moe_flydsl(trace_tree):
    """
    Create pseudo ops for the two flydsl MoE stages.

    Strategy: look up
    each stage marker in the tree's name index, then walk up the parent chain
    to confirm the stage event lives under an aiter::fused_moe_ ancestor. The
    pseudo op is injected as the new parent of the stage event, inheriting
    Input Dims / Input type / Input Strides / Concrete Inputs / Sequence number
    from the aiter::fused_moe_ donor.

    The extension is a no-op if aiter::fused_moe_ is not in the trace.
    """

    if FUSED_MOE_PARENT not in trace_tree.name2event_uids:
        return

    # Resolve full event names that contain each marker.
    marker_to_event_names = {marker: [] for marker in STAGE_WRAPPERS.values()}
    for name in trace_tree.name2event_uids:
        for marker in marker_to_event_names:
            if name.endswith(": " + marker):
                marker_to_event_names[marker].append(name)

    for pseudo_name, marker in STAGE_WRAPPERS.items():
        matched_names = marker_to_event_names[marker]
        if not matched_names:
            logger.debug(f"No events matching marker {marker!r}")
            continue

        injected = 0
        for ev_name in matched_names:
            for uid in trace_tree.name2event_uids[ev_name]:
                stage_evt = trace_tree.get_UID2event(uid)
                if stage_evt.get("cat") not in _PYTHON_FUNC_CATS:
                    continue
                fused_moe_evt = _find_fused_moe_ancestor(trace_tree, stage_evt)
                if fused_moe_evt is None:
                    continue
                seq_num = fused_moe_evt.get("args", {}).get(
                    "Sequence number", fused_moe_evt["UID"]
                )
                inject_pseudo_op_above_cpu_op(
                    trace_tree,
                    stage_evt,
                    pseudo_name,
                    shape_donor_evt=fused_moe_evt,
                    extra_args={
                        "Sequence number": seq_num,
                        "MoE flydsl stage": marker,
                    },
                )
                injected += 1

        logger.info(f"Injected {injected} {pseudo_name} pseudo ops")


def _find_fused_moe_ancestor(trace_tree, evt: dict):
    """
    Walk up the parent chain from evt and return the nearest aiter::fused_moe_
    ancestor, or None if no such ancestor exists.
    """

    return _find_ancestor(trace_tree, evt, FUSED_MOE_PARENT)


def create_pseudo_ops_mfma_moe1(trace_tree):
    """
    Create a pseudo op for the MXFP4 flydsl MoE stage-1 kernel under
    ``launcher_shapes::run_a4w4``.

    run_a4w4 (recorded by the shape profiler) launches the whole MoE -- quant,
    sort, the ``mfma_moe1_silu_mul_*`` stage-1 kernel, stage-2 and finalize.
    To model stage-1 on its own, the pseudo op is injected as the new parent of
    each stage-1 kernel's launch event, inheriting Input Dims / Input type /
    Input Strides / Concrete Inputs from the enclosing run_a4w4 -- the same
    level as ``pseudo_op::moe_flydsl_stage1`` under aiter::fused_moe_:

        run_a4w4 -> [python frames] -> pseudo op -> launch -> mfma_moe1 kernel

    Stage-1 kernels with no run_a4w4 ancestor carry no shapes and are skipped.
    The extension is a no-op if run_a4w4 is not in the trace.
    """

    if RUN_A4W4_PARENT not in trace_tree.name2event_uids:
        return

    injected = 0
    for evt in list(trace_tree.events):
        if evt.get("cat") != "kernel":
            continue
        if not evt.get("name", "").startswith(MFMA_MOE1_KERNEL_PREFIX):
            continue
        launch_evt = trace_tree.get_parent_event(evt)
        if launch_evt is None:
            continue
        run_evt = _find_ancestor(trace_tree, launch_evt, RUN_A4W4_PARENT)
        if run_evt is None:
            continue
        inject_pseudo_op_above_cpu_op(
            trace_tree, launch_evt, MFMA_MOE1_PSEUDO_OP, shape_donor_evt=run_evt
        )
        injected += 1

    logger.info(f"Injected {injected} {MFMA_MOE1_PSEUDO_OP} pseudo ops")


def _find_ancestor(trace_tree, evt: dict, name: str):
    """Return the nearest ancestor of evt named ``name``, or None."""

    current = trace_tree.get_parent_event(evt)
    while current is not None:
        if current.get("name") == name:
            return current
        current = trace_tree.get_parent_event(current)
    return None
