###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Inject stable Flash SGLang pseudo ops for mHC / MXFP8 / router / RMSNorm.

Python owners (from Flash decode captures) are wrapped so Synthetic Op launches
gain a FLOPs-capable cpu_op name. The injector stamps only what the call itself
carries: the token count of the step that contains it. Hidden size, expert count
and stream count are not stamped, so these ops report no FLOPs or bytes until a
source for them exists (the owner has no Input Dims on graph-capture paths).
"""

import re
import logging

from .pseudo_ops_utils import inject_pseudo_op_wrap_children

logger = logging.getLogger(__name__)

HC_BOUNDARY_RE = re.compile(
    r"(?:mhc_boundary_hip\.py\(\d+\):\s*(?:hc_boundary_fused|_hc_boundary_partials)"
    r"|deepseek_v4_fused_mhc\.py\(\d+\):\s*hc_boundary)\b"
)
HC_SINKHORN_RE = re.compile(
    r"mhc_boundary_hip\.py\(\d+\):\s*hc_mix_reduce_sinkhorn_vec\b"
)
RMSNORM_FQ_RE = re.compile(
    r"rmsnorm_fake_quant_amd_gfx95\.py\(\d+\):\s*rmsnorm_fake_quant_fp8\b"
)
ROUTER_GEMV_RE = re.compile(
    r"rocm_router_gate\.py\(\d+\):\s*rocm_router_gemv_split_k\b"
)
ROUTER_GATE_RE = re.compile(r"rocm_router_gate\.py\(\d+\):\s*rocm_router_gate\b")
MXFP8_RE = re.compile(
    r"mxfp8_native_amd_gfx95\.py\(\d+\):\s*mxfp8_native_blockscaled_linear\b"
)


def create_pseudo_ops_sglang_flash_misc(trace_tree):
    annotation_events = [
        e for e in trace_tree.events if "user_annotation" in (e.get("cat") or "")
    ]
    for pattern, pseudo_name in (
        (HC_BOUNDARY_RE, "pseudo_hc_boundary"),
        (HC_SINKHORN_RE, "pseudo_hc_mix_reduce_sinkhorn"),
        (RMSNORM_FQ_RE, "pseudo_rmsnorm_fake_quant_fp8"),
        (ROUTER_GEMV_RE, "pseudo_router_gemv_split_k"),
        (ROUTER_GATE_RE, "pseudo_router_gate"),
        (MXFP8_RE, "pseudo_mxfp8_gemv"),
    ):
        _wrap(trace_tree, pattern, pseudo_name, annotation_events)


def _call_tokens(owner, annotation_events):
    """Token count of the step that contains ``owner``, or None when it has none."""
    from TraceLens.Trace2Tree.trace_to_tree import covering_user_annotation
    from TraceLens.TraceUtils.utils.annotation_utils import IterationAnnotation

    ann = owner.get("annotation")
    if not ann or ann == "NA":
        ann = covering_user_annotation(owner, annotation_events)
    try:
        stats = IterationAnnotation(str(ann)).chunk_stats()
    except (ValueError, TypeError, KeyError, AttributeError, NotImplementedError):
        return None
    return int(stats.get("c_sq", 0) + stats.get("g_sq", 0)) or None


def _wrap(trace_tree, pattern, pseudo_name, annotation_events):
    owners = []
    for name, uids in trace_tree.name2event_uids.items():
        if not pattern.search(name):
            continue
        for uid in uids:
            evt = trace_tree.get_UID2event(uid)
            if evt.get("cat") in {"python_function", "python_func"}:
                owners.append(evt)
    for owner in owners:
        children = owner.get("children") or []
        if len(children) == 1:
            child = trace_tree.get_UID2event(children[0])
            if child and child.get("name") == pseudo_name:
                continue
        if not children and not owner.get("gpu_events"):
            continue
        tokens = _call_tokens(owner, annotation_events)
        inject_pseudo_op_wrap_children(
            trace_tree,
            owner,
            pseudo_name,
            shape_donor_evt=owner,
            extra_args={"M": tokens, "num_tokens": tokens} if tokens else {},
        )
        logger.info("Injected %s under %s", pseudo_name, owner.get("name"))
