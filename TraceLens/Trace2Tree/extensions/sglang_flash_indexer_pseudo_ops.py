###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Inject stable indexer pseudo ops off SGLang/aiter python owners.

Covers:
  - pa_mqa_logits_fp4 → pseudo_pa_mqa_logits_fp4
  - quantize_fp4_indexer_tensor → pseudo_quantize_fp4_indexer
  - fused_k_norm_rope flashmla → fused_k_norm_rope_q_flashmla
"""

import re
import logging

from .pseudo_ops_utils import (
    inject_pseudo_op_wrap_children,
)

logger = logging.getLogger(__name__)

MQA_OWNER_RE = re.compile(r"pa_mqa_logits_fp4\.py\(\d+\):\s*flydsl_pa_mqa_logits_fp4\b")
QUANT_OWNER_RE = re.compile(r"fp4_indexer\.py\(\d+\):\s*quantize_fp4_indexer_tensor\b")
FLASHMLA_OWNER_RE = re.compile(
    r"(?:elementwise(?:_hip)?\.py\(\d+\):\s*fused_k_norm_rope_flashmla"
    r"(?:_with_q)?\b)"
)

# Geometry stamps when Synthetic Ops lack Input Dims (overridable via args).
_INDEXER_GEOM = {
    "index_n_heads": 64,
    "index_head_dim": 128,
    "index_topk": 512,
}
_FLASHMLA_GEOM = {"d_h": 512, "rope_dim": 64}


def create_pseudo_ops_sglang_flash_indexer(trace_tree):
    _inject_named_owners(
        trace_tree,
        MQA_OWNER_RE,
        "pseudo_pa_mqa_logits_fp4",
        extra=dict(_INDEXER_GEOM),
    )
    _inject_named_owners(
        trace_tree,
        QUANT_OWNER_RE,
        "pseudo_quantize_fp4_indexer",
        extra=dict(_INDEXER_GEOM),
    )
    _inject_named_owners(
        trace_tree,
        FLASHMLA_OWNER_RE,
        "fused_k_norm_rope_q_flashmla",
        extra=dict(_FLASHMLA_GEOM),
    )


def _inject_named_owners(trace_tree, pattern, pseudo_name, extra=None):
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
        inject_pseudo_op_wrap_children(
            trace_tree,
            owner,
            pseudo_name,
            shape_donor_evt=owner,
            extra_args=dict(extra or {}),
        )
        logger.info("Injected %s under %s", pseudo_name, owner.get("name"))
