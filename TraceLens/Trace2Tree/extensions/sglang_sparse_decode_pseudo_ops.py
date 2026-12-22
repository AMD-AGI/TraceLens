###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""SGLang Flash sparse paged-decode → existing pseudo_v4_paged_decode_* models.

Flash SGLang launches `_pa_decode_sparse_*` (and optional
`_aiter_sparse_decode_reduce`) under python owners in
`aiter/.../pa_decode_sparse.py` / `aiter_sparse_decode_reduce.py`, not under
ATOM `sparse_attn_v4_paged_decode`. This injector bridges those owners to the
mode-specific V4 paged-decode pseudo ops already modeled on main.

The mode (SWA / CSA / HCA) is read from the kernels of the enclosing
``aiter::v4_attention_with_output`` op, using the same helpers as the ATOM
injector in ``v4_paged_decode_pseudo_ops``. The sparse-decode kernels do not
carry the mode in their names, so an owner with no such ancestor is skipped
rather than assumed to be SWA.
"""

import os
import re
import logging

from .pseudo_ops_utils import inject_pseudo_op_wrap_children
from .v4_paged_decode_pseudo_ops import (
    V4_ATTN_OP_NAME,
    _detect_v4_mode,
    _find_v4_attn_ancestor,
    _kernel_names_under,
)

logger = logging.getLogger(__name__)

SPARSE_OWNER_RE = re.compile(
    r"pa_decode_sparse\.py\(\d+\):\s*(?:_pa_decode_sparse_gfx950_gluon|pa_decode_sparse)\b"
)
REDUCE_OWNER_RE = re.compile(
    r"aiter_sparse_decode_reduce\.py\(\d+\):\s*aiter_sparse_split_reduce\b"
)
# Also accept hip_flash_mla owners that wrap the decode forward.
FLASH_MLA_OWNER_RE = re.compile(
    r"hip_flash_mla\.py\(\d+\):\s*aiter_sparse_decode_fwd\b"
)


def create_pseudo_ops_sglang_sparse_decode(trace_tree):
    """Inject pseudo_v4_paged_decode_{mode} under each sparse-decode owner.

    Mode (swa/csa/hca) comes from the enclosing v4_attention_with_output's
    kernels; no model-name branching. Optional ``TL_TP`` stamps
    tensor-parallel width when set.
    """
    owners = _find_owners(trace_tree)
    if not owners:
        logger.warning("No SGLang sparse-decode python owners found")
        return

    tp = _safe_int(os.environ.get("TL_TP"), default=1)
    owners.sort(key=lambda e: (e.get("pid", 0), e.get("tid", 0), e.get("ts", 0)))
    logger.info(
        "Processing %d SGLang sparse-decode owners (tp=%s)",
        len(owners),
        tp,
    )
    for call_idx, owner in enumerate(owners):
        _inject_owner(trace_tree, owner, tp, call_idx)


def _find_owners(trace_tree):
    matched = []
    for name, uids in trace_tree.name2event_uids.items():
        if not (
            SPARSE_OWNER_RE.search(name)
            or REDUCE_OWNER_RE.search(name)
            or FLASH_MLA_OWNER_RE.search(name)
        ):
            continue
        for uid in uids:
            evt = trace_tree.get_UID2event(uid)
            if evt.get("cat") in {"python_function", "python_func"}:
                matched.append(evt)
    # Prefer the gluon/pa_decode_sparse owners; keep reduce-only owners that
    # are not already under a sparse owner we will wrap.
    sparse_first = [
        e
        for e in matched
        if SPARSE_OWNER_RE.search(e.get("name", ""))
        or FLASH_MLA_OWNER_RE.search(e.get("name", ""))
    ]
    return _outermost(trace_tree, sparse_first or matched)


def _outermost(trace_tree, owners):
    """Drop owners nested inside another owner.

    ``inject_pseudo_op_wrap_children`` wraps a whole subtree, so wrapping both an
    owner and the owner it calls would give two pseudo ops over the same kernels.
    """
    owner_uids = {e.get("UID") for e in owners}
    kept = []
    for owner in owners:
        cur = trace_tree.get_parent_event(owner)
        while cur is not None and cur.get("UID") not in owner_uids:
            cur = trace_tree.get_parent_event(cur)
        if cur is None:
            kept.append(owner)
    return kept


def _safe_int(value, default=None):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _inject_owner(trace_tree, owner, tp, call_idx):
    if not owner.get("children") and not owner.get("gpu_events"):
        logger.warning(
            "SGLang sparse-decode owner UID %s has no children/gpu_events; skip",
            owner.get("UID"),
        )
        return
    # Avoid double-inject if a V4 pseudo is already the sole child.
    children = owner.get("children") or []
    if len(children) == 1:
        child = trace_tree.get_UID2event(children[0])
        if child and str(child.get("name", "")).startswith("pseudo_v4_paged_decode_"):
            return

    v4_attn_evt = _find_v4_attn_ancestor(trace_tree, owner)
    if v4_attn_evt is None:
        logger.warning(
            "No %s ancestor for sparse-decode owner UID %s; skip (mode unknown)",
            V4_ATTN_OP_NAME,
            owner.get("UID"),
        )
        return
    kernel_names = _kernel_names_under(trace_tree, v4_attn_evt)
    if not kernel_names:
        logger.warning(
            "No GPU kernels under %s UID %s; skip (mode unknown)",
            V4_ATTN_OP_NAME,
            v4_attn_evt.get("UID"),
        )
        return
    mode = _detect_v4_mode(kernel_names)
    # Stamp mode/tp only — paged-decode models use their own geometry defaults
    # when v4_model_name is absent (no TL_MODEL / DeepSeek name branching here).
    extra_args = {
        "v4_mode": mode,
        "v4_call_index": call_idx,
        "v4_tp": tp,
        "sglang_sparse_decode": True,
    }
    inject_pseudo_op_wrap_children(
        trace_tree,
        owner,
        f"pseudo_v4_paged_decode_{mode}",
        shape_donor_evt=owner,
        extra_args=extra_args,
    )
