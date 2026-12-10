###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Align the op executions of two JAX traces.

Anchor ops (GEMM, attention, collectives, ...) are aligned one to one, separately
for each op class: the order of ops *within* a class is stable across backends,
while the interleaving of classes (concurrent streams) is not. Everything else
(fusions, elementwise ops) is rolled up by HLO scope, because backends fuse those
ops differently and a one-to-one match would be noise.
"""

import collections
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .jax_op_executions import GENERIC_COLLECTIVE, JaxOpExecution

UNATTRIBUTED = "(no scope)"

TIER_SCOPE_SHAPE = "scope+shape"
TIER_SHAPE = "shape"
TIER_SCOPE = "scope"
TIER_CLASS = "class"


@dataclass
class OpPair:
    """A baseline op, a variant op, or both, with how confidently they match."""

    baseline: Optional[JaxOpExecution]
    variant: Optional[JaxOpExecution]
    tier: Optional[str] = None


@dataclass
class ScopeRegion:
    """The non-anchor ops of one scope, summed per trace."""

    scope: str
    baseline_count: int = 0
    variant_count: int = 0
    baseline_time_us: float = 0.0
    variant_time_us: float = 0.0


def _same_signature(a: JaxOpExecution, b: JaxOpExecution) -> bool:
    return a.signature is not None and a.signature == b.signature


def _same_scope(a: JaxOpExecution, b: JaxOpExecution) -> bool:
    return a.scope is not None and a.scope == b.scope


def _collectives_conflict(a: JaxOpExecution, b: JaxOpExecution) -> bool:
    """Two collectives of known, different types (all-gather vs all-reduce)."""
    generic = {None, GENERIC_COLLECTIVE}
    if a.collective in generic or b.collective in generic:
        return False
    return a.collective != b.collective


def match_score(a: JaxOpExecution, b: JaxOpExecution) -> int:
    """How well two ops match; 0 means they must not be paired.

    Ops of one class pair when their shapes agree, their scopes agree, or either
    side has no HLO metadata (for example kernels inside a CUDA command buffer),
    in which case order within the class is all there is to go on.
    """
    if a.op_class != b.op_class or _collectives_conflict(a, b):
        return 0
    same_sig, same_scope = _same_signature(a, b), _same_scope(a, b)
    unknown_side = not (a.attributed and b.attributed)
    if not (same_sig or same_scope or unknown_side):
        return 0
    same_name = a.hlo_op is not None and a.hlo_op == b.hlo_op
    return 1 + 2 * same_sig + 2 * same_scope + int(same_name)


def match_tier(a: JaxOpExecution, b: JaxOpExecution) -> str:
    same_sig, same_scope = _same_signature(a, b), _same_scope(a, b)
    if same_sig and same_scope:
        return TIER_SCOPE_SHAPE
    if same_sig:
        return TIER_SHAPE
    return TIER_SCOPE if same_scope else TIER_CLASS


def _score_table(seq1: Sequence, seq2: Sequence, score: Callable) -> List[List[int]]:
    best = [[0] * (len(seq2) + 1) for _ in range(len(seq1) + 1)]
    for i in range(1, len(seq1) + 1):
        for j in range(1, len(seq2) + 1):
            pair_score = score(seq1[i - 1], seq2[j - 1])
            diagonal = best[i - 1][j - 1] + pair_score if pair_score else -1
            best[i][j] = max(best[i - 1][j], best[i][j - 1], diagonal)
    return best


def align_sequences(
    seq1: Sequence, seq2: Sequence, score: Callable
) -> List[Tuple[Optional[int], Optional[int]]]:
    """Order-preserving alignment that maximises the total pair score.

    Returns ``(i, j)`` index pairs in order; ``None`` marks an unmatched side.
    """
    best = _score_table(seq1, seq2, score)
    pairs, i, j = [], len(seq1), len(seq2)
    while i > 0 or j > 0:
        pair_score = score(seq1[i - 1], seq2[j - 1]) if i > 0 and j > 0 else 0
        if pair_score and best[i][j] == best[i - 1][j - 1] + pair_score:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and best[i][j] == best[i - 1][j]:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    return pairs[::-1]


def _by_class(ops: Sequence[JaxOpExecution]) -> Dict[str, List[JaxOpExecution]]:
    grouped = collections.defaultdict(list)
    for op in ops:
        if op.is_anchor:
            grouped[op.op_class].append(op)
    return grouped


def align_anchors(
    baseline: Sequence[JaxOpExecution], variant: Sequence[JaxOpExecution]
) -> List[OpPair]:
    """Pair up the anchor ops of the two traces, class by class."""
    base_by_class, var_by_class = _by_class(baseline), _by_class(variant)
    pairs = []
    for op_class in sorted(set(base_by_class) | set(var_by_class)):
        ops1, ops2 = base_by_class.get(op_class, []), var_by_class.get(op_class, [])
        for i, j in align_sequences(ops1, ops2, match_score):
            a = ops1[i] if i is not None else None
            b = ops2[j] if j is not None else None
            tier = match_tier(a, b) if a is not None and b is not None else None
            pairs.append(OpPair(a, b, tier))
    return sorted(pairs, key=_pair_start)


def _pair_start(pair: OpPair) -> float:
    return min(op.start_us for op in (pair.baseline, pair.variant) if op is not None)


def rollup_regions(
    baseline: Sequence[JaxOpExecution], variant: Sequence[JaxOpExecution]
) -> List[ScopeRegion]:
    """Sum the non-anchor ops of each scope, per trace."""
    regions: Dict[str, ScopeRegion] = {}
    for side, ops in (("baseline", baseline), ("variant", variant)):
        for op in ops:
            if op.is_anchor:
                continue
            region = regions.setdefault(
                op.scope or UNATTRIBUTED, ScopeRegion(op.scope or UNATTRIBUTED)
            )
            setattr(region, f"{side}_count", getattr(region, f"{side}_count") + 1)
            attr = f"{side}_time_us"
            setattr(region, attr, getattr(region, attr) + op.time_us)
    return sorted(
        regions.values(),
        key=lambda r: -max(r.baseline_time_us, r.variant_time_us),
    )
