###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Tests for recovering HLO ops of unattributed collective kernels."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from TraceLens.TraceDiff import jax_collectives as coll
from TraceLens.TraceDiff import jax_hlo_schedule as sched_mod
from TraceLens.TraceDiff import jax_op_executions as opx
from TraceLens.TraceDiff.jax_command_buffers import (
    AMBIGUOUS,
    INFERRED,
    UNRESOLVED,
    KernelResolution,
)

NCCL_GATHER = "ncclDevKernel_AllGather_RING(ncclDevKernelArgsStorage<4096ul>)"
NCCL_SCATTER = "ncclDevKernel_ReduceScatter_RING(ncclDevKernelArgsStorage<4096ul>)"
COMM_CLASS = "Communication rccl/nccl"
MODULE = "jit_m"


def program(second_scope="jit(s)/ag_b"):
    """A scheduled program.

    The entry runs ``all-gather-start.1`` (scope ``ag_a``, done at slot 3),
    ``all-gather-start.2`` (scope ``second_scope``, never awaited), and a
    ``reduce-scatter-start.4`` without a done. A while body runs two collectives,
    ``all-gather-start.3`` and ``all-gather-start.8``. The main stream is
    ``fusion.1``, ``fusion.2``, ``fusion.3`` in the entry and ``fusion.9`` in the body.
    """
    return f"""HloModule jit_m, is_scheduled=true

%body.7 (p: bf16[4]) -> bf16[4] {{
  %p = bf16[4]{{0}} parameter(0)
  %all-gather-start.3 = (bf16[4]{{0}}, bf16[8]{{0}}) all-gather-start(%p), replica_groups={{{{0,1}}}}, dimensions={{0}}, metadata={{op_name="jit(s)/while/body/ag_loop"}}
  %all-gather-done.3 = bf16[8]{{0}} all-gather-done(%all-gather-start.3), metadata={{op_name="jit(s)/while/body/ag_loop"}}
  %all-gather-start.8 = (bf16[4]{{0}}, bf16[8]{{0}}) all-gather-start(%p), replica_groups={{{{0,1}}}}, dimensions={{0}}, metadata={{op_name="jit(s)/while/body/ag_loop2"}}
  %all-gather-done.8 = bf16[8]{{0}} all-gather-done(%all-gather-start.8), metadata={{op_name="jit(s)/while/body/ag_loop2"}}
  ROOT %fusion.9 = bf16[4]{{0}} fusion(%p), kind=kLoop, calls=%fn, metadata={{op_name="jit(s)/while/body/add"}}
}}

ENTRY %main.1 (a: bf16[4]) -> bf16[4] {{
  %a = bf16[4]{{0}} parameter(0)
  %all-gather-start.1 = (bf16[4]{{0}}, bf16[8]{{0}}) all-gather-start(%a), replica_groups={{{{0,1}}}}, dimensions={{0}}, metadata={{op_name="jit(s)/ag_a"}}
  %fusion.1 = bf16[4]{{0}} fusion(%a), kind=kLoop, calls=%fn, metadata={{op_name="jit(s)/add"}}
  %all-gather-done.1 = bf16[8]{{0}} all-gather-done(%all-gather-start.1), metadata={{op_name="jit(s)/ag_a"}}
  %fusion.2 = bf16[4]{{0}} fusion(%fusion.1), kind=kLoop, calls=%fn, metadata={{op_name="jit(s)/add2"}}
  %all-gather-start.2 = (bf16[4]{{0}}, bf16[8]{{0}}) all-gather-start(%fusion.2), replica_groups={{{{0,1}}}}, dimensions={{0}}, metadata={{op_name="{second_scope}"}}
  %reduce-scatter-start.4 = (bf16[8]{{0}}, bf16[4]{{0}}) reduce-scatter-start(%fusion.2), replica_groups={{{{0,1}}}}, metadata={{op_name="jit(s)/rs"}}
  ROOT %fusion.3 = bf16[4]{{0}} fusion(%fusion.2), kind=kLoop, calls=%fn, metadata={{op_name="jit(s)/add3"}}
}}
"""


def schedule(second_scope="jit(s)/ag_b"):
    return sched_mod.parse_schedule(program(second_scope))


def kernel(uid, hlo_op, ts, dur=5, *, tid=1, pid=1, cat="kernel", klass=None):
    """A main-stream kernel of the module, attributed to ``hlo_op``."""
    return {
        "UID": uid,
        "name": f"fusion_{uid}",
        "cat": cat,
        "pid": pid,
        "tid": tid,
        "ts": ts,
        "dur": dur,
        "gpu_kernel_op_cat": klass or "Uncategorized Events/XLA",
        "args": {"hlo_module": MODULE, "hlo_op": hlo_op, "scope_range_id": uid},
        "metadata": {"output": "x", "operands": []},
    }


def comm(uid, tag, ts, dur, scope, *, kernel_name=NCCL_GATHER, pid=1, module=MODULE):
    """An unattributed collective kernel on the communication stream."""
    return {
        "UID": uid,
        "name": kernel_name,
        "cat": "kernel",
        "pid": pid,
        "tid": 7,
        "ts": ts,
        "dur": dur,
        "gpu_kernel_op_cat": COMM_CLASS,
        "args": {"hlo_module": module, "hlo_op": tag, "name": scope},
    }


def main_stream():
    """The entry's main-stream kernels."""
    return [
        kernel(1, "fusion.1", 0.0),
        kernel(2, "fusion.2", 100.0),
        kernel(3, "fusion.3", 110.0),
    ]


def loop_body(first_uid, count):
    """``count`` loop iterations, each a body kernel 50 us after its start."""
    return [kernel(first_uid + i, "fusion.9", 1050.0 + 100.0 * i) for i in range(count)]


def resolve(events, sched=None):
    sched = sched or schedule()
    return coll.resolve_collectives(events, sched, 1, MODULE)


# --------------------------------------------------------------------- tests


def test_each_collective_resolves_to_the_start_that_launched_it():
    events = main_stream() + loop_body(1000, 40)
    # Entry collectives: one per scope, the reduce-scatter has no done to wait for.
    events += [
        comm(10, "all-gather.1.1", 10.0, 20.0, "jit(s)/ag_a"),
        comm(11, "all-gather.1.1", 200.0, 5.0, "jit(s)/ag_a"),
        comm(
            12, "reduce-scatter.7.1", 200.0, 5.0, "jit(s)/rs", kernel_name=NCCL_SCATTER
        ),
    ]
    # The loop body runs 40 times. One tag names its scope exactly; the other only
    # gives the scope "jit(s)", which also fits the entry, and is placed in the body
    # by its 40 occurrences and then takes the body's remaining start.
    for i in range(40):
        start = 1000.0 + 100.0 * i
        events += [
            comm(2000 + i, "all-gather.3.1", start, 10.0, "jit(s)/while/body/ag_loop"),
            comm(3000 + i, "all-gather.5.1", start, 10.0, "jit(s)"),
        ]
    res = resolve(events)
    assert res[10] == KernelResolution(INFERRED, ("all-gather-start.1",))
    assert res[11].instruction == "all-gather-start.1"
    assert res[12].instruction == "reduce-scatter-start.4"
    assert {res[2000 + i].instruction for i in range(40)} == {"all-gather-start.3"}
    assert {res[3000 + i].instruction for i in range(40)} == {"all-gather-start.8"}


@pytest.mark.parametrize("cap", [coll.MAX_ASSIGNMENTS, 1])
def test_collectives_that_several_starts_fit_stay_ambiguous(monkeypatch, cap):
    # Two tags and two starts of one scope: either tag could be either start. With a
    # cap of 1 the assignments cannot all be listed, and each tag keeps its own fits.
    monkeypatch.setattr(coll, "MAX_ASSIGNMENTS", cap)
    events = main_stream() + [
        comm(10, "all-gather.1.1", 200.0, 5.0, "jit(s)/ag_a"),
        comm(11, "all-gather.1.2", 200.0, 5.0, "jit(s)/ag_a"),
    ]
    res = resolve(events, schedule(second_scope="jit(s)/ag_a"))
    for uid in (10, 11):
        assert res[uid].kind == AMBIGUOUS
        assert res[uid].candidates == ("all-gather-start.1", "all-gather-start.2")
        assert res[uid].instruction is None


@pytest.mark.parametrize(
    "events",
    [
        # Ends before fusion.2, so a start placed after fusion.2 cannot have launched it.
        [comm(10, "all-gather.2.1", 20.0, 10.0, "jit(s)/ag_b")],
        # Still running after the main stream passed the done that waits for it.
        [comm(10, "all-gather.1.1", 50.0, 80.0, "jit(s)/ag_a")],
        # Two tags that fit the same single start: one of them cannot be placed.
        [
            comm(10, "all-gather.1.1", 10.0, 20.0, "jit(s)/ag_a"),
            comm(10 + 1, "all-gather.1.2", 10.0, 20.0, "jit(s)/ag_a"),
        ],
        # Three occurrences match neither the entry (once) nor the body (40 times).
        loop_body(1000, 3)
        + [comm(10, "all-gather.6.1", 1000.0 + i, 10.0, "jit(s)") for i in range(3)],
        # A collective on another device is not this device's.
        [comm(10, "all-gather.1.1", 200.0, 5.0, "jit(s)/ag_a", pid=2)],
    ],
    ids=[
        "too-late",
        "outlives-done",
        "competing-tags",
        "no-trip-count",
        "other-device",
    ],
)
def test_collectives_no_start_explains_are_left_unresolved(events):
    res = resolve(main_stream() + events)
    assert res.get(10, KernelResolution(UNRESOLVED)) == KernelResolution(UNRESOLVED)
    assert res.get(11, KernelResolution(UNRESOLVED)) == KernelResolution(UNRESOLVED)


@pytest.mark.parametrize(
    "trace, instruction, expected",
    [
        ("jit(s)/ag", "jit(s)/ag", True),
        ("jit(s)", "jit(s)/ag", True),  # a whole-segment prefix
        ("jit(s)/a", "jit(s)/ab", False),  # but not a partial segment
        ("jit(s)/...dot", "jit(s)/x/dot_general", True),  # abbreviated by the trace
        ("a'b", "a\\'b", True),  # HLO escapes quotes, the trace does not
        (None, "jit(s)", False),
        ("jit(s)", None, False),
    ],
)
def test_scopes_match_when_the_trace_abbreviates_the_op_name(
    trace, instruction, expected
):
    assert coll.scope_matches(trace, instruction) is expected


# ------------------------------------------------- recovered ops in the diff


def _window(events):
    """A module execution covering all the events."""
    module = {
        "name": "jit_m(7)",
        "pid": 1,
        "ts": 0.0,
        "dur": 10000.0,
        "thread": {"thread_name": "XLA Modules"},
    }
    return [module] + events


def _collect(events, ops, sched):
    tree = SimpleNamespace(events=_window(events), hlo_ops={MODULE: ops})
    analyzer = SimpleNamespace(tree=tree, pb_file_name="/t.xplane.pb")
    with patch.object(opx, "find_hlo_proto", return_value="/x.pb"), patch.object(
        opx, "read_hlo_op_scopes", return_value={}
    ), patch.object(opx, "read_hlo_schedule", return_value=sched):
        found, _ = opx.collect_op_executions(analyzer, module=MODULE, device=1)
    return [op for op in found if op.op_class == COMM_CLASS]


def _meta(shape):
    return {"output": f"({shape})", "operands": [shape]}


def test_a_pinned_collective_becomes_the_op_it_came_from():
    events = main_stream() + [comm(10, "all-gather.1.1", 10.0, 20.0, "jit(s)/ag_a")]
    ops = {"%all-gather-start.1": _meta("bf16[8]{0}")}
    (pinned,) = _collect(events, ops, schedule())
    assert (pinned.hlo_op, pinned.resolution) == ("all-gather-start.1", INFERRED)
    assert pinned.scope == "jit(s)/ag_a" and pinned.shapes is not None
    # Without metadata for the start, the kernel stays as the trace recorded it.
    assert _collect(events, {}, schedule())[0].resolution is None
    # A collective no start explains is left as the trace recorded it.
    too_late = main_stream() + [comm(11, "all-gather.2.1", 20.0, 10.0, "jit(s)/ag_b")]
    assert _collect(too_late, ops, schedule())[0].resolution is None


@pytest.mark.parametrize(
    "second_shape, resolution, hlo_op, has_shapes",
    [
        ("bf16[8]{0}", opx.SHAPE_ONLY, "all-gather.1.1", True),
        ("bf16[16]{0}", opx.SCOPE_ONLY, None, False),
    ],
)
def test_an_ambiguous_collective_keeps_what_its_candidates_agree_on(
    second_shape, resolution, hlo_op, has_shapes
):
    events = main_stream() + [comm(10, "all-gather.1.1", 200.0, 5.0, "jit(s)/ag_a")]
    ops = {
        "%all-gather-start.1": _meta("bf16[8]{0}"),
        "%all-gather-start.2": _meta(second_shape),
    }
    (op,) = _collect(events, ops, schedule(second_scope="jit(s)/ag_a"))
    assert (op.resolution, op.hlo_op) == (resolution, hlo_op)
    assert op.scope == "jit(s)/ag_a"
    assert (op.shapes is not None) == has_shapes
