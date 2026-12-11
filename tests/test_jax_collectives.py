###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Tests for recovering HLO ops of unattributed collective kernels."""

from types import SimpleNamespace

from TraceLens.TraceDiff import jax_collectives as coll
from TraceLens.TraceDiff import jax_hlo_schedule as sched_mod
from TraceLens.TraceDiff import jax_op_executions as opx
from TraceLens.TraceDiff.jax_command_buffers import (
    AMBIGUOUS,
    INFERRED,
    UNRESOLVED,
    KernelResolution,
)
from TraceLens.TraceDiff.jax_hlo_schedule import HloInstruction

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


# ------------------------------------------------------------- scope matching


def test_scope_matches_exact_and_segment_prefix_scopes():
    assert coll.scope_matches("jit(s)/ag", "jit(s)/ag")
    assert coll.scope_matches("jit(s)", "jit(s)/ag")
    assert not coll.scope_matches("jit(s)/a", "jit(s)/ab")


def test_scope_matches_abbreviated_trace_scopes_and_escaped_quotes():
    assert coll.scope_matches("jit(s)/...k,k->/dot", "jit(s)/x/k,k->/dot_general")
    assert coll.scope_matches("a'b", "a\\'b")
    assert not coll.scope_matches("x/...", "jit(s)")


def test_scope_matches_is_false_without_a_scope():
    assert not coll.scope_matches(None, "jit(s)")
    assert not coll.scope_matches("jit(s)", None)
    assert not coll.scope_matches("", "")


def test_trace_scope_reads_args_name_or_none():
    assert coll.trace_scope({"args": {"name": "jit(s)"}}) == "jit(s)"
    assert coll.trace_scope({"args": {}}) is None
    assert coll.trace_scope({}) is None


# -------------------------------------------------------------- event filters


def test_only_unattributed_communication_kernels_of_the_device_are_collectives():
    sched = schedule()
    ok = comm(1, "all-gather.1.1", 0, 5, "jit(s)/ag_a")
    assert coll._is_unattributed_collective(ok, sched, 1, MODULE)
    assert not coll._is_unattributed_collective(ok, sched, 2, MODULE)
    assert not coll._is_unattributed_collective(ok, sched, 1, "other")
    attributed = comm(2, "all-gather-start.1", 0, 5, "jit(s)/ag_a")
    assert not coll._is_unattributed_collective(attributed, sched, 1, MODULE)
    not_comm = kernel(3, "fusion.1", 0.0, klass="GEMM")
    assert not coll._is_unattributed_collective(not_comm, sched, 1, MODULE)
    in_cb = comm(4, "all-gather.1.1", 0, 5, "jit(s)/ag_a")
    in_cb["args"]["hlo_op"] = "command_buffer_7"
    assert not coll._is_unattributed_collective(in_cb, sched, 1, MODULE)
    not_kernel = comm(5, "all-gather.1.1", 0, 5, "jit(s)/ag_a")
    not_kernel["cat"] = "cpu_op"
    assert not coll._is_unattributed_collective(not_kernel, sched, 1, MODULE)


def test_starts_of_lists_collective_starts_per_scheduled_computation():
    starts = coll._starts_of(schedule())
    assert [i.name for i in starts["main.1"]] == [
        "all-gather-start.1",
        "all-gather-start.2",
        "reduce-scatter-start.4",
    ]
    assert [i.name for i in starts["body.7"]] == [
        "all-gather-start.3",
        "all-gather-start.8",
    ]


# ------------------------------------------------------------- resolution


def test_collective_pinned_by_scope_and_timing_is_inferred():
    # Launched after fusion.1 and finished before fusion.2: only start.1 fits.
    events = main_stream() + [
        comm(10, "all-gather.1.1", 10.0, 20.0, "jit(s)/ag_a"),
        comm(11, "all-gather.1.1", 200.0, 5.0, "jit(s)/ag_a"),
    ]
    res = resolve(events)
    assert res[10] == KernelResolution(INFERRED, ("all-gather-start.1",))
    assert res[11].instruction == "all-gather-start.1"


def test_collective_is_unresolved_when_its_timing_fits_no_start():
    # Ends before fusion.2 (slot 4), but start.2 has slot 5: it cannot have launched it.
    events = main_stream() + [comm(10, "all-gather.2.1", 20.0, 10.0, "jit(s)/ag_b")]
    assert resolve(events)[10] == KernelResolution(UNRESOLVED)


def test_collective_still_running_when_its_done_is_passed_is_rejected():
    # Ends at 130, after fusion.2 started at 100 although the main stream waited on
    # all-gather-done.1 (slot 3) first.
    events = main_stream() + [comm(10, "all-gather.1.1", 50.0, 80.0, "jit(s)/ag_a")]
    assert resolve(events)[10] == KernelResolution(UNRESOLVED)


def test_collective_admitted_by_two_starts_of_one_scope_is_ambiguous():
    events = main_stream() + [comm(10, "all-gather.1.1", 200.0, 5.0, "jit(s)/ag_a")]
    res = resolve(events, schedule(second_scope="jit(s)/ag_a"))
    assert res[10].kind == AMBIGUOUS
    assert res[10].candidates == ("all-gather-start.1", "all-gather-start.2")


def test_reduce_scatter_start_without_done_is_admitted_by_timing_alone():
    events = main_stream() + [
        comm(
            10, "reduce-scatter.7.1", 200.0, 5.0, "jit(s)/rs", kernel_name=NCCL_SCATTER
        )
    ]
    assert resolve(events)[10] == KernelResolution(
        INFERRED, ("reduce-scatter-start.4",)
    )


def test_loop_body_collectives_take_the_trip_count_of_their_body():
    # The body runs 40 times and so does its tag; the entry runs once.
    events = main_stream() + loop_body(1000, 40)
    events += [
        comm(
            2000 + i,
            "all-gather.3.1",
            1000.0 + 100.0 * i,
            10.0,
            "jit(s)/while/body/ag_loop",
        )
        for i in range(40)
    ]
    res = resolve(events)
    expected = KernelResolution(INFERRED, ("all-gather-start.3",))
    assert all(res[2000 + i] == expected for i in range(40))


def test_tag_seen_in_several_computations_goes_to_the_one_with_its_trip_count():
    # The scope "jit(s)" fits the entry and the body. Its 40 occurrences fit the body,
    # which runs 40 times, but not the entry, which runs once.
    events = main_stream() + loop_body(1000, 40)
    events += [
        comm(
            2000 + i,
            "all-gather.3.1",
            1000.0 + 100.0 * i,
            10.0,
            "jit(s)/while/body/ag_loop",
        )
        for i in range(40)
    ]
    events += [
        comm(3000 + i, "all-gather.5.1", 1000.0 + 100.0 * i, 10.0, "jit(s)")
        for i in range(40)
    ]
    res = resolve(events)
    assert res[3000].kind == INFERRED
    assert res[3000].instruction == "all-gather-start.8"


def test_tag_matching_no_trip_count_stays_unresolved():
    # Three occurrences match neither the entry (once) nor the body (40 times).
    events = main_stream() + loop_body(1000, 3)
    events += [
        comm(2000 + i, "all-gather.6.1", 1000.0 + 100.0 * i, 10.0, "jit(s)")
        for i in range(3)
    ]
    res = resolve(events)
    assert res[2000] == KernelResolution(UNRESOLVED)


def test_two_tags_competing_for_one_start_stay_unresolved():
    # Both tags fit only all-gather-start.1, which cannot launch both.
    events = main_stream() + [
        comm(10, "all-gather.1.1", 10.0, 20.0, "jit(s)/ag_a"),
        comm(11, "all-gather.1.2", 10.0, 20.0, "jit(s)/ag_a"),
    ]
    res = resolve(events)
    assert res[10] == KernelResolution(UNRESOLVED)
    assert res[11] == KernelResolution(UNRESOLVED)


def test_resolve_collectives_without_collectives_is_empty():
    assert resolve(main_stream()) == {}


def test_kernels_of_other_devices_are_not_resolved():
    events = main_stream() + [
        comm(10, "all-gather.1.1", 200.0, 5.0, "jit(s)/ag_a", pid=2)
    ]
    assert 10 not in resolve(events)


# -------------------------------------------------- assignments and the timeline


def test_assignments_are_injective_and_enumerated():
    a1, a2, b1 = (
        HloInstruction(n, "all-gather-start", "m", 0, "s") for n in ("a1", "a2", "b1")
    )
    solutions = coll._assignments({"a": [a1, a2], "b": [b1, a1]})
    assert sorted(sorted(sol.items()) for sol in solutions) == sorted(
        sorted(d.items())
        for d in [
            {"a": "a1", "b": "b1"},
            {"a": "a2", "b": "b1"},
            {"a": "a2", "b": "a1"},
        ]
    )


def test_assignments_give_up_past_the_cap(monkeypatch):
    monkeypatch.setattr(coll, "MAX_ASSIGNMENTS", 1)
    s = [HloInstruction(n, "all-gather-start", "m", 0, "s") for n in ("a", "b", "c")]
    assert coll._assignments({"x": s[:2], "y": s[:2]}) is None


def test_ambiguous_group_past_the_cap_reports_each_start_as_a_candidate(monkeypatch):
    monkeypatch.setattr(coll, "MAX_ASSIGNMENTS", 1)
    events = main_stream() + [
        comm(10, "all-gather.1.1", 200.0, 5.0, "jit(s)/ag_a"),
        comm(11, "all-gather.1.2", 200.0, 5.0, "jit(s)/ag_a"),
    ]
    res = resolve(events, schedule(second_scope="jit(s)/ag_a"))
    assert res[10].candidates == ("all-gather-start.1", "all-gather-start.2")
    assert res[11].kind == AMBIGUOUS


def test_timeline_ignores_command_buffer_and_foreign_kernels():
    sched = schedule()
    events = [
        kernel(1, "fusion.1", 0.0),
        kernel(2, "command_buffer_3", 5.0),
        kernel(3, "fusion.2", 10.0, pid=2),
        kernel(4, "not_in_schedule", 12.0),
    ]
    timeline = coll._Timeline(events, sched, 1, MODULE)
    assert timeline.times == [0.0]
    assert timeline.first_after(1.0) is None
    assert timeline.first_after(-1.0).name == "fusion.1"
    assert timeline.first_after_slot("main.1", 0.0, 5) is None
    assert timeline.first_after_slot("nowhere", 0.0, 0) is None


def test_done_of_pairs_a_start_with_its_done_only():
    sched = schedule()
    assert (
        coll._done_of(sched.instructions["all-gather-start.1"], sched).name
        == "all-gather-done.1"
    )
    assert coll._done_of(sched.instructions["reduce-scatter-start.4"], sched) is None


def test_admissible_when_the_next_kernel_is_in_another_computation():
    sched = schedule()
    timeline = coll._Timeline(main_stream() + loop_body(1000, 1), sched, 1, MODULE)
    event = comm(1, "all-gather.3.1", 1000.0, 10.0, "jit(s)/while/body/ag_loop")
    # After the collective's end the next kernel (fusion.9 at 1050) is in the body, so
    # the entry's upper bound is not checked against it.
    start = sched.instructions["all-gather-start.1"]
    assert coll._admissible_for_event(event, start, timeline, sched)


# ------------------------------------------------- integration with op executions


def _tree_with_ops(ops):
    return SimpleNamespace(hlo_ops={MODULE: ops})


def _meta(shape):
    return {"output": shape, "operands": [shape]}


def test_resolved_op_pins_name_scope_and_metadata():
    sched = schedule()
    ops = {"%all-gather-start.1": _meta("bf16[8]")}
    event = comm(1, "all-gather.1.1", 0, 5, "jit(s)/ag_a")
    res = KernelResolution(INFERRED, ("all-gather-start.1",))
    assert opx._resolved_op(res, event, sched, ops) == (
        "all-gather-start.1",
        INFERRED,
        "jit(s)/ag_a",
        ops["%all-gather-start.1"],
    )
    assert opx._resolved_op(res, event, sched, {}) is None


def test_resolved_op_keeps_scope_and_shape_of_ambiguous_same_shape_starts():
    sched = schedule()
    ops = {
        "%all-gather-start.1": _meta("bf16[8]"),
        "%all-gather-start.2": _meta("bf16[8]"),
    }
    event = comm(1, "all-gather.1.1", 0, 5, "jit(s)/ag_a")
    res = KernelResolution(AMBIGUOUS, ("all-gather-start.1", "all-gather-start.2"))
    hit = opx._resolved_op(res, event, sched, ops)
    assert hit == (None, opx.SHAPE_ONLY, "jit(s)/ag_a", ops["%all-gather-start.1"])


def test_resolved_op_keeps_only_the_scope_of_ambiguous_starts_with_other_shapes():
    sched = schedule()
    ops = {
        "%all-gather-start.1": _meta("bf16[8]"),
        "%all-gather-start.2": _meta("bf16[16]"),
    }
    event = comm(1, "all-gather.1.1", 0, 5, "jit(s)/ag_a")
    res = KernelResolution(AMBIGUOUS, ("all-gather-start.1", "all-gather-start.2"))
    assert opx._resolved_op(res, event, sched, ops) == (
        None,
        opx.SCOPE_ONLY,
        "jit(s)/ag_a",
        None,
    )
    missing = {"%all-gather-start.1": _meta("bf16[8]")}
    assert opx._resolved_op(res, event, sched, missing) == (
        None,
        opx.SCOPE_ONLY,
        "jit(s)/ag_a",
        None,
    )


def test_resolved_op_ignores_unresolved_and_empty_ambiguous_resolutions():
    sched = schedule()
    event = comm(1, "all-gather.1.1", 0, 5, "jit(s)/ag_a")
    assert opx._resolved_op(KernelResolution(UNRESOLVED), event, sched, {}) is None
    assert opx._resolved_op(KernelResolution(AMBIGUOUS), event, sched, {}) is None


def test_with_resolution_sets_op_only_when_known():
    event = comm(1, "all-gather.1.1", 0, 5, "jit(s)/ag_a")
    untouched = opx._with_resolution(event, {})
    assert untouched is event
    scoped = opx._with_resolution(
        event, {1: (None, opx.SCOPE_ONLY, "jit(s)/ag_a", None)}
    )
    assert scoped["args"]["hlo_op"] == "all-gather.1.1"
    assert scoped["resolution"] == opx.SCOPE_ONLY
    assert scoped["resolved_scope"] == "jit(s)/ag_a"
    pinned = opx._with_resolution(
        event, {1: ("all-gather-start.1", INFERRED, "s", {"m": 1})}
    )
    assert pinned["args"]["hlo_op"] == "all-gather-start.1"
    assert pinned["metadata"] == {"m": 1}


def test_resolve_kernels_without_a_schedule_is_empty():
    assert opx._resolve_kernels(SimpleNamespace(), None, 1, MODULE) == {}
