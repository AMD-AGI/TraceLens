###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Tests for recovering HLO ops of command-buffer kernels from the schedule."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from TraceLens.TraceDiff import jax_command_buffers as cbm
from TraceLens.TraceDiff import jax_hlo_schedule as sched_mod
from TraceLens.TraceDiff import jax_op_executions as opx
from TraceLens.TraceDiff.jax_hlo_schedule import HloInstruction

# A scheduled program: an entry computation with two anchors (fusion.1, fusion.3)
# around a cuBLAS GEMM and a fusion whose body is a fused-attention custom call.
ENTRY_HLO = """HloModule jit_m, is_scheduled=true

%fused_attn (p0: bf16[4]) -> bf16[4] {
  %p0 = bf16[4]{0} parameter(0)
  ROOT %custom-call.9 = bf16[4]{0} custom-call(%p0), custom_call_target="te_fused_attn_backward_ffi", metadata={op_name="jit(s)/attn/custom_partitioning"}
}

ENTRY %main.1 (a: bf16[4]) -> bf16[4] {
  %a = bf16[4]{0} parameter(0)
  %fusion.1 = bf16[4]{0} fusion(%a), kind=kLoop, calls=%fn_add, metadata={op_name="jit(s)/add"}
  %custom-call.1 = bf16[4]{0} custom-call(%fusion.1), custom_call_target="__cublas$lt$matmul", metadata={op_name="jit(s)/dot_general"}
  %dynamic_slice_fusion = bf16[4]{0} fusion(%custom-call.1), kind=kCustom, calls=%fused_attn
  ROOT %fusion.3 = bf16[4]{0} fusion(%dynamic_slice_fusion), kind=kLoop, calls=%fn_add, metadata={op_name="jit(s)/add"}
}
"""

SECOND_GEMM = (
    '  %custom-call.2 = bf16[4]{0} custom-call(%fusion.1), custom_call_target="__cublas$lt$matmul", '
    'metadata={op_name="jit(s)/dot_general_2"}\n'
)

GEMM, ATTN, HELPER = (
    "nvjet_sm103_gemm",
    "cudnn_generated_fmha_bprop",
    "cudnn::fusion::fmha_reduce_head<true>",
)
OUTPUT = "(bf16[4]{0})"
OPERANDS = ["bf16[4]{0}"]


def schedule(two_gemms=False):
    text = ENTRY_HLO
    if two_gemms:
        text = text.replace("  ROOT %fusion.3", SECOND_GEMM + "  ROOT %fusion.3")
    return sched_mod.parse_schedule(text)


def anchor(uid, hlo_op, ts, dur=5, tid=1, pid=1, metadata=True):
    event = {
        "UID": uid,
        "name": hlo_op,
        "cat": "kernel",
        "pid": pid,
        "tid": tid,
        "ts": ts,
        "dur": dur,
        "gpu_kernel_op_cat": "Uncategorized Events/XLA",
        "args": {"hlo_module": "jit_m", "hlo_op": hlo_op, "scope_range_id": uid},
    }
    if metadata:
        event["metadata"] = {"output": OUTPUT, "operands": OPERANDS}
    return event


def cb_kernel(uid, name, ts, cat, scope, dur=2, tid=1, pid=1):
    """A kernel recorded in command buffer 7 (no HLO metadata, as in the trace)."""
    return {
        "UID": uid,
        "name": name,
        "cat": "kernel",
        "pid": pid,
        "tid": tid,
        "ts": ts,
        "dur": dur,
        "gpu_kernel_op_cat": cat,
        "args": {
            "hlo_module": "jit_m",
            "hlo_op": "command_buffer_7",
            "scope_range_id": scope,
            "program_id": "7",
        },
    }


def replay(first_uid, scope, base_ts, names=(GEMM, ATTN, HELPER)):
    """One replay of the three-kernel sequence: GEMM, attention, cuDNN helper."""
    cats = ("GEMM", "FA BWD", "Uncategorized Events/XLA")
    return [
        cb_kernel(first_uid + j, name, base_ts + 10 * j, cat, scope)
        for j, (name, cat) in enumerate(zip(names, cats))
    ]


def events(*, replays=((10, 1, 10.0), (60, 2, 60.0)), with_end=True, extra=()):
    out = [anchor(1, "fusion.1", 0.0)]
    for first_uid, scope, base_ts in replays:
        out += replay(first_uid, scope, base_ts)
    if with_end:
        out.append(anchor(2, "fusion.3", 100.0))
    return out + list(extra)


# ------------------------------------------------------------------ schedule


def test_parse_schedule_records_fusion_body_kernel_and_scope():
    sched = schedule()
    fusion = sched.instructions["dynamic_slice_fusion"]
    assert fusion.opcode == "fusion"
    assert fusion.body_target == "te_fused_attn_backward_ffi"
    assert fusion.body_scope == "jit(s)/attn/custom_partitioning"
    assert fusion.scope is None  # a fusion has no op_name of its own in HLO
    assert sched.instructions["fusion.1"].body_target is None
    assert "fused_attn" in sched.fusion_bodies
    assert sched.scheduled_computation("main.1")
    assert not sched.scheduled_computation("fused_attn")


def test_schedule_slots_and_kernel_names():
    sched = schedule()
    names = [ins.name for ins in sched.slots_between("main.1", 1, 4)]
    assert names == ["custom-call.1", "dynamic_slice_fusion"]
    assert sched.slot_of("custom-call.1") == ("main.1", 2)
    assert sched.slot_of("missing") is None
    assert sched.lookup_kernel_name("custom_call_1") == ["custom-call.1"]
    assert sched.lookup_kernel_name("nope") == []
    assert sched_mod.kernel_name_of("input_reduce_fusion.2") == "input_reduce_fusion_2"
    assert [i.name for i in sched_mod.instructions_named(sched, ["fusion.3", "x"])] == [
        "fusion.3"
    ]


def test_launches_kernel_excludes_trivial_done_and_unmodelled_custom_calls():
    plain = HloInstruction("p", "parameter", "main", 0, "f32[]")
    done = HloInstruction("d", "all-gather-done", "main", 1, "f32[]")
    other = HloInstruction("c", "custom-call", "main", 2, "f32[]", "Sharding")
    gemm = HloInstruction("g", "custom-call", "main", 3, "f32[]", "__cublas$lt$matmul")
    assert not plain.launches_kernel and not done.launches_kernel
    assert not other.launches_kernel and gemm.launches_kernel
    assert not HloInstruction("c", "custom-call", "main", 4, "f32[]").launches_kernel


def test_read_hlo_schedule_parses_the_text_of_the_dumped_program(tmp_path):
    proto = tmp_path / "jit_m(7).hlo_proto.pb"
    proto.write_bytes(b"proto")
    sched_mod.read_hlo_schedule.cache_clear()
    with patch.object(
        sched_mod, "hlo_module_bytes", return_value=b"module"
    ), patch.object(sched_mod, "_hlo_text_with_metadata", return_value=ENTRY_HLO):
        read = sched_mod.read_hlo_schedule(str(proto))
    assert read.entry == "main.1"
    assert "custom-call.1" in read.instructions
    sched_mod.read_hlo_schedule.cache_clear()


def test_read_hlo_schedule_is_none_when_the_proto_cannot_be_read(tmp_path):
    sched_mod.read_hlo_schedule.cache_clear()
    assert sched_mod.read_hlo_schedule(str(tmp_path / "missing.pb")) is None
    sched_mod.read_hlo_schedule.cache_clear()


# ------------------------------------------------------------- compatibility


def test_instruction_kind_follows_the_kernel_an_instruction_launches():
    gemm = HloInstruction("g", "custom-call", "m", 0, "s", "__cublas$lt$matmul")
    attn_fusion = HloInstruction(
        "f", "fusion", "m", 1, "s", body_target="te_fused_attn"
    )
    plain_fusion = HloInstruction("f2", "fusion", "m", 2, "s")
    gather = HloInstruction("a", "all-gather-start", "m", 3, "s")
    no_target = HloInstruction("c", "custom-call", "m", 4, "s")
    assert cbm.instruction_kind(gemm) == "gemm"
    assert cbm.instruction_kind(attn_fusion) == "attn"
    assert cbm.instruction_kind(plain_fusion) == "xla"
    assert cbm.instruction_kind(gather) == "comm"
    assert cbm.instruction_kind(no_target) is None
    assert (
        cbm.instruction_kind(HloInstruction("d", "all-gather-done", "m", 5, "s"))
        is None
    )


def test_kernel_kind_maps_trace_categories():
    assert cbm.kernel_kind("GEMM") == "gemm"
    assert cbm.kernel_kind("FA BWD") == "attn" and cbm.kernel_kind("TE") == "attn"
    assert cbm.kernel_kind("Communication rccl/nccl") == "comm"
    assert cbm.kernel_kind("Uncategorized Events/XLA") == "xla"
    assert cbm.kernel_kind(None) == "xla"


def test_compatible_allows_attention_fusions_to_take_their_helper_kernels():
    attn_fusion = HloInstruction(
        "f", "fusion", "m", 1, "s", body_target="te_fused_attn"
    )
    assert cbm.compatible("FA BWD", "cudnn_x", attn_fusion)
    assert cbm.compatible("Uncategorized Events/XLA", HELPER, attn_fusion)
    assert not cbm.compatible("GEMM", GEMM, attn_fusion)
    plain_fusion = HloInstruction("f2", "fusion", "m", 2, "s")
    assert not cbm.compatible("FA BWD", "cudnn_x", plain_fusion)


def test_collective_kernels_must_name_the_same_collective():
    gather = HloInstruction("a", "all-gather-start", "m", 0, "s")
    assert cbm.compatible(
        "Communication rccl/nccl", "ncclDevKernel_AllGather_RING", gather
    )
    assert not cbm.compatible(
        "Communication rccl/nccl", "ncclDevKernel_ReduceScatter_RING", gather
    )
    assert cbm.compatible("Communication rccl/nccl", "ncclDevKernel_Generic_1", gather)
    assert not cbm.compatible("GEMM", "nvjet", gather)


def test_target_kind_ignores_custom_calls_it_does_not_model():
    assert cbm._target_kind("Sharding") is None
    assert cbm._target_kind("__cublas$lt$matmul") == "gemm"


def test_instructions_that_launch_no_kernel_are_never_compatible():
    param = HloInstruction("p", "parameter", "m", 0, "s")
    assert not cbm.compatible("GEMM", GEMM, param)


def test_anchor_index_keeps_only_ordinary_kernels_of_the_device_and_module():
    evs = [
        anchor(1, "fusion.1", 0.0, tid=3),
        anchor(2, "fusion.3", 5.0, tid=3, pid=2),  # other device
        dict(anchor(3, "fusion.3", 6.0, tid=3), cat="cpu_op"),  # not a kernel
        anchor(4, "custom-call.1", 7.0, tid=3),
        anchor(5, "not_in_schedule", 8.0, tid=3),
    ]
    evs[3]["args"]["hlo_module"] = "other"
    index = cbm._anchor_index(evs, schedule(), 1, "jit_m")
    assert index == {3: ([0.0], ["fusion.1"])}


def test_bracket_is_none_for_an_unknown_stream_or_an_unscheduled_computation():
    sched = schedule()
    assert cbm._bracket({}, 1, 0.0, 1.0, sched) is None
    sched.instructions["a"] = HloInstruction("a", "fusion", "fused_attn", 0, "s")
    sched.instructions["b"] = HloInstruction("b", "fusion", "fused_attn", 1, "s")
    index = {1: ([0.0, 10.0], ["a", "b"])}
    assert not sched.scheduled_computation("fused_attn")
    assert cbm._bracket(index, 1, 3.0, 5.0, sched) is None


def test_a_command_buffer_group_without_replays_resolves_nothing():
    results = {}
    cbm._resolve_group([], schedule(), True, set(), results)
    assert results == {}


# --------------------------------------------------------------- resolution


def test_each_kernel_resolves_to_the_instruction_it_came_from():
    results = cbm.resolve_command_buffers(events(), schedule(), pid=1, module="jit_m")
    assert (
        results[10].kind == cbm.INFERRED and results[10].instruction == "custom-call.1"
    )
    assert results[11].instruction == "dynamic_slice_fusion"
    assert results[12].instruction == "dynamic_slice_fusion"
    assert results[60].instruction == "custom-call.1"
    assert results[62].instruction == "dynamic_slice_fusion"


def test_a_kernel_named_after_its_instruction_is_exact():
    evs = events(
        replays=((10, 1, 10.0),),
        extra=(),
    )
    evs[3]["name"] = "dynamic_slice_fusion"  # the helper kernel carries the name
    results = cbm.resolve_command_buffers(evs, schedule(), pid=1, module="jit_m")
    assert results[12].kind == cbm.EXACT
    assert results[12].instruction == "dynamic_slice_fusion"


def test_two_candidate_gemms_stay_ambiguous_and_list_both():
    results = cbm.resolve_command_buffers(
        events(), schedule(two_gemms=True), pid=1, module="jit_m"
    )
    gemm = results[10]
    assert gemm.kind == cbm.AMBIGUOUS
    assert gemm.candidates == ("custom-call.1", "custom-call.2")
    assert gemm.instruction is None
    assert results[11].instruction == "dynamic_slice_fusion"


def test_instructions_seen_outside_a_command_buffer_are_never_candidates():
    outside = anchor(99, "custom-call.1", 40.0, tid=3, metadata=True)
    results = cbm.resolve_command_buffers(
        events(extra=[outside]), schedule(), pid=1, module="jit_m"
    )
    assert results[10].kind == cbm.UNRESOLVED
    assert results[11].instruction == "dynamic_slice_fusion"


def test_replays_without_an_anchor_bracket_are_unresolved():
    results = cbm.resolve_command_buffers(
        events(with_end=False), schedule(), pid=1, module="jit_m"
    )
    assert set(results) == {10, 11, 12, 60, 61, 62}
    assert all(res.kind == cbm.UNRESOLVED for res in results.values())


def test_anchors_in_different_computations_do_not_bracket():
    evs = events()
    evs[0]["name"] = evs[0]["args"]["hlo_op"] = "dynamic_slice_fusion"  # in ENTRY
    sched = schedule()
    sched.instructions["dynamic_slice_fusion"] = HloInstruction(
        "dynamic_slice_fusion", "fusion", "other", 0, "s"
    )
    results = cbm.resolve_command_buffers(evs, sched, pid=1, module="jit_m")
    assert all(res.kind == cbm.UNRESOLVED for res in results.values())


def test_kernel_resolution_only_names_exact_and_inferred_singletons():
    assert cbm.KernelResolution(cbm.AMBIGUOUS, ("a", "b")).instruction is None
    assert cbm.KernelResolution(cbm.INFERRED, ("a",)).instruction == "a"
    assert cbm.UNRESOLVED_RESOLUTION.instruction is None


# ------------------------------------------------------- op-execution wiring


OPS_META = {
    "%custom-call.1": {"output": OUTPUT, "operands": OPERANDS},
    "%dynamic_slice_fusion": {"output": OUTPUT, "operands": OPERANDS},
}


def _tree(evs):
    return SimpleNamespace(events=evs, hlo_ops={"jit_m": OPS_META})


def _window(evs):
    """A module execution covering all the events."""
    module = {
        "name": "jit_m(7)",
        "pid": 1,
        "ts": 0.0,
        "dur": 1000.0,
        "thread": {"thread_name": "XLA Modules"},
    }
    return [module] + evs


def test_collect_attributes_recovered_kernels_and_tags_them():
    evs = _window(events())
    analyzer = SimpleNamespace(tree=_tree(evs), pb_file_name="/t.xplane.pb")
    with patch.object(opx, "find_hlo_proto", return_value="/x.pb"), patch.object(
        opx, "read_hlo_op_scopes", return_value={"fusion.1": "jit(s)/add"}
    ), patch.object(opx, "read_hlo_schedule", return_value=schedule()):
        ops, sel = opx.collect_op_executions(analyzer, module="jit_m", device=1)
    recovered = {o.hlo_op: o for o in ops if o.resolution}
    gemm = recovered["custom-call.1"]
    assert gemm.resolution == cbm.INFERRED and gemm.shapes is not None
    fused = recovered["dynamic_slice_fusion"]
    assert fused.scope == "jit(s)/attn/custom_partitioning"
    assert len(fused.kernel_names) == 2  # the attention kernel and its helper
    assert sel.resolved_time_us == pytest.approx(
        sum(o.time_us for o in ops if o.resolution)
    )
    assert sel.resolved_time_us > 0


def test_collect_leaves_kernels_alone_without_a_schedule():
    evs = _window(events())
    analyzer = SimpleNamespace(tree=_tree(evs), pb_file_name="/t.xplane.pb")
    with patch.object(opx, "find_hlo_proto", return_value="/x.pb"), patch.object(
        opx, "read_hlo_op_scopes", return_value={}
    ), patch.object(opx, "read_hlo_schedule", return_value=None):
        ops, sel = opx.collect_op_executions(analyzer, module="jit_m", device=1)
    assert all(o.resolution is None for o in ops)
    assert sel.resolved_time_us == 0
