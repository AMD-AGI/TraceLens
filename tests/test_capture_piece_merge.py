###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Tests for SGLang spec-decode capture matching (verify, prefill, draft prefill)."""

from types import SimpleNamespace

from TraceLens.TraceUtils.utils.annotation_utils import (
    IterationAnnotation,
    find_step_annotations,
    find_step_label,
    innermost_extend_steps,
    parse_draft_prefill_tokens,
    spec_span_roles,
)
import TraceLens.Trace2Tree.trace_capture_merge_experimental as merge
from TraceLens.Trace2Tree.trace_capture_merge_experimental import (
    UID,
    _batch_sizes_by_mode,
    _candidate_capture_sizes,
    _merge_capture_pair,
    _pair_capture_roots,
    _preferred_target_mode,
    _resolve_capture_query,
    build_execution_graph_root_map,
    find_execution_roots,
)


def test_sglang_verify_with_forward_id_parses_requests():
    ann = IterationAnnotation("step[VERIFY bs=7 forward_id=866]")
    assert ann.matched
    assert ann.generation_requests == 7
    assert ann.kind == "sglang_native"
    assert spec_span_roles("step[VERIFY bs=7 forward_id=866]").capture == "target"


def test_sglang_extend_reads_toks_after_forward_id():
    ann = IterationAnnotation("step[EXTEND bs=1 forward_id=3 toks=2048]")
    assert ann.matched
    assert ann.context_requests == 1
    assert ann.context_sum == 2048
    assert ann.batch_size == 2048


def test_sglang_plain_labels_unchanged():
    ann = IterationAnnotation("step[DECODE bs=64]")
    assert ann.matched
    assert ann.generation_requests == 64


def test_preferred_target_mode():
    assert _preferred_target_mode("step[EXTEND bs=1 toks=2048]") == "PIECEWISE"
    assert _preferred_target_mode("step[VERIFY bs=8 forward_id=1]") == "FULL"
    assert _preferred_target_mode("step[DECODE bs=8]") == "FULL"
    assert _preferred_target_mode("step[MIXED bs=2]") is None
    assert _preferred_target_mode("scheduler.run_batch") is None
    assert _preferred_target_mode(None) is None


def test_draft_prefill_tokens():
    assert parse_draft_prefill_tokens("step[DRAFT bs=1 toks=2048 c_sq=2048]") == 2048
    assert parse_draft_prefill_tokens("step[VERIFY bs=8]") is None
    assert parse_draft_prefill_tokens(None) is None


def _span(uid, name, ts, dur):
    return {UID: uid, "name": name, "ts": ts, "dur": dur, "cat": "user_annotation"}


def test_innermost_extend_drops_outer_spec_prefill_wrapper():
    outer = _span(1, "step[EXTEND bs=1 toks=2048 c_sq=2048 c_sqsq=1]", 0, 1000)
    inner = _span(2, "step[EXTEND bs=1 toks=2048 c_sq=2048 c_sqsq=1]", 10, 800)
    plain = _span(3, "step[EXTEND bs=1 toks=512 c_sq=512 c_sqsq=1]", 2000, 300)
    assert [e[UID] for e in innermost_extend_steps([outer, inner, plain])] == [2, 3]


def test_innermost_extend_ignores_gpu_annotation_copies():
    outer = _span(1, "step[EXTEND bs=1 toks=2048 c_sq=2048 c_sqsq=1]", 0, 1000)
    inner = _span(2, "step[EXTEND bs=1 toks=2048 c_sq=2048 c_sqsq=1]", 10, 800)
    gpu_outer = dict(outer, **{UID: 11, "cat": "gpu_user_annotation", "ts": 5})
    gpu_inner = dict(inner, **{UID: 12, "cat": "gpu_user_annotation", "ts": 15})
    events = [outer, gpu_outer, inner, gpu_inner]
    assert [e[UID] for e in innermost_extend_steps(events)] == [2]
    roots = find_execution_roots(SimpleNamespace(events=events))
    assert [e[UID] for e in roots] == [2]


def test_launch_outside_cut_run_batch_maps_to_its_step_label():
    # The window starts inside the first run_batch, so only its step label is left.
    step1 = _span(1, "step[DECODE bs=32 forward_id=1]", 100, 200)
    launch1 = _span(2, "hipGraphLaunch", 150, 20)
    run_batch2 = _span(3, "scheduler.run_batch", 400, 300)
    step2 = _span(4, "step[DECODE bs=32 forward_id=2]", 450, 150)
    launch2 = _span(5, "hipGraphLaunch", 500, 20)
    trailing = _span(6, "scheduler.run_batch", 800, 300)
    events = [step1, launch1, run_batch2, step2, launch2, trailing]
    root_map = build_execution_graph_root_map(SimpleNamespace(events=events))
    assert [(r[UID], [g[UID] for g in gs]) for r, gs in root_map] == [
        (1, [2]),
        (3, [5]),
        (6, []),
    ]


def test_launch_belongs_only_to_innermost_root():
    # run_batch wraps the spec-decode roots; each launch is merged once.
    run_batch = _span(1, "scheduler.run_batch", 0, 1000)
    draft = _span(2, "draft", 10, 100)
    draft_launch = _span(3, "hipGraphLaunch", 20, 10)
    verify = _span(4, "step[VERIFY bs=2 forward_id=9]", 200, 100)
    verify_launch = _span(5, "hipGraphLaunch", 220, 10)
    events = [run_batch, draft, draft_launch, verify, verify_launch]
    root_map = build_execution_graph_root_map(SimpleNamespace(events=events))
    assert [(r[UID], [g[UID] for g in gs]) for r, gs in root_map] == [
        (1, []),
        (2, [3]),
        (4, [5]),
    ]


def test_launch_under_nested_step_labels_maps_to_the_inner_one():
    # An idle batch's run_batch keeps its name, so the split's renamed run_batch
    # spans are no execution roots; a renamed span and the step it wraps then
    # both hold the launch, which is merged once, under the step.
    idle = _span(1, "scheduler.run_batch", 0, 50)
    idle_step = _span(2, "step[IDLE bs=0]", 10, 30)
    renamed = _span(3, "step[DECODE bs=8]", 100, 300)
    step = _span(4, "step[DECODE bs=8]", 110, 200)
    launch = _span(5, "hipGraphLaunch", 150, 20)
    events = [idle, idle_step, renamed, step, launch]
    root_map = build_execution_graph_root_map(SimpleNamespace(events=events))
    assert [(r[UID], [g[UID] for g in gs]) for r, gs in root_map] == [
        (1, []),
        (4, [5]),
    ]


def test_step_annotations_keep_only_cpu_labels():
    cpu = _span(1, "step[VERIFY bs=8 forward_id=4]", 0, 100)
    gpu = dict(cpu, **{UID: 2, "cat": "gpu_user_annotation"})
    other = _span(3, "scheduler.run_batch", 0, 100)
    assert [e[UID] for e in find_step_annotations([gpu, cpu, other])] == [1]


def test_step_label_finds_draft_label_inside_draft_extend():
    draft_extend = {"name": "draft_extend", "ts": 100, "dur": 50}
    steps = [
        _span(1, "step[EXTEND bs=1 toks=2048]", 0, 200),
        _span(2, "step[DRAFT bs=1 toks=2048]", 110, 30),
    ]
    assert find_step_label(steps, draft_extend) == "step[DRAFT bs=1 toks=2048]"
    assert find_step_label(steps, {"name": "step[VERIFY bs=8]"}) == "step[VERIFY bs=8]"
    assert find_step_label(steps, {"name": "draft", "ts": 500, "dur": 10}) is None


def test_batch_sizes_split_by_mode():
    capture_map = {
        "target_28_PIECEWISE": ["a"],
        "target_2048_PIECEWISE": ["b"],
        "target_32_FULL": ["c"],
        "drafter_extend_32_FULL": ["d"],
    }
    sizes = _batch_sizes_by_mode(capture_map)
    assert sorted(sizes[("target", "PIECEWISE")]) == [28, 2048]
    assert sizes[("target", "FULL")] == [32]
    assert sizes[("drafter_extend", "FULL")] == [32]


def test_find_execution_roots_uses_innermost_extend():
    outer = _span(1, "step[EXTEND bs=1 toks=2048 c_sq=2048 c_sqsq=1]", 0, 1000)
    inner = _span(2, "step[EXTEND bs=1 toks=2048 c_sq=2048 c_sqsq=1]", 10, 800)
    verify = _span(3, "step[VERIFY bs=8 forward_id=4]", 2000, 100)
    roots = find_execution_roots(SimpleNamespace(events=[outer, inner, verify]))
    assert [e[UID] for e in roots] == [2, 3]


def test_resolve_capture_query_draft_prefill():
    root = {"name": "draft_extend"}
    assert _resolve_capture_query(root, "step[DRAFT bs=1 toks=2048]", None) == (
        "drafter",
        (2048,),
        "PIECEWISE",
    )


def test_resolve_capture_query_target_and_drafter():
    verify = {"name": "step[VERIFY bs=7 forward_id=1]"}
    assert _resolve_capture_query(verify, verify["name"], None) == (
        "target",
        ("7",),
        "FULL",
    )
    # draft_extend outside a prefill keeps its own role and spec batch size.
    assert _resolve_capture_query(
        {"name": "draft_extend"}, "step[VERIFY bs=8]", (8,)
    ) == ("drafter_extend", (8,), None)
    assert _resolve_capture_query({"name": "draft"}, None, None) == (
        "drafter",
        None,
        None,
    )


def test_resolve_capture_query_run_batch_uses_step_label():
    run_batch = {"name": "scheduler.run_batch"}
    label = "step[DECODE bs=32 g_sq=32 g_sqsq=32 g_sqsk=51169 g_sk=51169 forward_id=5]"
    assert _resolve_capture_query(run_batch, label, None) == ("target", ("32",), "FULL")
    assert _resolve_capture_query(run_batch, None, None) == ("target", None, None)


def test_candidate_capture_sizes_rounds_up_within_mode():
    mult = {"target": 4}
    # bs-7 verify pads to the bs-32 decode graph (7 * 4 = 28 -> 32).
    assert _candidate_capture_sizes((7,), "target", "FULL", [32], mult) == [32]
    # Prefill tokens are not scaled by the request-bs multiplier.
    assert _candidate_capture_sizes(
        (2048,), "target", "PIECEWISE", [28, 2048], mult
    ) == [2048]
    assert _candidate_capture_sizes((64,), "target", "FULL", [32], mult) == []


def _source(mode, n_roots, tag):
    roots = [{"name": f"{tag}{i}"} for i in range(n_roots)]
    data = [([], set()) for _ in range(n_roots)]
    return (tag, roots, data, mode)


def test_pair_capture_roots_prefers_mode_and_pairs_positionally():
    graph_roots = [{"name": "g0"}, {"name": "g1"}]
    sources = [_source("PIECEWISE", 1, "pw"), _source("FULL", 2, "full")]
    pairs, data, trees = _pair_capture_roots(None, graph_roots, sources, "FULL")
    assert [(c["name"], g["name"]) for c, g in pairs] == [
        ("full0", "g0"),
        ("full1", "g1"),
    ]
    assert trees == ["full", "full"]

    pairs, _, trees = _pair_capture_roots(
        None, graph_roots, [_source("PIECEWISE", 1, "pw")], None
    )
    assert [c["name"] for c, _ in pairs] == ["pw0", "pw0"]
    assert trees == ["pw", "pw"]


def test_pair_capture_roots_matches_by_count_with_several_files(monkeypatch):
    # One execution root can replay graphs from different capture files (vLLM
    # sample_*: the drafter's first-pass and decode graphs), so the first
    # single-root file must not be paired with every graph root.
    graph_roots = [{"name": "first_pass"}, {"name": "decode"}]
    sources = [_source("FULL", 1, "decode_capture"), _source("FULL", 1, "first_pass")]
    calls = []
    monkeypatch.setattr(
        merge,
        "_match_graph_roots_to_captures",
        lambda tree, roots, srcs: calls.append((roots, srcs)) or "by_count",
    )
    assert _pair_capture_roots(None, graph_roots, sources, None) == "by_count"
    assert calls == [(graph_roots, sources)]


def test_pair_capture_roots_falls_back_to_count_matching():
    assert _pair_capture_roots(None, [{"name": "g0"}], [], "FULL") is None


def _stub_graph_kernels(monkeypatch, kernels):
    monkeypatch.setattr(merge, "get_subtree_events", lambda *a, **k: ([], kernels))


def _merge_pair():
    graph_tree = SimpleNamespace(events=[{UID: 0}])
    c_root, g_root = {"name": "CaptureRoot"}, {"name": "hipGraphLaunch"}
    return _merge_capture_pair(graph_tree, c_root, g_root, ([], set()), None)


def test_merge_capture_pair_skips_graph_without_kernels(monkeypatch):
    _stub_graph_kernels(monkeypatch, [])
    assert _merge_pair()[1] is False


def test_merge_capture_pair_multistream_without_names_fails(monkeypatch):
    _stub_graph_kernels(monkeypatch, [{"name": "k"}])
    monkeypatch.setattr(merge, "is_multistream", lambda events: True)
    monkeypatch.setattr(merge, "capture_has_kernel_names", lambda events: False)
    assert _merge_pair()[1] is True


def test_merge_capture_pair_skips_failed_stream_alignment(monkeypatch):
    _stub_graph_kernels(monkeypatch, [{"name": "k"}])
    monkeypatch.setattr(merge, "is_multistream", lambda events: True)
    monkeypatch.setattr(merge, "capture_has_kernel_names", lambda events: True)
    monkeypatch.setattr(merge, "align_streams", lambda g, c: None)
    assert _merge_pair()[1] is False


def test_merge_capture_pair_skips_failed_verification(monkeypatch):
    _stub_graph_kernels(monkeypatch, [{"name": "k"}])
    monkeypatch.setattr(merge, "is_multistream", lambda events: False)
    monkeypatch.setattr(merge, "verify_subtree_events", lambda c, g: (0, c, g))
    assert _merge_pair()[1] is False


def test_merge_capture_pair_grafts_aligned_subtree(monkeypatch):
    _stub_graph_kernels(monkeypatch, [{"name": "k"}])
    monkeypatch.setattr(merge, "is_multistream", lambda events: True)
    monkeypatch.setattr(merge, "capture_has_kernel_names", lambda events: True)
    monkeypatch.setattr(merge, "align_streams", lambda g, c: c)
    grafted = []
    monkeypatch.setattr(
        merge, "_graft_capture_subtree", lambda tree, *a: grafted.append(a) or tree
    )
    _, failed = _merge_pair()
    assert failed is False
    assert len(grafted) == 1


def test_merge_capture_trace_into_graph_skips_and_aborts(monkeypatch):
    def root(name):
        return {"name": name, "ts": 0, "dur": 1}

    graph = {"name": "hipGraphLaunch"}
    root_map = [
        (root("step[VERIFY bs=8 forward_id=1]"), []),  # no graph roots
        (root("scheduler.run_batch"), [graph]),  # unknown batch size
        (root("step[VERIFY bs=64 forward_id=2]"), [graph]),  # no capture size
        (root("step[VERIFY bs=8 forward_id=3]"), [graph]),  # no capture match
        (root("step[VERIFY bs=8 forward_id=4]"), [graph]),  # merged, then fails
    ]
    tree = SimpleNamespace(events=[], build_tree=lambda **k: None)
    monkeypatch.setattr(merge, "build_execution_graph_root_map", lambda t: root_map)
    monkeypatch.setattr(
        merge,
        "load_capture_folder",
        lambda *a: ({"target_32_FULL": ["f"]}, {"target": [32]}, {"target": 4}),
    )
    monkeypatch.setattr(
        merge, "spec_decode_batch_sizes", lambda roots: [None] * len(roots)
    )
    sources = iter([[], [_source("FULL", 1, "full")]])
    monkeypatch.setattr(merge, "_load_all_capture_sources", lambda *a: next(sources))
    monkeypatch.setattr(merge, "_merge_capture_pair", lambda t, *a: (t, True))

    result = merge.merge_capture_trace_into_graph(
        capture_folder="caps",
        metadata_json_path="caps/execution_details.json",
        graph_tree_filepath="replay-TP-0-EP-0.trace.json.gz",
        graph_tree=tree,
    )
    assert result is None


def _graph_kernel(name, stream):
    return {"name": name, "args": {"stream": stream}}


def _capture_launch(name):
    return {"name": "hipLaunchKernel", "args": {"kernel": name}}


def test_align_streams_tolerates_reorder_on_one_stream():
    graph = [
        _graph_kernel("gemm_a", 1),
        _graph_kernel("comm", 2),
        _graph_kernel("gemm_b", 1),
        _graph_kernel("gate", 1),
        _graph_kernel("norm", 1),
    ]
    capture = [_capture_launch(n) for n in ["gate", "gemm_a", "comm", "gemm_b", "norm"]]

    aligned = merge.align_streams(graph, capture)

    assert [_c["args"]["kernel"] for _c in aligned] == [g["name"] for g in graph]


def test_align_streams_rejects_kernel_missing_from_capture():
    graph = [
        _graph_kernel("gemm_a", 1),
        _graph_kernel("comm", 2),
        _graph_kernel("x", 1),
    ]
    capture = [_capture_launch(n) for n in ["gemm_a", "comm"]]

    assert merge.align_streams(graph, capture) is None


def test_align_streams_matches_mangled_graph_name():
    mangled = "_ZN5aiter50fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_ps_32x128E.kd"
    demangled = "aiter::fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_ps_32x128"
    graph = [_graph_kernel(mangled, 1), _graph_kernel("comm", 2)]
    capture = [_capture_launch(demangled), _capture_launch("comm")]

    aligned = merge.align_streams(graph, capture)

    assert [c["args"]["kernel"] for c in aligned] == [demangled, "comm"]


def test_alignment_matches_same_mangled_name_on_both_sides():
    # bfloat16 (DF16b) decodes only on newer libstdc++; equal either way.
    mangled = "_ZN5aiter24add_rmsnorm_quant_kernelIDF16bEEvPT_"
    graph = [_graph_kernel(mangled + ".kd", 1), _graph_kernel("comm", 2)]
    capture = [_capture_launch(mangled), _capture_launch("comm")]

    by_group = merge._align_graph_to_capture_by_group(capture, graph)
    by_stream = merge.align_streams(graph, capture)

    assert [g["name"] for g in by_group] == [mangled + ".kd", "comm"]
    assert [c["args"]["kernel"] for c in by_stream] == [mangled, "comm"]


def test_group_alignment_pairs_memset_dispatch_with_fill_kernel():
    capture = [
        _capture_launch("gemm_a"),
        {"name": "hipMemsetAsync", "args": {}},
        _capture_launch("norm"),
    ]
    graph = [
        _graph_kernel("norm", 1),
        _graph_kernel("__amd_rocclr_fillBufferUnAligned.kd", 1),
        _graph_kernel("gemm_a", 1),
    ]

    aligned = merge._align_graph_to_capture_by_group(capture, graph)

    assert [g["name"] for g in aligned] == [
        "gemm_a",
        "__amd_rocclr_fillBufferUnAligned.kd",
        "norm",
    ]
