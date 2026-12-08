###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Tests for SGLang spec-decode capture matching (verify, prefill, draft prefill)."""

from types import SimpleNamespace

import pytest

from TraceLens.TraceUtils.utils.annotation_utils import (
    IterationAnnotation,
    find_step_annotations,
    find_step_label,
    innermost_extend_steps,
    parse_draft_prefill_tokens,
    spec_decode_batch_sizes,
    spec_decode_role,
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
    find_graph_roots_under_execution,
)


def test_sglang_verify_with_forward_id_parses_requests():
    ann = IterationAnnotation("step[VERIFY bs=7 forward_id=866]")
    assert ann.matched
    assert ann.generation_requests == 7
    assert ann.kind == "sglang_native"
    assert spec_decode_role("step[VERIFY bs=7 forward_id=866]") == "target"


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


# A container root marks where an iteration begins but carries no batch size of
# its own, so it can only name a capture through the annotations it wraps.
# ``scheduler.run_batch`` is the container used here because it is the sole
# entry in ``ITERATION_PREFERRED_PATTERNS``; any other name is not a root at all.
CONTAINER = "scheduler.run_batch"
PREFILL_STEP = "step[EXTEND bs=1 toks=2048 c_sq=2048 c_sqsq=1]"
VERIFY_STEP = "step[VERIFY bs=8 forward_id=1]"
DRAFT_STEP = "step[DRAFT bs=4 forward_id=1]"


def _container_trace():
    """A container-rooted trace: a prefill iteration, then a decode iteration
    whose container wraps replays of two different roles."""
    return [
        _span(1, CONTAINER, 0, 1000),
        _span(2, PREFILL_STEP, 10, 900),
        _span(3, CONTAINER, 2000, 1000),
        _span(4, VERIFY_STEP, 2010, 400),
        _span(5, DRAFT_STEP, 2500, 400),
    ]


def test_containers_are_expanded_into_the_annotations_they_contain():
    roots = find_execution_roots(SimpleNamespace(events=_container_trace()))
    assert [e[UID] for e in roots] == [2, 4, 5]


@pytest.mark.parametrize(
    "uid, role, batch_sizes",
    [
        # Prefill is keyed by token count, decode by request count, and a
        # drafter borrows the request count of the verify beside it.
        (2, "target", ("2048",)),
        (4, "target", (8,)),
        (5, "drafter", (8,)),
    ],
    ids=["prefill", "verify", "draft"],
)
def test_each_expanded_root_names_a_capture_in_its_own_role(uid, role, batch_sizes):
    events = _container_trace()
    roots = find_execution_roots(SimpleNamespace(events=events))
    steps = sorted(find_step_annotations(events), key=lambda e: e["ts"])
    spec = dict(zip((r[UID] for r in roots), spec_decode_batch_sizes(roots)))
    root = next(r for r in roots if r[UID] == uid)
    query = _resolve_capture_query(root, find_step_label(steps, root), spec[uid])
    assert query[:2] == (role, batch_sizes)


def test_a_two_role_container_does_not_claim_its_replays_twice():
    """Each replay of a decode iteration belongs to exactly one root, of the
    role that replayed it. A container kept alongside its contents would claim
    both, which is why the single step label its time span resolves to is not
    enough to stand in for it.
    """
    events = _container_trace()
    roots = find_execution_roots(SimpleNamespace(events=events))
    replays = [
        _span(6, "hipGraphLaunch", 2100, 10),
        _span(7, "hipGraphLaunch", 2600, 10),
    ]
    claimed = [
        (
            spec_decode_role(r["name"]),
            [g[UID] for g in find_graph_roots_under_execution(r, replays)],
        )
        for r in roots
    ]
    assert claimed == [(None, []), ("target", [6]), ("drafter", [7])]


@pytest.mark.parametrize(
    "contained", [[], ["step[WARMUP]"]], ids=["empty", "unparsable_label"]
)
def test_a_container_holding_nothing_usable_is_kept(contained):
    events = [_span(0, CONTAINER, 0, 1000)]
    events += [_span(i, name, 10 * i, 10) for i, name in enumerate(contained, start=1)]
    roots = find_execution_roots(SimpleNamespace(events=events))
    assert [e[UID] for e in roots] == [0]


@pytest.mark.parametrize("stage_name", ["draft", "draft_extend"])
@pytest.mark.parametrize(
    "stage_span, label_span",
    [((100, 50), (110, 30)), ((110, 30), (100, 50))],
    ids=["label_inside_stage", "stage_inside_label"],
)
def test_a_draft_stage_span_wins_over_an_overlapping_draft_label(
    stage_name, stage_span, label_span
):
    """Both annotations describe the same drafter replay, so only the stage
    span may be a root; it also distinguishes extend from decode, which the
    label does not. Containment runs either way depending on the build.
    """
    stage = _span(1, stage_name, *stage_span)
    label = _span(2, DRAFT_STEP, *label_span)
    roots = find_execution_roots(SimpleNamespace(events=[stage, label]))
    assert [e[UID] for e in roots] == [1]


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

    pairs, _, trees = _pair_capture_roots(None, graph_roots, sources, None)
    assert [c["name"] for c, _ in pairs] == ["pw0", "pw0"]
    assert trees == ["pw", "pw"]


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
