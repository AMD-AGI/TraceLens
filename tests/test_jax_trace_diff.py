###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Tests for JaxTraceDiff, its CLI and packaging."""

import json
import os
import re
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from TraceLens.Reporting import generate_trace_diff_jax as cli
from TraceLens.TraceDiff import JaxTraceDiff
from TraceLens.TraceDiff import jax_hlo_scopes as scopes_mod
from TraceLens.TraceDiff import jax_op_executions as opx
from TraceLens.TraceDiff import jax_report
from TraceLens.TraceDiff.jax_alignment import (
    TIER_CLASS,
    TIER_SCOPE,
    TIER_SCOPE_SHAPE,
    TIER_SHAPE,
    UNATTRIBUTED,
    align_anchors,
    align_sequences,
    match_score,
    match_tier,
    rollup_regions,
)

SETUP_PY = os.path.join(os.path.dirname(os.path.dirname(__file__)), "setup.py")

GEMM_SCOPE = "jit(step)/dot_general"
GEMM_OUT = "(bf16[8,16]{1,0}, s8[1024]{0})"
GEMM_OPERANDS = ["bf16[8,4]{1,0}", "bf16[4,16]{1,0}"]


def kernel(
    uid,
    name,
    ts,
    dur,
    hlo_op=None,
    scope_id=None,
    cat="GEMM",
    pid=1,
    module="jit_m",
    output=GEMM_OUT,
    operands=GEMM_OPERANDS,
    program_id="7",
):
    """A GPU kernel event; HLO metadata is present when ``hlo_op`` is given."""
    event = {
        "UID": uid,
        "name": name,
        "cat": "kernel",
        "pid": pid,
        "tid": 7,
        "ts": ts,
        "dur": dur,
        "gpu_kernel_op_cat": cat,
        "args": {"hlo_module": module, "program_id": program_id},
    }
    if hlo_op:
        event["args"]["hlo_op"] = hlo_op
        event["args"]["scope_range_id"] = scope_id
        event["metadata"] = {"output": output, "operands": operands}
    return event


def module_event(ts, dur, pid=1, module="jit_m", thread="XLA Modules"):
    return {
        "name": f"{module}(7)",
        "pid": pid,
        "ts": ts,
        "dur": dur,
        "thread": {"thread_name": thread},
    }


def analyzer(events, pb=None):
    return SimpleNamespace(tree=SimpleNamespace(events=events), pb_file_name=pb)


def execution(op_class="GEMM", scope=None, shapes=None, hlo_op=None, **kwargs):
    defaults = dict(index=0, time_us=10.0, start_us=0.0, kernel_names=["k"])
    defaults.update(kwargs)
    return opx.JaxOpExecution(
        op_class=op_class, scope=scope, shapes=shapes, hlo_op=hlo_op, **defaults
    )


GEMM_SHAPES = ((("bf16[8,16]",)), ("bf16[8,4]", "bf16[4,16]"))
OTHER_SHAPES = ((("bf16[2,2]",)), ("bf16[2,2]",))


# ---------------------------------------------------------------- HLO scopes


def _varint(value):
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def test_hlo_module_bytes_reads_field_one_after_skipping_other_fields():
    module = b"module-bytes"
    proto = (
        _varint(2 << 3 | 0)
        + _varint(300)  # varint field
        + _varint(3 << 3 | 1)
        + b"\x00" * 8  # fixed64 field
        + _varint(4 << 3 | 5)
        + b"\x00" * 4  # fixed32 field
        + _varint(5 << 3 | 2)
        + _varint(2)
        + b"xx"  # other length-delimited field
        + _varint(1 << 3 | 2)
        + _varint(len(module))
        + module
    )
    assert scopes_mod.hlo_module_bytes(proto) == module


def test_hlo_module_bytes_rejects_missing_field_and_unknown_wire_type():
    with pytest.raises(ValueError, match="no hlo_module"):
        scopes_mod.hlo_module_bytes(_varint(2 << 3 | 0) + _varint(1))
    with pytest.raises(ValueError, match="wire type"):
        scopes_mod.hlo_module_bytes(_varint(1 << 3 | 3))


def test_parse_op_scopes_reads_instruction_names_and_op_names():
    text = "\n".join(
        [
            "HloModule jit_m",
            '  %dot.1 = f32[2] dot(%a, %b), metadata={op_name="jit(f)/dot" x=1}',
            '  ROOT %add.2 = f32[2] add(%dot.1, %c), metadata={op_name="jit(f)/add"}',
            "  %no_scope.3 = f32[2] negate(%add.2)",
        ]
    )
    assert scopes_mod.parse_op_scopes(text) == {
        "dot.1": "jit(f)/dot",
        "add.2": "jit(f)/add",
    }


def test_find_hlo_proto_prefers_the_program_id(tmp_path):
    xplane = tmp_path / "run.xplane.pb"
    xplane.write_bytes(b"")
    (tmp_path / "jit_m(1).hlo_proto.pb").write_bytes(b"")
    (tmp_path / "jit_m(2).hlo_proto.pb").write_bytes(b"")
    assert scopes_mod.find_hlo_proto(str(xplane), "jit_m", "2").endswith(
        "jit_m(2).hlo_proto.pb"
    )
    assert scopes_mod.find_hlo_proto(str(xplane), "jit_m").endswith(
        "jit_m(1).hlo_proto.pb"
    )
    assert scopes_mod.find_hlo_proto(str(xplane), "jit_other") is None


def test_read_hlo_text_raises_when_unreadable(tmp_path):
    scopes_mod.read_hlo_text.cache_clear()
    scopes_mod.read_hlo_op_scopes.cache_clear()
    with pytest.raises(FileNotFoundError):
        scopes_mod.read_hlo_op_scopes(str(tmp_path / "missing.pb"))


def test_read_hlo_op_scopes_decodes_module_with_jaxlib(tmp_path):
    scopes_mod.read_hlo_text.cache_clear()
    scopes_mod.read_hlo_op_scopes.cache_clear()
    proto = tmp_path / "m.hlo_proto.pb"
    proto.write_bytes(_varint(1 << 3 | 2) + _varint(3) + b"abc")
    text = '%op.1 = f32[] add(%a), metadata={op_name="jit(f)/add"}'
    with patch.object(scopes_mod, "_hlo_text_with_metadata", return_value=text) as m:
        assert scopes_mod.read_hlo_op_scopes(str(proto)) == {"op.1": "jit(f)/add"}
    m.assert_called_once_with(b"abc")


def test_hlo_print_options_class_finds_the_first_module_that_has_it():
    class Options:
        pass

    modules = {
        "jaxlib._hlo": SimpleNamespace(),
        "jaxlib.xla_extension": SimpleNamespace(HloPrintOptions=Options),
    }

    def fake_import(name):
        if name not in modules:
            raise ImportError(name)
        return modules[name]

    with patch("importlib.import_module", side_effect=fake_import):
        assert scopes_mod._hlo_print_options_class() is Options
    with patch("importlib.import_module", side_effect=ImportError):
        with pytest.raises(ImportError, match="HloPrintOptions"):
            scopes_mod._hlo_print_options_class()


def test_hlo_text_with_metadata_turns_metadata_printing_on():
    printed = {}

    class Options:
        print_metadata = False

    class FakeModule:
        def to_string(self, options):
            printed["metadata"] = options.print_metadata
            return "text"

    fake_client = SimpleNamespace(
        XlaComputation=lambda module_bytes: SimpleNamespace(get_hlo_module=FakeModule)
    )
    fake_jaxlib = SimpleNamespace(xla_client=fake_client)
    with patch.dict(
        sys.modules, {"jaxlib": fake_jaxlib, "jaxlib.xla_client": fake_client}
    ):
        with patch.object(scopes_mod, "_hlo_print_options_class", return_value=Options):
            assert scopes_mod._hlo_text_with_metadata(b"x") == "text"
    assert printed["metadata"] is True


# ----------------------------------------------------------- op executions


def test_op_class_and_collective_type():
    assert opx.op_class_of(None) == opx.XLA_CLASS
    assert opx.op_class_of("Uncategorized Events/XLA") == opx.XLA_CLASS
    assert opx.op_class_of("GEMM") == "GEMM"
    assert opx.collective_type("all-gather.3", "x") == "all-gather"
    assert opx.collective_type("all-to-all-start.1", "x") == "all-to-all"
    assert (
        opx.collective_type(None, "ncclDevKernel_ReduceScatter_RING")
        == "reduce-scatter"
    )
    assert (
        opx.collective_type(None, "ncclDevKernel_Generic_1") == opx.GENERIC_COLLECTIVE
    )


def test_shapes_drop_layouts_and_scratch_workspaces():
    meta = {"output": GEMM_OUT, "operands": GEMM_OPERANDS}
    assert opx.shapes_of(meta) == GEMM_SHAPES
    # a different workspace size must not change the signature
    other = {"output": "(bf16[8,16]{1,0}, s8[2048]{0})", "operands": GEMM_OPERANDS}
    assert opx.shapes_of(other) == opx.shapes_of(meta)
    # a pure int8 output is data, not scratch
    assert opx.shapes_of({"output": "s8[4]{0}"}) == (("s8[4]",), ())
    assert opx.shapes_of({}) is None
    assert opx.shapes_of(None) is None
    assert opx.shapes_of({"operands": []}) is None


def test_execution_properties():
    attributed = execution(shapes=GEMM_SHAPES, collective="all-gather")
    assert attributed.attributed and attributed.is_anchor
    assert attributed.signature == (GEMM_SHAPES, "all-gather")
    fusion = execution(op_class=opx.XLA_CLASS)
    assert not fusion.attributed and not fusion.is_anchor
    assert fusion.signature is None


def test_pick_module_defaults_to_the_busiest_and_validates():
    tree = SimpleNamespace(
        events=[
            kernel(1, "a", 0, 10, module="jit_small"),
            kernel(2, "b", 0, 90, module="jit_big"),
            {"cat": "cpu_op", "args": {"hlo_module": "ignored"}},
        ]
    )
    assert opx.available_modules(tree) == {"jit_small": 10, "jit_big": 90}
    assert opx.pick_module(tree, None) == "jit_big"
    assert opx.pick_module(tree, "jit_small") == "jit_small"
    with pytest.raises(ValueError, match="not found"):
        opx.pick_module(tree, "jit_nope")
    with pytest.raises(ValueError, match="no kernels"):
        opx.pick_module(SimpleNamespace(events=[]), None)


def test_pick_device_defaults_to_the_first_and_validates():
    tree = SimpleNamespace(
        events=[kernel(1, "a", 0, 1, pid=3), kernel(2, "b", 0, 1, pid=2)]
    )
    assert opx.pick_device(tree, "jit_m", None) == 2
    assert opx.pick_device(tree, "jit_m", 3) == 3
    with pytest.raises(ValueError, match="Device 9"):
        opx.pick_device(tree, "jit_m", 9)
    with pytest.raises(ValueError, match="No kernels"):
        opx.pick_device(tree, "jit_other", None)


def test_step_windows_and_pick_step():
    events = [
        module_event(100, 50),
        module_event(0, 10),
        module_event(200, 30),
        module_event(0, 999, thread="Steps"),  # not the XLA Modules row
        module_event(0, 999, pid=2),  # another device
        module_event(50, 5, module="jit_other"),
    ]
    windows = opx.step_windows(SimpleNamespace(events=events), 1, "jit_m")
    assert windows == [(0, 10), (100, 150), (200, 230)]
    assert opx.pick_step(windows, None) == 2  # median duration is 30
    assert opx.pick_step(windows, 0) == 0
    with pytest.raises(ValueError, match="out of range"):
        opx.pick_step(windows, 3)
    assert opx.pick_step([], None) == 0


def test_collect_folds_attributed_kernels_and_keeps_unattributed_separate():
    events = [
        module_event(0, 1000),
        kernel(1, "helper", 0, 10, hlo_op="custom-call.1", scope_id=5),
        kernel(2, "main", 5, 100, hlo_op="custom-call.1", scope_id=5),
        kernel(3, "cmd_a", 200, 20, cat="GEMM"),
        kernel(4, "cmd_b", 300, 30, cat="GEMM"),
        kernel(5, "ag", 400, 5, cat="Communication rccl/nccl"),
        kernel(
            6,
            "fusion",
            500,
            7,
            cat="Uncategorized Events/XLA",
            hlo_op="loop.2",
            scope_id=9,
        ),
        kernel(7, "other_device", 5, 5, pid=2),
        kernel(8, "other_module", 5, 5, module="jit_other"),
    ]
    with patch.object(opx, "find_hlo_proto", return_value="/x.pb"), patch.object(
        opx, "read_hlo_op_scopes", return_value={"custom-call.1": GEMM_SCOPE}
    ), patch.object(opx, "read_hlo_schedule", return_value=None):
        ops, sel = opx.collect_op_executions(
            analyzer(events, pb="/t.xplane.pb"), module="jit_m", device=1
        )
    gemm, cmd_a, cmd_b, comm, fusion = ops
    assert gemm.kernel_names == ["helper", "main"]
    assert gemm.time_us == pytest.approx(105)  # union of [0,10) and [5,105)
    assert (gemm.scope, gemm.hlo_op, gemm.attributed) == (
        GEMM_SCOPE,
        "custom-call.1",
        True,
    )
    assert not cmd_a.attributed and not cmd_b.attributed and cmd_a.hlo_op is None
    assert comm.collective == opx.GENERIC_COLLECTIVE
    assert fusion.op_class == opx.XLA_CLASS and fusion.scope is None
    assert [o.index for o in ops] == [0, 1, 2, 3, 4]
    assert sel.module == "jit_m" and sel.device == 1 and sel.program_id == "7"
    assert sel.scopes_available and sel.n_steps == 1
    assert sel.kernel_time_us == pytest.approx(sum(o.time_us for o in ops))
    assert sel.attributed_time_us == pytest.approx(gemm.time_us + fusion.time_us)
    assert sel.scoped_time_us == pytest.approx(gemm.time_us)


def test_collect_selects_a_step_window_and_survives_missing_protos(caplog):
    events = [
        module_event(0, 100),
        module_event(1000, 100),
        kernel(1, "first", 10, 5),
        kernel(2, "second", 1010, 5),
    ]
    with caplog.at_level("WARNING"):
        ops, sel = opx.collect_op_executions(
            analyzer(events, pb="/t.xplane.pb"), step=1
        )
    assert [o.kernel_names for o in ops] == [["second"]]
    assert sel.step == 1 and sel.n_steps == 2 and not sel.scopes_available
    assert "No HLO proto found" in caplog.text


def test_collect_without_step_windows_uses_all_kernels():
    events = [kernel(1, "a", 0, 5), kernel(2, "b", 10, 5, program_id=None)]
    ops, sel = opx.collect_op_executions(analyzer(events))
    assert len(ops) == 2 and sel.n_steps == 0 and sel.step == 0


# ---------------------------------------------------------------- alignment


def test_match_score_and_tier():
    a = execution(scope="s", shapes=GEMM_SHAPES, hlo_op="op.1")
    same = execution(scope="s", shapes=GEMM_SHAPES, hlo_op="op.1")
    renamed = execution(scope="s", shapes=GEMM_SHAPES, hlo_op="other.9")
    shape_only = execution(scope="t", shapes=GEMM_SHAPES)
    scope_only = execution(scope="s", shapes=OTHER_SHAPES)
    unrelated = execution(scope="t", shapes=OTHER_SHAPES)
    unknown_side = execution()
    other_class = execution(op_class="TE", scope="s", shapes=GEMM_SHAPES)

    assert match_score(a, same) == 6 and match_tier(a, same) == TIER_SCOPE_SHAPE
    assert match_score(a, renamed) == 5
    assert match_score(a, shape_only) == 3 and match_tier(a, shape_only) == TIER_SHAPE
    assert match_score(a, scope_only) == 3 and match_tier(a, scope_only) == TIER_SCOPE
    assert match_score(a, unrelated) == 0
    assert (
        match_score(a, unknown_side) == 1 and match_tier(a, unknown_side) == TIER_CLASS
    )
    assert match_score(a, other_class) == 0


def test_collectives_of_different_known_types_never_match():
    comm = dict(op_class="Communication rccl/nccl")
    gather = execution(collective="all-gather", **comm)
    reduce = execution(collective="all-reduce", **comm)
    generic = execution(collective=opx.GENERIC_COLLECTIVE, **comm)
    assert match_score(gather, reduce) == 0
    assert match_score(gather, generic) == 1
    assert match_score(gather, execution(collective="all-gather", **comm)) == 1


def test_align_sequences_keeps_order_and_maximises_score():
    pairs = align_sequences("abcd", "xbd", lambda p, q: 2 if p == q else 0)
    matched = [p for p in pairs if None not in p]
    assert matched == [(1, 1), (3, 2)]
    assert sorted(i for i, _ in pairs if i is not None) == [0, 1, 2, 3]
    assert sorted(j for _, j in pairs if j is not None) == [0, 1, 2]
    assert align_sequences([], "ab", lambda p, q: 1) == [(None, 0), (None, 1)]
    assert align_sequences("ab", [], lambda p, q: 1) == [(0, None), (1, None)]


def _gemm(index, scope, shapes, hlo_op, start, time_us=10.0):
    return execution(
        index=index,
        scope=scope,
        shapes=shapes,
        hlo_op=hlo_op,
        start_us=start,
        time_us=time_us,
    )


def test_align_anchors_matches_across_renamed_ops_and_reports_unmatched():
    baseline = [
        _gemm(0, "s1", GEMM_SHAPES, "custom-call.1", 0),
        _gemm(1, "s2", OTHER_SHAPES, "custom-call.2", 10),
        execution(op_class="FA FWD", scope="attn", shapes=OTHER_SHAPES, start_us=20),
        execution(op_class=opx.XLA_CLASS, scope="f", start_us=5),
    ]
    variant = [
        _gemm(0, "s1", GEMM_SHAPES, "cublas-lt-matmul.7", 0, time_us=20.0),
        execution(op_class="TE", scope="te", shapes=OTHER_SHAPES, start_us=15),
        execution(op_class=opx.XLA_CLASS, scope="f", start_us=6),
    ]
    pairs = align_anchors(baseline, variant)
    kinds = [
        (p.baseline.op_class if p.baseline else None, p.variant is not None, p.tier)
        for p in pairs
    ]
    assert kinds == [
        ("GEMM", True, TIER_SCOPE_SHAPE),  # same GEMM despite different hlo_op names
        ("GEMM", False, None),  # baseline only
        (None, True, None),  # TE: variant only
        ("FA FWD", False, None),  # attention: baseline only
    ]


def test_rollup_regions_sums_fusions_per_scope():
    baseline = [
        execution(op_class=opx.XLA_CLASS, scope="a", time_us=5, kernel_names=["k"]),
        execution(op_class=opx.XLA_CLASS, scope="a", time_us=7),
        execution(op_class=opx.XLA_CLASS, scope=None, time_us=3),
        execution(op_class="GEMM", scope="a"),  # anchors are not rolled up
    ]
    variant = [execution(op_class=opx.XLA_CLASS, scope="a", time_us=1)]
    regions = {r.scope: r for r in rollup_regions(baseline, variant)}
    assert set(regions) == {"a", UNATTRIBUTED}
    assert (regions["a"].baseline_count, regions["a"].baseline_time_us) == (2, 12)
    assert (regions["a"].variant_count, regions["a"].variant_time_us) == (1, 1)
    assert regions[UNATTRIBUTED].variant_count == 0


# ------------------------------------------------------- JaxTraceDiff & report


def _trace(gemm_us, with_extra=False, ids=("custom-call.1", "custom-call.2")):
    events = [module_event(0, 10000)]
    events.append(kernel(1, "gemm_a", 0, gemm_us, hlo_op=ids[0], scope_id=1))
    events.append(
        kernel(
            2,
            "gemm_b",
            100,
            50,
            hlo_op=ids[1],
            scope_id=2,
            output="bf16[2,2]{1,0}",
            operands=["bf16[2,2]{1,0}"],
        )
    )
    events.append(
        kernel(
            3,
            "fusion",
            200,
            8,
            cat="Uncategorized Events/XLA",
            hlo_op="loop.1",
            scope_id=3,
        )
    )
    events.append(kernel(4, "no_meta_gemm", 300, 4))
    if with_extra:
        events.append(
            kernel(
                5,
                "ag",
                400,
                40,
                cat="Communication rccl/nccl",
                hlo_op="all-gather.1",
                scope_id=4,
            )
        )
    return events


def _diff(baseline_events, variant_events, **kwargs):
    scopes = {
        "custom-call.1": GEMM_SCOPE,
        "cublas-lt-matmul.9": GEMM_SCOPE,
        "custom-call.2": "jit(step)/other",
        "cublas-lt-matmul.10": "jit(step)/other",
        "loop.1": "jit(step)/f",
    }
    with patch.object(opx, "find_hlo_proto", return_value="/x.pb"), patch.object(
        opx, "read_hlo_op_scopes", return_value=scopes
    ), patch.object(opx, "read_hlo_schedule", return_value=None):
        diff = JaxTraceDiff(
            analyzer(baseline_events, pb="/b.xplane.pb"),
            analyzer(variant_events, pb="/v.xplane.pb"),
            **kwargs,
        )
    diff.generate_tracediff_report()
    return diff


def test_diffing_a_trace_with_itself_matches_everything_with_no_delta():
    diff = _diff(_trace(100), _trace(100))
    df = diff.diff_stats_df
    assert set(df["match"]) == {jax_report.MATCH_BOTH}
    assert df["diff_us"].abs().max() == 0
    assert (df["speedup"] == 1).all()
    assert diff.coverage["baseline"]["pct_matched_one_to_one"] > 0


def test_diff_reports_speedup_unmatched_ops_and_coverage():
    diff = _diff(
        _trace(100),
        _trace(50, with_extra=True, ids=("cublas-lt-matmul.9", "cublas-lt-matmul.10")),
    )
    df = diff.diff_stats_df
    gemm = df[
        (df.op_class == "GEMM") & (df.match == "both") & (df.time_us_baseline == 100)
    ].iloc[0]
    assert gemm.speedup == pytest.approx(2.0) and gemm.diff_us == pytest.approx(-50)
    assert gemm.match_tier == TIER_SCOPE_SHAPE
    only_variant = df[df.match == jax_report.MATCH_VARIANT_ONLY]
    assert list(only_variant.op_class) == ["Communication rccl/nccl"]
    assert only_variant.iloc[0].speedup == 0  # no baseline time
    region = df[df.row_type == jax_report.ROW_REGION]
    assert list(region.scope) == ["jit(step)/f"]
    cov = diff.coverage
    assert cov["module"] == "jit_m"
    assert 0 < cov["variant"]["pct_with_hlo_metadata"] < 100
    assert cov["variant"]["pct_with_scope"] <= cov["variant"]["pct_with_hlo_metadata"]
    assert cov["baseline"]["pct_rolled_up_by_shared_scope"] > 0
    assert not diff.diff_stats_summary_df.empty
    assert "shapes" in diff.diff_stats_unique_args_summary_df.columns


def test_scope_rollup_rows_report_which_side_has_the_scope():
    baseline = _trace(100) + [
        kernel(
            9,
            "b_only",
            500,
            3,
            cat="Uncategorized Events/XLA",
            hlo_op="loop.b",
            scope_id=8,
        )
    ]
    variant = _trace(100) + [
        kernel(
            9,
            "v_only",
            500,
            3,
            cat="Uncategorized Events/XLA",
            hlo_op="loop.v",
            scope_id=8,
        )
    ]
    scopes = {
        "loop.b": "jit(step)/only_b",
        "loop.v": "jit(step)/only_v",
        "loop.1": "jit(step)/f",
    }
    with patch.object(opx, "find_hlo_proto", return_value="/x.pb"), patch.object(
        opx, "read_hlo_op_scopes", return_value=scopes
    ), patch.object(opx, "read_hlo_schedule", return_value=None):
        diff = JaxTraceDiff(analyzer(baseline, "/b.pb"), analyzer(variant, "/v.pb"))
    diff.generate_tracediff_report()
    regions = diff.diff_stats_df[diff.diff_stats_df.row_type == jax_report.ROW_REGION]
    assert dict(zip(regions.scope, regions.match)) == {
        "jit(step)/f": jax_report.MATCH_BOTH,
        "jit(step)/only_b": jax_report.MATCH_BASELINE_ONLY,
        "jit(step)/only_v": jax_report.MATCH_VARIANT_ONLY,
    }


def test_variant_must_contain_the_baseline_module():
    with pytest.raises(ValueError, match="not found"):
        _diff(_trace(100), [kernel(1, "k", 0, 1, module="jit_other")])


def test_print_report_files_writes_every_output(tmp_path):
    diff = _diff(_trace(100), _trace(60, with_extra=True))
    diff.diff_stats_df = pd.DataFrame()  # files must be generated on demand
    diff.print_tracediff_report_files(str(tmp_path / "out"))
    out = tmp_path / "out"
    assert sorted(os.listdir(out)) == [
        "coverage.json",
        "diff_stats.csv",
        "diff_stats_summary.csv",
        "diff_stats_unique_args_summary.csv",
        "merged_ops_output.txt",
    ]
    assert json.loads((out / "coverage.json").read_text())["module"] == "jit_m"
    text = (out / "merged_ops_output.txt").read_text()
    assert text.startswith("marker")
    assert "nan" not in text.lower().replace("(no scope)", "")
    assert "=" in text and ">" in text


def test_report_of_an_empty_diff_is_empty():
    selection = SimpleNamespace(
        module="m",
        device=1,
        step=0,
        n_steps=1,
        program_id=None,
        kernel_time_us=0.0,
        attributed_time_us=0.0,
        scoped_time_us=0.0,
    )
    report = jax_report.JaxDiffReport([], [], selection, selection)
    assert report.diff_stats_df.empty
    assert report.summary_df.empty and report.unique_args_df.empty
    assert report.coverage["baseline"]["pct_matched_one_to_one"] == 0
    assert report.merged_ops_text().count("\n") == 1  # the header only
    speedup = jax_report.JaxDiffReport._speedup(1.0, 0.0)
    assert speedup != speedup  # nan


def test_from_files_builds_both_analyzers():
    fake = SimpleNamespace(from_file=lambda profile_filepath: profile_filepath)
    with patch("TraceLens.TreePerf.JaxTreePerfAnalyzer", fake), patch.object(
        JaxTraceDiff, "__init__", return_value=None
    ) as init:
        JaxTraceDiff.from_files("a.xplane.pb", "b.xplane.pb", module="m")
    init.assert_called_once_with("a.xplane.pb", "b.xplane.pb", module="m")


# --------------------------------------------------------------- CLI & setup


def test_cli_parser_defaults_and_options():
    args = cli.build_parser().parse_args(
        ["--baseline_xplane_path", "a", "--variant_xplane_path", "b"]
    )
    assert (args.output_dir, args.module, args.device, args.step) == (
        "jax_trace_diff",
        None,
        None,
        None,
    )
    args = cli.build_parser().parse_args(
        [
            "--baseline_xplane_path",
            "a",
            "--variant_xplane_path",
            "b",
            "--module",
            "m",
            "--device",
            "2",
            "--step",
            "1",
            "--output_dir",
            "o",
        ]
    )
    assert (args.module, args.device, args.step, args.output_dir) == ("m", 2, 1, "o")


def test_cli_exits_with_install_hint_without_the_jax_extra():
    with patch.dict(sys.modules, {"jaxlib": None}):
        with pytest.raises(SystemExit) as exc:
            cli._require_jax_extra()
    assert "TraceLens[jax]" in str(exc.value)


def test_cli_extra_check_covers_xprof_and_passes_when_both_are_present():
    with patch.dict(sys.modules, {"jaxlib": SimpleNamespace(), "xprof": None}):
        with pytest.raises(SystemExit):
            cli._require_jax_extra()
    with patch.dict(
        sys.modules, {"jaxlib": SimpleNamespace(), "xprof": SimpleNamespace()}
    ):
        cli._require_jax_extra()  # no exit


def test_cli_main_runs_the_diff_and_prints_coverage(capsys):
    coverage = {
        side: {
            "device": 1,
            "step": 0,
            "n_steps": 1,
            "pct_matched_one_to_one": 80.0,
            "pct_rolled_up_by_shared_scope": 5.0,
        }
        for side in ("baseline", "variant")
    }
    fake = SimpleNamespace(coverage=coverage)
    with patch.object(cli, "_require_jax_extra"), patch.object(
        cli, "generate_trace_diff_jax", return_value=fake
    ) as run:
        cli.main(
            [
                "--baseline_xplane_path",
                "a",
                "--variant_xplane_path",
                "b",
                "--output_dir",
                "o",
            ]
        )
    run.assert_called_once_with("a", "b", "o", module=None, device=None, step=None)
    out = capsys.readouterr().out
    assert (
        "80.0% of GPU time matched one to one" in out and "Wrote the diff to o" in out
    )


def test_generate_trace_diff_jax_writes_the_report(tmp_path):
    fake = SimpleNamespace(
        generate_tracediff_report=lambda: None,
        print_tracediff_report_files=lambda folder: os.makedirs(folder),
    )
    with patch.object(JaxTraceDiff, "from_files", return_value=fake) as from_files:
        diff = cli.generate_trace_diff_jax("a", "b", str(tmp_path / "o"), module="m")
    assert diff is fake and (tmp_path / "o").is_dir()
    from_files.assert_called_once_with("a", "b", module="m", device=None, step=None)


def test_cli_entry_point_is_gated_on_the_jax_extra():
    setup_text = open(SETUP_PY, encoding="utf-8").read()
    entry = re.search(r'"(TraceLens_generate_trace_diff_jax = [^"]+)"', setup_text)
    assert entry is not None
    assert entry.group(1).endswith("generate_trace_diff_jax:main [jax]")
    jax_extra = re.search(r'"jax": \[(.*?)\],\n        "comparative"', setup_text, re.S)
    assert '"jaxlib"' in jax_extra.group(1)
