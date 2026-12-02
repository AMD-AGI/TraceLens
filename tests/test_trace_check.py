###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import warnings

import pytest

from TraceLens.PerfModel.trace_constants import TraceConstants
from TraceLens.TraceUtils.utils.benchmark_config import BenchmarkConfig
from TraceLens.TraceUtils.utils import trace_check
from TraceLens.TraceUtils.utils.trace_check import Status
from TraceLens.Trace2Tree.trace_to_tree import TraceToTree


def _kernel(ts, dur=10, corr=None, pid=0, tid=1):
    e = {
        "cat": "kernel",
        "name": "gemm",
        "ph": "X",
        "ts": ts,
        "dur": dur,
        "pid": pid,
        "tid": tid,
    }
    if corr is not None:
        e["args"] = {"correlation": corr}
    return e


def _cpu_op(ts, dur=5):
    return {"cat": "cpu_op", "name": "aten::mm", "ph": "X", "ts": ts, "dur": dur}


def _python_func(ts, dur=5):
    return {
        "cat": "python_function",
        "name": "forward",
        "ph": "X",
        "ts": ts,
        "dur": dur,
    }


def _graph_launch(ts, dur=5):
    return {
        "cat": "cuda_runtime",
        "name": "hipGraphLaunch",
        "ph": "X",
        "ts": ts,
        "dur": dur,
    }


def _runtime(ts, corr, pid=0, tid=0, dur=5):
    return {
        "cat": "cuda_runtime",
        "name": "cudaLaunchKernel",
        "ph": "X",
        "ts": ts,
        "dur": dur,
        "pid": pid,
        "tid": tid,
        "args": {"correlation": corr},
    }


def _ac2g(corr, ph, pid, tid):
    return {"cat": "ac2g", "id": corr, "ph": ph, "pid": pid, "tid": tid}


class TestKernelPresence:
    def test_empty_events_reports_error(self):
        report = trace_check.run_trace_checks([], framework="pytorch")
        assert any(
            "No GPU kernel events" in f.message and f.status == Status.ERROR
            for f in report.findings
        )

    def test_has_kernels_passes(self):
        events = [_kernel(i * 100) for i in range(5)]
        report = trace_check.run_trace_checks(events, framework="pytorch")
        assert not any("No GPU kernel events" in f.message for f in report.findings)

    def test_skipped_for_jax(self):
        report = trace_check.run_trace_checks([], framework="jax")
        assert not any("No GPU kernel events" in f.message for f in report.findings)


class TestTraceFileSize:
    def test_normal_size_no_finding(self, tmp_path):
        p = tmp_path / "trace.json"
        p.write_text('{"traceEvents": []}' + " " * 200_000)
        report = trace_check.run_pre_load_checks(str(p))
        assert not report.findings

    def test_small_file_no_finding(self, tmp_path):
        # Tiny files are no longer flagged here; emptiness is _check_kernels_present.
        p = tmp_path / "trace.json"
        p.write_text('{"traceEvents": []}')
        report = trace_check.run_pre_load_checks(str(p))
        assert not report.findings

    def test_large_uncompressed_warns(self, tmp_path, monkeypatch):
        monkeypatch.setattr(trace_check, "_MAX_TRACE_BYTES_UNCOMPRESSED", 100)
        p = tmp_path / "trace.json"
        p.write_text(" " * 500)
        report = trace_check.run_pre_load_checks(str(p))
        assert any(
            "consider splitting" in f.message and f.status == Status.WARN
            for f in report.findings
        )

    def test_large_compressed_warns(self, tmp_path, monkeypatch):
        monkeypatch.setattr(trace_check, "_MAX_TRACE_BYTES_COMPRESSED", 100)
        p = tmp_path / "trace.json.gz"
        p.write_bytes(b"\x00" * 500)
        report = trace_check.run_pre_load_checks(str(p))
        msgs = [f.message for f in report.findings if f.status == Status.WARN]
        assert any("consider splitting" in m and "compressed" in m for m in msgs)

    def test_compressed_under_uncompressed_limit_no_finding(
        self, tmp_path, monkeypatch
    ):
        # A .json.gz is gated by the compressed limit, not the (larger) uncompressed one.
        monkeypatch.setattr(trace_check, "_MAX_TRACE_BYTES_COMPRESSED", 10_000)
        monkeypatch.setattr(trace_check, "_MAX_TRACE_BYTES_UNCOMPRESSED", 100)
        p = tmp_path / "trace.json.gz"
        p.write_bytes(b"\x00" * 500)
        report = trace_check.run_pre_load_checks(str(p))
        assert not report.findings

    def test_missing_file_no_finding(self, tmp_path):
        report = trace_check.run_pre_load_checks(str(tmp_path / "nope.json"))
        assert not report.findings


class TestCpuOpShapes:
    def test_shapes_present_passes(self):
        events = [_kernel(100)] + [
            {
                "cat": "cpu_op",
                "name": "aten::mm",
                "ph": "X",
                "ts": i * 100,
                "dur": 5,
                "args": {"Input Dims": [[32, 64]]},
            }
            for i in range(20)
        ]
        report = trace_check.run_trace_checks(events, framework="pytorch")
        assert not any("input shapes" in f.message for f in report.findings)

    def test_no_shapes_warns(self):
        events = [_kernel(100)] + [_cpu_op(i * 100) for i in range(20)]
        report = trace_check.run_trace_checks(events, framework="pytorch")
        assert any(
            "input shapes" in f.message and f.status == Status.WARN
            for f in report.findings
        )

    def test_no_cpu_ops_no_finding(self):
        events = [_kernel(i * 100) for i in range(20)]
        report = trace_check.run_trace_checks(events, framework="pytorch")
        assert not any("input shapes" in f.message for f in report.findings)

    def test_skipped_for_jax(self):
        events = [_kernel(100)] + [_cpu_op(i * 100) for i in range(20)]
        report = trace_check.run_trace_checks(events, framework="jax")
        assert not any("input shapes" in f.message for f in report.findings)


def _build_tree(events):
    tree = TraceToTree(events)
    tree.build_tree(add_python_func=False)
    return tree


class TestKernelDropDetection:
    def test_all_launches_matched_no_drops(self):
        """Every runtime launch has a matching GPU kernel via correlation ID."""
        events = [
            _cpu_op(0, dur=1000),
            _runtime(100, corr=1),
            _ac2g(1, "s", pid=0, tid=0),
            _ac2g(1, "f", pid=0, tid=1),
            _kernel(110, corr=1),
            _runtime(200, corr=2),
            _ac2g(2, "s", pid=0, tid=0),
            _ac2g(2, "f", pid=0, tid=1),
            _kernel(210, corr=2),
        ]
        report = trace_check.run_trace_checks(
            pre_report=False, tree=_build_tree(events)
        )
        assert not any(
            "no corresponding GPU kernel" in f.message for f in report.findings
        )

    def test_missing_kernel_triggers_warning(self):
        """A runtime launch with no matching GPU kernel is a dropped kernel."""
        events = [
            _cpu_op(0, dur=1000),
            _runtime(100, corr=1),
            _ac2g(1, "s", pid=0, tid=0),
            _ac2g(1, "f", pid=0, tid=1),
            _kernel(110, corr=1),
            _runtime(200, corr=2),
            _ac2g(2, "s", pid=0, tid=0),
            _ac2g(2, "f", pid=0, tid=1),
            # no kernel with corr=2 — dropped
        ]
        report = trace_check.run_trace_checks(
            pre_report=False, tree=_build_tree(events)
        )
        assert any(
            "no corresponding GPU kernel" in f.message and f.status == Status.WARN
            for f in report.findings
        )

    def test_no_runtime_events_no_finding(self):
        """Traces without runtime events (e.g. rocprof) skip the check."""
        events = [_kernel(i * 100) for i in range(20)]
        report = trace_check.run_trace_checks(
            pre_report=False, tree=_build_tree(events)
        )
        assert not any(
            "no corresponding GPU kernel" in f.message for f in report.findings
        )

    def test_message_includes_count(self):
        """The finding message should report how many launches had no kernel."""
        events = [
            _cpu_op(0, dur=1000),
            _runtime(100, corr=1),
            _runtime(200, corr=2),
            _runtime(300, corr=3),
        ]
        report = trace_check.run_trace_checks(
            pre_report=False, tree=_build_tree(events)
        )
        finding = next(
            f for f in report.findings if "no corresponding GPU kernel" in f.message
        )
        assert "3" in finding.message


class TestCallStackMissing:
    def test_python_function_events_pass(self):
        events = [_kernel(i * 100) for i in range(20)] + [_python_func(50)]
        report = trace_check.run_trace_checks(events)
        assert not any("call stack data" in f.message for f in report.findings)

    def test_no_python_func_warns(self):
        events = [_kernel(i * 100) for i in range(20)]
        report = trace_check.run_trace_checks(events)
        assert any(
            "call stack data" in f.message and f.status == Status.WARN
            for f in report.findings
        )


class TestGraphMode:
    def test_eager_mode_no_finding(self):
        events = [_kernel(i * 100) for i in range(20)]
        report = trace_check.run_trace_checks(events)
        assert not any("graph launch" in f.message for f in report.findings)

    def test_graph_launch_without_capture_warns(self):
        events = [_kernel(i * 100) for i in range(20)] + [_graph_launch(500)]
        report = trace_check.run_trace_checks(events, capture_folder=None)
        assert any(
            "graph launch" in f.message and f.status == Status.WARN
            for f in report.findings
        )

    def test_graph_launch_with_capture_ok(self):
        events = [_kernel(i * 100) for i in range(20)] + [_graph_launch(500)]
        report = trace_check.run_trace_checks(events, capture_folder="/some/path")
        assert not any("graph launch" in f.message for f in report.findings)


class TestBypass:
    def test_env_var_skips_quality_check(self, monkeypatch, tmp_path):
        """TRACELENS_SKIP_QUALITY_CHECK=1 prevents run_trace_checks from being called."""
        import json

        from TraceLens.util import DataLoader

        trace_file = tmp_path / "trace.json"
        trace_file.write_text(json.dumps({"traceEvents": []}))
        monkeypatch.setenv("TRACELENS_SKIP_QUALITY_CHECK", "1")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            DataLoader.load_trace_events(str(trace_file))
            health_warnings = [x for x in w if "trace_check" in str(x.message)]
            assert len(health_warnings) == 0

    def test_env_var_unset_runs_checks(self, monkeypatch, tmp_path):
        import json

        from TraceLens.util import DataLoader

        trace_file = tmp_path / "trace.json"
        trace_file.write_text(json.dumps({"traceEvents": []}))
        monkeypatch.delenv("TRACELENS_SKIP_QUALITY_CHECK", raising=False)
        with pytest.raises(ValueError, match="No GPU kernel events"):
            DataLoader.load_trace_events(str(trace_file), framework="pytorch")


class TestLogFindings:
    def test_warn_emits_user_warning(self):
        report = trace_check.TraceCheckReport(
            findings=[trace_check.TraceCheck(Status.WARN, "test message")]
        )
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            report.log_findings()
            assert len(w) == 1
            assert "test message" in str(w[0].message)
            assert w[0].category is UserWarning

    def test_error_raises_value_error(self):
        report = trace_check.TraceCheckReport(
            findings=[trace_check.TraceCheck(Status.ERROR, "error message")]
        )
        with pytest.raises(ValueError, match="error message"):
            report.log_findings()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
class TestHelpers:
    def test_coefficient_of_variation_empty(self):
        assert trace_check.coefficient_of_variation([]) == 0.0

    def test_coefficient_of_variation_uniform(self):
        assert trace_check.coefficient_of_variation([5, 5, 5]) == 0.0

    def test_coefficient_of_variation_varied(self):
        cv = trace_check.coefficient_of_variation([1, 2, 3, 4, 5])
        assert 0.4 < cv < 0.6


# ---------------------------------------------------------------------------
# Detailed pre-report checks
# ---------------------------------------------------------------------------
class TestDetailedPreReport:
    def test_detailed_checks_skipped_by_default(self):
        events = [_kernel(i * 100) for i in range(50)]
        report = trace_check.run_trace_checks(events, framework="pytorch")
        assert not any("CV>=" in f.message for f in report.findings)
        assert not any("GPU idle" in f.message for f in report.findings)

    def test_detailed_checks_run_when_enabled(self, monkeypatch):
        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        events = [_kernel(i * 100) for i in range(50)]
        report = trace_check.run_trace_checks(events, framework="pytorch")
        # A detailed pre-report check now runs that is skipped by default.
        assert "_check_runtime_variability" in report.ran_checks

    def test_cpu_op_shapes_detailed_low_coverage(self, monkeypatch):
        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        events = [_kernel(100)] + [_cpu_op(i * 100) for i in range(50)]
        report = trace_check.run_trace_checks(events, framework="pytorch")
        assert any("cpu_ops have shapes" in f.message for f in report.findings)

    def test_cpu_op_shapes_detailed_high_coverage(self, monkeypatch):
        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        events = [_kernel(100)] + [
            {
                "cat": "cpu_op",
                "name": "aten::mm",
                "ph": "X",
                "ts": i * 100,
                "dur": 5,
                "args": {"Input Dims": [[32, 64]]},
            }
            for i in range(50)
        ]
        report = trace_check.run_trace_checks(events, framework="pytorch")
        assert not any("cpu_ops have shapes" in f.message for f in report.findings)

    def test_cpu_gpu_ratio_normal(self, monkeypatch):
        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        events = [_kernel(i * 100) for i in range(20)] + [
            _cpu_op(i * 100) for i in range(20)
        ]
        report = trace_check.run_trace_checks(events, framework="pytorch")
        assert not any("CPU:GPU" in f.message for f in report.findings)

    def test_cpu_gpu_ratio_suspicious(self, monkeypatch):
        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        events = [_kernel(100)] + [_cpu_op(i) for i in range(1000)]
        report = trace_check.run_trace_checks(events, framework="pytorch")
        assert any("CPU:GPU" in f.message for f in report.findings)

    def test_runtime_variability_stable(self, monkeypatch):
        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        events = [
            {
                "cat": "kernel",
                "name": "gemm",
                "ph": "X",
                "ts": i * 100,
                "dur": 10,
                "args": {"grid": "[1,1,1]", "block": "[256,1,1]"},
            }
            for i in range(50)
        ]
        report = trace_check.run_trace_checks(events, framework="pytorch")
        assert not any("CV>=" in f.message for f in report.findings)

    def test_jax_metadata_richness_skipped_for_pytorch(self, monkeypatch):
        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        events = [_kernel(i * 100) for i in range(20)]
        report = trace_check.run_trace_checks(events, framework="pytorch")
        assert not any("HLO metadata" in f.message for f in report.findings)

    def test_jax_metadata_richness_sparse(self, monkeypatch):
        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        events = [
            {"cat": "kernel", "ph": "X", "ts": i, "dur": 1, "name": "k", "args": {}}
            for i in range(20)
        ]
        report = trace_check.run_trace_checks(events, framework="jax")
        assert any("HLO metadata" in f.message for f in report.findings)


# ---------------------------------------------------------------------------
# Post-report checks
# ---------------------------------------------------------------------------
class TestPostReportChecks:
    def _make_dfs(self, idle_pct=5.0, num_ops=10, shape_coverage=1.0):
        import pandas as pd

        timeline = pd.DataFrame(
            {
                "type": ["computation_time", "idle_time"],
                "percent": [100 - idle_pct, idle_pct],
            }
        )
        ops_summary = pd.DataFrame(
            {"name": [f"op_{i}" for i in range(num_ops)], "Count": [10] * num_ops}
        )
        shaped = int(num_ops * shape_coverage)
        dims = [[[32, 64]]] * shaped + [None] * (num_ops - shaped)
        ops_unique_args = pd.DataFrame(
            {
                "name": [f"op_{i}" for i in range(num_ops)],
                "Input Dims": dims,
                "total_subtree_kernel_time_sum": [100.0] * num_ops,
                "total_direct_kernel_time_sum": [90.0] * num_ops,
            }
        )
        return {
            "gpu_timeline": timeline,
            "ops_summary": ops_summary,
            "ops_unique_args": ops_unique_args,
        }

    def test_post_report_skipped_without_env(self):
        report = trace_check.run_trace_checks(pre_report=False, dfs={})
        # Only kernels_dropped_correlation runs (basic), not detailed checks
        assert not any("GPU idle" in f.message for f in report.findings)

    def test_ops_have_shapes_good_coverage(self, monkeypatch):
        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        dfs = self._make_dfs(shape_coverage=1.0)
        report = trace_check.run_trace_checks(
            pre_report=False, dfs=dfs, framework="pytorch"
        )
        assert not any("ops have shapes" in f.message for f in report.findings)

    def test_ops_have_shapes_poor_coverage(self, monkeypatch):
        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        dfs = self._make_dfs(shape_coverage=0.1)
        report = trace_check.run_trace_checks(
            pre_report=False, dfs=dfs, framework="pytorch"
        )
        assert any("ops have shapes" in f.message for f in report.findings)

    def test_attention_kernel_count_skipped_for_pytorch(self, monkeypatch):
        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        dfs = self._make_dfs()
        report = trace_check.run_trace_checks(
            pre_report=False, dfs=dfs, framework="pytorch"
        )
        assert not any("Attention launches" in f.message for f in report.findings)

    def test_attention_kernel_count_mismatch(self, monkeypatch):
        import pandas as pd

        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        dfs = self._make_dfs()
        dfs["gpu_timeline"] = pd.DataFrame(
            {"type": ["idle_time"], "percent": [5.0], "gpu_pid": [0]}
        )
        dfs["op_fa_fwd"] = pd.DataFrame({"name": ["fmha_fwd"], "name_count": [10]})
        cfg = trace_check.AttnCountConfig(num_layers=4, num_steps=2, num_gpus=1)
        report = trace_check.run_trace_checks(
            pre_report=False, dfs=dfs, framework="jax", attn_cfg=cfg
        )
        assert any("Attention launches" in f.message for f in report.findings)

    def test_attention_kernel_count_disabled_without_config(self, monkeypatch):
        import pandas as pd

        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        dfs = self._make_dfs()
        dfs["op_fa_fwd"] = pd.DataFrame({"name": ["fmha_fwd"], "name_count": [10]})
        report = trace_check.run_trace_checks(
            pre_report=False, dfs=dfs, framework="jax"
        )
        assert not any("Attention launches" in f.message for f in report.findings)

    def test_ops_have_shapes_missing_column(self, monkeypatch):
        import pandas as pd

        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        dfs = self._make_dfs()
        dfs["ops_unique_args"] = pd.DataFrame({"name": ["op"]})
        report = trace_check.run_trace_checks(
            pre_report=False, dfs=dfs, framework="pytorch"
        )
        assert not any("ops have shapes" in f.message for f in report.findings)

    def test_ops_have_shapes_empty_df(self, monkeypatch):
        import pandas as pd

        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        dfs = self._make_dfs()
        dfs["ops_unique_args"] = pd.DataFrame({"Input Dims": []})
        report = trace_check.run_trace_checks(
            pre_report=False, dfs=dfs, framework="pytorch"
        )
        assert not any("ops have shapes" in f.message for f in report.findings)

    def test_attention_kernel_count_no_sheets(self, monkeypatch):
        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        dfs = self._make_dfs()
        cfg = trace_check.AttnCountConfig(num_layers=4, num_steps=2, num_gpus=1)
        report = trace_check.run_trace_checks(
            pre_report=False, dfs=dfs, framework="jax", attn_cfg=cfg
        )
        assert not any("Attention launches" in f.message for f in report.findings)

    def test_attention_kernel_count_no_gpus(self, monkeypatch):
        import pandas as pd

        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        dfs = self._make_dfs()
        dfs["op_fa_fwd"] = pd.DataFrame({"name": ["fmha"], "name_count": [10]})
        cfg = trace_check.AttnCountConfig(num_layers=4, num_steps=2)
        report = trace_check.run_trace_checks(
            pre_report=False, dfs=dfs, framework="jax", attn_cfg=cfg
        )
        assert not any("Attention launches" in f.message for f in report.findings)

    def test_attention_kernel_count_match(self, monkeypatch):
        import pandas as pd

        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        dfs = self._make_dfs()
        dfs["gpu_timeline"] = pd.DataFrame(
            {"type": ["idle_time"], "percent": [5.0], "gpu_pid": [0]}
        )
        # 1 gpu * 2 steps * 4 layers * 1 call * 1 unique = 8 launches
        dfs["op_fa_fwd"] = pd.DataFrame({"name": ["fmha"], "name_count": [8]})
        cfg = trace_check.AttnCountConfig(num_layers=4, num_steps=2, num_gpus=1)
        report = trace_check.run_trace_checks(
            pre_report=False, dfs=dfs, framework="jax", attn_cfg=cfg
        )
        assert not any("Attention launches" in f.message for f in report.findings)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------
class TestEdgeCases:
    def test_coefficient_of_variation_zero_mean(self):
        assert trace_check.coefficient_of_variation([0, 0, 0]) == 0.0

    def test_attn_count_config_enabled(self):
        cfg = trace_check.AttnCountConfig(num_layers=4, num_steps=2)
        assert cfg.enabled
        cfg2 = trace_check.AttnCountConfig()
        assert not cfg2.enabled

    def test_runtime_variability_high_cv(self, monkeypatch):
        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        events = []
        for i in range(20):
            dur = 10 if i % 2 == 0 else 1000
            events.append(
                {
                    "cat": "kernel",
                    "name": "unstable_kernel",
                    "ph": "X",
                    "ts": i * 2000,
                    "dur": dur,
                    "args": {"grid": "[1,1,1]", "block": "[256,1,1]"},
                }
            )
        report = trace_check.run_trace_checks(events, framework="pytorch")
        assert any("CV>=" in f.message for f in report.findings)

    def _timeline(self, idle_pct):
        import pandas as pd

        return pd.DataFrame(
            {
                "type": ["computation_time", "idle_time", "total_time"],
                "time ms": [100.0 - idle_pct, idle_pct, 100.0],
                "percent": [100.0 - idle_pct, idle_pct, 100.0],
            }
        )

    def test_gpu_idle_high_is_info_not_warn(self, monkeypatch):
        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        dfs = {"gpu_timeline": self._timeline(idle_pct=88.0)}
        report = trace_check.run_trace_checks(
            pre_report=False, dfs=dfs, framework="pytorch"
        )
        idle = [f for f in report.findings if "GPU idle" in f.message]
        assert len(idle) == 1
        # Red flag, not a defect: INFO level, never WARN/ERROR.
        assert idle[0].status == Status.INFO

    def test_gpu_idle_low_no_finding(self, monkeypatch):
        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        dfs = {"gpu_timeline": self._timeline(idle_pct=5.0)}
        report = trace_check.run_trace_checks(
            pre_report=False, dfs=dfs, framework="pytorch"
        )
        assert not any("GPU idle" in f.message for f in report.findings)

    def test_gpu_idle_no_timeline_no_finding(self, monkeypatch):
        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        report = trace_check.run_trace_checks(
            pre_report=False, dfs={}, framework="pytorch"
        )
        assert not any("GPU idle" in f.message for f in report.findings)

    def test_gpu_idle_micro_macro_split_summed(self, monkeypatch):
        # --micro_idle_thresh_us splits idle into micro/macro rows (no idle_time
        # row); the check must sum them. 50 + 40 = 90% >= 30% warn threshold.
        import pandas as pd

        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        tl = pd.DataFrame(
            {
                "type": ["computation_time", "micro_idle_time", "macro_idle_time"],
                "time ms": [10.0, 50.0, 40.0],
                "percent": [10.0, 50.0, 40.0],
            }
        )
        report = trace_check.run_trace_checks(
            pre_report=False, dfs={"gpu_timeline": tl}, framework="pytorch"
        )
        idle = [f for f in report.findings if "GPU idle" in f.message]
        assert len(idle) == 1
        assert idle[0].status == Status.INFO
        assert "90.0%" in idle[0].message

    def test_runtime_instability_from_summary(self):
        # CV 0.5 > 0.25 threshold → finding with count + example in metrics.
        import pandas as pd

        df = pd.DataFrame(
            {
                "name": ["gemm", "stable"],
                "Kernel Time (µs)_mean": [100.0, 100.0],
                "Kernel Time (µs)_std": [50.0, 1.0],
            }
        )
        thr = trace_check.QualityThresholds(runtime_cv_warn=0.25)
        findings = trace_check._check_runtime_instability(
            {"dfs": {"unified_perf_summary": df}, "thr": thr}
        )
        assert len(findings) == 1
        assert findings[0].metrics["unstable_count"] == 1
        assert "gemm" in findings[0].metrics["examples"]

    def test_runtime_instability_stable_no_finding(self):
        import pandas as pd

        df = pd.DataFrame(
            {
                "name": ["stable"],
                "Kernel Time (µs)_mean": [100.0],
                "Kernel Time (µs)_std": [1.0],
            }
        )
        thr = trace_check.QualityThresholds(runtime_cv_warn=0.25)
        findings = trace_check._check_runtime_instability(
            {"dfs": {"unified_perf_summary": df}, "thr": thr}
        )
        assert findings == []

    def test_cpu_op_shapes_detailed_warn_threshold(self, monkeypatch):
        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        # 60% coverage — between warn (80%) and fail (40%)
        shaped = [
            {
                "cat": "cpu_op",
                "name": "op",
                "ph": "X",
                "ts": i,
                "dur": 5,
                "args": {"Input Dims": [[32]]},
            }
            for i in range(6)
        ]
        unshaped = [_cpu_op(100 + i) for i in range(4)]
        events = [_kernel(0)] + shaped + unshaped
        report = trace_check.run_trace_checks(events, framework="pytorch")
        assert any("cpu_ops have shapes" in f.message for f in report.findings)

    def test_jax_metadata_no_gpu_events(self, monkeypatch):
        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        events = [_cpu_op(i) for i in range(10)]
        report = trace_check.run_trace_checks(events, framework="jax")
        assert not any("HLO metadata" in f.message for f in report.findings)

    def test_jax_metadata_good_coverage(self, monkeypatch):
        monkeypatch.setenv("TRACELENS_DETAILED_QUALITY_CHECKS", "1")
        events = [
            {
                "cat": "kernel",
                "ph": "X",
                "ts": i,
                "dur": 1,
                "name": "k",
                "args": {"hlo_op": "conv", "hlo_module": "m", "tf_op": "t"},
            }
            for i in range(20)
        ]
        report = trace_check.run_trace_checks(events, framework="jax")
        assert not any("HLO metadata" in f.message for f in report.findings)

    def test_kernels_dropped_non_launch_skipped(self):
        events = [
            _cpu_op(0, dur=1000),
            {
                "cat": "cuda_runtime",
                "name": "hipDeviceSynchronize",
                "ph": "X",
                "ts": 100,
                "dur": 5,
                "pid": 0,
                "tid": 0,
                "args": {"correlation": 1},
            },
            _kernel(110, corr=1),
        ]
        report = trace_check.run_trace_checks(
            pre_report=False, tree=_build_tree(events)
        )
        assert not any(
            "no corresponding GPU kernel" in f.message for f in report.findings
        )


class TestKernelTimeCoverage:
    """Tests for _check_kernel_time_coverage."""

    def _make_timeline(self, comp_time_ms=100.0):
        import pandas as pd

        return pd.DataFrame(
            {
                "type": ["computation_time", "idle_time", "busy_time"],
                "time ms": [comp_time_ms, 10.0, comp_time_ms + 5.0],
                "percent": [80.0, 10.0, 85.0],
            }
        )

    def test_kernel_time_exceeds_computation_no_warning(self):
        import pandas as pd

        dfs = {
            "gpu_timeline": self._make_timeline(comp_time_ms=100.0),
            "ops_summary": pd.DataFrame(
                {
                    "total_direct_kernel_time_sum": [200_000.0],
                }
            ),
        }
        report = trace_check.run_trace_checks(
            pre_report=False, dfs=dfs, framework="pytorch"
        )
        assert not any("kernel time" in f.message for f in report.findings)

    def test_kernel_time_below_computation_warns(self):
        import pandas as pd

        dfs = {
            "gpu_timeline": self._make_timeline(comp_time_ms=100.0),
            "ops_summary": pd.DataFrame(
                {
                    "total_direct_kernel_time_sum": [50_000.0],
                }
            ),
        }
        report = trace_check.run_trace_checks(
            pre_report=False, dfs=dfs, framework="pytorch"
        )
        assert any("kernel_launchers kernel time" in f.message for f in report.findings)

    def test_unified_perf_below_computation_warns(self):
        import pandas as pd

        dfs = {
            "gpu_timeline": self._make_timeline(comp_time_ms=100.0),
            "unified_perf_summary": pd.DataFrame(
                {
                    "Kernel Time (µs)_sum": [50_000.0],
                }
            ),
        }
        report = trace_check.run_trace_checks(
            pre_report=False, dfs=dfs, framework="pytorch"
        )
        assert any("unified_perf kernel time" in f.message for f in report.findings)

    def test_within_tolerance_no_warning(self):
        # Kernel time a hair below computation (floating-point noise) must not warn.
        import pandas as pd

        dfs = {
            "gpu_timeline": self._make_timeline(comp_time_ms=100.0),
            "ops_summary": pd.DataFrame(
                {
                    # 100 ms == 100_000 µs, 0.5 µs short (within TIMESTAMP_TOLERANCE_US)
                    "total_direct_kernel_time_sum": [99_999.5],
                }
            ),
        }
        report = trace_check.run_trace_checks(
            pre_report=False, dfs=dfs, framework="pytorch"
        )
        assert not any("kernel time" in f.message for f in report.findings)

    def test_no_timeline_no_finding(self):
        report = trace_check.run_trace_checks(
            pre_report=False, dfs={}, framework="pytorch"
        )
        assert not any("kernel time" in f.message for f in report.findings)

    def test_no_computation_time_rows_no_finding(self):
        import pandas as pd

        dfs = {
            "gpu_timeline": pd.DataFrame(
                {
                    "type": ["idle_time"],
                    "time ms": [10.0],
                    "percent": [100.0],
                }
            ),
        }
        report = trace_check.run_trace_checks(
            pre_report=False, dfs=dfs, framework="pytorch"
        )
        assert not any("kernel time" in f.message for f in report.findings)


class TestKernelCountAlignment:
    """Tests for _check_kernel_count_alignment."""

    def _make_tree_with_kernels(self, kernel_names):
        events = [_cpu_op(0, dur=10000)]
        for i, name in enumerate(kernel_names):
            events.append(
                {
                    "cat": "kernel",
                    "name": name,
                    "ph": "X",
                    "ts": 100 + i * 20,
                    "dur": 10,
                    "pid": 0,
                    "tid": 1,
                }
            )
        return _build_tree(events)

    def test_counts_match_no_warning(self):
        import pandas as pd

        tree = self._make_tree_with_kernels(["gemm", "gemm", "relu"])
        dfs = {
            "ops_summary": pd.DataFrame(
                {
                    "kernel_details": [
                        [
                            {"name": "gemm", "count": 2},
                            {"name": "relu", "count": 1},
                        ]
                    ],
                }
            ),
        }
        report = trace_check.run_trace_checks(
            pre_report=False, tree=tree, dfs=dfs, framework="pytorch"
        )
        assert not any("kernel count" in f.message for f in report.findings)

    def test_counts_mismatch_warns(self):
        import pandas as pd

        tree = self._make_tree_with_kernels(["gemm", "gemm", "relu"])
        dfs = {
            "ops_summary": pd.DataFrame(
                {
                    "kernel_details": [
                        [
                            {"name": "gemm", "count": 1},
                        ]
                    ],
                }
            ),
        }
        report = trace_check.run_trace_checks(
            pre_report=False, tree=tree, dfs=dfs, framework="pytorch"
        )
        assert any("kernel count" in f.message for f in report.findings)

    def test_mismatch_reports_contributing_kernels(self):
        import pandas as pd

        # tree: gemm x2, relu x1; report: gemm x1 (relu missing entirely).
        tree = self._make_tree_with_kernels(["gemm", "gemm", "relu"])
        dfs = {
            "ops_summary": pd.DataFrame(
                {"kernel_details": [[{"name": "gemm", "count": 1}]]}
            ),
        }
        report = trace_check.run_trace_checks(
            pre_report=False, tree=tree, dfs=dfs, framework="pytorch"
        )
        f = next(f for f in report.findings if "kernel count" in f.message)
        # Per-kernel contributors appear in the message...
        assert "gemm" in f.message and "relu" in f.message
        assert "diff=1" in f.message
        # ...and structured detail is in metrics.
        by_name = {m["name"]: m for m in f.metrics["mismatches"]}
        assert by_name["gemm"] == {"name": "gemm", "tree": 2, "report": 1, "diff": 1}
        assert by_name["relu"] == {"name": "relu", "tree": 1, "report": 0, "diff": 1}

    def test_nccl_kernels_excluded_from_tree_count(self):
        import pandas as pd

        tree = self._make_tree_with_kernels(
            ["gemm", "gemm", "ncclAllReduceRingLLKernel_sum_bf16"]
        )
        dfs = {
            "ops_summary": pd.DataFrame(
                {
                    "kernel_details": [
                        [
                            {"name": "gemm", "count": 2},
                        ]
                    ],
                }
            ),
        }
        report = trace_check.run_trace_checks(
            pre_report=False, tree=tree, dfs=dfs, framework="pytorch"
        )
        assert not any("kernel count" in f.message for f in report.findings)

    def test_no_tree_no_finding(self):
        import pandas as pd

        dfs = {
            "ops_summary": pd.DataFrame(
                {"kernel_details": [[{"name": "gemm", "count": 1}]]}
            ),
        }
        report = trace_check.run_trace_checks(
            pre_report=False, tree=None, dfs=dfs, framework="pytorch"
        )
        assert not any("kernel count" in f.message for f in report.findings)

    def test_no_kernel_details_column_no_finding(self):
        import pandas as pd

        tree = self._make_tree_with_kernels(["gemm"])
        dfs = {
            "ops_summary": pd.DataFrame({"name": ["op1"]}),
        }
        report = trace_check.run_trace_checks(
            pre_report=False, tree=tree, dfs=dfs, framework="pytorch"
        )
        assert not any("kernel count" in f.message for f in report.findings)


class TestTraceConstantsAvailable:
    @staticmethod
    def _tree(*names):
        events = [
            {"cat": "cpu_op", "name": name, "ph": "X", "ts": 10 * i, "dur": 5}
            for i, name in enumerate(names)
        ]
        return _build_tree(events)

    @staticmethod
    def _findings(tree, constants=None):
        report = trace_check.run_trace_checks(
            pre_report=False, tree=tree, framework="pytorch", trace_constants=constants
        )
        assert "_check_trace_constants_available" in report.ran_checks
        return [
            f
            for f in report.findings
            if f.check_name == "_check_trace_constants_available"
        ]

    def test_ops_without_constant_perf_models_pass(self):
        assert self._findings(self._tree("aten::mm", "aten::add")) == []

    def test_warns_without_model(self):
        tree = self._tree(
            "fused_k_norm_rope_q_flashmla",
            "fused_k_norm_rope_q_flashmla",
            "aten::mm",
        )
        (finding,) = self._findings(tree)
        assert finding.status == Status.WARN
        assert finding.message == (
            "Performance models need model constants. Pass --model with the "
            "model's HF id, checkpoint directory, or config.json"
        )
        missing = {"fused_k_norm_rope_q_flashmla": ["head_dim", "qk_rope_head_dim"]}
        assert finding.metrics["missing_by_op"] == missing
        report = trace_check.TraceCheckReport(
            findings=[finding], ran_checks=[finding.check_name]
        )
        assert report.to_json_dict()[finding.check_name]["message"] == (
            "Performance models need model constants. Pass --model with the "
            "model's HF id, checkpoint directory, or config.json. Affected "
            f"performance models and their model constants: {missing}"
        )

    def test_logged_warning_omits_details(self):
        (finding,) = self._findings(self._tree("fused_k_norm_rope_q_flashmla"))
        report = trace_check.TraceCheckReport(findings=[finding])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            report.log_findings()
        (warning,) = caught
        assert str(warning.message) == f"[trace_check] {finding.message}"
        assert "Affected" not in str(warning.message)

    def test_warns_for_model_and_runtime_constants(self):
        tree = self._tree("pseudo_v4_paged_decode_csa", "fused_k_norm_rope_q_flashmla")
        (finding,) = self._findings(tree)
        assert finding.message == (
            "Performance models need model constants. Pass --model with the "
            "model's HF id, checkpoint directory, or config.json. "
            "Performance models need runtime constants. Pass --benchmark_config "
            "with the run's Magpie/InferenceX config.yaml."
        )
        assert finding.metrics["missing_by_op"]["pseudo_v4_paged_decode_csa"] == [
            "num_attention_heads",
            "tp",
            "head_dim",
            "sliding_window",
            "index_topk",
        ]
        assert "model and runtime constants" in finding.details

    def test_runtime_only_warning_names_the_benchmark_config(self):
        model_config = {
            "head_dim": 512,
            "num_attention_heads": 64,
            "sliding_window": 128,
            "index_topk": 512,
        }
        tree = self._tree("pseudo_v4_paged_decode_csa")
        (finding,) = self._findings(tree, TraceConstants(model_config, "config.json"))
        assert finding.message == (
            "Performance models need runtime constants. Pass --benchmark_config "
            "with the run's Magpie/InferenceX config.yaml"
        )
        run = BenchmarkConfig("envs: {EP_SIZE: 1}")
        constants = TraceConstants(model_config, "config.json", run, "bench.yaml")
        (finding,) = self._findings(tree, constants)
        assert finding.message == (
            "Performance models need runtime constants missing from bench.yaml."
        )
        assert finding.metrics["missing_by_op"] == {
            "pseudo_v4_paged_decode_csa": ["tp"]
        }

    def test_no_warning_when_model_config_has_constants(self):
        constants = TraceConstants(
            {
                "head_dim": 512,
                "qk_rope_head_dim": 64,
                "num_attention_heads": 64,
                "sliding_window": 128,
                "index_topk": 512,
            },
            "config.json",
            BenchmarkConfig("envs: {TP: 1}"),
            "bench.yaml",
        )
        tree = self._tree("pseudo_v4_paged_decode_csa", "fused_k_norm_rope_q_flashmla")
        assert self._findings(tree, constants) == []

    def test_names_config_missing_a_key(self):
        constants = TraceConstants(
            {"head_dim": 512, "qk_rope_head_dim": 64}, "hf://org/model/config.json"
        )
        tree = self._tree("fused_k_norm_rope_q_flashmla", "aiter::mla_decode_v4_asm")
        (finding,) = self._findings(tree, constants)
        assert finding.message == (
            "Performance models need model constants missing from "
            "hf://org/model/config.json."
        )
        assert finding.metrics["missing_by_op"] == {
            "aiter::mla_decode_v4_asm": ["sliding_window", "index_topk"]
        }

    def test_skipped_for_jax(self):
        report = trace_check.run_trace_checks(
            pre_report=False,
            tree=self._tree("pseudo_v4_paged_decode_csa"),
            framework="jax",
        )
        assert "_check_trace_constants_available" not in report.ran_checks
