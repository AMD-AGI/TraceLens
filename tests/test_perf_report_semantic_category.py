###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit tests for the --semantic-category-json consumer: the gpu_op_uid ->
semantic category join that adds the ops_summary_by_semantic_category sheet.

Both the training (generate_perf_report_pytorch) and inference
(generate_perf_report_pytorch_inference) reports expose the same consumer -- the
inference module imports the helpers from the training module so the
orchestrated semantic run (which dispatches to the inference report) emits the
sheet identically. Every test is parametrized over both modules.
"""

import importlib
import json

import pandas as pd
import pytest

# import_module returns the real module from sys.modules; a plain
# ``from ... import generate_perf_report_pytorch`` would bind the re-exported
# function of the same name that the package __init__ exposes.
training_report = importlib.import_module(
    "TraceLens.Reporting.generate_perf_report_pytorch"
)
inference_report = importlib.import_module(
    "TraceLens.Reporting.generate_perf_report_pytorch_inference"
)

_REPORTS = pytest.mark.parametrize(
    "report",
    [training_report, inference_report],
    ids=["training", "inference"],
)


def _kernels():
    return pd.DataFrame(
        {
            "UID": [10, 11, 12],
            "Kernel duration (µs)": [100.0, 50.0, 25.0],
            "Parent op category": ["GEMM", "GEMM", "other"],
        }
    )


@_REPORTS
def test_summary_joins_semantic_category_by_uid(report):
    # Two kernels share the name-based "GEMM" category but, by position, map to
    # different semantic blocks via uid -- the whole point of a uid-keyed map.
    smap = {"10": "QKV Projection", "11": "MLP Down"}
    out = report._build_semantic_category_summary(_kernels(), smap)

    by = dict(zip(out["semantic category"], out["total_direct_kernel_time_ms"]))
    assert by["QKV Projection"] == pytest.approx(0.1)  # 100 us
    assert by["MLP Down"] == pytest.approx(0.05)  # 50 us
    # uid 12 absent from the map -> falls back to its name-based category.
    assert by["other"] == pytest.approx(0.025)  # 25 us
    assert out["Count"].sum() == 3
    assert out["Percentage (%)"].sum() == pytest.approx(100.0)
    # sorted descending by time.
    vals = list(out["total_direct_kernel_time_ms"])
    assert vals == sorted(vals, reverse=True)


@_REPORTS
def test_summary_fallback_parent_category_then_other(report):
    df = pd.DataFrame(
        {
            "UID": [1, 2],
            "Kernel duration (µs)": [10.0, 20.0],
            "Parent op category": ["Normalization", float("nan")],
        }
    )
    # Empty map -> every kernel uses its fallback.
    out = report._build_semantic_category_summary(df, {})
    by = dict(zip(out["semantic category"], out["total_direct_kernel_time_ms"]))
    assert by["Normalization"] == pytest.approx(0.01)  # parent-category fallback
    assert by["other"] == pytest.approx(0.02)  # NaN parent -> "other"


@_REPORTS
def test_summary_empty_without_uid_column(report):
    df = pd.DataFrame({"Kernel duration (µs)": [1.0, 2.0]})
    assert report._build_semantic_category_summary(df, {"0": "X"}).empty


@_REPORTS
def test_summary_empty_frame(report):
    assert report._build_semantic_category_summary(pd.DataFrame(), {"0": "X"}).empty


@_REPORTS
def test_load_map_none_and_missing(report, tmp_path):
    assert report._load_semantic_category_map(None) is None
    assert report._load_semantic_category_map(str(tmp_path / "nope.json")) is None


@_REPORTS
def test_load_map_reads_file(report, tmp_path):
    p = tmp_path / "semantic_category_trace1.json"
    p.write_text(json.dumps({"10": "QKV Projection"}))
    assert report._load_semantic_category_map(str(p)) == {"10": "QKV Projection"}
