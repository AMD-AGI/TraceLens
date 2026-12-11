###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Compare two JAX traces, on the same or on different hardware vendors."""

import json
import os
from typing import Optional

import pandas as pd

from .jax_alignment import align_anchors, rollup_regions
from .jax_op_executions import collect_op_executions
from .jax_report import (
    build_coverage,
    build_diff_stats_df,
    build_summary_df,
    build_unique_args_df,
    render_merged_ops,
)


class JaxTraceDiff:
    """Op-level diff of two JAX traces (baseline vs variant).

    ``TraceDiff`` merges PyTorch call trees. A JAX trace has no such tree: its
    host call chain differs by vendor (deep on CUDA, nearly flat on ROCm) and says
    little about the program. ``JaxTraceDiff`` instead compares the HLO program:
    each op execution of one step on one device is matched to its counterpart by
    op class, HLO scope path (``op_name``) and shapes.

    * GEMM, attention, collectives and other anchor ops are paired one to one, so
      they work across vendors even though the kernels have different names.
    * Fusions and elementwise ops are summed per HLO scope.

    ``baseline`` and ``variant`` are ``JaxTreePerfAnalyzer`` objects. Pick the
    compared ``module``, ``device`` (pid) and ``step`` or leave them to the
    defaults: the module with the most GPU time, the first device, and the
    execution with the median duration.
    """

    def __init__(
        self,
        baseline,
        variant,
        module: Optional[str] = None,
        device: Optional[int] = None,
        step: Optional[int] = None,
    ):
        self.baseline = baseline
        self.variant = variant
        self.baseline_ops, self.baseline_selection = collect_op_executions(
            baseline, module=module, device=device, step=step
        )
        self.variant_ops, self.variant_selection = collect_op_executions(
            variant, module=self.baseline_selection.module, device=device, step=step
        )
        self.pairs = align_anchors(self.baseline_ops, self.variant_ops)
        self.regions = rollup_regions(self.baseline_ops, self.variant_ops)
        self.diff_stats_df = pd.DataFrame()
        self.diff_stats_summary_df = pd.DataFrame()
        self.diff_stats_unique_args_summary_df = pd.DataFrame()
        self.coverage = {}

    @classmethod
    def from_files(cls, baseline_xplane_path, variant_xplane_path, **selection):
        """Build both analyzers from ``.xplane.pb`` files and diff them."""
        from ..TreePerf import JaxTreePerfAnalyzer

        baseline = JaxTreePerfAnalyzer.from_file(profile_filepath=baseline_xplane_path)
        variant = JaxTreePerfAnalyzer.from_file(profile_filepath=variant_xplane_path)
        return cls(baseline, variant, **selection)

    def generate_tracediff_report(self) -> None:
        """Build the result DataFrames in memory; writes no files."""
        self.diff_stats_df = build_diff_stats_df(self.pairs, self.regions)
        self.diff_stats_summary_df = build_summary_df(self.diff_stats_df)
        self.diff_stats_unique_args_summary_df = build_unique_args_df(
            self.diff_stats_df
        )
        self.coverage = build_coverage(
            self.diff_stats_df, self.baseline_selection, self.variant_selection
        )

    def print_tracediff_report_files(self, output_folder: str) -> None:
        """Write the report files to ``output_folder`` (generated on demand)."""
        if self.diff_stats_df.empty:
            self.generate_tracediff_report()
        os.makedirs(output_folder, exist_ok=True)
        self.diff_stats_df.to_csv(
            os.path.join(output_folder, "diff_stats.csv"), index=False
        )
        self.diff_stats_summary_df.to_csv(
            os.path.join(output_folder, "diff_stats_summary.csv"), index=False
        )
        self.diff_stats_unique_args_summary_df.to_csv(
            os.path.join(output_folder, "diff_stats_unique_args_summary.csv"),
            index=False,
        )
        with open(os.path.join(output_folder, "merged_ops_output.txt"), "w") as f:
            f.write(render_merged_ops(self.diff_stats_df))
        with open(os.path.join(output_folder, "coverage.json"), "w") as f:
            json.dump(self.coverage, f, indent=2, default=str)
