###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Tables and text output of a ``JaxTraceDiff``."""

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .jax_alignment import OpPair, ScopeRegion
from .jax_op_executions import JaxOpExecution, TraceSelection

MATCH_BOTH = "both"
MATCH_BASELINE_ONLY = "baseline_only"
MATCH_VARIANT_ONLY = "variant_only"
ROW_ANCHOR = "anchor"
ROW_REGION = "region"
_MARKER = {MATCH_BOTH: "=", MATCH_BASELINE_ONLY: "<", MATCH_VARIANT_ONLY: ">"}


class JaxDiffReport:
    """The tables and text of one diff, built from its pairs and regions.

    Attributes:
        diff_stats_df: One row per aligned anchor op, then one per scope of
            rolled-up fusions.
        summary_df: Totals per op class and match kind.
        unique_args_df: Totals per op class and unique shape signature.
        coverage: How much of each trace's kernel time the diff could attribute
            and match.
    """

    def __init__(
        self,
        pairs: Sequence[OpPair],
        regions: Sequence[ScopeRegion],
        baseline: TraceSelection,
        variant: TraceSelection,
    ):
        self.baseline = baseline
        self.variant = variant
        self.diff_stats_df = self._build_diff_stats(pairs, regions)
        self.summary_df = self._summarise(["op_class", "match"])
        self.unique_args_df = self._summarise(
            ["op_class", "shapes", "collective", "match"]
        )
        self.coverage = self._build_coverage()

    # ------------------------------------------------------------------ tables

    @staticmethod
    def _speedup(baseline_us: float, variant_us: float) -> float:
        """Baseline time over variant time: above 1 means the variant is faster."""
        return baseline_us / variant_us if variant_us else np.nan

    @staticmethod
    def _side(op: Optional[JaxOpExecution], suffix: str) -> dict:
        if op is None:
            return {
                f"hlo_op_{suffix}": None,
                f"kernel_count_{suffix}": 0,
                f"time_us_{suffix}": 0.0,
                f"kernel_names_{suffix}": "",
            }
        return {
            f"hlo_op_{suffix}": op.hlo_op,
            f"kernel_count_{suffix}": len(op.kernel_names),
            f"time_us_{suffix}": op.time_us,
            f"kernel_names_{suffix}": " | ".join(dict.fromkeys(op.kernel_names)),
        }

    @staticmethod
    def _format_shapes(shapes) -> Optional[str]:
        if shapes is None:
            return None
        return f"{','.join(shapes[0])} <- {', '.join(shapes[1])}"

    @classmethod
    def _anchor_row(cls, pair: OpPair) -> dict:
        if pair.baseline is not None and pair.variant is not None:
            match = MATCH_BOTH
        else:
            match = (
                MATCH_BASELINE_ONLY if pair.baseline is not None else MATCH_VARIANT_ONLY
            )
        ref = pair.baseline or pair.variant
        row = {
            "row_type": ROW_ANCHOR,
            "match": match,
            "match_tier": pair.tier,
            "op_class": ref.op_class,
            "scope": ref.scope,
            "shapes": cls._format_shapes(ref.shapes),
            "collective": ref.collective,
        }
        row.update(cls._side(pair.baseline, "baseline"))
        row.update(cls._side(pair.variant, "variant"))
        return row

    @staticmethod
    def _region_row(region: ScopeRegion) -> dict:
        match = MATCH_BOTH
        if not region.variant_count:
            match = MATCH_BASELINE_ONLY
        elif not region.baseline_count:
            match = MATCH_VARIANT_ONLY
        return {
            "row_type": ROW_REGION,
            "match": match,
            "match_tier": "scope" if match == MATCH_BOTH else None,
            "op_class": "XLA",
            "scope": region.scope,
            "shapes": None,
            "collective": None,
            "hlo_op_baseline": None,
            "hlo_op_variant": None,
            "kernel_count_baseline": region.baseline_count,
            "kernel_count_variant": region.variant_count,
            "time_us_baseline": region.baseline_time_us,
            "time_us_variant": region.variant_time_us,
            "kernel_names_baseline": "",
            "kernel_names_variant": "",
        }

    @classmethod
    def _build_diff_stats(
        cls, pairs: Sequence[OpPair], regions: Sequence[ScopeRegion]
    ) -> pd.DataFrame:
        rows = [cls._anchor_row(pair) for pair in pairs]
        rows += [cls._region_row(region) for region in regions]
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        df["diff_us"] = df["time_us_variant"] - df["time_us_baseline"]
        df["speedup"] = [
            cls._speedup(b, v)
            for b, v in zip(df["time_us_baseline"], df["time_us_variant"])
        ]
        return df

    def _summarise(self, keys: List[str]) -> pd.DataFrame:
        if self.diff_stats_df.empty:
            return pd.DataFrame()
        grouped = self.diff_stats_df.groupby(keys, dropna=False).agg(
            rows=("match", "size"),
            count_baseline=("kernel_count_baseline", "sum"),
            count_variant=("kernel_count_variant", "sum"),
            time_us_baseline=("time_us_baseline", "sum"),
            time_us_variant=("time_us_variant", "sum"),
        )
        summary = grouped.reset_index()
        summary["diff_us"] = summary["time_us_variant"] - summary["time_us_baseline"]
        summary["speedup"] = [
            self._speedup(b, v)
            for b, v in zip(summary["time_us_baseline"], summary["time_us_variant"])
        ]
        return summary.sort_values(
            "time_us_baseline", ascending=False, ignore_index=True
        )

    # ---------------------------------------------------------------- coverage

    @staticmethod
    def _share(part: float, whole: float) -> float:
        return 100.0 * part / whole if whole else 0.0

    def _build_coverage(self) -> Dict[str, object]:
        df = self.diff_stats_df
        if df.empty:
            df = pd.DataFrame(
                columns=["row_type", "match", "time_us_baseline", "time_us_variant"]
            )
        matched = df[(df["row_type"] == ROW_ANCHOR) & (df["match"] == MATCH_BOTH)]
        rolled_up = df[(df["row_type"] == ROW_REGION) & (df["match"] == MATCH_BOTH)]
        coverage: Dict[str, object] = {"module": self.baseline.module}
        for name, selection, column in (
            ("baseline", self.baseline, "time_us_baseline"),
            ("variant", self.variant, "time_us_variant"),
        ):
            total = selection.kernel_time_us
            coverage[name] = {
                "device": selection.device,
                "step": selection.step,
                "n_steps": selection.n_steps,
                "program_id": selection.program_id,
                "kernel_time_us": total,
                "pct_with_hlo_metadata": self._share(
                    selection.attributed_time_us, total
                ),
                "pct_with_scope": self._share(selection.scoped_time_us, total),
                "pct_matched_one_to_one": self._share(matched[column].sum(), total),
                "pct_rolled_up_by_shared_scope": self._share(
                    rolled_up[column].sum(), total
                ),
            }
        return coverage

    # -------------------------------------------------------------------- text

    def merged_ops_text(self) -> str:
        """Text view: ``=`` matched, ``<`` baseline only, ``>`` variant only."""
        df = self.diff_stats_df.fillna(
            {
                "match_tier": "-",
                "scope": "-",
                "hlo_op_baseline": "",
                "hlo_op_variant": "",
            }
        )
        lines = ["marker  op_class  tier  baseline_us  variant_us  hlo_op(s)  scope"]
        for row in df.itertuples(index=False):
            ops = " | ".join((row.hlo_op_baseline, row.hlo_op_variant)).strip(" |")
            lines.append(
                f"{_MARKER[row.match]}  {row.op_class}  {row.match_tier}  "
                f"{row.time_us_baseline:.1f}  {row.time_us_variant:.1f}  "
                f"{ops or '-'}  {row.scope}"
            )
        return "\n".join(lines) + "\n"
