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


def _speedup(baseline_us: float, variant_us: float) -> float:
    """Baseline time over variant time: above 1 means the variant is faster."""
    return baseline_us / variant_us if variant_us else np.nan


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


def _match_kind(pair: OpPair) -> str:
    if pair.baseline is not None and pair.variant is not None:
        return MATCH_BOTH
    return MATCH_BASELINE_ONLY if pair.baseline is not None else MATCH_VARIANT_ONLY


def _format_shapes(shapes) -> Optional[str]:
    if shapes is None:
        return None
    return f"{','.join(shapes[0])} <- {', '.join(shapes[1])}"


def _anchor_row(pair: OpPair) -> dict:
    ref = pair.baseline or pair.variant
    row = {
        "row_type": ROW_ANCHOR,
        "match": _match_kind(pair),
        "match_tier": pair.tier,
        "op_class": ref.op_class,
        "scope": ref.scope,
        "shapes": _format_shapes(ref.shapes),
        "collective": ref.collective,
    }
    row.update(_side(pair.baseline, "baseline"))
    row.update(_side(pair.variant, "variant"))
    return row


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


def build_diff_stats_df(
    pairs: Sequence[OpPair], regions: Sequence[ScopeRegion]
) -> pd.DataFrame:
    """One row per aligned anchor op, then one per scope of rolled-up fusions."""
    rows = [_anchor_row(pair) for pair in pairs]
    rows += [_region_row(region) for region in regions]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["diff_us"] = df["time_us_variant"] - df["time_us_baseline"]
    df["speedup"] = [
        _speedup(b, v) for b, v in zip(df["time_us_baseline"], df["time_us_variant"])
    ]
    return df


def _summarise(df: pd.DataFrame, keys: List[str]) -> pd.DataFrame:
    grouped = df.groupby(keys, dropna=False).agg(
        rows=("match", "size"),
        count_baseline=("kernel_count_baseline", "sum"),
        count_variant=("kernel_count_variant", "sum"),
        time_us_baseline=("time_us_baseline", "sum"),
        time_us_variant=("time_us_variant", "sum"),
    )
    summary = grouped.reset_index()
    summary["diff_us"] = summary["time_us_variant"] - summary["time_us_baseline"]
    summary["speedup"] = [
        _speedup(b, v)
        for b, v in zip(summary["time_us_baseline"], summary["time_us_variant"])
    ]
    return summary.sort_values("time_us_baseline", ascending=False, ignore_index=True)


def build_summary_df(diff_stats_df: pd.DataFrame) -> pd.DataFrame:
    """Totals per op class and match kind."""
    if diff_stats_df.empty:
        return pd.DataFrame()
    return _summarise(diff_stats_df, ["op_class", "match"])


def build_unique_args_df(diff_stats_df: pd.DataFrame) -> pd.DataFrame:
    """Totals per op class and unique shape signature."""
    if diff_stats_df.empty:
        return pd.DataFrame()
    return _summarise(diff_stats_df, ["op_class", "shapes", "collective", "match"])


def _share(part: float, whole: float) -> float:
    return 100.0 * part / whole if whole else 0.0


def build_coverage(
    diff_stats_df: pd.DataFrame,
    baseline: TraceSelection,
    variant: TraceSelection,
) -> Dict[str, object]:
    """How much of each trace's kernel time the diff could attribute and match."""
    matched = diff_stats_df[
        (diff_stats_df["row_type"] == ROW_ANCHOR)
        & (diff_stats_df["match"] == MATCH_BOTH)
    ]
    rolled_up = diff_stats_df[
        (diff_stats_df["row_type"] == ROW_REGION)
        & (diff_stats_df["match"] == MATCH_BOTH)
    ]
    coverage: Dict[str, object] = {"module": baseline.module}
    for name, selection, column in (
        ("baseline", baseline, "time_us_baseline"),
        ("variant", variant, "time_us_variant"),
    ):
        coverage[name] = {
            "device": selection.device,
            "step": selection.step,
            "n_steps": selection.n_steps,
            "program_id": selection.program_id,
            "kernel_time_us": selection.kernel_time_us,
            "pct_with_hlo_metadata": _share(
                selection.attributed_time_us, selection.kernel_time_us
            ),
            "pct_with_scope": _share(
                selection.scoped_time_us, selection.kernel_time_us
            ),
            "pct_matched_one_to_one": _share(
                matched[column].sum(), selection.kernel_time_us
            ),
            "pct_rolled_up_by_shared_scope": _share(
                rolled_up[column].sum(), selection.kernel_time_us
            ),
        }
    return coverage


_MARKER = {MATCH_BOTH: "=", MATCH_BASELINE_ONLY: "<", MATCH_VARIANT_ONLY: ">"}


def _text(value, default: str = "-") -> str:
    return default if value is None or pd.isna(value) else str(value)


def render_merged_ops(diff_stats_df: pd.DataFrame) -> str:
    """Text view of the diff: ``=`` matched, ``<`` baseline only, ``>`` variant only."""
    lines = ["marker  op_class  tier  baseline_us  variant_us  hlo_op(s)  scope"]
    for row in diff_stats_df.itertuples(index=False):
        ops = " | ".join(
            _text(o, "") for o in (row.hlo_op_baseline, row.hlo_op_variant)
        ).strip(" |")
        lines.append(
            f"{_MARKER[row.match]}  {row.op_class}  {_text(row.match_tier)}  "
            f"{row.time_us_baseline:.1f}  {row.time_us_variant:.1f}  "
            f"{ops or '-'}  {_text(row.scope)}"
        )
    return "\n".join(lines) + "\n"
