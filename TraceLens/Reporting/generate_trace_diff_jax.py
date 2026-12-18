###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Compare two JAX traces op by op (same or different hardware vendors).

Usage:
    TraceLens_generate_trace_diff_jax \\
        --baseline_xplane_path base/host.xplane.pb \\
        --variant_xplane_path new/host.xplane.pb \\
        --output_dir jax_diff

Requires the ``jax`` extra: ``pip install 'TraceLens[jax]'``.
"""

import argparse
import sys
from typing import Optional, Sequence

_MISSING_EXTRA = (
    "TraceLens_generate_trace_diff_jax needs the 'jax' extra (xprof and jaxlib). "
    "Install it with: pip install 'TraceLens[jax]'"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Op-level diff of two JAX xplane.pb profiles. Ops are matched "
        "by op class, HLO scope path and shapes, so traces from different "
        "hardware vendors can be compared."
    )
    parser.add_argument(
        "--baseline_xplane_path", required=True, help="Baseline .xplane.pb"
    )
    parser.add_argument(
        "--variant_xplane_path", required=True, help="Variant .xplane.pb"
    )
    parser.add_argument(
        "--output_dir",
        default="jax_trace_diff",
        help="Directory for diff_stats.csv, the summaries and merged_ops_output.txt",
    )
    parser.add_argument(
        "--module",
        default=None,
        help="HLO module to compare (default: the module with the most GPU time)",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="Device (trace pid) to compare (default: the first device)",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=None,
        help="Index of the module execution to compare (default: median duration)",
    )
    return parser


def _require_jax_extra() -> None:
    try:
        import jaxlib  # noqa: F401
        import xprof  # noqa: F401
    except ImportError:
        sys.exit(_MISSING_EXTRA)


def generate_trace_diff_jax(
    baseline_xplane_path: str,
    variant_xplane_path: str,
    output_dir: str,
    module: Optional[str] = None,
    device: Optional[int] = None,
    step: Optional[int] = None,
):
    """Diff two JAX traces and write the report files to ``output_dir``."""
    from TraceLens.TraceDiff import JaxTraceDiff

    diff = JaxTraceDiff.from_files(
        baseline_xplane_path,
        variant_xplane_path,
        module=module,
        device=device,
        step=step,
    )
    diff.generate_tracediff_report()
    diff.print_tracediff_report_files(output_dir)
    return diff


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    _require_jax_extra()
    diff = generate_trace_diff_jax(
        args.baseline_xplane_path,
        args.variant_xplane_path,
        args.output_dir,
        module=args.module,
        device=args.device,
        step=args.step,
    )
    for name in ("baseline", "variant"):
        info = diff.coverage[name]
        print(
            f"{name}: device {info['device']}, step {info['step']}/{info['n_steps']}, "
            f"{info['pct_matched_one_to_one']:.1f}% of GPU time matched one to one, "
            f"{info['pct_rolled_up_by_shared_scope']:.1f}% rolled up by shared scope"
        )
    print(f"Wrote the diff to {args.output_dir}")


if __name__ == "__main__":
    main()
