###############################################################################
# Copyright (c) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import argparse
import ast
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd
from openpyxl.utils import get_column_letter

logger = logging.getLogger(__name__)


def resolve_gpu_arch(
    *,
    gpu_arch_json_path: Optional[str] = None,
    gpu_arch_platform: Optional[str] = None,
    gpu_arch: Optional[dict] = None,
) -> Optional[dict]:
    """Resolve a GPU architecture dict for roofline / Origami.

    Exactly one of ``gpu_arch_json_path``, ``gpu_arch_platform``, or ``gpu_arch``
    may be set. ``gpu_arch_platform`` is loaded via
    ``TraceLens.Agent.Analysis.utils.arch_utils.load_arch``. With none set,
    returns ``None`` and warns that no spec is available; no default spec is
    substituted.
    """
    sources = [
        gpu_arch_json_path is not None,
        gpu_arch_platform is not None,
        gpu_arch is not None,
    ]
    if sum(sources) > 1:
        raise ValueError(
            "At most one of gpu_arch_json_path, gpu_arch_platform, and gpu_arch "
            "may be set."
        )
    if gpu_arch is not None:
        return gpu_arch
    if gpu_arch_json_path is not None:
        with open(gpu_arch_json_path, "r") as f:
            return json.load(f)
    if gpu_arch_platform is not None:
        from TraceLens.Agent.Analysis.utils.arch_utils import load_arch

        return load_arch(gpu_arch_platform)
    logger.warning(
        "No GPU architecture spec given (--gpu_arch_platform or "
        "--gpu_arch_json_path): roofline columns are omitted and no default "
        "spec is assumed."
    )
    return None


def add_gpu_arch_cli_args(parser: argparse.ArgumentParser) -> None:
    """Add mutually exclusive GPU arch CLI options to *parser*."""
    from TraceLens.Agent.Analysis.utils.arch_utils import list_platforms

    platforms = ", ".join(list_platforms())
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--gpu_arch_json_path",
        type=str,
        default=None,
        help="Path to the GPU architecture JSON file",
    )
    group.add_argument(
        "--gpu_arch_platform",
        type=str,
        default=None,
        metavar="PLATFORM",
        help=(
            "Bundled or TL_EXTENSION platform name loaded via load_arch "
            f"(available: {platforms})"
        ),
    )


def export_data_df(
    data_df: pd.DataFrame,
    output_folder_path: Path,
    output_filename: str,
    output_table_format: list = [".xlsx", ".csv"],
    suffix: str = "_summary_statistics",
    verbose: int = 0,
) -> None:
    """
    Exports a pandas DataFrame to one or more file formats (.xlsx, .csv) in the specified output directory.

    Args:
        data_df (pd.DataFrame): The DataFrame containing data to export.
        output_folder_path (Path): The directory where the output file(s) will be saved.
        output_filename (str): The base name of the output file.
        output_table_format (list, optional): A list of desired file extensions (e.g. [".xlsx", ".csv"]).
        suffix (str, optional): Suffix added to the output filename before the extension. Defaults to "_summary_statistics".
        verbose (int, optional): If > 0, prints additional information during processing. Defaults to 0.

    Returns:
        None
    """
    if verbose:
        print(f"Exporting data to {output_folder_path}")
    if verbose > 3:
        print(f"Data: {data_df}")

    data_df = data_df.round(2)

    for output_table_format in output_table_format:
        if output_table_format == ".xlsx":
            output_path = output_folder_path.joinpath(
                output_filename + suffix
            ).with_suffix(".xlsx")
            if verbose:
                print(f"Exporting summary statistics to {output_path}")

            data_df.to_excel(output_path, index=False)
        elif output_table_format == ".csv":
            output_path = output_folder_path.joinpath(
                output_filename + suffix
            ).with_suffix(".csv")
            if verbose:
                print(f"Exporting summary statistics to {output_path}")
            data_df.to_csv(output_path, index=False)


def _safe_sheet_name(name: str, used: set) -> str:
    """Truncate *name* to Excel's 31-char limit with collision avoidance.

    If the truncated name already appears in *used*, a numeric suffix
    (``_1``, ``_2``, ...) is appended while staying within the limit.
    The final name is added to *used* before returning.
    """
    base = name[:31]
    n = 0
    while base in used:
        n += 1
        suffix = f"_{n}"
        base = name[: 31 - len(suffix)] + suffix
    used.add(base)
    return base


def write_report_outputs(
    dfs: Dict[str, pd.DataFrame],
    *,
    xlsx_path: Optional[str] = None,
    csvs_dir: Optional[str] = None,
    hide_columns: Optional[Dict[str, List[str]]] = None,
    skip_empty: bool = False,
) -> None:
    """Write report DataFrames to CSV files and/or an Excel workbook.

    Sheet names are truncated to 31 characters (Excel limit) with
    collision-safe suffixes.

    Args:
        dfs: Mapping of sheet name -> DataFrame.
        xlsx_path: If set, write an ``.xlsx`` workbook here.
        csvs_dir: If set, write one CSV per DataFrame into this directory.
        hide_columns: Optional mapping of sheet name -> column names to
            hide in the Excel output. Hidden columns stay in the file;
            names absent from a DataFrame are ignored.
        skip_empty: If True, ``None`` or empty DataFrames are omitted from
            all outputs.
    """
    if skip_empty:
        dfs = {name: df for name, df in dfs.items() if df is not None and not df.empty}

    if csvs_dir:
        os.makedirs(csvs_dir, exist_ok=True)
        for sheet_name, df in dfs.items():
            csv_path = os.path.join(csvs_dir, f"{sheet_name}.csv")
            df.to_csv(csv_path, index=False)
            logger.info("Wrote %s (%d rows)", csv_path, len(df))

    if xlsx_path:
        hide_columns = hide_columns or {}
        used: set = set()
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            for sheet_name, df in dfs.items():
                safe = _safe_sheet_name(sheet_name, used)
                df.to_excel(writer, sheet_name=safe, index=False)
                cols_to_hide = hide_columns.get(sheet_name, [])
                if not cols_to_hide:
                    continue
                worksheet = writer.book.worksheets[-1]
                for col in cols_to_hide:
                    if col not in df.columns:
                        continue
                    col_letter = get_column_letter(df.columns.get_loc(col) + 1)
                    worksheet.column_dimensions[col_letter].hidden = True
        logger.info("Wrote %s", xlsx_path)

    if csvs_dir:
        output_dir = csvs_dir
        trace_checks_filename = "trace_checks.json"
    elif xlsx_path:
        output_dir = os.path.dirname(xlsx_path) or "."
        xlsx_stem = os.path.splitext(os.path.basename(xlsx_path))[0]
        trace_checks_filename = f"{xlsx_stem}_trace_checks.json"
    else:
        output_dir = None
        trace_checks_filename = "trace_checks.json"

    if output_dir:
        try:
            from TraceLens.TraceUtils.utils import trace_check

            trace_check.write_accumulated_json(output_dir, trace_checks_filename)
        except ImportError:
            pass


def request_install(package_name):
    """
    Prompts the user to install a Python package via pip. If the user agrees, attempts installation.
    Exits the program if the user declines or if installation fails.

    Args:
        package_name (str): The name of the package to install.

    Returns:
        None

    Side Effects:
        - Prompts the user for input.
        - May install a package using pip.
        - Exits the program (calls sys.exit(1)) if the user declines or installation fails.
    """
    choice = (
        input(f"Do you want to install '{package_name}' via pip? [y/N]: ")
        .strip()
        .lower()
    )
    if choice == "y":
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", package_name]
            )
        except subprocess.CalledProcessError:
            print(
                f"Failed to install '{package_name}'. Please install it manually. Exiting."
            )
            sys.exit(1)
    else:
        print(f"Skipping installation of '{package_name}' and exiting.")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Node-span utilities for multi-node collective analysis
# ---------------------------------------------------------------------------


def _parse_pg_ranks(value: Union[str, List[int], tuple]) -> List[int]:
    """Extract a list of integer rank ids from a Process Group Ranks value.

    Handles lists, tuples, and the string representations commonly found in
    PyTorch trace JSON (e.g. ``"[0, 1, 2, 3]"``).
    """
    if isinstance(value, (list, tuple)):
        return [int(x) for x in value]
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, (list, tuple)):
                return [int(x) for x in parsed]
        except (ValueError, SyntaxError):
            return [int(s) for s in re.findall(r"\d+", value)]
    return []


def _rank_to_node_map(world_size: int, gpus_per_node: int) -> Dict[int, int]:
    """Build a rank -> node_id mapping: ``node_id = rank // gpus_per_node``."""
    return {r: r // gpus_per_node for r in range(world_size)}


def _node_span_for_pg(
    pg_ranks_value, rank_to_node: Dict[int, int], gpus_per_node: int
) -> str:
    """Return ``'intra_node'``, ``'inter_node'``, or ``'unknown'``."""
    ranks = _parse_pg_ranks(pg_ranks_value)
    if not ranks:
        return "unknown"
    nodes = {rank_to_node.get(r, r // gpus_per_node) for r in ranks}
    return "intra_node" if len(nodes) == 1 else "inter_node"


def add_node_span_columns(
    df: pd.DataFrame,
    gpus_per_node: int,
    world_size: Optional[int] = None,
) -> pd.DataFrame:
    """Add ``node_id`` and ``node_span`` columns to a DataFrame.

    * ``node_id``: derived from a ``rank`` column (``rank // gpus_per_node``).
    * ``node_span``: ``'intra_node'`` or ``'inter_node'``, derived from
      ``Process Group Ranks`` membership.

    The DataFrame is returned unchanged (no copy) if the required source
    columns are missing.

    Args:
        df: DataFrame produced by NcclAnalyser (must have ``rank`` and/or
            ``Process Group Ranks`` columns).
        gpus_per_node: Number of GPUs (ranks) per physical node.
        world_size: Total number of ranks.  Used to build the rank-to-node
            map; inferred from the ``rank`` column if not provided.
    """
    if df is None or df.empty:
        return df

    if gpus_per_node <= 0:
        raise ValueError(
            f"gpus_per_node must be a positive integer, got {gpus_per_node}"
        )

    has_rank = "rank" in df.columns
    has_pg_ranks = "Process Group Ranks" in df.columns
    if not has_rank and not has_pg_ranks:
        return df

    if world_size is None:
        if has_rank:
            world_size = int(df["rank"].max()) + 1
        elif has_pg_ranks:
            all_ranks: set = set()
            for v in df["Process Group Ranks"].dropna().unique():
                all_ranks.update(_parse_pg_ranks(v))
            world_size = max(all_ranks) + 1 if all_ranks else None

    if world_size is None:
        logger.warning(
            "Cannot infer world_size for node_span labeling; " "skipping node columns."
        )
        return df

    r2n = _rank_to_node_map(world_size, gpus_per_node)
    df = df.copy()

    if has_rank:
        df["node_id"] = df["rank"].map(r2n)

    if has_pg_ranks:
        pg_series = df["Process Group Ranks"]
        unique_pgs = pg_series.unique()
        pg_to_span = {v: _node_span_for_pg(v, r2n, gpus_per_node) for v in unique_pgs}
        df["node_span"] = pg_series.map(pg_to_span)

    return df


def detect_gpus_per_node(trace_filepath: str) -> Optional[int]:
    """Try to read ``gpus_per_node`` from a trace file's ``deviceProperties``.

    PyTorch profiler traces include a top-level ``deviceProperties`` list whose
    length equals the number of locally visible GPUs on the node that produced
    the trace.  Returns ``None`` if detection fails (e.g. non-PyTorch traces,
    CPU-only traces, or missing metadata).

    Note: this loads the full trace file to parse JSON metadata.  The same file
    will be loaded again by NcclAnalyser, so this adds one redundant read of
    a single trace (~5 s for a typical 30 MB gzipped trace).
    """
    try:
        from TraceLens.util import DataLoader

        data = DataLoader.load_data(trace_filepath)
        device_props = data.get("deviceProperties")
        if isinstance(device_props, list) and len(device_props) > 0:
            return len(device_props)
    except Exception as exc:
        logger.warning("Could not auto-detect gpus_per_node: %s", exc)
    return None
