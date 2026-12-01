###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Command line: ``detect``, ``apply`` and ``verify``.

Exit codes: 0 done, 1 ``verify`` found a changed file, 3 a write failed and was
rolled back, 4 bad usage or the framework is not installed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import SCHEMA, manifest
from .apply import apply, inspect
from .detect import detect
from .receipt import read_receipt, sha256_file


def _emit(value) -> None:
    sys.stdout.write(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _fail(message: str, code: int) -> int:
    sys.stderr.write(f"tracelens_patch: {message}\n")
    _emit({"schema": SCHEMA, "error": message})
    return code


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tracelens_patch", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    detect_cmd = commands.add_parser(
        "detect", help="report the patch status and capabilities without writing"
    )
    detect_cmd.add_argument("--framework", required=True, choices=manifest.names())
    detect_cmd.add_argument("--tools-dir", help="where installed tools are")

    apply_cmd = commands.add_parser(
        "apply", help="apply what TraceLens decides is needed and report capabilities"
    )
    apply_cmd.add_argument("--framework", required=True, choices=manifest.names())
    apply_cmd.add_argument("--mode", choices=("in-place", "copy"), default="in-place")
    apply_cmd.add_argument("--site", help="patched-copy directory (copy mode)")
    apply_cmd.add_argument("--receipt", required=True)
    apply_cmd.add_argument(
        "--tools-dir", help="where tools go (default: <receipt dir>/tools)"
    )
    apply_cmd.add_argument("--dry-run", action="store_true")

    verify_cmd = commands.add_parser(
        "verify", help="check that patched files still match a receipt"
    )
    verify_cmd.add_argument("--receipt", required=True)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "verify":
        receipt = read_receipt(args.receipt)
        if receipt is None:
            return _fail(f"cannot read receipt {args.receipt}", 4)
        changed = []
        for path, digest in (
            (receipt.get("patch") or {}).get("touched_files") or {}
        ).items():
            actual = sha256_file(Path(path)) if Path(path).is_file() else None
            if actual != digest:
                changed.append(path)
        _emit({"schema": SCHEMA, "ok": not changed, "changed": changed})
        return 1 if changed else 0

    spec = manifest.load(args.framework)
    install = detect(args.framework, spec["package"], spec["dists"])
    if install is None:
        return _fail(f"{args.framework} is not importable by {sys.executable}", 4)

    if args.command == "detect":
        tools_dir = Path(args.tools_dir) if args.tools_dir else None
        tools = {
            name: str(tools_dir / name)
            for name in spec.get("tools", [])
            if tools_dir and (tools_dir / name).is_dir()
        }
        _emit(inspect(install, tools))
        return 0

    if args.mode == "copy" and not args.site:
        return _fail("--mode copy needs --site", 4)
    try:
        receipt = apply(
            install,
            args.mode,
            Path(args.receipt),
            site=Path(args.site) if args.site else None,
            tools_dir=Path(args.tools_dir) if args.tools_dir else None,
            dry_run=args.dry_run,
        )
    except OSError as exc:
        return _fail(f"writing failed and was rolled back: {exc}", 3)
    sys.stderr.write(f"tracelens_patch: {receipt['summary']}\n")
    _emit(receipt)
    return 0
