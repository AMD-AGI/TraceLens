###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Command line: ``detect``, ``apply`` and ``verify``.

Exit codes: 0 done, 1 ``verify`` found a changed file, 3 a write failed and no
framework file was changed, 4 bad usage or the framework is not installed, 5
framework files were patched but ``apply`` did not finish.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import SCHEMA, manifest
from .apply import TOOL_SOURCES, PartiallyApplied, apply, inspect
from .detect import detect
from .receipt import read_receipt, sha256_file, tracelens_commit, write_json


def _emit(value) -> None:
    sys.stdout.write(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _fail(message: str, code: int) -> int:
    sys.stderr.write(f"tracelens_patch: {message}\n")
    _emit({"schema": SCHEMA, "error": message})
    return code


def _unsupported(command: str, framework: str) -> dict:
    kind = "receipt" if command == "apply" else "detect"
    return {
        "schema": SCHEMA,
        "kind": f"tracelens_patch.{kind}",
        "tracelens_commit": tracelens_commit(),
        "framework": {"framework": framework},
        "patch": {
            "status": "unavailable",
            "reasons": [f"tracelens_patch does not support {framework}"],
        },
        "available": {},
        "unavailable": {},
        "summary": f"{framework}: not supported by tracelens_patch; running unpatched",
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tracelens_patch", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    detect_cmd = commands.add_parser(
        "detect", help="report the patch status and capabilities without writing"
    )
    detect_cmd.add_argument("--framework", required=True)
    detect_cmd.add_argument(
        "--tools-dir", help="where installed tools are (default: this checkout's)"
    )

    apply_cmd = commands.add_parser(
        "apply", help="apply what TraceLens decides is needed and report capabilities"
    )
    apply_cmd.add_argument("--framework", required=True)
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
        patch = receipt.get("patch") or {}
        files = {
            **(patch.get("touched_files") or {}),
            **(patch.get("patched_files") or {}),
        }
        changed = []
        for path, digest in files.items():
            actual = sha256_file(Path(path)) if Path(path).is_file() else None
            if actual != digest:
                changed.append(path)
        _emit({"schema": SCHEMA, "ok": not changed, "changed": changed})
        return 1 if changed else 0

    if args.framework not in manifest.names():
        report = _unsupported(args.command, args.framework)
        if args.command == "apply" and not args.dry_run:
            write_json(Path(args.receipt), report)
        _emit(report)
        return 0

    spec = manifest.load(args.framework)
    install = detect(args.framework, spec["package"], spec["dists"])
    if install is None:
        return _fail(f"{args.framework} is not importable by {sys.executable}", 4)

    if args.command == "detect":
        paths = {
            name: Path(args.tools_dir) / name if args.tools_dir else TOOL_SOURCES[name]
            for name in spec.get("tools", [])
        }
        tools = {name: str(path) for name, path in paths.items() if path.is_dir()}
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
    except ValueError as exc:
        return _fail(str(exc), 4)
    except PartiallyApplied as exc:
        return _fail(str(exc), 5)
    except OSError as exc:
        return _fail(f"writing failed; no framework file was changed: {exc}", 3)
    sys.stderr.write(f"tracelens_patch: {receipt['summary']}\n")
    _emit(receipt)
    return 0
