###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Command line: ``detect``, ``prepare``, ``launch`` and ``verify``.

Exit codes: 0 when the command finished (for ``prepare`` that includes
"patched", "nothing needed" and "nothing applied", all recorded in the
receipt); 1 when ``verify`` finds a changed file; 3 when writing failed and
the changes were rolled back; 4 for bad usage or a framework that is not
installed. JSON goes to stdout, diagnostics to stderr.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import SCHEMA, frameworks
from .detect import detect
from .launch import launch
from .prepare import prepare
from .receipt import read_receipt, sha256_file


def _emit(value) -> None:
    sys.stdout.write(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _fail(message: str, code: int) -> int:
    sys.stderr.write(f"tracelens_patch: {message}\n")
    _emit({"schema": SCHEMA, "error": message})
    return code


def _install(framework: str, site: Optional[str] = None):
    manifest = frameworks.manifest(framework)
    return detect(framework, manifest["package"], manifest["dists"], site)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tracelens_patch", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    detect_cmd = commands.add_parser(
        "detect", help="show the installed framework and matching manifest entries"
    )
    detect_cmd.add_argument("--framework", required=True, choices=frameworks.names())

    prepare_cmd = commands.add_parser(
        "prepare", help="patch, install tools and apply fix-ups as TraceLens decides"
    )
    prepare_cmd.add_argument("--framework", required=True, choices=frameworks.names())
    prepare_cmd.add_argument("--mode", choices=("in-place", "copy"), default="in-place")
    prepare_cmd.add_argument("--site", help="patched-copy directory (copy mode)")
    prepare_cmd.add_argument("--receipt", required=True)
    prepare_cmd.add_argument(
        "--tools-dir", help="where tools go (default: <receipt dir>/tools)"
    )
    prepare_cmd.add_argument("--dry-run", action="store_true")

    launch_cmd = commands.add_parser(
        "launch", help="print what to add to the server launch"
    )
    launch_cmd.add_argument("--framework", required=True, choices=frameworks.names())
    launch_cmd.add_argument("--receipt")
    launch_cmd.add_argument("--site")
    launch_cmd.add_argument(
        "server_args", nargs=argparse.REMAINDER, help="-- <server arguments>"
    )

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

    if args.command == "launch":
        server_args = list(args.server_args)
        if server_args[:1] == ["--"]:
            server_args = server_args[1:]
        _emit(launch(args.framework, args.receipt, args.site, server_args))
        return 0

    install = _install(args.framework)
    if install is None:
        return _fail(f"{args.framework} is not importable by {sys.executable}", 4)

    if args.command == "detect":
        from . import versions

        manifest = frameworks.manifest(args.framework)
        _emit(
            {
                "schema": SCHEMA,
                "framework": install.to_dict(),
                "matching_entries": [
                    entry["id"]
                    for entry in manifest["entries"]
                    if versions.matches(install.version, entry["match"])
                ],
            }
        )
        return 0

    if args.mode == "copy" and not args.site:
        return _fail("--mode copy needs --site", 4)
    try:
        receipt = prepare(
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
