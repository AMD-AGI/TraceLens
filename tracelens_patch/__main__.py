###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Command line: ``detect``, ``apply`` and ``verify``.

Exit codes: 0 done, 1 ``verify`` found a changed file, 2 ``apply
--require-patch`` left the framework unpatched, 3 a write failed and no
framework file was changed, 4 bad usage, an invalid receipt, or the framework
is not installed, 5
framework files were patched but ``apply`` did not finish.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

if __package__ in (None, ""):  # run as ``python3 <checkout>/tracelens_patch``
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tracelens_patch import SCHEMA  # noqa: E402
from tracelens_patch.apply import (  # noqa: E402
    TOOL_SOURCES,
    PartiallyApplied,
    apply,
    inspect,
    read_receipt,
    tracelens_commit,
    write_json,
)
from tracelens_patch.install import find_install, load, names  # noqa: E402
from tracelens_patch.patching import sha256_file  # noqa: E402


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
    apply_cmd.add_argument(
        "--require-patch",
        action="store_true",
        help="exit 2 unless the framework ends up patched or needs no patch",
    )

    verify_cmd = commands.add_parser(
        "verify", help="check that patched files still match a receipt"
    )
    verify_cmd.add_argument("--receipt", required=True)
    return parser


def _receipt_files(receipt: dict) -> dict:
    """Path -> sha256 (None for a deleted file) from a receipt; ValueError if invalid."""
    if receipt.get("kind") != "tracelens_patch.receipt":
        raise ValueError(f"kind is {receipt.get('kind')!r}, not a receipt")
    if receipt.get("schema") != SCHEMA:
        raise ValueError(f"schema {receipt.get('schema')!r} is not {SCHEMA}")
    patch = receipt.get("patch")
    if not isinstance(patch, dict):
        raise ValueError("no patch record")
    files = {}
    for key in ("touched_files", "patched_files"):
        hashes = patch.get(key, {})
        if not isinstance(hashes, dict) or not all(
            isinstance(name, str) and (digest is None or isinstance(digest, str))
            for name, digest in hashes.items()
        ):
            raise ValueError(f"patch.{key} is not a map of path to sha256")
        files.update(hashes)
    return files


def _verify(path: str) -> int:
    receipt = read_receipt(path)
    if receipt is None:
        return _fail(f"cannot read receipt {path}", 4)
    try:
        files = _receipt_files(receipt)
    except ValueError as exc:
        return _fail(f"{path} is not a valid receipt: {exc}", 4)
    changed = []
    for name, digest in files.items():
        actual = sha256_file(Path(name)) if Path(name).is_file() else None
        if actual != digest:
            changed.append(name)
    _emit({"schema": SCHEMA, "ok": not changed, "changed": changed})
    return 1 if changed else 0


def main(argv: Optional[List[str]] = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "verify":
        return _verify(args.receipt)

    if args.framework not in names():
        report = _unsupported(args.command, args.framework)
        if args.command == "apply" and not args.dry_run:
            write_json(Path(args.receipt), report)
        _emit(report)
        return 2 if args.command == "apply" and args.require_patch else 0

    manifest = load(args.framework)
    install = find_install(manifest)
    if install is None:
        return _fail(f"{args.framework} is not importable by {sys.executable}", 4)

    if args.command == "detect":
        paths = {
            name: Path(args.tools_dir) / name if args.tools_dir else TOOL_SOURCES[name]
            for name in manifest.get("tools", [])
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
    status = receipt["patch"]["status"]
    if args.require_patch and status not in (
        "applied",
        "already_applied",
        "not_needed",
    ):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
