###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Choose and apply the patch set for an install, install tools, write the receipt."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import SCHEMA, capabilities
from .install import (
    PATCH_ROOT,
    REPO_ROOT,
    Install,
    PatchSet,
    load,
    matches,
    patch_sets,
)
from .patching import (
    FilePatch,
    PatchError,
    Tree,
    build_mirror,
    materialize,
    parse,
    relative_path,
    sha256_file,
    write_atomic,
)

PATCHED = ("applied", "already_applied")
TOOLS_ROOT = REPO_ROOT / "TraceLens" / "TraceUtils"
TOOL_SOURCES = {"generic_shape_profiler": TOOLS_ROOT / "generic_shape_profiler"}


class PartiallyApplied(RuntimeError):
    """Framework files were written, but a later step of ``apply`` failed."""


def tracelens_commit() -> str:
    """The TraceLens commit, read without git; ``TRACELENS_COMMIT`` overrides it."""
    override = os.environ.get("TRACELENS_COMMIT", "").strip()
    if override:
        return override
    git = REPO_ROOT / ".git"
    if git.is_file():  # a worktree or submodule: "gitdir: <path>"
        text = git.read_text(errors="ignore").strip()
        if text.startswith("gitdir:"):
            git = (REPO_ROOT / text.split(":", 1)[1].strip()).resolve()
    head = git / "HEAD"
    if not head.is_file():
        return "unknown"
    ref = head.read_text(errors="ignore").strip()
    if not ref.startswith("ref:"):
        return ref
    name = ref.split(":", 1)[1].strip()
    common = git
    commondir = git / "commondir"
    if commondir.is_file():
        common = (git / commondir.read_text().strip()).resolve()
    for root in (git, common):
        loose = root / name
        if loose.is_file():
            return loose.read_text(errors="ignore").strip()
        packed = root / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(errors="ignore").splitlines():
                match = re.match(r"^([0-9a-f]{40}) (.+)$", line)
                if match and match.group(2) == name:
                    return match.group(1)
    return "unknown"


def read_receipt(path: Optional[str]) -> Optional[Dict[str, Any]]:
    try:
        value = json.loads(Path(path).read_text()) if path else None
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def write_json(path: Path, value: Dict[str, Any]) -> None:
    text = json.dumps(value, indent=2, sort_keys=True) + "\n"
    write_atomic(Path(path), text.encode("utf-8"))


def _load(patch_set: PatchSet) -> List[FilePatch]:
    if not patch_set.files:
        raise PatchError("no .patch files")
    return [fp for path in patch_set.files for fp in parse(path.read_text())]


def _record(patch_set: PatchSet) -> List[Dict[str, str]]:
    records = []
    for path in patch_set.files:
        try:
            name = str(path.relative_to(PATCH_ROOT))
        except ValueError:
            name = str(path)
        records.append({"file": name, "sha256": sha256_file(path)})
    return records


def _is_applied(root: Path, package: str, patches: List[FilePatch]) -> bool:
    try:
        Tree(root, package).apply([fp.reversed() for fp in reversed(patches)])
    except PatchError:
        return False
    return True


def _not_needed(
    manifest: Dict[str, Any], install: Install, root: Path
) -> Optional[str]:
    upstream = manifest.get("upstream_from")
    if upstream and matches(install.version, {"min": upstream["version"]}):
        return upstream["note"]
    for rule in manifest.get("not_needed_if", []):
        path = root / rule["file"]
        if path.is_file() and rule["contains"] in path.read_text(errors="ignore"):
            return f"{rule['file']} already provides {rule['contains']} (upstream)"
    return None


def _optional(patch_set: PatchSet, tree: Tree, root: Path) -> Dict[str, Any]:
    result: Dict[str, Any] = {"id": patch_set.id}
    try:
        patches = _load(patch_set)
        if _is_applied(root, tree.package, patches):
            result["status"] = "already_applied"
        else:
            snapshot = tree.snapshot()
            try:
                tree.apply(patches)
            except PatchError:
                tree.restore(snapshot)
                raise
            result["status"] = "applied"
        result["patches"] = _record(patch_set)
    except (OSError, PatchError) as exc:
        result.update(status="failed", reason=str(exc))
    return result


def decide(
    manifest: Dict[str, Any], install: Install, root: Path
) -> Tuple[Dict[str, Any], Tree]:
    """Return (patch record, pending tree) without writing."""
    package = manifest["package"]
    sets = [s for s in patch_sets(manifest) if matches(install.version, s.match)]
    candidates = [s for s in sets if not s.optional]
    tree = Tree(root, package)
    record: Dict[str, Any] = {"status": None, "entry": None, "patches": []}
    record["reasons"] = reasons = []

    loaded = {}
    for patch_set in candidates:
        try:
            loaded[patch_set.id] = _load(patch_set)
        except (OSError, PatchError) as exc:
            reasons.append(f"{patch_set.id}: {exc}")
    chosen = next(
        (
            s
            for s in candidates
            if s.id in loaded and _is_applied(root, package, loaded[s.id])
        ),
        None,
    )
    upstream = None if chosen else _not_needed(manifest, install, root)
    if chosen:
        record["status"] = "already_applied"
    elif upstream:
        record["status"] = "not_needed"
        reasons.append(upstream)
    else:
        for patch_set in candidates:
            if patch_set.id not in loaded:
                continue
            try:
                tree.apply(loaded[patch_set.id])
            except PatchError as exc:
                reasons.append(f"{patch_set.id}: {exc}")
                continue
            chosen = patch_set
            record["status"] = "applied"
            break
        else:
            record["status"] = "failed" if candidates else "unavailable"
            if not candidates:
                version = install.version or "(unknown version)"
                reasons.append(
                    f"no TraceLens patch set covers {install.framework} {version}"
                )
    if chosen:
        record.update(entry=chosen.id, patches=_record(chosen))
    record["optional"] = (
        [_optional(s, tree, root) for s in sets if s.optional]
        if record["status"] in (*PATCHED, "not_needed")
        else []
    )
    return record, tree


def _patched_files(record: Dict[str, Any], package: str) -> List[str]:
    """Package-relative files the applied patches change."""
    files = set()
    for item in [record] + record.get("optional", []):
        if item.get("status") not in PATCHED:
            continue
        for patch in item.get("patches", []):
            for file_patch in parse((PATCH_ROOT / patch["file"]).read_text()):
                files.add(relative_path(file_patch.path, package))
    return sorted(files)


def _install_tools(
    names: List[str], tools_dir: Path, dry_run: bool
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Return (installed name -> path, failed name -> why)."""
    installed, failed = {}, {}
    for name in names:
        target = tools_dir / name
        if not dry_run:
            try:
                if target.exists():
                    shutil.rmtree(target)
                shutil.copytree(
                    TOOL_SOURCES[name],
                    target,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.md"),
                )
            except OSError as exc:
                shutil.rmtree(target, ignore_errors=True)
                failed[name] = str(exc)
                continue
        installed[name] = str(target)
    return installed, failed


def _matching(manifest: Dict[str, Any], install: Install) -> List[str]:
    return [s.id for s in patch_sets(manifest) if matches(install.version, s.match)]


def inspect(install: Install, tools: Dict[str, str]) -> Dict[str, Any]:
    """Patch status and capabilities of the install as it is, without writing."""
    manifest = load(install.framework)
    root = Path(install.package_dir).parent
    record, _ = decide(manifest, install, root)
    if record["status"] == "applied":
        record["status"] = "not_applied"
    status = record["status"]
    record["optional"] = [
        o for o in record["optional"] if o["status"] == "already_applied"
    ]
    patched = _patched_files(record, manifest["package"])
    available, unavailable = capabilities.evaluate(
        manifest, capabilities.Source(root), tools, patched
    )
    return {
        "schema": SCHEMA,
        "kind": "tracelens_patch.detect",
        "tracelens_commit": tracelens_commit(),
        "framework": install.to_dict(),
        "patch": {"status": status, "entry": record["entry"]},
        "available": available,
        "unavailable": unavailable,
        "matching_entries": _matching(manifest, install),
    }


def apply(
    install: Install,
    mode: str,
    receipt_path: Path,
    site: Optional[Path] = None,
    tools_dir: Optional[Path] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    manifest = load(install.framework)
    package = manifest["package"]
    package_dir = Path(install.package_dir)
    root = package_dir.parent
    record, tree = decide(manifest, install, root)

    tools_dir = Path(tools_dir) if tools_dir else Path(receipt_path).parent / "tools"
    tools, tool_failures = _install_tools(manifest.get("tools", []), tools_dir, dry_run)

    written: Dict[str, Optional[str]] = {}
    used_site: Optional[Path] = None
    pending = tree.changes()
    if pending and not dry_run:
        if mode == "copy":
            if site is None:
                raise ValueError("--mode copy needs --site")
            used_site = Path(site).resolve()
            build_mirror(package_dir, used_site)
            materialize(used_site, pending)
            written = tree.rebased(used_site).commit()
        else:
            written = tree.commit()
    elif pending:
        record["would_change"] = sorted(pending)
    record["touched_files"] = written

    try:
        patched = _patched_files(record, package)
        if not dry_run and patched:
            base = used_site or root
            record["patched_files"] = {
                str(base / rel): (
                    sha256_file(base / rel) if (base / rel).is_file() else None
                )
                for rel in patched
            }
        available, unavailable = capabilities.evaluate(
            manifest, capabilities.Source(root, pending), tools, patched, tool_failures
        )
        summary = summarize(install, record)
        if tool_failures:
            summary += f"; {', '.join(tool_failures)} failed to install"
        receipt = {
            "schema": SCHEMA,
            "kind": "tracelens_patch.receipt",
            "tracelens_commit": tracelens_commit(),
            "framework": install.to_dict(),
            "mode": mode,
            "site": str(used_site) if used_site else None,
            "dry_run": dry_run,
            "patch": record,
            "tools": tools,
            "tool_failures": tool_failures,
            "available": available,
            "unavailable": unavailable,
            "summary": summary,
        }
        if not dry_run:
            write_json(Path(receipt_path), receipt)
    except OSError as exc:
        if not written:
            raise
        raise PartiallyApplied(
            f"{len(written)} framework file(s) were patched, but apply did not "
            f"finish and wrote no receipt: {exc}"
        ) from exc
    return receipt


def summarize(install: Install, record: Dict[str, Any]) -> str:
    head = f"{install.framework} {install.version or '(unknown version)'}"
    status = record.get("status")
    if status in PATCHED:
        text = f"{head}: patch set {record['entry']} {status.replace('_', ' ')}"
    elif status == "not_needed":
        text = f"{head}: no patch needed"
    elif status == "failed":
        text = f"{head}: no patch set applied cleanly; running unpatched"
    else:
        text = f"{head}: no TraceLens patch set for this version; running unpatched"
    applied = [o["id"] for o in record.get("optional", []) if o["status"] in PATCHED]
    if applied:
        text += f" (+ {', '.join(applied)})"
    return text
