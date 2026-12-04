###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``apply``: patch what this install needs and report its capabilities."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import SCHEMA, capabilities, laying, manifest as manifests, versions
from .detect import Install
from .fixups import FIXUPS
from .receipt import PATCH_ROOT, TOOLS_ROOT, sha256_file, tracelens_commit, write_json
from .unidiff import FilePatch, PatchError, Tree, parse, relative_path

PATCHED = ("applied", "already_applied")

TOOL_SOURCES = {"generic_shape_profiler": TOOLS_ROOT / "generic_shape_profiler"}


class PartiallyApplied(RuntimeError):
    """Framework files were written, but a later step of ``apply`` failed."""


def entry_patch_files(entry: Dict[str, Any]) -> List[Path]:
    if "patch_dir" in entry:
        directory = PATCH_ROOT / entry["patch_dir"]
        files = sorted(directory.glob("*.patch"))
        if not files:
            raise PatchError(f"{entry['id']}: no patches in {directory}")
        return files
    return [PATCH_ROOT / name for name in entry.get("patches", [])]


def _load(entry: Dict[str, Any]) -> List[Tuple[Path, List[FilePatch]]]:
    return [(path, parse(path.read_text())) for path in entry_patch_files(entry)]


def _all(patches: List[Tuple[Path, List[FilePatch]]]) -> List[FilePatch]:
    return [file_patch for _, parsed in patches for file_patch in parsed]


def _is_applied(root: Path, package: str, patches) -> bool:
    tree = Tree(root, package)
    try:
        tree.apply([file_patch.reversed() for file_patch in reversed(_all(patches))])
    except PatchError:
        return False
    return True


def _not_needed(manifest: Dict[str, Any], root: Path) -> Optional[str]:
    for rule in manifest.get("not_needed_if", []):
        path = root / rule["file"]
        if path.is_file() and rule["contains"] in path.read_text(errors="ignore"):
            return f"{rule['file']} already provides {rule['contains']} (upstream)"
    return None


def _patch_record(patches) -> List[Dict[str, str]]:
    records = []
    for path, _ in patches:
        try:
            name = str(path.relative_to(PATCH_ROOT))
        except ValueError:
            name = str(path)
        records.append({"file": name, "sha256": sha256_file(path)})
    return records


def _patched_files(record: Dict[str, Any], package: str) -> List[str]:
    """Package-relative files the applied patches change."""
    files = set()
    for item in [record] + record.get("optional", []):
        if item.get("status") not in PATCHED:
            continue
        for patch in item.get("patches", []):
            path = Path(patch["file"])
            for file_patch in parse((PATCH_ROOT / path).read_text()):
                files.add(relative_path(file_patch.path, package))
    return sorted(files)


def decide(
    manifest: Dict[str, Any], install: Install, root: Path
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Tree]:
    """Return (patch record, chosen entry, pending tree) without writing."""
    package = manifest["package"]
    matching = [
        e for e in manifest["entries"] if versions.matches(install.version, e["match"])
    ]
    candidates = [e for e in matching if not e.get("upstream")]
    upstream = next((e for e in matching if e.get("upstream")), None)
    tree = Tree(root, package)
    record: Dict[str, Any] = {
        "status": None,
        "entry": None,
        "patches": [],
        "reasons": [],
    }

    loaded = {}
    for entry in candidates:
        try:
            loaded[entry["id"]] = _load(entry)
        except (OSError, PatchError) as exc:
            record["reasons"].append(f"{entry['id']}: {exc}")
    for entry in candidates:
        patches = loaded.get(entry["id"])
        if patches and _is_applied(root, package, patches):
            record.update(
                status="already_applied",
                entry=entry["id"],
                patches=_patch_record(patches),
            )
            return record, entry, tree

    reason = _not_needed(manifest, root)
    if reason or upstream:
        record.update(status="not_needed", entry=upstream["id"] if upstream else None)
        record["reasons"].append(reason or upstream.get("note", "upstream"))
        return record, upstream, tree

    for entry in candidates:
        patches = loaded.get(entry["id"])
        if not patches:
            continue
        try:
            tree.apply(_all(patches))
        except PatchError as exc:
            record["reasons"].append(f"{entry['id']}: {exc}")
            continue
        record.update(
            status="applied", entry=entry["id"], patches=_patch_record(patches)
        )
        return record, entry, tree

    if candidates:
        record["status"] = "failed"
    else:
        record["status"] = "unavailable"
        record["reasons"].append(
            f"no TraceLens patch set covers {install.framework} {install.version or '(unknown version)'}"
        )
    return record, None, tree


def _optional(
    entry: Optional[Dict[str, Any]],
    install: Install,
    root: Path,
    package: str,
    tree: Tree,
):
    results = []
    for option in (entry or {}).get("optional", []):
        if not versions.matches(install.version, option["match"]):
            continue
        try:
            patches = _load(option)
        except (OSError, PatchError) as exc:
            results.append({"id": option["id"], "status": "failed", "reason": str(exc)})
            continue
        if _is_applied(root, package, patches):
            results.append(
                {
                    "id": option["id"],
                    "status": "already_applied",
                    "patches": _patch_record(patches),
                }
            )
            continue
        snapshot = tree.snapshot()
        try:
            tree.apply(_all(patches))
        except PatchError as exc:
            tree.restore(snapshot)
            results.append({"id": option["id"], "status": "failed", "reason": str(exc)})
            continue
        results.append(
            {"id": option["id"], "status": "applied", "patches": _patch_record(patches)}
        )
    return results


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


def inspect(install: Install, tools: Dict[str, str]) -> Dict[str, Any]:
    """Patch status and capabilities of the install as it is, without writing."""
    manifest = manifests.load(install.framework)
    root = Path(install.package_dir).parent
    record, _, _ = decide(manifest, install, root)
    status = record["status"]
    if status == "applied":
        status = "not_applied"
    patch = {"status": status, "entry": record["entry"]}
    patched = _patched_files(record, manifest["package"]) if status in PATCHED else []
    available, unavailable = capabilities.evaluate(
        manifest, capabilities.Source(root), tools, patched
    )
    return {
        "schema": SCHEMA,
        "kind": "tracelens_patch.detect",
        "tracelens_commit": tracelens_commit(),
        "framework": install.to_dict(),
        "patch": patch,
        "available": available,
        "unavailable": unavailable,
        "matching_entries": [
            entry["id"]
            for entry in manifest["entries"]
            if versions.matches(install.version, entry["match"])
        ],
    }


def apply(
    install: Install,
    mode: str,
    receipt_path: Path,
    site: Optional[Path] = None,
    tools_dir: Optional[Path] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    manifest = manifests.load(install.framework)
    package = manifest["package"]
    package_dir = Path(install.package_dir)
    root = package_dir.parent
    record, entry, tree = decide(manifest, install, root)
    record["optional"] = _optional(entry, install, root, package, tree)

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
            laying.build_mirror(package_dir, used_site)
            laying.materialize(used_site, pending)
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
        fixups: Dict[str, str] = {}
        for name in manifest.get("fixups", []):
            if mode != "in-place":
                fixups[name] = "skipped: copy mode"
                continue
            try:
                fixups[name] = FIXUPS[name](dry_run)
            except (OSError, RuntimeError) as exc:
                fixups[name] = f"failed: {exc}"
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
            "fixups": fixups,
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
    if status in ("applied", "already_applied"):
        text = f"{head}: patch set {record['entry']} {status.replace('_', ' ')}"
    elif status == "not_needed":
        text = f"{head}: no patch needed"
    elif status == "failed":
        text = f"{head}: no patch set applied cleanly; running unpatched"
    else:
        text = f"{head}: no TraceLens patch set for this version; running unpatched"
    applied = [
        o["id"]
        for o in record.get("optional", [])
        if o["status"] in ("applied", "already_applied")
    ]
    if applied:
        text += f" (+ {', '.join(applied)})"
    return text
