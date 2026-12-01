###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``launch``: what to add to the server launch for TraceLens.

Read-only and offline. The caller merges the layer into its launch:
``args`` are server arguments, ``env`` variables to set, ``env_prepend``
path entries to put first (in order), ``profiler_config`` vLLM
``--profiler-config`` fields, ``profiler_config_dirs`` vLLM fields that take a
directory (the value is a subdirectory name for the caller to place under its
trace directory) and ``profile_request`` fields for the ``/start_profile``
body. The layer never carries capture-window settings or absolute output
paths; those belong to the caller.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import SCHEMA, frameworks
from .detect import detect
from .frameworks._common import Context, Layer
from .receipt import read_receipt, tracelens_commit


def launch(
    framework: str,
    receipt_path: Optional[str],
    site: Optional[str],
    server_args: List[str],
) -> Dict[str, Any]:
    receipt = read_receipt(receipt_path)
    notes: List[str] = []
    if receipt and (receipt.get("framework") or {}).get("framework") != framework:
        notes.append(f"ignored receipt {receipt_path}: it is for another framework")
        receipt = None
    if receipt and receipt.get("dry_run"):
        receipt = None
    site = site or (receipt or {}).get("site")
    manifest = frameworks.manifest(framework)
    install = detect(framework, manifest["package"], manifest["dists"], site)
    commit = tracelens_commit()
    if commit == "unknown":
        # The tool is often mounted without .git; the receipt knows the build.
        commit = (receipt or {}).get("tracelens_commit") or commit
    out: Dict[str, Any] = {
        "schema": SCHEMA,
        "kind": "tracelens_patch.launch",
        "tracelens_commit": commit,
        "receipt_sha256": (
            hashlib.sha256(Path(receipt_path).read_bytes()).hexdigest()
            if receipt is not None
            else None
        ),
        "framework": install.to_dict() if install else {"framework": framework},
        "patch_status": ((receipt or {}).get("patch") or {}).get("status"),
    }
    if install is None:
        out.update(
            ready=False,
            summary=f"{framework} is not importable by {sys.executable}",
            layer=Layer().to_dict(),
            degraded=[f"{framework} is not installed for this interpreter"],
            notes=notes,
        )
        return out

    tools = {
        name: path
        for name, path in ((receipt or {}).get("tools") or {}).items()
        if Path(path).is_dir()
    }
    context = Context(
        package_dir=Path(install.package_dir),
        version=install.version,
        server_args=list(server_args),
        receipt=receipt,
        tools=tools,
    )
    layer = frameworks.recipe(framework).layer(context)
    if site:
        layer.prepend("PYTHONPATH", str(site))
    if receipt is None:
        notes.append("no receipt: prepare has not run for this runtime")
    summary = (receipt or {}).get("summary") or (
        f"{framework} {install.version or '(unknown version)'}: not prepared"
    )
    if layer.degraded:
        summary += f"; {len(layer.degraded)} degraded"
    out.update(
        ready=layer.ready,
        summary=summary,
        layer=layer.to_dict(),
        degraded=layer.degraded,
        notes=notes + layer.notes,
    )
    return out
