#!/usr/bin/env python3
###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""List the perf-model changes in a PR diff: added classes, mapping keys and pseudo-op injectors.

usage: list_perf_model_changes.py <WORK_DIR>
Reads <WORK_DIR>/diff.txt and writes <WORK_DIR>/models.txt (tab-separated) and prints it.
"""

import re
import sys
from pathlib import Path

# Constants
PERF_MODEL_DIR = "TraceLens/PerfModel/"
INJECTOR_DIR = "TraceLens/Trace2Tree/extensions/"
MAPPING_FILES = (
    "TraceLens/PerfModel/extensions/pseudo_ops_perf_utils.py",
    "TraceLens/PerfModel/torch_op_mapping.py",
)
FILE_RE = re.compile(r"^\+\+\+ b/(.+)$")
HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
CLASS_RE = re.compile(r"^class\s+(\w+)\s*(?:\(([^)]*)\))?\s*:")
MAP_RE = re.compile(r'^\s*"([^"]+)"\s*:\s*([^,#]+?)\s*,?\s*(?:#.*)?$')
INJECTOR_DEF_RE = re.compile(r"^def\s+(create_pseudo_ops\w*|tree_postprocess\w*)\s*\(")
QUOTED_NAME_RE = re.compile(r'"([\w:.]+)"')
LAUNCH_PREFIX_RE = re.compile(r"^hip\w*Launch\w*->|^cuda\w*Launch\w*->")
HEADER = ("kind", "name", "value", "class_of_key", "path:line")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    work = Path(sys.argv[1])
    rows = _scan(work / "diff.txt")
    keys = {r[1] for r in rows if r[0] == "mapping"}
    # A namespaced key named by an injector is the op it matches on, not a name it creates.
    injected = {
        r[1] for r in rows if r[0] == "injector-literal" and "::" not in r[1]
    } & keys
    rows = [r for r in rows if r[0] != "injector-literal"]
    rows += [("injected-name", n, "", "") for n in sorted(injected)]
    lines = ["\t".join(HEADER)]
    for kind, name, value, loc in rows:
        key_class = _classify(name, value, injected) if kind == "mapping" else ""
        lines.append("\t".join((kind, name, value, key_class, loc)))
    (work / "models.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def _scan(diff_path):
    rows, path, line_no = [], None, 0
    for raw in diff_path.read_text(errors="replace").splitlines():
        m = FILE_RE.match(raw)
        if m:
            path, line_no = m.group(1), 0
            continue
        m = HUNK_RE.match(raw)
        if m:
            line_no = int(m.group(1))
            continue
        if path is None or raw.startswith("---") or raw.startswith("\\"):
            continue
        if raw.startswith("-"):
            continue
        added, text = raw.startswith("+"), raw[1:]
        if added:
            rows.extend(_added_line(path, line_no, text))
        line_no += 1
    return rows


def _added_line(path, line_no, text):
    loc = f"{path}:{line_no}"
    out = []
    if path.startswith(PERF_MODEL_DIR):
        m = CLASS_RE.match(text)
        if m:
            out.append(("class", m.group(1), m.group(2) or "", loc))
    if path in MAPPING_FILES:
        m = MAP_RE.match(text)
        if m:
            out.append(("mapping", m.group(1), m.group(2).strip(), loc))
    if path.startswith(INJECTOR_DIR):
        m = INJECTOR_DEF_RE.match(text)
        if m:
            out.append(("injector", m.group(1), "", loc))
        out.extend(
            ("injector-literal", n, "", loc) for n in QUOTED_NAME_RE.findall(text)
        )
    return out


def _classify(name, value, injected):
    if name.endswith("(Synthetic Op)"):
        return "synthetic"
    if LAUNCH_PREFIX_RE.match(name):
        return "kernel-launch"
    if value.startswith('"') or value.startswith("'"):
        return "category-only"
    if name.startswith("pseudo_") or name in injected:
        return "pseudo"
    if "::" in name:
        return "real"
    return "unknown"


if __name__ == "__main__":
    main()
