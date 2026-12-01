###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Tests for the ``tracelens_patch`` command line tool."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tracelens_patch import frameworks, versions
from tracelens_patch.prepare import entry_patch_files
from tracelens_patch.receipt import PATCH_ROOT
from tracelens_patch.unidiff import PatchError, Tree, parse, relative_path

REPO = Path(__file__).resolve().parents[1]
# Hunk line counts in this file are wrong; git apply rejects it too.
CORRUPT_PATCHES = {"xdit_patches/config_xdit_v26.6.patch"}


# --- versions -----------------------------------------------------------------


@pytest.mark.parametrize(
    "version,spec,expected",
    [
        ("0.5.18", {"min": "0.5.18", "below": "0.5.19"}, True),
        ("0.5.18.post1", {"min": "0.5.18", "below": "0.5.19"}, True),
        ("0.5.19", {"min": "0.5.18", "below": "0.5.19"}, False),
        ("0.26.1rc2.dev3+gabc", {"min": "0.26.0", "below": "0.27.0"}, True),
        ("1.0", {"min": "0.5.19"}, True),
        ("0.29.1rc1.dev47+gdc36fcce9", {"exact": "0.29.1rc1.dev47+gdc36fcce9"}, True),
        ("0.29.1", {"exact": "0.29.1rc1.dev47+gdc36fcce9"}, False),
        (None, {"min": "0.1"}, False),
        (None, {"any": True}, True),
    ],
)
def test_version_matching(version, spec, expected):
    assert versions.matches(version, spec) is expected


def test_release_padding():
    release = versions.release
    assert versions.compare(release("0.5"), release("0.5.0")) == 0
    assert versions.compare(release("0.10.0"), release("0.9.9")) > 0


# --- unified diff ---------------------------------------------------------------


def _write(root, rel, text):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_apply_with_offset_and_reverse(tmp_path):
    target = _write(tmp_path, "pkg/mod.py", "x = 0\na = 1\nb = 2\nc = 3\n")
    patch = parse(
        "--- a/pkg/mod.py\n+++ b/pkg/mod.py\n@@ -1,3 +1,3 @@\n a = 1\n-b = 2\n+b = 20\n c = 3\n"
    )
    tree = Tree(tmp_path, "pkg")
    tree.apply(patch)
    tree.commit()
    assert target.read_text() == "x = 0\na = 1\nb = 20\nc = 3\n"

    back = Tree(tmp_path, "pkg")
    back.apply([file_patch.reversed() for file_patch in patch])
    assert back.changes()


def test_failed_hunk_leaves_tree_unchanged(tmp_path):
    first = _write(tmp_path, "pkg/a.py", "one\n")
    second = _write(tmp_path, "pkg/b.py", "two\n")
    patch = parse(
        "--- a/pkg/a.py\n+++ b/pkg/a.py\n@@ -1 +1 @@\n-one\n+ONE\n"
        "--- a/pkg/b.py\n+++ b/pkg/b.py\n@@ -1 +1 @@\n-missing\n+TWO\n"
    )
    tree = Tree(tmp_path, "pkg")
    with pytest.raises(PatchError):
        tree.apply(patch)
    assert not tree.changes()
    assert first.read_text() == "one\n" and second.read_text() == "two\n"


def test_no_fuzz(tmp_path):
    _write(tmp_path, "pkg/a.py", "a\nB\nc\n")
    patch = parse("--- a/pkg/a.py\n+++ b/pkg/a.py\n@@ -1,3 +1,3 @@\n a\n-b\n+x\n c\n")
    with pytest.raises(PatchError):
        Tree(tmp_path, "pkg").apply(patch)


def test_new_file_and_missing_newline(tmp_path):
    _write(tmp_path, "pkg/a.py", "last")
    patch = parse(
        "--- /dev/null\n+++ b/pkg/new.py\n@@ -0,0 +1,2 @@\n+one\n+two\n"
        "--- a/pkg/a.py\n+++ b/pkg/a.py\n@@ -1 +1,2 @@\n-last\n\\ No newline at end of file\n+last\n+more\n"
    )
    tree = Tree(tmp_path, "pkg")
    tree.apply(patch)
    tree.commit()
    assert (tmp_path / "pkg/new.py").read_text() == "one\ntwo\n"
    assert (tmp_path / "pkg/a.py").read_text() == "last\nmore\n"


def test_truncated_hunk_is_rejected():
    with pytest.raises(PatchError):
        parse("--- a/pkg/a.py\n+++ b/pkg/a.py\n@@ -1,3 +1,3 @@\n a\n-b\n")


def test_relative_path_anchors_on_package():
    assert relative_path("b/python/sglang/srt/x.py", "sglang") == "sglang/srt/x.py"
    assert (
        relative_path("a/vllm/config/profiler.py", "vllm") == "vllm/config/profiler.py"
    )


def test_commit_replaces_symlink_not_target(tmp_path):
    original = _write(tmp_path / "orig", "pkg/a.py", "one\n")
    mirror = tmp_path / "mirror" / "pkg"
    mirror.mkdir(parents=True)
    (mirror / "a.py").symlink_to(original)
    tree = Tree(tmp_path / "mirror", "pkg")
    tree.apply(parse("--- a/pkg/a.py\n+++ b/pkg/a.py\n@@ -1 +1 @@\n-one\n+ONE\n"))
    tree.commit()
    assert original.read_text() == "one\n"
    assert not (mirror / "a.py").is_symlink()
    assert (mirror / "a.py").read_text() == "ONE\n"


# --- manifests ------------------------------------------------------------------


@pytest.mark.parametrize("framework", frameworks.names())
def test_manifest_patches_exist_and_parse(framework):
    manifest = frameworks.manifest(framework)
    assert manifest["framework"] == framework
    ids = [entry["id"] for entry in manifest["entries"]]
    assert len(ids) == len(set(ids))
    for entry in manifest["entries"]:
        for option in [entry] + entry.get("optional", []):
            for path in entry_patch_files(option):
                assert path.is_file(), path
                rel = str(path.relative_to(PATCH_ROOT))
                if rel in CORRUPT_PATCHES:
                    continue
                for file_patch in parse(path.read_text()):
                    relative_path(file_patch.path, manifest["package"])


def test_every_patch_in_the_repo_is_in_a_manifest():
    referenced = set()
    for framework in frameworks.names():
        for entry in frameworks.manifest(framework)["entries"]:
            for option in [entry] + entry.get("optional", []):
                referenced.update(entry_patch_files(option))
    roots = [
        "vllm_patches",
        "sglang_roofline_patches",
        "sglang_gc_patch",
        "atom_roofline_patches",
        "xdit_patches",
    ]
    on_disk = {path for root in roots for path in (PATCH_ROOT / root).rglob("*.patch")}
    assert on_disk - referenced == set()


def test_sglang_after_0_5_18_needs_no_patch():
    entries = frameworks.manifest("sglang")["entries"]
    for version in ("0.5.19", "0.5.21", "0.6.0"):
        matching = [e for e in entries if versions.matches(version, e["match"])]
        assert [e.get("upstream", False) for e in matching] == [True]


# --- end to end through the command line ----------------------------------------


def _fake_vllm(site, profiler_fields=("profiler: str = 'torch'",)):
    package = site / "vllm"
    _write(site, "vllm/__init__.py", "")
    _write(site, "vllm/_version.py", '__version__ = "0.20.0"\n')
    body = "".join(f"    {line}\n" for line in profiler_fields)
    _write(site, "vllm/config/profiler.py", f"class ProfilerConfig:\n{body}")
    return package


def _cli(args, site, cwd=None):
    env = dict(os.environ, PYTHONPATH=str(site))
    proc = subprocess.run(
        [sys.executable, str(REPO / "tracelens_patch"), *args],
        env=env,
        capture_output=True,
        text=True,
        cwd=cwd,
    )
    return proc.returncode, json.loads(proc.stdout)


def test_prepare_and_launch_unpatched_fields(tmp_path):
    site = tmp_path / "site"
    _fake_vllm(site)
    code, receipt = _cli(
        ["prepare", "--framework", "vllm", "--receipt", str(tmp_path / "r.json")], site
    )
    assert code == 0
    assert receipt["patch"]["status"] == "failed"
    assert receipt["framework"]["version"] == "0.20.0"
    assert (site / "vllm/config/profiler.py").read_text().count("\n") == 2

    code, layer = _cli(
        ["launch", "--framework", "vllm", "--receipt", str(tmp_path / "r.json"), "--"],
        site,
    )
    assert code == 0
    assert layer["ready"] is False
    assert layer["layer"]["profiler_config"] == {}
    assert layer["degraded"]


def test_launch_reads_fields_and_respects_enforce_eager(tmp_path):
    site = tmp_path / "site"
    _fake_vllm(
        site,
        (
            "profiler: str = 'torch'",
            "capture_torch_profiler: bool = False",
            "detailed_trace_annotation: bool = False",
            "torch_profiler_record_shapes: bool = False",
        ),
    )
    code, layer = _cli(["launch", "--framework", "vllm", "--", "--enforce-eager"], site)
    assert code == 0
    assert layer["ready"] is True
    assert layer["layer"]["profiler_config"] == {
        "detailed_trace_annotation": True,
        "torch_profiler_record_shapes": True,
    }
    for key in ("dir", "max_iterations", "torch_profiler_dir", "start_step"):
        assert key not in layer["layer"]["profiler_config"]


def test_directory_fields_are_named_not_placed(tmp_path):
    site = tmp_path / "site"
    _fake_vllm(
        site,
        (
            "detailed_trace_annotation: bool = False",
            "capture_torch_profiler_dir: str = ''",
        ),
    )
    code, out = _cli(["launch", "--framework", "vllm", "--"], site)
    assert code == 0
    assert out["layer"]["profiler_config_dirs"] == {
        "capture_torch_profiler_dir": "capture_traces"
    }
    assert "capture_torch_profiler_dir" not in out["layer"]["profiler_config"]


@pytest.mark.parametrize("framework", ["vllm", "atom"])
def test_prepare_installs_the_generic_shape_profiler(tmp_path, framework):
    site = tmp_path / "site"
    if framework == "vllm":
        _fake_vllm(site, ("detailed_trace_annotation: bool = False",))
    else:
        _write(site, "atom/__init__.py", "")
        _write(site, "atom/utils/envs.py", "ATOM_PROFILER_RECORD_SHAPES = 0\n")
    receipt = tmp_path / "r.json"
    code, out = _cli(
        ["prepare", "--framework", framework, "--receipt", str(receipt)], site
    )
    assert code == 0
    tool = Path(out["tools"]["generic_shape_profiler"])
    assert (tool / "sitecustomize.py").is_file()

    code, out = _cli(
        ["launch", "--framework", framework, "--receipt", str(receipt), "--"], site
    )
    assert code == 0
    assert out["layer"]["env_prepend"]["PYTHONPATH"][0] == str(tool)
    assert out["layer"]["env"]["TRACELENS_SHAPE_DISCOVERY"] == "1"
    if framework == "atom":
        assert out["layer"]["env"]["ATOM_PROFILER_RECORD_SHAPES"] == "1"


def test_launch_without_prepare_reports_missing_shape_profiler(tmp_path):
    site = tmp_path / "site"
    _fake_vllm(site, ("detailed_trace_annotation: bool = False",))
    code, out = _cli(["launch", "--framework", "vllm", "--"], site)
    assert code == 0
    assert out["ready"] is True
    assert "TRACELENS_SHAPE_DISCOVERY" not in out["layer"]["env"]
    assert any("generic_shape_profiler" in item for item in out["degraded"])


def test_prepare_copy_mode_patches_a_mirror(tmp_path, monkeypatch):
    site = tmp_path / "site"
    _fake_vllm(site)
    patch = tmp_path / "add_fields.patch"
    patch.write_text(
        "--- a/vllm/config/profiler.py\n+++ b/vllm/config/profiler.py\n"
        "@@ -1,2 +1,3 @@\n class ProfilerConfig:\n     profiler: str = 'torch'\n"
        "+    detailed_trace_annotation: bool = False\n"
    )
    from tracelens_patch import prepare as prepare_module
    from tracelens_patch.detect import detect

    manifest = {
        "schema": 1,
        "framework": "vllm",
        "package": "vllm",
        "dists": ["vllm"],
        "entries": [
            {
                "id": "test",
                "match": {"min": "0.20.0", "below": "0.21.0"},
                "patches": [str(patch)],
            }
        ],
    }
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.setattr(frameworks, "manifest", lambda name: manifest)
    install = detect("vllm", "vllm", ["vllm"])
    mirror = tmp_path / "mirror"
    receipt = prepare_module.prepare(install, "copy", tmp_path / "r.json", site=mirror)
    again = prepare_module.prepare(
        install, "copy", tmp_path / "r2.json", site=tmp_path / "m2"
    )
    assert receipt["patch"]["status"] == "applied"
    assert (
        "detailed_trace_annotation" in (mirror / "vllm/config/profiler.py").read_text()
    )
    assert (
        "detailed_trace_annotation"
        not in (site / "vllm/config/profiler.py").read_text()
    )
    assert (mirror / "vllm/__init__.py").is_symlink()
    assert again["patch"]["status"] == "applied"
    assert json.loads((tmp_path / "r.json").read_text())["site"] == str(
        mirror.resolve()
    )


def test_prepare_in_place_then_already_applied_then_verify(tmp_path, monkeypatch):
    site = tmp_path / "site"
    _fake_vllm(site)
    patch = tmp_path / "add_fields.patch"
    patch.write_text(
        "--- a/vllm/config/profiler.py\n+++ b/vllm/config/profiler.py\n"
        "@@ -1,2 +1,3 @@\n class ProfilerConfig:\n     profiler: str = 'torch'\n"
        "+    detailed_trace_annotation: bool = False\n"
    )
    from tracelens_patch import prepare as prepare_module
    from tracelens_patch.cli import main
    from tracelens_patch.detect import detect

    manifest = {
        "schema": 1,
        "framework": "vllm",
        "package": "vllm",
        "dists": ["vllm"],
        "entries": [{"id": "test", "match": {"any": True}, "patches": [str(patch)]}],
    }
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.setattr(frameworks, "manifest", lambda name: manifest)
    install = detect("vllm", "vllm", ["vllm"])
    first = prepare_module.prepare(install, "in-place", tmp_path / "r.json")
    second = prepare_module.prepare(install, "in-place", tmp_path / "r2.json")
    assert first["patch"]["status"] == "applied"
    assert second["patch"]["status"] == "already_applied"
    assert main(["verify", "--receipt", str(tmp_path / "r.json")]) == 0
    (site / "vllm/config/profiler.py").write_text("changed\n")
    assert main(["verify", "--receipt", str(tmp_path / "r.json")]) == 1


def test_launch_takes_the_commit_from_the_receipt_without_git(tmp_path, monkeypatch):
    site = tmp_path / "site"
    _fake_vllm(site, ("detailed_trace_annotation: bool = False",))
    receipt = tmp_path / "r.json"
    code, _ = _cli(["prepare", "--framework", "vllm", "--receipt", str(receipt)], site)
    assert code == 0
    data = json.loads(receipt.read_text())
    data["tracelens_commit"] = "c" * 40
    receipt.write_text(json.dumps(data))

    from tracelens_patch import launch as launch_module

    monkeypatch.syspath_prepend(str(site))
    monkeypatch.setattr(launch_module, "tracelens_commit", lambda: "unknown")
    out = launch_module.launch("vllm", str(receipt), None, [])
    assert out["tracelens_commit"] == "c" * 40


def test_dry_run_writes_nothing(tmp_path):
    site = tmp_path / "site"
    _fake_vllm(site)
    code, receipt = _cli(
        [
            "prepare",
            "--framework",
            "vllm",
            "--dry-run",
            "--receipt",
            str(tmp_path / "r.json"),
        ],
        site,
    )
    assert code == 0 and receipt["dry_run"] is True
    assert not (tmp_path / "r.json").exists()


def test_not_installed_exits_4(tmp_path):
    code, out = _cli(
        ["prepare", "--framework", "xdit", "--receipt", str(tmp_path / "r.json")],
        tmp_path,
    )
    assert code == 4 and "not importable" in out["error"]


def test_sglang_layer_from_source(tmp_path):
    site = tmp_path / "site"
    _write(site, "sglang/__init__.py", "")
    _write(site, "sglang/version.py", '__version__ = "0.5.21"\n')
    _write(site, "sglang/srt/server_args.py", "class ServerArgs:\n    pass\n")
    _write(
        site,
        "sglang/srt/arg_groups/fields/exec_.py",
        "class Exec:\n    enable_profile_cuda_graph: A[\n        bool, 'x'\n    ] = False\n",
    )
    _write(
        site,
        "sglang/srt/managers/io_struct.py",
        "class ProfileReq:\n    with_stack: bool = None\n    detailed_annotations: bool = False\n",
    )
    code, receipt = _cli(
        [
            "prepare",
            "--framework",
            "sglang",
            "--mode",
            "copy",
            "--site",
            str(tmp_path / "m"),
            "--receipt",
            str(tmp_path / "r.json"),
        ],
        site,
    )
    assert code == 0 and receipt["patch"]["status"] == "not_needed"
    code, out = _cli(
        [
            "launch",
            "--framework",
            "sglang",
            "--receipt",
            str(tmp_path / "r.json"),
            "--",
            "--model",
            "m",
            "--disable-cuda-graph",
        ],
        site,
    )
    layer = out["layer"]
    assert out["ready"] is True
    assert "--enable-profile-cuda-graph" not in layer["args"]
    assert layer["profile_request"] == {
        "detailed_annotations": True,
        "with_stack": True,
    }
    assert "shape_discovery" not in layer["profile_request"]
    assert layer["env"]["TRACELENS_SHAPE_DISCOVERY"] == "1"
    tool = Path(layer["env_prepend"]["PYTHONPATH"][0])
    assert tool.name == "generic_shape_profiler"
    assert (tool / "sitecustomize.py").is_file()
    assert (tool / "generic_shape_profiler.py").is_file()
