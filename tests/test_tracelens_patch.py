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

from tracelens_patch.install import (
    PATCH_ROOT,
    find_install,
    load,
    matches,
    names,
    patch_sets,
    release,
)
from tracelens_patch.patching import PatchError, Tree, parse, relative_path

REPO = Path(__file__).resolve().parents[1]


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
    ],
)
def test_version_matching(version, spec, expected):
    assert matches(version, spec) is expected


def test_release_padding():
    assert release("0.5") == release("0.5.0")
    assert release("0.10.0") > release("0.9.9")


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


@pytest.mark.parametrize("framework", names())
def test_manifest_patches_exist_and_parse(framework):
    spec = load(framework)
    assert spec["framework"] == framework
    sets = patch_sets(spec)
    assert len({s.id for s in sets}) == len(sets)
    for patch_set in sets:
        assert patch_set.files, patch_set.id
        for path in patch_set.files:
            for file_patch in parse(path.read_text()):
                relative_path(file_patch.path, spec["package"])


def _candidates(framework, version):
    sets = [s for s in patch_sets(load(framework)) if matches(version, s.match)]
    return [s.id.split("/")[1] for s in sets if not s.optional], [
        s.id.split("/")[1] for s in sets if s.optional
    ]


@pytest.mark.parametrize(
    "framework,version,main,optional",
    [
        ("sglang", "0.5.9", ["sglang_0_5_9"], []),
        ("sglang", "0.5.10", [], []),
        ("sglang", "0.5.17.post1", ["sglang_0_5_17", "sglang_0_5_17_sgldev"], []),
        (
            "sglang",
            "0.5.18",
            ["sglang_0_5_18", "sglang_0_5_18_sgldev"],
            ["sglang_0_5_18"],
        ),
        ("sglang", "0.5.21", [], ["sglang_0_5_21"]),
        ("vllm", "0.20.1", ["config_vllm_v0.20.0"], []),
        (
            "vllm",
            "0.29.1rc1.dev47+gdc36fcce9",
            ["config_vllm_v0.29.1rc1.dev47+gdc36fcce9", "config_vllm_v0.29.0"],
            [],
        ),
        ("vllm", "0.29.1rc1.dev48+gabc", ["config_vllm_v0.29.0"], []),
        ("atom", "0.1.6rc1", ["atom_0_1_6"], []),
    ],
)
def test_patch_set_names_give_their_versions(framework, version, main, optional):
    assert _candidates(framework, version) == (main, optional)


def test_every_patch_in_the_repo_is_in_a_manifest():
    referenced = set()
    for framework in names():
        for patch_set in patch_sets(load(framework)):
            referenced.update(patch_set.files)
    roots = [
        "vllm_patches",
        "sglang_roofline_patches",
        "sglang_gc_patch",
        "atom_roofline_patches",
    ]
    on_disk = {path for root in roots for path in (PATCH_ROOT / root).rglob("*.patch")}
    assert on_disk - referenced == set()


def test_sglang_after_0_5_18_needs_no_patch():
    spec = load("sglang")
    for version in ("0.5.19", "0.5.21", "0.6.0"):
        assert matches(version, {"min": spec["upstream_from"]["version"]})
        assert _candidates("sglang", version)[0] == []


def _fake_vllm(site, profiler_fields=("profiler: str = 'torch'",)):
    package = site / "vllm"
    _write(site, "vllm/__init__.py", "")
    _write(site, "vllm/_version.py", '__version__ = "0.20.0"\n')
    body = "".join(f"    {line}\n" for line in profiler_fields)
    _write(site, "vllm/config/profiler.py", f"class ProfilerConfig:\n{body}")
    return package


def _cli(args, site, cwd=None):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(site), str(REPO)]))
    proc = subprocess.run(
        [sys.executable, "-m", "tracelens_patch", *args],
        env=env,
        capture_output=True,
        text=True,
        cwd=cwd,
    )
    return proc.returncode, json.loads(proc.stdout)


def test_every_capability_option_is_well_formed():
    from tracelens_patch.capabilities import ENABLE_KEYS

    for framework in names():
        spec = load(framework)
        for name, options in spec["capabilities"].items():
            assert options, name
            for option in options:
                assert set(option) <= {"requires", "enable"}
                assert option["enable"] and set(option["enable"]) <= set(ENABLE_KEYS)
                for requirement in option.get("requires", []):
                    if "tool" in requirement:
                        assert requirement["tool"] in spec["tools"]
                    else:
                        assert requirement["files"]
                        assert ("field" in requirement) != ("contains" in requirement)


def test_apply_reports_what_an_unpatched_install_lacks(tmp_path):
    site = tmp_path / "site"
    _fake_vllm(site)
    code, receipt = _cli(
        ["apply", "--framework", "vllm", "--receipt", str(tmp_path / "r.json")], site
    )
    assert code == 0
    assert receipt["patch"]["status"] == "failed"
    assert receipt["framework"]["version"] == "0.20.0"
    assert (site / "vllm/config/profiler.py").read_text().count("\n") == 2
    assert set(receipt["available"]) == {"kernel_shapes"}
    assert "detailed_trace_annotation" in receipt["unavailable"]["detailed_annotations"]
    code, _ = _cli(
        ["apply", "--framework", "vllm", "--receipt", str(tmp_path / "r.json")]
        + ["--require-patch"],
        site,
    )
    assert code == 2


def test_detect_reports_capabilities_from_source(tmp_path):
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
    code, out = _cli(["detect", "--framework", "vllm"], site)
    assert code == 0
    assert out["available"]["detailed_annotations"] == {
        "source": "upstream",
        "profiler_config": {"detailed_trace_annotation": True},
    }
    assert set(out["unavailable"]) == {"graph_capture_trace", "with_stack"}


def test_detect_finds_tools_in_the_checkout_or_the_given_directory(tmp_path):
    site = tmp_path / "site"
    _fake_vllm(site)
    code, out = _cli(["detect", "--framework", "vllm"], site)
    tool = Path(out["available"]["kernel_shapes"]["env_prepend"]["PYTHONPATH"][0])
    assert code == 0 and tool == REPO / "TraceLens/TraceUtils/generic_shape_profiler"

    tools = tmp_path / "tools"
    (tools / "generic_shape_profiler").mkdir(parents=True)
    code, out = _cli(["detect", "--framework", "vllm", "--tools-dir", str(tools)], site)
    assert out["available"]["kernel_shapes"]["env_prepend"]["PYTHONPATH"] == [
        str(tools / "generic_shape_profiler")
    ]

    code, out = _cli(
        ["detect", "--framework", "vllm", "--tools-dir", str(tmp_path / "none")], site
    )
    assert "generic_shape_profiler" in out["unavailable"]["kernel_shapes"]


@pytest.mark.parametrize(
    "runner,source",
    [
        (None, None),
        ("vllm/v1/worker/gpu_model_runner.py", "upstream"),
        ("vllm/profiler/graph_capture.py", "upstream"),
    ],
)
def test_vllm_graph_capture_needs_code_that_captures(tmp_path, runner, source):
    site = tmp_path / "site"
    _fake_vllm(site, ("capture_torch_profiler: bool = False",))
    if runner:
        _write(site, runner, "if config.capture_torch_profiler:\n    pass\n")
    code, out = _cli(["detect", "--framework", "vllm"], site)
    assert code == 0
    if source is None:
        assert "capture_torch_profiler" in out["unavailable"]["graph_capture_trace"]
    else:
        assert out["available"]["graph_capture_trace"] == {
            "source": source,
            "profiler_config": {"capture_torch_profiler": True},
        }


def test_directory_fields_are_named_not_placed(tmp_path):
    site = tmp_path / "site"
    _fake_vllm(
        site,
        (
            "detailed_trace_annotation: bool = False",
            "capture_torch_profiler_dir: str = ''",
        ),
    )
    _write(site, "vllm/v1/worker/gpu_worker.py", "x = c.capture_torch_profiler_dir\n")
    code, out = _cli(["detect", "--framework", "vllm"], site)
    assert code == 0
    assert out["available"]["graph_capture_trace"] == {
        "source": "upstream",
        "profiler_config_dirs": {"capture_torch_profiler_dir": "capture_traces"},
    }


@pytest.mark.parametrize("framework", ["vllm", "atom"])
def test_apply_installs_the_generic_shape_profiler(tmp_path, framework):
    site = tmp_path / "site"
    if framework == "vllm":
        _fake_vllm(site, ("detailed_trace_annotation: bool = False",))
    else:
        _write(site, "atom/__init__.py", "")
        _write(site, "atom/utils/envs.py", "ATOM_PROFILER_RECORD_SHAPES = 0\n")
    code, out = _cli(
        ["apply", "--framework", framework, "--receipt", str(tmp_path / "r.json")],
        site,
    )
    assert code == 0
    tool = Path(out["tools"]["generic_shape_profiler"])
    assert (tool / "sitecustomize.py").is_file()
    assert out["available"]["kernel_shapes"] == {
        "source": "tool",
        "env": {"TRACELENS_SHAPE_DISCOVERY": "1"},
        "env_prepend": {"PYTHONPATH": [str(tool)]},
    }
    if framework == "atom":
        assert out["available"]["record_shapes"]["env"] == {
            "ATOM_PROFILER_RECORD_SHAPES": "1"
        }
        assert out["available"]["trace_markers"]["server_args"] == ["--mark-trace"]


_ADD_FIELD = (
    "--- a/vllm/config/profiler.py\n+++ b/vllm/config/profiler.py\n"
    "@@ -1,2 +1,3 @@\n class ProfilerConfig:\n     profiler: str = 'torch'\n"
    "+    detailed_trace_annotation: bool = False\n"
)


def _test_manifest(tmp_path, **extra):
    patches = tmp_path / "patches"
    patches.mkdir(exist_ok=True)
    (patches / "add_fields_v0.20.0.patch").write_text(_ADD_FIELD)
    folder = {"dir": str(patches), "covers": "minor"}
    return dict(load("vllm"), patch_sets=[folder], **extra)


def _patched_vllm(tmp_path, monkeypatch, **extra):
    from tracelens_patch import apply as apply_module

    spec = _test_manifest(tmp_path, **extra)
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    monkeypatch.setattr(apply_module, "load", lambda name: spec)
    return apply_module, find_install(spec)


def test_apply_copy_mode_patches_a_mirror(tmp_path, monkeypatch):
    site = tmp_path / "site"
    _fake_vllm(site)
    apply_module, install = _patched_vllm(tmp_path, monkeypatch)
    mirror = tmp_path / "mirror"
    receipt = apply_module.apply(install, "copy", tmp_path / "r.json", site=mirror)
    again = apply_module.apply(
        install, "copy", tmp_path / "r2.json", site=tmp_path / "m2"
    )
    assert receipt["patch"]["status"] == "applied"
    assert receipt["available"]["detailed_annotations"]["source"] == "patch"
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


def test_apply_in_place_then_already_applied_then_verify(tmp_path, monkeypatch):
    site = tmp_path / "site"
    _fake_vllm(site)
    from tracelens_patch.__main__ import main

    apply_module, install = _patched_vllm(tmp_path, monkeypatch)
    first = apply_module.apply(install, "in-place", tmp_path / "r.json")
    second = apply_module.apply(install, "in-place", tmp_path / "r2.json")
    assert first["patch"]["status"] == "applied"
    assert second["patch"]["status"] == "already_applied"
    assert second["available"]["detailed_annotations"]["source"] == "patch"
    detected = apply_module.inspect(install, {})
    assert detected["patch"]["status"] == "already_applied"
    assert second["patch"]["touched_files"] == {}
    for receipt in ("r.json", "r2.json"):
        assert main(["verify", "--receipt", str(tmp_path / receipt)]) == 0
    (site / "vllm/config/profiler.py").write_text("changed\n")
    for receipt in ("r.json", "r2.json"):
        assert main(["verify", "--receipt", str(tmp_path / receipt)]) == 1


_RECEIPT = {"kind": "tracelens_patch.receipt", "schema": 1}


@pytest.mark.parametrize(
    "receipt",
    [
        {},
        dict(_RECEIPT, schema=2, patch={}),
        {"kind": "tracelens_patch.detect", "schema": 1, "patch": {}},
        _RECEIPT,
        dict(_RECEIPT, patch={"touched_files": ["a.py"]}),
        dict(_RECEIPT, patch={"patched_files": {"a.py": 1}}),
    ],
)
def test_verify_rejects_what_is_not_a_receipt(tmp_path, receipt):
    path = tmp_path / "r.json"
    path.write_text(json.dumps(receipt))
    code, out = _cli(["verify", "--receipt", str(path)], tmp_path)
    assert code == 4 and "not a valid receipt" in out["error"]


@pytest.mark.parametrize(
    "patch",
    [
        {"status": "unavailable", "reasons": ["not supported"]},
        {"status": "not_needed", "touched_files": {}},
    ],
)
def test_verify_accepts_a_receipt_with_no_patched_files(tmp_path, patch):
    path = tmp_path / "r.json"
    path.write_text(json.dumps(dict(_RECEIPT, patch=patch)))
    code, out = _cli(["verify", "--receipt", str(path)], tmp_path)
    assert code == 0 and out["ok"] is True


def test_dry_run_writes_nothing_but_reports_the_patched_capabilities(
    tmp_path, monkeypatch
):
    site = tmp_path / "site"
    _fake_vllm(site)
    apply_module, install = _patched_vllm(tmp_path, monkeypatch)
    receipt = apply_module.apply(install, "in-place", tmp_path / "r.json", dry_run=True)
    assert receipt["dry_run"] is True
    assert not (tmp_path / "r.json").exists()
    assert (
        "detailed_trace_annotation"
        not in (site / "vllm/config/profiler.py").read_text()
    )
    assert "detailed_annotations" in receipt["available"]


def test_not_installed_exits_4(tmp_path):
    code, out = _cli(
        ["apply", "--framework", "atom", "--receipt", str(tmp_path / "r.json")],
        tmp_path,
    )
    assert code == 4 and "not importable" in out["error"]


def test_unsupported_framework_runs_unpatched(tmp_path):
    receipt = tmp_path / "r.json"
    code, out = _cli(
        ["apply", "--framework", "xdit", "--receipt", str(receipt)], tmp_path
    )
    assert code == 0
    assert out["patch"]["status"] == "unavailable"
    assert out["available"] == {} and out["unavailable"] == {}
    assert json.loads(receipt.read_text()) == out
    code, out = _cli(["detect", "--framework", "xdit"], tmp_path)
    assert code == 0 and out["kind"] == "tracelens_patch.detect"


def test_copy_mode_never_writes_through_a_symlinked_directory(tmp_path, monkeypatch):
    site = tmp_path / "site"
    _fake_vllm(site)
    shared = tmp_path / "shared_config"
    (site / "vllm/config").rename(shared)
    (site / "vllm/config").symlink_to(shared, target_is_directory=True)
    apply_module, install = _patched_vllm(tmp_path, monkeypatch)
    mirror = tmp_path / "mirror"

    receipt = apply_module.apply(install, "copy", tmp_path / "r.json", site=mirror)

    assert receipt["patch"]["status"] == "applied"
    assert "detailed_trace_annotation" not in (shared / "profiler.py").read_text()
    assert not (mirror / "vllm/config").is_symlink()
    assert (
        "detailed_trace_annotation" in (mirror / "vllm/config/profiler.py").read_text()
    )


@pytest.mark.parametrize("where", ["install_parent", "inside_package"])
def test_copy_mode_rejects_a_site_that_overlaps_the_install(
    tmp_path, monkeypatch, where
):
    site = tmp_path / "site"
    _fake_vllm(site)
    apply_module, install = _patched_vllm(tmp_path, monkeypatch)
    mirror = site if where == "install_parent" else site / "vllm" / "m"
    with pytest.raises(ValueError, match="overlaps"):
        apply_module.apply(install, "copy", tmp_path / "r.json", site=mirror)
    assert (site / "vllm/config/profiler.py").is_file()
    assert (site / "vllm/__init__.py").is_file()


def test_copy_mode_records_absolute_paths_for_a_relative_site(tmp_path, monkeypatch):
    _fake_vllm(tmp_path / "site")
    apply_module, install = _patched_vllm(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    receipt = apply_module.apply(install, "copy", tmp_path / "r.json", site=Path("m"))
    expected = str(tmp_path.resolve() / "m/vllm/config/profiler.py")
    assert list(receipt["patch"]["touched_files"]) == [expected]
    assert list(receipt["patch"]["patched_files"]) == [expected]


def test_a_failure_after_patching_is_reported_as_partial(tmp_path, monkeypatch):
    site = tmp_path / "site"
    _fake_vllm(site)
    apply_module, install = _patched_vllm(tmp_path, monkeypatch)
    from tracelens_patch import __main__ as cli

    def fail(path, value):
        raise PermissionError("receipt is read-only")

    monkeypatch.setattr(apply_module, "write_json", fail)
    monkeypatch.setattr(cli, "find_install", lambda *args: install)
    code = cli.main(
        ["apply", "--framework", "vllm", "--receipt", str(tmp_path / "r.json")]
    )
    assert code == 5
    assert "detailed_trace_annotation" in (site / "vllm/config/profiler.py").read_text()


def _fake_sglang(site, environ=""):
    _write(site, "sglang/__init__.py", "")
    _write(site, "sglang/version.py", '__version__ = "0.5.21"\n')
    _write(site, "sglang/srt/server_args.py", "class ServerArgs:\n    pass\n")
    _write(site, "sglang/srt/environ.py", environ)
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


def test_sglang_capabilities_from_source(tmp_path):
    site = tmp_path / "site"
    _fake_sglang(site)
    code, receipt = _cli(
        [
            "apply",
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
    available = receipt["available"]
    assert code == 0 and receipt["patch"]["status"] == "not_needed"
    assert receipt["unavailable"] == {}
    assert available["detailed_annotations"]["profile_request"] == {
        "detailed_annotations": True
    }
    assert available["graph_capture_trace"] == {
        "source": "upstream",
        "server_args": ["--enable-profile-cuda-graph"],
    }
    assert available["with_stack"]["profile_request"] == {"with_stack": True}
    assert "profile_request" not in available["record_shapes"]
    tool = Path(available["kernel_shapes"]["env_prepend"]["PYTHONPATH"][0])
    assert tool.name == "generic_shape_profiler"
    assert (tool / "generic_shape_profiler.py").is_file()


def test_sglang_batch_capture_env_needs_the_source_to_read_it(tmp_path):
    site = tmp_path / "site"
    _fake_sglang(site, environ="SGLANG_GRAPH_BATCH_CAPTURE = EnvBool(False)\n")
    code, out = _cli(["detect", "--framework", "sglang"], site)
    assert code == 0
    assert out["available"]["graph_capture_trace"]["env"] == {
        "SGLANG_GRAPH_BATCH_CAPTURE": "True"
    }


def test_a_tool_that_fails_to_install_only_loses_its_capability(tmp_path, monkeypatch):
    site = tmp_path / "site"
    _fake_vllm(site)
    apply_module, install = _patched_vllm(tmp_path, monkeypatch)
    monkeypatch.setitem(
        apply_module.TOOL_SOURCES, "generic_shape_profiler", tmp_path / "missing"
    )

    receipt = apply_module.apply(install, "in-place", tmp_path / "r.json")

    assert receipt["patch"]["status"] == "applied"
    assert receipt["tools"] == {}
    assert "generic_shape_profiler" in receipt["tool_failures"]
    assert receipt["unavailable"]["kernel_shapes"].startswith(
        "generic_shape_profiler failed to install"
    )
    assert receipt["available"]["detailed_annotations"]["source"] == "patch"
    assert receipt["summary"].endswith("generic_shape_profiler failed to install")
    assert not (tmp_path / "tools/generic_shape_profiler").exists()
    assert json.loads((tmp_path / "r.json").read_text()) == receipt


def test_optional_sets_apply_when_no_main_patch_is_needed(tmp_path, monkeypatch):
    site = tmp_path / "site"
    _fake_vllm(site)
    apply_module, install = _patched_vllm(
        tmp_path,
        monkeypatch,
        upstream_from={"version": "0.20.0", "note": "upstream"},
    )
    spec = apply_module.load("vllm")
    spec["patch_sets"][0]["optional"] = True

    receipt = apply_module.apply(install, "in-place", tmp_path / "r.json")

    assert receipt["patch"]["status"] == "not_needed"
    assert [o["status"] for o in receipt["patch"]["optional"]] == ["applied"]
    assert receipt["summary"].endswith("(+ patches/add_fields_v0.20.0)")
    assert "detailed_trace_annotation" in (site / "vllm/config/profiler.py").read_text()
    detected = apply_module.inspect(install, {})
    assert detected["available"]["detailed_annotations"]["source"] == "patch"


def test_variants_are_tried_after_the_plain_set(tmp_path):
    for name in ("pkg_1_2_3_dev", "pkg_1_2_3", "pkg_1_2_3rc1"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "x.patch").write_text(_ADD_FIELD)
    sets = patch_sets({"patch_sets": [{"dir": str(tmp_path), "covers": "patch"}]})
    assert [(s.id.split("/")[1], s.match) for s in sets] == [
        ("pkg_1_2_3rc1", {"exact": "1.2.3rc1"}),
        ("pkg_1_2_3", {"min": "1.2.3", "below": "1.2.4"}),
        ("pkg_1_2_3_dev", {"min": "1.2.3", "below": "1.2.4"}),
    ]
    assert [s.variant for s in sets] == [False, False, True]
