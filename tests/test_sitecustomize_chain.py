###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The shape tools' ``sitecustomize`` shims leave other tools' start-up hooks working."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

_UTILS = Path(__file__).parent.parent / "TraceLens" / "TraceUtils"
_TOOLS = ["generic_shape_profiler", "kernel_shape_tool"]
_PROBE = "import os, sitecustomize; print(os.environ.get('OTHER_HOOK_RAN'))"
_OTHER_HOOK = "import os\nos.environ['OTHER_HOOK_RAN'] = '1'\n"


def _run(tmp_path, *first, hook=_OTHER_HOOK):
    other = tmp_path / "other"
    other.mkdir()
    (other / "sitecustomize.py").write_text(hook)
    entries = [str(_UTILS / tool) for tool in first] + [str(other)]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(entries))
    env.pop("TRACELENS_SHAPE_DISCOVERY", None)
    return subprocess.run(
        [sys.executable, "-c", _PROBE],
        env=env,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("tool", _TOOLS)
def test_the_next_sitecustomize_still_runs(tmp_path, tool):
    proc = _run(tmp_path, tool)
    assert proc.returncode == 0
    assert proc.stdout.strip() == "1"
    assert proc.stderr == ""


def test_both_tools_and_another_hook_all_run(tmp_path):
    assert _run(tmp_path, *_TOOLS).stdout.strip() == "1"


@pytest.mark.parametrize("tool", _TOOLS)
@pytest.mark.parametrize("hook", ["import missing_module_for_test\n", "def broken(:\n"])
def test_a_next_hook_that_cannot_load_is_reported(tmp_path, tool, hook):
    proc = _run(tmp_path, tool, hook=hook)
    assert proc.returncode == 0
    assert proc.stdout.strip() == "None"
    assert "Error in sitecustomize" in proc.stderr
