###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Test for TraceLens.Agent.Walkthroughs.utils.toy_mlp."""

import pytest

from TraceLens.util import DataLoader

toy_mlp = pytest.importorskip("TraceLens.Agent.Walkthroughs.utils.toy_mlp")


def test_profile_writes_active_steps(tmp_path, monkeypatch):
    torch = toy_mlp.torch
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    a = torch.randn(64, 64)
    out = str(tmp_path / "trace.json.gz")
    toy_mlp.profile(lambda: a @ a, out)
    events = DataLoader.load_data(out)["traceEvents"]
    assert sum(e.get("name") == "aten::mm" for e in events) == toy_mlp.ACTIVE
