###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit tests for TraceLens.PerfModel.trace_constants."""

import json

from TraceLens.PerfModel.extensions import attention_perf_model_extensions as aext
from TraceLens.PerfModel.trace_constants import (
    HeadDim,
    IndexTopK,
    KvLoraRank,
    SlidingWindow,
    TraceConstant,
    TraceConstants,
)
from TraceLens.TreePerf import tree_perf

# A multimodal wrapper: the text model's keys sit under ``text_config``.
_DSV4_CONFIG = {
    "architectures": ["DeepseekV4ForCausalLM"],
    "model_type": "deepseek_v4",
    "text_config": {
        "hidden_size": 5120,
        "num_attention_heads": 64,
        "head_dim": 512,
        "qk_rope_head_dim": 64,
        "sliding_window": 128,
        "index_topk": 512,
    },
    "vision_config": {"num_attention_heads": 16, "head_dim": 64},
}


def test_every_constant_names_a_config_key():
    constants = TraceConstant.__subclasses__()
    assert all(c.CONFIG_KEY for c in constants)
    assert len({c.CONFIG_KEY for c in constants}) == len(constants)


def test_get_reads_declared_keys():
    constants = TraceConstants(
        {"head_dim": 512, "index_topk": "1024", "sliding_window": None}, "cfg"
    )
    assert constants.get(HeadDim) == 512
    assert constants.get(IndexTopK) == 1024
    assert constants.get(SlidingWindow) is None
    assert constants.get(KvLoraRank) is None
    assert TraceConstants().get(HeadDim) is None
    assert constants.source == "cfg"
    assert constants.as_dict() == {"HeadDim": 512, "IndexTopK": 1024}


def test_get_ignores_values_that_are_not_integers():
    constants = TraceConstants(
        {"sliding_window": False, "index_topk": [512, 1024], "head_dim": {"q": 128}}
    )
    assert constants.get(SlidingWindow) is None
    assert constants.get(IndexTopK) is None
    assert constants.get(HeadDim) is None
    assert constants.as_dict() == {}


def test_new_constant_needs_only_its_class():
    class Vocab(TraceConstant):
        CONFIG_KEY = "vocab_size"

    constants = TraceConstants({"vocab_size": 129280})
    assert constants.get(Vocab) == 129280
    assert constants.as_dict()["Vocab"] == 129280


def test_from_model_reads_text_config_of_local_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_DSV4_CONFIG))
    for model in (tmp_path, tmp_path / "config.json"):
        constants = TraceConstants.from_model(str(model))
        assert constants.as_dict() == {
            "HeadDim": 512,
            "QkRopeHeadDim": 64,
            "NumAttentionHeads": 64,
            "SlidingWindow": 128,
            "IndexTopK": 512,
        }
        assert constants.source.endswith("config.json")


def test_init_kwargs_pass_constants_only_to_declaring_models():
    constants = TraceConstants({"head_dim": 512})

    class Plain:
        def __init__(self, event, arch=None, **kwargs):
            pass

    kwargs = tree_perf._perf_model_init_kwargs(
        Plain, {}, None, trace_constants=constants
    )
    assert "trace_constants" not in kwargs
    kwargs = tree_perf._perf_model_init_kwargs(
        aext.fused_k_norm_rope_q_flashmla, {}, None, trace_constants=constants
    )
    assert kwargs["trace_constants"] is constants


def test_analyzer_builds_models_with_its_constants():
    constants = TraceConstants({"head_dim": 512, "qk_rope_head_dim": 64})
    analyzer = tree_perf.TreePerfAnalyzer.__new__(tree_perf.TreePerfAnalyzer)
    analyzer.arch = None
    analyzer.inductor_cache_dir = None
    analyzer.trace_constants = constants
    event = {"name": "fused_k_norm_rope_q_flashmla", "args": {"num_tokens": 4}}
    model = analyzer._build_perf_model(event, aext.fused_k_norm_rope_q_flashmla)
    assert model.trace_constants is constants
    assert model.param_details["d_h"] == 512
    assert model.flops() == 4 * (2 * 512 + 6 * 64)
