###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit tests for TraceLens.ModelUtils.config_resolve.TraceConstants."""

import argparse
import json

import pytest

from TraceLens.PerfModel.extensions import attention_perf_model_extensions as aext
from TraceLens.ModelUtils.config_resolve import TraceConstants, model_constant_arg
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


def test_every_perf_model_constant_is_a_config_key():
    declared = {
        key
        for cls in vars(aext).values()
        if isinstance(cls, type)
        for key in getattr(cls, "TRACE_CONSTANTS", ())
    }
    assert declared
    assert declared <= set(TraceConstants.all().values())


def test_get_reads_declared_keys():
    constants = TraceConstants(
        {"head_dim": 512, "index_topk": "1024", "sliding_window": None}, "cfg"
    )
    assert constants.get(TraceConstants.HEAD_DIM) == 512
    assert constants.get(TraceConstants.INDEX_TOPK) == 1024
    assert constants.get(TraceConstants.SLIDING_WINDOW) is None
    assert constants.get(TraceConstants.KV_LORA_RANK) is None
    assert TraceConstants().get(TraceConstants.HEAD_DIM) is None
    assert constants.source == "cfg"
    assert constants.as_dict() == {"head_dim": 512, "index_topk": 1024}


def test_get_ignores_values_that_are_not_integers_or_booleans():
    constants = TraceConstants({"index_topk": [512, 1024], "head_dim": {"q": 128}})
    assert constants.get(TraceConstants.INDEX_TOPK) is None
    assert constants.get(TraceConstants.HEAD_DIM) is None
    assert constants.as_dict() == {}


def test_get_keeps_a_fraction_and_reads_a_whole_float_as_an_int():
    constants = TraceConstants({"rms_norm_eps": 1e-6, "hidden_size": 4096.0})
    # A norm epsilon stays a float; a dimension saved as 4096.0 is an int.
    assert constants.get(TraceConstants.RMS_NORM_EPS) == 1e-6
    assert constants.get(TraceConstants.HIDDEN_SIZE) == 4096
    assert isinstance(constants.get(TraceConstants.HIDDEN_SIZE), int)


def test_get_returns_flags_as_booleans():
    constants = TraceConstants(
        {
            "qk_norm": True,
            "attention_bias": False,
            "mlp_bias": "true",
            "layer_types": ["sliding_attention", "full_attention"],
        }
    )
    assert constants.get(TraceConstants.QK_NORM) is True
    assert constants.get(TraceConstants.ATTENTION_BIAS) is False
    # Only a JSON boolean is a flag; a string or a list states nothing.
    assert constants.get(TraceConstants.MLP_BIAS) is None
    assert constants.get(TraceConstants.LAYER_TYPES) is None
    assert constants.as_dict() == {"qk_norm": True, "attention_bias": False}


def test_all_lists_every_constant_and_read_returns_raw_values():
    constants = TraceConstants.all()
    assert constants["HEAD_DIM"] == "head_dim"
    assert constants["SLIDING_WINDOW"] == ("sliding_window", "sliding_window_size")
    assert "from_model" not in constants
    layers = ["sliding_attention", "full_attention"]
    config = TraceConstants({"layer_types": layers, "use_qk_norm": True})
    assert config.read(TraceConstants.LAYER_TYPES) == layers
    assert config.read(TraceConstants.QK_NORM) is True
    assert config.read(TraceConstants.HEAD_DIM) is None


def test_get_takes_the_first_key_the_config_states():
    assert TraceConstants.keys(TraceConstants.SLIDING_WINDOW) == (
        "sliding_window",
        "sliding_window_size",
    )
    assert TraceConstants.keys(TraceConstants.HEAD_DIM) == ("head_dim",)
    # The preferred key wins when both are stated ...
    both = TraceConstants({"sliding_window": 128, "sliding_window_size": 4096})
    assert both.get(TraceConstants.SLIDING_WINDOW) == 128
    # ... the alternate stands in when the preferred one is absent or null ...
    alternate = TraceConstants({"sliding_window": None, "sliding_window_size": 4096})
    assert alternate.get(TraceConstants.SLIDING_WINDOW) == 4096
    assert alternate.as_dict() == {"sliding_window": 4096}
    # ... and the same order holds for flags.
    flag = TraceConstants({"use_qk_norm": True})
    assert flag.get(TraceConstants.QK_NORM) is True


def test_from_model_reads_text_config_of_local_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_DSV4_CONFIG))
    for model in (tmp_path, tmp_path / "config.json"):
        constants = TraceConstants.from_model(str(model))
        assert constants.as_dict() == {
            "hidden_size": 5120,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "num_attention_heads": 64,
            "sliding_window": 128,
            "index_topk": 512,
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


def test_model_constant_overrides_win_over_the_config(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_DSV4_CONFIG))
    constants = TraceConstants.from_model(
        str(tmp_path), overrides=["qk_rope_head_dim=32", "is_causal=true"]
    )
    assert constants.get(TraceConstants.QK_ROPE_HEAD_DIM) == 32
    assert constants.get(TraceConstants.IS_CAUSAL) is True
    # Constants the overrides do not name still come from the config.
    assert constants.get(TraceConstants.HEAD_DIM) == 512
    assert constants.source.endswith("config.json with --model-constant")


def test_model_constant_override_replaces_the_constant_under_any_of_its_keys():
    # The config states the window as ``sliding_window``; an override named by
    # the other key still replaces it rather than losing to the preferred key.
    constants = TraceConstants(
        {"sliding_window": 128},
        overrides=TraceConstants.parse_overrides(["sliding_window_size=256"]),
    )
    assert constants.get(TraceConstants.SLIDING_WINDOW) == 256
    assert constants.as_dict()["sliding_window"] == 256


def test_model_constants_without_a_model():
    constants = TraceConstants.from_model(None, overrides={"index_topk": 1024})
    assert constants.as_dict() == {"index_topk": 1024}
    assert constants.source == "--model-constant"
    assert TraceConstants.from_model(None).source == ""


def test_parse_overrides_reads_values_as_json():
    parsed = TraceConstants.parse_overrides(
        [
            "head_dim=128",
            "attention_bias=false",
            "torch_dtype=bfloat16",
            "index_topk=null",
        ]
    )
    assert parsed == {
        TraceConstants.HEAD_DIM: 128,
        TraceConstants.ATTENTION_BIAS: False,
        TraceConstants.TORCH_DTYPE: "bfloat16",
        TraceConstants.INDEX_TOPK: None,
    }
    # ``null`` unsets the constant even when the config states it.
    constants = TraceConstants({"index_topk": 512}, overrides=parsed)
    assert constants.get(TraceConstants.INDEX_TOPK) is None


def test_parse_overrides_rejects_unknown_keys_and_malformed_items():
    for bad in (["head_dims=128"], ["head_dim"], ["=128"], "head_dim=128"):
        try:
            TraceConstants.parse_overrides(bad)
        except ValueError as error:
            if bad == ["head_dims=128"]:
                assert "unknown model constant 'head_dims'" in str(error)
                assert "head_dim" in str(error)
        else:
            raise AssertionError(f"{bad!r} was accepted")


def test_a_repeated_override_takes_the_last_value():
    parsed = TraceConstants.parse_overrides(["head_dim=64", "head_dim=128"])
    assert parsed == {TraceConstants.HEAD_DIM: 128}


def test_missing_constants_honor_overrides():
    from types import SimpleNamespace

    tree = SimpleNamespace(
        events=[{"name": "sgl_kernel::deepseek_v4_topk_transform_512"}]
    )
    assert tree_perf.missing_trace_constants(tree, TraceConstants()) == {
        "sgl_kernel::deepseek_v4_topk_transform_512": ["index_topk"]
    }
    supplied = TraceConstants.from_model(None, overrides=["index_topk=512"])
    assert tree_perf.missing_trace_constants(tree, supplied) == {}


def test_parse_overrides_rejects_inputs_that_are_not_a_mapping_or_strings():
    for bad in (64, "head_dim=64", [64], {"head_dim"}):
        try:
            TraceConstants.parse_overrides(bad)
        except ValueError as error:
            assert "must be a mapping" in str(error)
        else:
            raise AssertionError(f"{bad!r} was accepted")
    assert TraceConstants.parse_overrides(("head_dim=64",)) == {"head_dim": 64}


def test_model_constant_arg_accepts_a_known_key_and_rejects_others_as_usage_errors():
    assert model_constant_arg("sliding_window_size=128") == "sliding_window_size=128"
    with pytest.raises(argparse.ArgumentTypeError, match="head_dims"):
        model_constant_arg("head_dims=64")
    with pytest.raises(argparse.ArgumentTypeError):
        model_constant_arg("head_dim")
