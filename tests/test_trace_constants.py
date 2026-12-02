###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit tests for TraceLens.PerfModel.trace_constants."""

import json

import yaml

from TraceLens.PerfModel.extensions import attention_perf_model_extensions as aext
from TraceLens.PerfModel.trace_constants import (
    HeadDim,
    IndexTopK,
    KVCacheDtype,
    KvLoraRank,
    ModelConstant,
    RuntimeConstant,
    SlidingWindow,
    TensorParallel,
    TraceConstants,
)
from TraceLens.TraceUtils.utils.benchmark_config import BenchmarkConfig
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


def test_every_constant_names_its_source():
    for base in (ModelConstant, RuntimeConstant):
        labels = [c.label() for c in base.__subclasses__()]
        assert all(labels) and len(set(labels)) == len(labels)
    run = BenchmarkConfig()
    for constant in RuntimeConstant.__subclasses__():
        assert hasattr(run, constant.RUN_FIELD)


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


def test_new_constant_needs_only_its_class():
    class Vocab(ModelConstant):
        CONFIG_KEY = "vocab_size"

    constants = TraceConstants({"vocab_size": 129280})
    assert constants.get(Vocab) == 129280
    assert constants.as_dict()["Vocab"] == 129280


def test_runtime_constants_come_from_the_benchmark_config():
    run = BenchmarkConfig(
        yaml.safe_dump(
            {
                "framework": "vllm",
                "envs": {"TP": 8, "EP_SIZE": 2},
                "agentx": {
                    "launch_overrides": {"append_args": ["--kv-cache-dtype", "fp8"]}
                },
            }
        )
    )
    constants = TraceConstants({"head_dim": 512}, "cfg", run, "config.yaml")
    assert constants.get(TensorParallel) == 8
    assert constants.get(KVCacheDtype) == "fp8"
    assert constants.get(HeadDim) == 512
    assert TraceConstants().get(TensorParallel) is None


def test_load_from_benchmark_config_uses_the_model_it_names(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_DSV4_CONFIG))
    bench = tmp_path / "bench.yaml"
    bench.write_text(
        yaml.safe_dump(
            {
                "benchmark": {
                    "model": "org/absent",
                    "envs": {"TP": 4, "MODEL_PATH": str(tmp_path)},
                }
            }
        )
    )
    constants = TraceConstants.load(benchmark_config=str(bench))
    assert constants.get(TensorParallel) == 4
    assert constants.get(HeadDim) == 512
    assert constants.run_source == str(bench)
    # --model overrides the checkpoint the benchmark config names.
    other = tmp_path / "other"
    other.mkdir()
    (other / "config.json").write_text(json.dumps({"head_dim": 128}))
    constants = TraceConstants.load(model=str(other), benchmark_config=str(bench))
    assert (constants.get(HeadDim), constants.get(TensorParallel)) == (128, 4)
    assert TraceConstants.load().as_dict() == {}


def test_load_model_reads_text_config_of_local_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_DSV4_CONFIG))
    for model in (tmp_path, tmp_path / "config.json"):
        constants = TraceConstants.load(model=str(model))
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
