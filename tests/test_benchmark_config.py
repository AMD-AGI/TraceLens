###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit tests for TraceLens.TraceUtils.utils.benchmark_config."""

import pytest
import yaml

from TraceLens.TraceUtils.utils.benchmark_config import BenchmarkConfig

# The config a user writes for Magpie: everything under ``benchmark:``.
_INPUT = {
    "benchmark": {
        "framework": "SGLang",
        "model": "org/Model-A",
        "precision": "fp8",
        "envs": {
            "tp": 8,
            "EP_SIZE": 2,
            "EXTRA_SGLANG_ARGS": "--kv-cache-dtype fp8_e4m3",
        },
        "agentx": {"enabled": True},
        "profiler": {"torch_profiler": {"num_steps": 32}},
    }
}

# The config.yaml Magpie writes next to torch_trace: flat, with agentx.resolved.
_RESOLVED = {
    "framework": "vllm",
    "model": "amd/GLM-5.2-MXFP4",
    "envs": {"TP": 8, "EP_SIZE": 8, "PP_SIZE": 2},
    "agentx": {
        "enabled": True,
        "launch_overrides": {
            "append_args": ["--spec-method", "mtp", "--kv-cache-dtype", "fp8"]
        },
        "resolved": {
            "tp": 4,
            "ep": 1,
            "pp": 1,
            "spec-decoding": "none",
            "server-launch-spec": {
                "argv": ["python3", "-m", "vllm.entrypoints.openai.api_server"]
            },
        },
    },
}


def _config(data):
    return BenchmarkConfig(yaml.safe_dump(data))


def test_input_shape():
    config = _config(_INPUT)
    assert config.framework == "sglang"
    assert config.model == config.checkpoint == "org/Model-A"
    assert config.tp == 8
    assert config.agentx and config.num_steps == 32
    assert config.launch_args == ["--kv-cache-dtype", "fp8_e4m3"]
    assert config.kv_cache_dtype == "fp8_e4m3"


def test_resolved_shape_prefers_what_was_launched():
    config = _config(_RESOLVED)
    assert config.framework == "vllm"
    assert config.model == "amd/GLM-5.2-MXFP4"
    assert config.tp == 4
    assert config.launch_args[-4:] == [
        "--spec-method",
        "mtp",
        "--kv-cache-dtype",
        "fp8",
    ]
    assert config.kv_cache_dtype == "fp8"
    # The recipe says no spec decoding, but the appended launch flags turn it on.
    assert config.speculative is True


def test_checkpoint_prefers_existing_model_path(tmp_path):
    data = {
        "benchmark": {"model": "org/Model-A", "envs": {"MODEL_PATH": str(tmp_path)}}
    }
    assert _config(data).checkpoint == str(tmp_path)
    data["benchmark"]["envs"]["MODEL_PATH"] = str(tmp_path / "absent")
    assert _config(data).checkpoint == "org/Model-A"


def test_empty_config_states_nothing():
    config = BenchmarkConfig()
    assert (
        config.model is config.framework is config.tp is config.kv_cache_dtype is None
    )
    assert config.speculative is None and config.agentx is False
    assert config.launch_args == []


def test_kv_cache_dtype_underscore_spelling():
    data = {"framework": "atom", "envs": {"EXTRA_ATOM_ARGS": "--kv_cache_dtype fp8"}}
    assert _config(data).kv_cache_dtype == "fp8"


def test_kv_cache_dtype_equals_form_and_last_wins():
    data = {
        "framework": "vllm",
        "envs": {"EXTRA_VLLM_ARGS": "--kv-cache-dtype=auto --kv-cache-dtype=fp8"},
    }
    assert _config(data).kv_cache_dtype == "fp8"


@pytest.mark.parametrize(
    "config, expected",
    [
        ("", None),
        ("args: --speculative-algorithm eagle", True),
        ("SPEC_NUM_TOKENS_OVERRIDE: '0'\nargs: --speculative-algorithm eagle", False),
        ("args: --max-num-seqs 8", False),
    ],
)
def test_speculative(config, expected):
    assert BenchmarkConfig(config).speculative is expected


def test_from_file(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(_RESOLVED))
    assert BenchmarkConfig.from_file(path).tp == 4
