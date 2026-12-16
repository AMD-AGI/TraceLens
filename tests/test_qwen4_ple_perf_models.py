###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Tests for the Qwen4 n-gram embedding gate and short-conv perf models (vLLM)."""

import pytest

from TraceLens.PerfModel.extensions.perf_model_extensions import vllm_qwen4_ple_conv
from TraceLens.PerfModel.extensions.rmsnorm_perf_model_extensions import (
    vllm_qwen4_ple_gate,
)
from TraceLens.PerfModel.torch_op_mapping import op_to_perf_model_class_map

BF16 = "c10::BFloat16"
C, H, HC = 8192, 2048, 4
K, DIL = 4, 3
S = (K - 1) * DIL


def _gate_event(t, weight_type=BF16):
    return {
        "name": "launcher_shapes::ple_gate",
        "args": {
            "Input Dims": [[t, C], [t, H], [t, C], [C], [C], [C], []],
            "Input type": [BF16] * 3 + [weight_type] * 3 + ["Scalar"],
            "Input Strides": [[C + H, 1], [C + H, 1], [C, 1], [1], [1], [1], []],
            "Concrete Inputs": [""] * 6 + ["1e-06"],
        },
    }


def _conv_event(t, mode, reqs=None, q=1, token_map=False, fused=True):
    reqs = t if mode == "decode" else reqs
    rows = 2 * t if token_map else t
    dims = [[rows, C], [rows, C], [reqs + 1, C, S + q - 1], [C, K], [reqs]]
    dims += [[rows, C] if fused else [], [], [] if mode == "decode" else [reqs + 1]]
    dims += [[reqs] if mode == "spec" else [], [] if mode == "spec" else [reqs]]
    dims += [[], [t] if token_map else []]
    return {
        "name": "launcher_shapes::ple_conv",
        "args": {
            "Input Dims": dims,
            "Input type": [BF16] * 4
            + ["int", BF16, "Scalar"]
            + [""] * 3
            + ["Scalar", ""],
            "Input Strides": [[]] * 12,
            "Concrete Inputs": [""] * 6 + [str(DIL), "", "", "", str(q), ""],
        },
    }


def test_ops_are_mapped():
    assert (
        op_to_perf_model_class_map["launcher_shapes::ple_gate"] is vllm_qwen4_ple_gate
    )
    assert (
        op_to_perf_model_class_map["launcher_shapes::ple_conv"] is vllm_qwen4_ple_conv
    )


@pytest.mark.parametrize("t", [1, 32, 946])
def test_gate_flops_and_bytes(t):
    model = vllm_qwen4_ple_gate(_gate_event(t))
    elems = t * C
    # Per group of H: x^2, mean, scale, weight multiply (4H) + add and rsqrt (5).
    norm = t * HC * (4 * H + 5)
    assert model.flops() == 3 * norm + 3 * elems + 2 * elems + elems
    # key + hidden + value + 3 weights read, gated + normed written.
    assert model.bytes() == 2 * (2 * elems + t * H + 3 * C + 2 * elems)
    assert model.get_compute_precision() == "fp32"


def test_gate_weights_use_their_own_dtype():
    t = 32
    bf16 = vllm_qwen4_ple_gate(_gate_event(t)).bytes()
    fp32 = vllm_qwen4_ple_gate(_gate_event(t, "float")).bytes()
    assert fp32 - bf16 == 3 * C * 2


def test_gate_rejects_mismatched_layout():
    event = _gate_event(32)
    event["args"]["Input Dims"][1] = [32, 3000]
    with pytest.raises(ValueError):
        vllm_qwen4_ple_gate(event)


@pytest.mark.parametrize(
    "t, mode, reqs, q",
    [
        (32, "decode", None, 1),
        (1024, "prefill", 1, 1),
        (1882, "prefill", 2, 1),
        (64, "spec", 32, 2),
    ],
)
def test_conv_flops_and_bytes(t, mode, reqs, q):
    model = vllm_qwen4_ple_conv(_conv_event(t, mode, reqs, q))
    pd = model.param_details
    r = t if mode == "decode" else reqs
    assert (pd["mode"], pd["num_reqs"], pd["state_width"]) == (mode, r, S + q - 1)
    # K multiply-adds, SiLU (14) and the two fused residual adds per output.
    assert model.flops() == t * C * (2 * K + 14 + 2)
    # x read, residual read + write, outer_residual read, weights, state read + rewrite.
    width = S + q - 1
    assert model.bytes() == 2 * (4 * t * C + C * K + 2 * r * width * C)
    assert model.get_compute_precision() == "fp32"
    assert model.get_maf_type() == "vector"


def test_conv_token_map_counts_mapped_rows_only():
    plain = vllm_qwen4_ple_conv(_conv_event(32, "decode"))
    mapped = vllm_qwen4_ple_conv(_conv_event(32, "decode", token_map=True))
    assert mapped.param_details["num_tokens"] == 32
    assert (mapped.flops(), mapped.bytes()) == (plain.flops(), plain.bytes())


def test_conv_without_outer_residual():
    t = 1024
    model = vllm_qwen4_ple_conv(_conv_event(t, "prefill", 1, fused=False))
    assert model.flops() == t * C * (2 * K + 14)
    assert model.bytes() == 2 * (2 * t * C + C * K + 2 * S * C)


def test_conv_rejects_short_argument_list():
    event = _conv_event(32, "decode")
    event["args"]["Input Dims"] = event["args"]["Input Dims"][:6]
    with pytest.raises(ValueError):
        vllm_qwen4_ple_conv(event)
