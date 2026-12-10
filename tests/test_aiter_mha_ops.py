###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from TraceLens.PerfModel.perf_model import (
    aiter__mha_fwd,
    aiter__fmha_v3_fwd,
    aiter__fmha_v4_fwd,
    aiter__mha_bwd,
)
from TraceLens.PerfModel.torch_op_mapping import (
    categorize_torch_op,
    op_to_perf_model_class_map,
)

# ---------------------------------------------------------------------------
# Mapping and categorization
# ---------------------------------------------------------------------------


def test_aiter_mha_ops_are_mapped():
    assert op_to_perf_model_class_map["aiter::mha_fwd"] is aiter__mha_fwd
    assert op_to_perf_model_class_map["aiter::fmha_v3_fwd"] is aiter__fmha_v3_fwd
    assert op_to_perf_model_class_map["aiter::mha_bwd"] is aiter__mha_bwd
    assert op_to_perf_model_class_map["aiter::_fmha_v4_fwd"] is aiter__fmha_v4_fwd


def test_aiter_fmha_v4_fwd_categorizes_as_sdpa_fwd():
    row = {"name": "aiter::_fmha_v4_fwd", "kernel_details": []}
    assert categorize_torch_op(row) == "SDPA_fwd"


def test_aiter_mha_fwd_categorizes_as_sdpa_fwd():
    row = {"name": "aiter::mha_fwd", "kernel_details": []}
    assert categorize_torch_op(row) == "SDPA_fwd"


def test_aiter_fmha_v3_fwd_categorizes_as_sdpa_fwd():
    row = {"name": "aiter::fmha_v3_fwd", "kernel_details": []}
    assert categorize_torch_op(row) == "SDPA_fwd"


def test_aiter_mha_bwd_categorizes_as_sdpa_bwd():
    row = {"name": "aiter::mha_bwd", "kernel_details": []}
    assert categorize_torch_op(row) == "SDPA_bwd"


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

# q/k/v shape: (B=2, N=512, H=16, d_h=64) in bnhd order; bhnd_idx=(0,2,1,3) extracts B,H,N,d_h
_Q_SHAPE = [2, 512, 16, 64]
_K_SHAPE = [2, 512, 16, 64]
_V_SHAPE = [2, 512, 16, 64]

# mha_fwd / fmha_v3_fwd: q[0], k[1], v[2]; dropout_p[3]; softmax_scale[4]; is_causal[5]
_FWD_CONCRETE = ["", "", "", "0.0", "0.125", "True", "-1", "-1", "0", "True", "False"]

# mha_bwd: dout[0], q[1], k[2], v[3], out[4], lse[5]; dropout_p[6]; scale[7]; is_causal[8]
_BWD_CONCRETE = ["", "", "", "", "", "", "0.0", "0.125", "True", "-1", "-1", "False"]


def _fwd_event(name, concrete=None):
    return {
        "name": name,
        "args": {
            "Input Dims": [_Q_SHAPE, _K_SHAPE, _V_SHAPE],
            "Concrete Inputs": concrete or _FWD_CONCRETE,
        },
    }


def _bwd_event():
    return {
        "name": "aiter::mha_bwd",
        "args": {
            "Input Dims": [_Q_SHAPE, _Q_SHAPE, _K_SHAPE, _V_SHAPE],
            "Concrete Inputs": _BWD_CONCRETE,
        },
    }


# ---------------------------------------------------------------------------
# aiter_mha_fwd
# ---------------------------------------------------------------------------


def test_aiter_mha_fwd_flops():
    model = aiter__mha_fwd(_fwd_event("aiter::mha_fwd"))
    # causal=True: 2 * B * H_Q * N_Q * N_KV/2 * (d_h_qk + d_h_v) = SDPA.flops_func causal
    assert model.flops() > 0


def test_aiter_mha_fwd_causal_flag():
    model = aiter__mha_fwd(_fwd_event("aiter::mha_fwd"))
    assert model.param_details["causal"] is True


def test_aiter_mha_fwd_non_causal():
    concrete = list(_FWD_CONCRETE)
    concrete[5] = "False"
    model = aiter__mha_fwd(_fwd_event("aiter::mha_fwd", concrete))
    assert model.param_details["causal"] is False
    causal_model = aiter__mha_fwd(_fwd_event("aiter::mha_fwd"))
    # non-causal attends to full KV → higher flops than causal
    assert model.flops() > causal_model.flops()


# ---------------------------------------------------------------------------
# aiter_fmha_v3_fwd
# ---------------------------------------------------------------------------


def test_aiter_fmha_v3_fwd_flops_match_mha_fwd():
    # Same argument layout as mha_fwd — flops must be identical for same shapes
    mha = aiter__mha_fwd(_fwd_event("aiter::mha_fwd"))
    v3 = aiter__fmha_v3_fwd(_fwd_event("aiter::fmha_v3_fwd"))
    assert mha.flops() == v3.flops()
    assert mha.bytes() == v3.bytes()


# ---------------------------------------------------------------------------
# aiter__mha_bwd
# ---------------------------------------------------------------------------


def test_aiter_mha_bwd_flops():
    model = aiter__mha_bwd(_bwd_event())
    assert model.flops() > 0


def test_aiter_mha_bwd_flops_greater_than_fwd():
    fwd = aiter__mha_fwd(_fwd_event("aiter::mha_fwd"))
    bwd = aiter__mha_bwd(_bwd_event())
    # Backward FLOPs > forward FLOPs (flash bwd is ~2.5x fwd for causal)
    assert bwd.flops() > fwd.flops()


# ---------------------------------------------------------------------------
# aiter__fmha_v4_fwd
# ---------------------------------------------------------------------------

# q, k, v, q/k/v_descale, out[6]; q/k/v_format[7:10] (aiter AttentionFormat:
# 2 BF16, 3 FP8 E4M3, 9 FP4 E2M1); v_pack; q/k/v_scale_mode; softmax_scale[14].
# Newer releases add seqlens_k[15], lse[16], causal_block[17], kv_splits[18].
_V4_B, _V4_N, _V4_H, _V4_D = 1, 4352, 3, 128
_V4_SHAPE = [_V4_B, _V4_N, _V4_H, _V4_D]
_V4_ELEMS = _V4_B * _V4_N * _V4_H * _V4_D


def _v4_event(
    formats=(2, 2, 2),
    causal_block=None,
    qkv_shape=None,
    qkv_type=None,
    descale=None,
    out=(_V4_SHAPE, "c10::BFloat16"),
    lse=([], ""),
    kv_splits=None,
):
    # Without a scale mode, aiter passes q, k and v in the descale slots.
    qkv = (qkv_shape or _V4_SHAPE, qkv_type or "c10::BFloat16")
    descale, mode = (descale, 5) if descale else (qkv, 0)
    concrete = [""] * 7 + [str(f) for f in formats] + ["0"] + [str(mode)] * 3
    concrete += ["0.0884"]
    dims = [qkv[0]] * 3 + [descale[0]] * 3 + [out[0]] + [[]] * 8
    types = [qkv[1]] * 3 + [descale[1]] * 3 + [out[1]] + ["Scalar"] * 8
    if causal_block is not None or kv_splits is not None:
        concrete += ["", "", str(causal_block or 0), str(kv_splits or 1)]
        dims += [[], lse[0], [], []]
        types += ["", lse[1], "Scalar", "Scalar"]
    return {
        "name": "aiter::_fmha_v4_fwd",
        "args": {
            "Input Dims": dims,
            "Input type": types,
            "Concrete Inputs": concrete,
        },
    }


def test_aiter_fmha_v4_fwd_bf16():
    model = aiter__fmha_v4_fwd(_v4_event())
    assert model.param_details["causal"] is False
    assert model.flops() == 4 * _V4_B * _V4_H * _V4_N * _V4_N * _V4_D
    assert model.bytes() == 4 * _V4_ELEMS * 2
    assert model.get_compute_precision() == "bf16"


def test_aiter_fmha_v4_fwd_causal_block_halves_flops():
    dense = aiter__fmha_v4_fwd(_v4_event(causal_block=0))
    causal = aiter__fmha_v4_fwd(_v4_event(causal_block=128))
    assert dense.param_details["causal"] is False
    assert causal.param_details["causal"] is True
    assert causal.flops() * 2 == dense.flops()


def test_aiter_fmha_v4_fwd_fp8():
    model = aiter__fmha_v4_fwd(
        _v4_event(formats=(3, 3, 3), qkv_type="c10::Float8_e4m3fn")
    )
    # FP8 Q, K, V and a BF16 output.
    assert model.bytes() == _V4_ELEMS * (1 + 2) + _V4_ELEMS * (1 + 1)
    assert model.get_compute_precision() == "fp8"


def test_aiter_fmha_v4_fwd_packed_mxfp4_reads_head_dim_from_output():
    packed = [_V4_B, _V4_N, _V4_H, _V4_D // 2]
    model = aiter__fmha_v4_fwd(
        _v4_event(formats=(9, 9, 9), qkv_shape=packed, qkv_type="c10::Byte")
    )
    bf16 = aiter__fmha_v4_fwd(_v4_event())
    assert model.param_details["d_h_qk"] == _V4_D
    assert model.flops() == bf16.flops()
    assert model.bytes() == _V4_ELEMS * (0.5 + 2) + _V4_ELEMS * (0.5 + 0.5)
    assert model.get_compute_precision() == "fp4"


def test_aiter_fmha_v4_fwd_mixed_formats_take_the_narrower_precision():
    model = aiter__fmha_v4_fwd(_v4_event(formats=(3, 3, 2)))
    assert model.get_compute_precision() == "fp8"


def test_aiter_fmha_v4_fwd_counts_mx_block_scales():
    packed = [_V4_B, _V4_N, _V4_H, _V4_D // 2]
    scales = [_V4_B, _V4_N, _V4_H, _V4_D // 32]
    model = aiter__fmha_v4_fwd(
        _v4_event(
            formats=(9, 9, 9),
            qkv_shape=packed,
            qkv_type="c10::Byte",
            descale=(scales, "c10::Float8_e8m0fnu"),
        )
    )
    # One E8M0 scale per 32 elements of each of Q, K and V.
    unscaled = _V4_ELEMS * (0.5 + 2) + _V4_ELEMS * (0.5 + 0.5)
    assert model.bytes() == unscaled + 3 * _V4_ELEMS // 32


def test_aiter_fmha_v4_fwd_counts_kv_split_partials():
    splits = 2
    partials = [_V4_B * splits, _V4_N, _V4_H, _V4_D]
    lse = [_V4_B * splits, _V4_H, _V4_N]
    model = aiter__fmha_v4_fwd(
        _v4_event(
            out=(partials, "c10::Float"),
            lse=(lse, "c10::Float"),
            kv_splits=splits,
        )
    )
    # FP32 partial outputs and LSE rows, one set per split.
    qkv = 3 * _V4_ELEMS * 2
    assert model.bytes() == qkv + splits * (_V4_ELEMS + _V4_H * _V4_N) * 4
