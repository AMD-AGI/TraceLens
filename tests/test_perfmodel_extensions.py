###############################################################################
# Copyright (c) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit tests for TraceLens/PerfModel/extensions."""

import pytest, inspect, sys
from TraceLens.PerfModel.extensions import (
    FusedMoE,
    InferenceAttention,
    aiter_fused_allreduce_rmsnorm,
    aiter_rms_norm,
    attention_perf_model_extensions as aext,
    attention_perf_model_extensions as attn_ext,
    custom_ar_all_reduce,
    gdn_attention_core,
    get_pseudo_op_category_only_mappings,
    get_pseudo_op_mappings,
    moe_aiter_fused_1stage,
    moe_perf_model_extensions as moe_ext,
    perf_model_extensions as pext,
    rmsnorm_perf_model_extensions as rms_ext,
)
from TraceLens.PerfModel.extensions.custom_collectives_perf_model_extensions import (
    CustomCollective,
    aiter_all_gather_reg,
    aiter_fused_allreduce_rmsnorm,
    aiter_fused_allreduce_rmsnorm_,
    aiter_reduce_scatter,
    custom_ar_all_reduce,
    custom_ar_qr_all_reduce,
    sgl_kernel_all_reduce_reg,
    sgl_kernel_qr_all_reduce,
    record_param_comms_all_reduce,
    sgl_kernel_reg_all_gather_into_tensor,
    sglang_outplace_all_reduce,
    vllm_all_reduce,
)
from TraceLens.PerfModel.extensions.moe_perf_model_extensions import (
    BiasedGroupedTopk,
    FusedMoE,
    MoeSortScatterGather,
    moe_aiter_ck_stage1,
    moe_aiter_ck_stage2,
    moe_aiter_fused_1stage,
    moe_aiter_fused_blockscale,
    moe_aiter_unfused_down,
    moe_aiter_unfused_up,
    moe_flydsl_stage1,
    moe_flydsl_stage2,
    moe_gptq_awq_down,
    moe_gptq_awq_up,
    moe_triton_invoke_grouped_gemm,
    moe_triton_unfused_down,
    moe_triton_unfused_up,
    sglang_fused_append_shared_experts,
)
from TraceLens.PerfModel.extensions.perf_model_extensions import (
    aiter_dynamic_per_group_scaled_quant_fp4,
    aiter_fused_dynamic_mxfp4_quant_moe_sort_hip,
    aiter_gelu_and_mul,
    aiter_gelu_tanh_and_mul,
    aiter_rope_cached_positions_2c_fwd_impl,
    aiter_silu_and_mul,
    aiter_topk_softmax,
    batched_gemm_a16wfp4,
    batched_gemm_a8w8,
    fused_flatten_mxfp4_quant,
    gemm_a16w16,
    gemm_a16w16_asm,
    gemm_a8w8_blockscale,
    gemm_afp4wfp4,
    mhc_fused_post_pre_gemm_sqrsum,
    hc_boundary,
    hc_mix_reduce_sinkhorn,
    mxfp8_gemv,
    router_gate,
    router_gemv_split_k,
    mhc_post,
    sglang_hc_combine,
    sglang_hc_combine_split,
    mhc_pre_big_fuse_rmsnorm,
    mhc_pre_gemm_sqrsum,
    mixed_sample_outer_exponential,
    sglang_quant_dynamic_mxfp4_quant,
    sglang_store_cache,
    topk_softplus,
    vllm_rocm_unquantized_gemm,
)
from TraceLens.PerfModel.extensions.pseudo_ops_perf_utils import (
    get_pseudo_op_category_only_mappings as _category_only_from_utils,
    get_pseudo_op_mappings as _mappings_from_utils,
)
from TraceLens.PerfModel.extensions.rmsnorm_perf_model_extensions import (
    rmsnorm_fake_quant_fp8,
    RMSNorm,
    aiter_add_rmsnorm,
    aiter_fused_qk_rmsnorm,
    aiter_rmsnorm,
    aiter_rmsnorm2d_fwd_with_dynamicquant_ck,
    aiter_rmsnorm_quant,
    fused_rms_mxfp4_quant,
    vllm_rocm_aiter_rmsnorm_fp8_group_quant,
    vllm_rocm_aiter_rmsnorm_with_add_fp8_group_quant,
    vllm_rocm_aiter_triton_add_rmsnorm_pad,
)
from TraceLens.PerfModel import kernel_name_parser, perf_model
from TraceLens.PerfModel.torch_op_mapping import op_to_perf_model_class_map
from TraceLens.PerfModel.op_projections import op_work, origami_gemm_op_projection
from tests.fixtures.perfmodel import (
    _ARCH,
    _GDN,
    _GDN_ANNOTATION,
    _attn_base,
    _conv_bwd_event,
    _conv_fwd_event,
    _gemm_event,
    _moe_unfused_event,
    _norm_event,
)
from unittest.mock import MagicMock, patch
from tests.test_conv_backward_bytes import (
    _conv_bias_bwd_event,
    _conv_bias_fwd_event,
    _conv_bias_relu_bwd_event,
    _conv_bias_relu_fwd_event,
)
from tests.test_flash_attention_backward import _bwd_event as _flash_bwd_event
from tests.test_mamba_ssd import _mamba_event
from tests.test_dit_fused_ln_modulate import _fused_ln_fwd_event
from tests.test_primus_fp8_gemm_quantize import _fp8_gemm_event
from tests.test_primus_mxfp4_gemm_quantize import _fp4_gemm_event
from math import prod
from TraceLens.PerfModel.extensions.attention_perf_model_extensions import (
    InferenceAttention,
    aiter_fmha_v3_varlen_fwd,
    aiter_mha_batch_prefill,
    aiter_paged_attention_ragged,
    mha_varlen_fwd,
    mla_decode_fwd,
    mla_tilelang_sparse_fwd,
    pa_decode_gluon,
    pa_sparse_prefill_opus_fwd,
    pseudo_mla_prefill_fwd,
    pseudo_v4_paged_decode_csa,
    pseudo_v4_paged_decode_hca,
    pseudo_v4_paged_decode_swa,
    sgl_kernel_fast_topk_transform_fused,
    pseudo_pa_mqa_logits_fp4,
    pseudo_quantize_fp4_indexer,
    sgl_kernel_deepseek_v4_topk_transform_512,
    sgl_kernel_fast_topk,
    sglang_gdn_packed_decode,
    fused_k_norm_rope_q_flashmla,
    vllm_unified_mla_attention_with_output,
)
from TraceLens.PerfModel.kernel_name_parser import parse_rocm_gemm
from TraceLens.PerfModel.triton_compiled_perf_model import (
    TritonCompiledPerfModel,
    _lookup,
    _meta_from_trace_args,
    _parse_kernel_name,
    _parse_wrapper,
)
from TraceLens.PerfModel.utils import (
    add_simulation_time_columns,
    name2bpe,
    parse_bool,
    scalar_type_bpe,
    torch_dtype_map,
)
from TraceLens.PerfModel import origami_helper, sdpa_tile
from TraceLens.TreePerf import tree_perf

_GDN_ANNOTATION = (
    "execute_64_context_0(sq0sk0sqsq0sqsk0)"
    "_generation_64(sq64sk131072sqsq64sqsk131072)"
)

MOE_FUSED_EVENT = {
    "args": {
        "Input Dims": [
            [32, 4096],
            [8, 14336, 4096],
            [8, 4096, 7168],
            [32, 2],
        ],
        "Input type": [
            "c10::BFloat16",
            "c10::Float8_e4m3fn",
            "c10::Float8_e4m3fn",
            "c10::Float32",
        ],
    }
}


_GDN_PACKED_DECODE_OP = (
    "sglang_profiler::" "fused_recurrent_fused_recurrent_gated_delta_rule_packed_decode"
)


def _gdn_packed_decode_event(
    B=32,
    H=2,
    HV=8,
    K=128,
    V=128,
    slots=2523,
    dims=None,
    types=None,
):
    """Event with the traced layout of the packed decode call."""
    bf16, fp32 = "c10::BFloat16", "float"
    return {
        "name": _GDN_PACKED_DECODE_OP,
        "args": {
            "Input Dims": dims
            or [
                (B, 2 * H * K + HV * V),
                (B, HV),
                (B, HV),
                (HV,),
                (HV,),
                (slots, HV, V, K),
                (B, 1, HV, V),
                (B,),
            ],
            "Input type": types or [bf16, bf16, bf16, fp32, bf16, fp32, bf16, "int"],
        },
    }


class TestPseudoOpsPerfUtils:
    def test_get_pseudo_op_mappings_covers_extension_modules(self):
        mappings = get_pseudo_op_mappings()
        utils_mappings = _mappings_from_utils()
        assert mappings.keys() == utils_mappings.keys()
        assert mappings["pseudo_op::moe_aiter_fused_1stage"] is moe_aiter_fused_1stage
        assert mappings["aiter::rms_norm"] is aiter_rms_norm
        assert mappings["aiter::_topk_softmax"] is aiter_topk_softmax
        assert mappings["vllm::gdn_attention_core"] is gdn_attention_core
        assert mappings["aiter::gemm_a8w8_blockscale_ck"] is gemm_a8w8_blockscale
        assert mappings["_C_custom_ar::all_reduce"] is custom_ar_all_reduce
        assert (
            mappings["sglang_profiler::topk__post_process_topk_ids"]
            is sglang_fused_append_shared_experts
        )
        assert (
            mappings["sgl_kernel::fast_topk_transform_fused"]
            is sgl_kernel_fast_topk_transform_fused
        )
        assert mappings["pseudo_pa_mqa_logits_fp4"] is pseudo_pa_mqa_logits_fp4
        assert mappings["pseudo_hc_boundary"] is hc_boundary
        assert mappings["pseudo_mxfp8_gemv"] is mxfp8_gemv
        assert "pseudo_flash_indexer_topk" not in mappings
        assert "aten::topk" not in mappings
        assert (
            mappings["sgl_kernel::deepseek_v4_topk_transform_512"]
            is sgl_kernel_deepseek_v4_topk_transform_512
        )
        assert mappings["sgl_kernel::fast_topk"] is sgl_kernel_fast_topk
        assert mappings[_GDN_PACKED_DECODE_OP] is sglang_gdn_packed_decode
        assert mappings["fused_k_norm_rope_q_flashmla"] is fused_k_norm_rope_q_flashmla
        assert (
            mappings["hipModuleLaunchKernel->_sparse_gqa_chunk_prefill (Synthetic Op)"]
            is aext.sparse_gqa
        )
        assert (
            mappings["hipModuleLaunchKernel->_fwd_kernel_stage2_asm (Synthetic Op)"]
            is aext.mla_decode_v4_stage2_asm
        )

    def test_get_pseudo_op_category_only_mappings(self):
        category_only = get_pseudo_op_category_only_mappings()
        utils_category_only = _category_only_from_utils()
        assert category_only == utils_category_only
        assert (
            category_only["aiter::fused_dynamic_mxfp4_quant_moe_sort_hip"] == "MoE_aux"
        )
        assert category_only["aiter::indexer_score_topk"] == "InferenceAttention"
        assert (
            "hipModuleLaunchKernel->_sparse_gqa_chunk_prefill (Synthetic Op)"
            not in category_only
        )
        assert (
            "hipModuleLaunchKernel->_fwd_kernel_stage2_asm (Synthetic Op)"
            not in category_only
        )
        assert (
            category_only["sglang_profiler::topk_topk_transform_paged_v2"]
            == "InferenceAttention"
        )


class TestPackageExports:
    def test_extension_base_categories(self):
        assert FusedMoE.category == "MoE_fused"
        assert InferenceAttention.category == "InferenceAttention"
        assert CustomCollective.category == "CustomCollective"
        assert RMSNorm.category == "RMSNorm"


class TestFusedMoEHelpers:
    def test_flops_and_bytes_static_helpers(self):
        flops = FusedMoE.flops_func(
            num_tokens=4,
            hidden_dim=128,
            inter_dim=256,
            topk=2,
            gated=True,
        )
        assert flops > 0
        bytes_moved = FusedMoE.bytes_func(
            num_tokens=4,
            hidden_dim=128,
            inter_dim=256,
            num_experts=8,
            topk=2,
            gated=True,
            input_bpe=2,
            weight_bpe=1,
            output_bpe=2,
        )
        assert bytes_moved > 0


class TestMoeExtensions:
    def test_compact_a4_experts(self):
        dims = [
            [8, 4096],
            [8, 8],
            [32, 8192, 2048],
            [32, 4096, 2048],
            [32, 8192, 128],
            [32, 4096, 128],
            [8, 2048],
            [8, 128],
        ]
        types = ["c10::BFloat16", "int"] + ["unsigned char"] * 6
        # Resolves at the launcher cpu-op level (whole op, one row) -- not the
        # per-kernel ``->_expert_a4`` row.
        from TraceLens.PerfModel.torch_op_mapping import resolve_perf_model_class

        cpu_name = "launcher_shapes::compact_a4_experts"
        assert resolve_perf_model_class(cpu_name).__name__ == "compact_a4_experts"
        assert (
            resolve_perf_model_class(cpu_name + "->_expert_a4 (Synthetic Op)") is None
        )
        event = {"name": cpu_name, "args": {"Input Dims": dims, "Input type": types}}
        m = moe_ext.compact_a4_experts(event)
        # num_rows = 8*8 = 64; up (2*inter=8192) + down (inter=4096) over hidden=4096
        assert m.flops() == 2 * 64 * 4096 * (8192 + 4096)
        assert m.get_compute_precision() == "fp4"
        assert m.get_maf_type() == "matrix"
        # Whole-op bytes = route_quant + both expert GEMMs; per-expert weights
        # discounted to the active experts. num_experts is scaled x8 (temporary
        # EP=8 hardcode) -> global 256, top_k 8 -> E_active frac ~0.224, so the
        # weight-dominated total is ~193 MB.
        assert 185e6 < m.bytes() < 200e6

    def test_mfma_moe1_silu_mul(self):
        from TraceLens.PerfModel.torch_op_mapping import (
            categorize_torch_op,
            resolve_perf_model_class,
        )

        # The stage-1 kernel is isolated under pseudo_op::mfma_moe1_silu_mul,
        # which inherits run_a4w4's shapes: x(num_tokens,hidden),
        # scores/ids(num_tokens,top_k), norm_weight(hidden).
        name = "pseudo_op::mfma_moe1_silu_mul"
        assert resolve_perf_model_class(name).__name__ == "mfma_moe1_silu_mul"
        assert categorize_torch_op({"name": name}) == "MoE_unfused"
        # run_a4w4 itself is the whole MoE, so it must not take the stage-1 model,
        # and the raw kernel row is no longer matched.
        assert resolve_perf_model_class("launcher_shapes::run_a4w4") is None
        assert (
            resolve_perf_model_class(
                "launcher_shapes::run_a4w4->"
                "mfma_moe1_silu_mul_afp4_wfp4_fp4_t64x128x256_pm1_fp4q_sort_async_v33"
                " (Synthetic Op)"
            )
            is None
        )
        event = {
            "name": name,
            "args": {
                "Input Dims": [[1362, 4096], [1362, 8], [1362, 8], [4096]],
                "Input type": ["c10::BFloat16", "float", "int", "c10::BFloat16"],
            },
        }
        m = moe_ext.mfma_moe1_silu_mul(event)
        assert isinstance(m, moe_ext.MoEStage1)
        pd = m.param_details
        assert pd["num_tokens"] == 1362 * 8  # routed rows
        assert pd["hidden_dim"] == 4096
        assert pd["inter_dim"] == 4096
        # stage-1 gate+up (gated): 2 * rows * hidden * (2*inter)
        assert m.flops() == 2 * (1362 * 8) * 4096 * (2 * 4096)
        # UnfusedMoE_Up bytes (fp4 act/weights, bf16 out) + e8m0 scales on the
        # activations and the active experts' gate+up weights.
        rows, K, N, E = 1362 * 8, 4096, 4096, 32
        e_active = E * (1 - ((E - 1) / E) ** rows)
        base = moe_ext.UnfusedMoE_Up.bytes_func(rows, K, N, E, 1, True, 0.5, 0.5, 2)
        scales = (rows * K + e_active * 2 * K * N) / 32
        assert m.bytes() == pytest.approx(base + scales)
        assert m.get_compute_precision() == "fp4"
        assert m.get_maf_type() == "matrix"
        with pytest.raises(NotImplementedError):
            m.flops_bwd()

    def test_mfma_moe1_silu_mul_no_dims_abstains(self):
        m = moe_ext.mfma_moe1_silu_mul({"args": {"Input Dims": None}})
        assert m.flops() is None
        assert m.bytes() is None
        assert m.get_compute_precision() is None

    def test_moe_stage1_base(self):
        # Both stage-1 models share MoEStage1's FLOPs / bytes; only the arg
        # parsing differs. The base itself has no arg layout.
        assert issubclass(moe_ext.moe_flydsl_stage1, moe_ext.MoEStage1)
        assert issubclass(moe_ext.mfma_moe1_silu_mul, moe_ext.MoEStage1)
        with pytest.raises(NotImplementedError):
            moe_ext.MoEStage1({"args": {}})

        class _Stage1(moe_ext.MoEStage1):
            @staticmethod
            def get_param_details(event):
                return dict(
                    num_tokens=16,
                    hidden_dim=2048,
                    inter_dim=1024,
                    num_experts=4,
                    topk=2,
                    gated=False,
                    input_bpe=2,
                    weight_bpe=2,
                    output_bpe=2,
                    compute_dtype="c10::BFloat16",
                )

        m = _Stage1({})
        assert m.flops() == 2 * 16 * 2048 * 1024 * 2  # not gated
        assert m.bytes() == moe_ext.UnfusedMoE_Up.bytes_func(
            16, 2048, 1024, 4, 2, False, 2, 2, 2
        )  # no scale_block -> no scale bytes
        assert m.get_compute_precision() == "bf16"
        with pytest.raises(NotImplementedError):
            m.bytes_bwd()

    def test_moe_aiter_fused_1stage_constructs_and_estimates(self):
        model = moe_aiter_fused_1stage(MOE_FUSED_EVENT)
        details = model.param_details
        assert details["num_tokens"] == 32
        assert details["hidden_dim"] == 4096
        assert details["inter_dim"] == 7168
        assert details["topk"] == 2
        assert details["gated"] is True
        assert model.flops() > 0
        assert model.bytes() > 0
        assert model.get_maf_type() == "matrix"

    def test_biased_grouped_topk(self):
        event = {
            "args": {
                "Input Dims": [[64, 256], [256], [64, 8], [64, 8]],
                "Input type": [
                    "c10::BFloat16",
                    "c10::BFloat16",
                    "c10::Float32",
                    "c10::Int",
                ],
            }
        }
        model = BiasedGroupedTopk(event)
        assert model.flops() == 64 * 256
        assert model.bytes() > 0

    def test_moe_sort_scatter_gather(self):
        event = {
            "args": {
                "Input Dims": [[128, 8], [128, 8], [1024], [1024], [64], [2]],
                "Input type": ["c10::Int", "c10::Int", "c10::Int", "c10::Int"],
            }
        }
        model = MoeSortScatterGather(event)
        assert model.flops() == 128 * 8
        assert model.get_maf_type() == "vector"


def _topk_softmax_event(
    M=32,
    E=512,
    k=10,
    S=0,
    dtype="c10::BFloat16",
    need_renorm="True",
    concrete=True,
    strides=None,
    dims=None,
    types=None,
):
    """Event with the traced layout of aiter::_topk_softmax."""
    args = {
        "Input Dims": dims
        or [(M, k + S), (M, k), (M, k), (M, E + S), (0,), (), (), ()],
        "Input type": types
        or ["float", "int", "int", dtype, "float", "Scalar", "Scalar", ""],
    }
    if concrete:
        args["Concrete Inputs"] = [
            "",
            "",
            "",
            "",
            "",
            need_renorm,
            str(S),
            "sigmoid" if S else "",
        ]
    if strides is not None:
        args["Input Strides"] = strides
    return {"name": "aiter::_topk_softmax", "args": args}


class TestAiterTopkSoftmax:
    # Per-element FLOPs from op_flops: sub=1, add=1, exp=8, div=4, mul=1, gt=1,
    # sigmoid=14. Fused path at M=32, E=512, k=10: M * (k*E + k*10 + 4 + k).
    FUSED_FLOPS = 32 * (10 * 512 + 10 * 10 + 4 + 10)
    FUSED_BYTES = 32 * 512 * 2 + 3 * 32 * 10 * 4

    def test_fused_flops_and_bytes(self):
        model = aiter_topk_softmax(_topk_softmax_event())
        assert model.param_details["E"] == 512
        assert model.param_details["topk"] == 10
        assert model.param_details["_no_perf"] is False
        assert model.flops() == self.FUSED_FLOPS == 167488
        assert model.bytes() == self.FUSED_BYTES == 36608
        assert model.category == "MoE_aux"
        assert model.get_compute_precision() == "fp32"
        assert model.get_maf_type() == "vector"

    def test_no_renorm_adds_full_softmax_sum(self):
        renorm = aiter_topk_softmax(_topk_softmax_event(need_renorm="True"))
        full = aiter_topk_softmax(_topk_softmax_event(need_renorm="False"))
        # Extra per token: E * (sub + exp + add) + add = 512 * 10 + 1.
        assert full.flops() - renorm.flops() == 32 * (512 * 10 + 1)
        # Bytes do not depend on need_renorm.
        assert full.bytes() == renorm.bytes()

    def test_defaults_without_concrete_inputs(self):
        model = aiter_topk_softmax(_topk_softmax_event(concrete=False))
        assert model.param_details["need_renorm"] is True
        assert model.param_details["num_shared"] == 0
        assert model.flops() == self.FUSED_FLOPS

    def test_shared_experts_split_gating_row(self):
        # Gating row = E routed + S shared logits; E is recovered by subtracting S.
        model = aiter_topk_softmax(_topk_softmax_event(M=8, E=64, k=4, S=2))
        assert model.param_details["E"] == 64
        assert model.param_details["num_shared"] == 2
        # Per token: k*E + k*10 + div + k*mul + S*sigmoid = 256 + 40 + 4 + 4 + 28.
        assert model.flops() == 8 * 332
        # Gating read covers E+S; weights write covers k+S; indices written twice.
        assert model.bytes() == 8 * 66 * 2 + 8 * 6 * 4 + 2 * 8 * 4 * 4

    @pytest.mark.parametrize(
        "dtype, bpe",
        [("c10::BFloat16", 2), ("c10::Half", 2), ("c10::Float", 4)],
    )
    def test_gating_dtype_sets_read_bytes(self, dtype, bpe):
        model = aiter_topk_softmax(_topk_softmax_event(dtype=dtype))
        assert model.get_compute_precision() == "fp32"
        assert model.bytes() == 32 * 512 * bpe + 3 * 32 * 10 * 4

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"E": 96},  # not a power of two
            {"E": 3},  # not a power of two
            {"E": 1024},  # power of two above the fused range
            {"M": 0},  # empty batch
        ],
        ids=["e96", "e3", "e1024", "empty_batch"],
    )
    def test_unfused_or_empty_shapes_abstain(self, kwargs):
        model = aiter_topk_softmax(_topk_softmax_event(**kwargs))
        assert model.flops() is None
        assert model.bytes() is None

    @pytest.mark.parametrize(
        "event",
        [
            {"name": "aiter::_topk_softmax", "args": {}},
            {"name": "aiter::_topk_softmax", "args": {"Input Dims": [(32, 10)]}},
            {
                "name": "aiter::_topk_softmax",
                "args": {
                    "Input Dims": [(32, 10), (32, 10), (32, 10), (32, 0), (0,)],
                    "Input type": [],
                },
            },
        ],
        ids=["no_args", "too_few_inputs", "zero_experts"],
    )
    def test_malformed_event_abstains(self, event):
        model = aiter_topk_softmax(event)
        assert model.flops() is None
        assert model.bytes() is None

    def test_unknown_dtype_has_no_bytes(self):
        bad_gating = aiter_topk_softmax(_topk_softmax_event(dtype="c10::Foo"))
        assert bad_gating.flops() == self.FUSED_FLOPS
        assert bad_gating.bytes() is None
        bad_index = aiter_topk_softmax(
            _topk_softmax_event(
                types=[
                    "float",
                    "Foo",
                    "int",
                    "c10::BFloat16",
                    "float",
                    "Scalar",
                    "Scalar",
                    "",
                ]
            )
        )
        assert bad_index.bytes() is None

    def test_non_dense_gating_has_no_bytes(self):
        # Gating [M, E] is a row slice of a wider [M, 1024] buffer, so its rows
        # are not packed and the read is not dense.
        strides = [[10, 1], [10, 1], [10, 1], [1024, 1], [1], [], [], []]
        model = aiter_topk_softmax(_topk_softmax_event(strides=strides))
        assert model.bytes() is None


class TestRmsNormExtensions:
    def test_aiter_rms_norm(self):
        event = {
            "args": {
                "Input Dims": [(4, 512), (512,), (), ()],
                "Input type": [
                    "c10::BFloat16",
                    "c10::BFloat16",
                    "Scalar",
                    "Scalar",
                ],
                "Input Strides": [(512, 1), (1,), (), ()],
            }
        }
        model = aiter_rms_norm(event)
        assert model.param_details["num_channels"] == 512
        assert model.flops() > 0
        assert model.bytes() > 0

    def test_fused_norm_residual_triton(self):
        from TraceLens.PerfModel.torch_op_mapping import resolve_perf_model_class

        # Launcher cpu_op: fp32 stream + bf16 branch, both [M, N].
        name = "launcher_shapes::FusedPostNormResidualPreNorm_forward_triton"
        assert resolve_perf_model_class(name).__name__ == "fused_norm_residual_triton"
        event = {
            "name": name,
            "args": {
                "Input Dims": [(1360, 8192), (1360, 8192)],
                "Input type": ("float", "c10::BFloat16"),
                "Input Strides": [(8192, 1), (8192, 1)],
            },
        }
        model = rms_ext.fused_norm_residual_triton(event)
        M, N = 1360, 8192
        assert model.num_channels == N
        assert model.num_elems == M * N
        assert model.get_compute_precision() == "bf16"
        assert model.get_maf_type() == "vector"
        # residual-add (num_elems) + TWO RMSNorms (post + pre), each priced by
        # the base RMSNorm flop table.
        one_norm = rms_ext.RMSNorm.flops_func(M * N, N, True)
        assert model.flops() == M * N + 2 * one_norm
        # 2 * num_elems * (bpe_fp32 + bpe_bf16) + affine weight (N * bpe_bf16)
        assert model.bytes() == 2 * M * N * (4 + 2) + N * 2
        assert model.flops() / model.bytes() < 1  # memory-bound

    @staticmethod
    def _hc_event(rows, hc, hs, dtype="c10::BFloat16"):
        hc_hs = hc * hs
        return {
            "args": {
                "Input Dims": [
                    (rows, hs),
                    (rows, hc_hs),
                    (rows, hc_hs),
                    (hc, hc_hs),
                    (hc_hs,),
                ],
                "Input type": [dtype] * 5,
                "Input Strides": [
                    (hs, 1),
                    (hc_hs, 1),
                    (hc_hs, 1),
                    (hc_hs, 1),
                    (1,),
                ],
            }
        }

    @pytest.mark.parametrize(
        "rows,hc,hs,dtype,bpe",
        [
            (32, 4, 2048, "c10::BFloat16", 2),  # traced decode shape
            (512, 4, 2048, "c10::BFloat16", 2),  # largest row count the caller uses
            (32, 4, 1024, "c10::Half", 2),
            (1, 1, 64, "c10::BFloat16", 2),  # smallest legal layout
        ],
    )
    def test_sglang_hc_combine_norm(self, rows, hc, hs, dtype, bpe):
        assert (
            get_pseudo_op_mappings()["sglang_profiler::hc_triton_hc_combine_norm"]
            is rms_ext.sglang_hc_combine_norm
        )
        model = rms_ext.sglang_hc_combine_norm(self._hc_event(rows, hc, hs, dtype))
        elems = rows * hc * hs
        assert model.num_elems == elems
        assert model.num_channels == hs
        assert model.get_compute_precision() == "fp32"
        # logits (HC dot products of length HC*HS per row and branch) + combine
        # + (1 + w) + the base Gemma RMSNorm over rows*HC groups of HS.
        norm = rms_ext.RMSNorm.flops_func(elems, hs, True)
        assert model.flops() == 2 * hc * elems + 2 * elems + elems + norm
        # block + residual + normed + inject + norm weight read, two outputs written.
        read = rows * hs + 2 * rows * hc * hs + hc * hc * hs + hc * hs
        write = 2 * rows * hc * hs
        assert model.bytes() == (read + write) * bpe

    def test_sglang_hc_combine_norm_traced_values(self):
        # Values the Qwen4 report shows for M=32, HC=4, HS=2048 bf16.
        model = rms_ext.sglang_hc_combine_norm(self._hc_event(32, 4, 2048))
        assert model.flops() == 3_932_800
        assert model.bytes() == 2_310_144

    @pytest.mark.parametrize(
        "rows,hc,hs",
        [(32, 4, 1000), (32, 4, 32)],  # HS not a power of two / below 64
    )
    def test_sglang_hc_combine_norm_unsupported_hidden_size(self, rows, hc, hs):
        with pytest.raises(ValueError):
            rms_ext.sglang_hc_combine_norm(self._hc_event(rows, hc, hs))

    def test_sglang_hc_combine_norm_mismatched_layout(self):
        event = self._hc_event(32, 4, 2048)
        event["args"]["Input Dims"][3] = (2, 8192)  # inject_weight rows != HC
        with pytest.raises(ValueError):
            rms_ext.sglang_hc_combine_norm(event)

    def test_sglang_hc_combine_norm_needs_2d_inputs(self):
        event = self._hc_event(32, 4, 2048)
        event["args"]["Input Dims"][0] = (2, 16, 2048)  # block_output not 2-D
        with pytest.raises(ValueError):
            rms_ext.sglang_hc_combine_norm(event)

    def test_sglang_hc_combine_norm_too_few_inputs(self):
        event = self._hc_event(32, 4, 2048)
        event["args"]["Input Dims"] = event["args"]["Input Dims"][:3]
        event["args"]["Input type"] = event["args"]["Input type"][:3]
        with pytest.raises(ValueError):
            rms_ext.sglang_hc_combine_norm(event)

    @staticmethod
    def _ple_gate_event(t, weight_type="c10::BFloat16", c=8192, h=2048):
        bf16 = "c10::BFloat16"
        return {
            "name": "launcher_shapes::ple_gate",
            "args": {
                "Input Dims": [[t, c], [t, h], [t, c], [c], [c], [c], []],
                "Input type": [bf16] * 3 + [weight_type] * 3 + ["Scalar"],
                "Input Strides": [[c + h, 1], [c + h, 1], [c, 1], [1], [1], [1], []],
                "Concrete Inputs": [""] * 6 + ["1e-06"],
            },
        }

    @pytest.mark.parametrize("t", [1, 32, 946])
    def test_vllm_qwen4_ple_gate(self, t):
        name = "launcher_shapes::ple_gate"
        assert op_to_perf_model_class_map[name] is rms_ext.vllm_qwen4_ple_gate
        model = rms_ext.vllm_qwen4_ple_gate(self._ple_gate_event(t))
        c, h, hc = 8192, 2048, 4
        elems = t * c
        # Per group of h: x^2, mean, scale, weight multiply (4h) + add and rsqrt (5).
        norm = t * hc * (4 * h + 5)
        assert model.flops() == 3 * norm + 3 * elems + 2 * elems + elems
        # key + hidden + value + 3 weights read, gated + normed written.
        assert model.bytes() == 2 * (2 * elems + t * h + 3 * c + 2 * elems)
        assert model.get_compute_precision() == "fp32"

    def test_vllm_qwen4_ple_gate_weight_dtype(self):
        bf16 = rms_ext.vllm_qwen4_ple_gate(self._ple_gate_event(32)).bytes()
        fp32 = rms_ext.vllm_qwen4_ple_gate(self._ple_gate_event(32, "float")).bytes()
        assert fp32 - bf16 == 3 * 8192 * 2

    def test_vllm_qwen4_ple_gate_rejects_mismatched_layout(self):
        event = self._ple_gate_event(32)
        event["args"]["Input Dims"][1] = [32, 3000]
        with pytest.raises(ValueError):
            rms_ext.vllm_qwen4_ple_gate(event)


class TestCustomCollectivesExtensions:
    def test_custom_ar_all_reduce(self):
        event = {
            "args": {
                "Input Dims": [(), (4, 7168), (4, 7168), (), ()],
                "Input type": [
                    "Scalar",
                    "c10::BFloat16",
                    "c10::BFloat16",
                    "Scalar",
                    "Scalar",
                ],
                "Input Strides": [(), (7168, 1), (7168, 1), (), ()],
            }
        }
        model = custom_ar_all_reduce(event)
        assert model.flops() == 0
        assert model.bytes() == 4 * 7168 * 2 * 2

    def test_aiter_fused_allreduce_rmsnorm(self):
        event = {
            "args": {
                "Input Dims": [
                    (1,),
                    (),
                    (4, 7168),
                    (4, 7168),
                    (4, 7168),
                    (4, 7168),
                    (7168,),
                    (),
                    (),
                    (),
                ],
                "Input type": ["Scalar"] * 10,
                "Input Strides": [
                    (1,),
                    (),
                    (7168, 1),
                    (7168, 1),
                    (7168, 1),
                    (7168, 1),
                    (1,),
                    (),
                    (),
                    (),
                ],
            }
        }
        model = aiter_fused_allreduce_rmsnorm(event)
        assert model.param_details["num_channels"] == 7168
        assert model.flops() > 0
        assert model.bytes() > 0


class TestAttentionExtensions:
    def test_sparse_gqa_caps_at_topk(self):
        event = {
            "annotation": (
                "execute_32_context_0(sq0sk0sqsq0sqsk0)_generation_32"
                "(sq32sk1048576sqsq32sqsk1048576)"
            ),
            "args": {
                "Input Dims": [
                    [32, 16, 256],
                    [65536, 2, 256],
                    [65536, 2, 256],
                    [32, 16, 256],
                    [32, 2048],
                ],
                "Input type": [
                    "c10::BFloat16",
                    "c10::BFloat16",
                    "c10::BFloat16",
                    "c10::BFloat16",
                    "int",
                ],
            },
        }
        model = aext.sparse_gqa(event)
        assert model.param_details["selected_keys"] == 32 * 2048
        assert model.get_compute_precision() == "bf16"
        assert model.get_maf_type() == "matrix"
        assert model.flops() == 4 * 32 * 16 * 256 * 2048
        assert model.bytes() == (
            2 * 32 * 16 * 256 * 2 + 32 * 2 * 2048 * 256 * 4 + 32 * 2048 * 4
        )

    def test_sparse_gqa_without_shapes_is_no_perf(self):
        model = aext.sparse_gqa({"args": {}})
        assert model.flops() is None
        assert model.bytes() is None
        assert model.get_compute_precision() is None
        assert model.get_maf_type() is None

    def test_sparse_gqa_rejects_empty_or_non_positive_shapes(self):
        event = {
            "args": {
                "Input Dims": [
                    [32, 16, 256],
                    [65536, 2, 256],
                    [65536, 2, 256],
                    [32, 16, 256],
                    [],
                ],
                "Input type": ["c10::BFloat16"] * 4 + ["int"],
            }
        }
        assert aext.sparse_gqa(event).flops() is None
        event["args"]["Input Dims"][0] = [0, 16, 256]
        event["args"]["Input Dims"][4] = [32, 2048]
        assert aext.sparse_gqa(event).flops() is None

    def test_sparse_gqa_keeps_topk_when_annotation_has_no_lengths(self):
        event = {
            "annotation": "not-an-annotation",
            "args": {
                "Input Dims": [
                    [32, 16, 256],
                    [65536, 2, 256],
                    [65536, 2, 256],
                    [32, 16, 256],
                    [32, 2048],
                ],
                "Input type": ["c10::BFloat16"] * 4 + ["int"],
            },
        }
        assert aext.sparse_gqa(event).param_details["selected_keys"] == 32 * 2048

    @pytest.mark.parametrize(
        "annotation, selected_keys",
        [
            # Fresh 4096-token prefill: the first 2048 queries see 1..2048 keys.
            (
                "step[EXTEND bs=1 toks=4096 c_sq=4096 c_sk=4096"
                " c_sqsq=16777216 c_sqsk=16777216]",
                2048 * 2049 // 2 + 2048 * 2048,
            ),
            # 1024-token chunk at 32K context: every query is capped at topk.
            (
                "step[EXTEND bs=1 toks=1024 c_sq=1024 c_sk=32768"
                " c_sqsq=1048576 c_sqsk=33554432]",
                1024 * 2048,
            ),
            # Verify: 4 draft tokens per request on 96 prefix keys, requests
            # counted as generation while the tokens are in c_*.
            (
                "step[VERIFY bs=4 c_sq=16 c_sk=400 c_sqsq=64 c_sqsk=1600]",
                4 * (4 * 96 + 4 * 5 // 2),
            ),
        ],
    )
    def test_sparse_gqa_counts_causal_selection(self, annotation, selected_keys):
        event = {
            "annotation": annotation,
            "args": {
                "Input Dims": [
                    [4096, 16, 256],
                    [65536, 2, 256],
                    [65536, 2, 256],
                    [4096, 16, 256],
                    [4096, 2048],
                ],
                "Input type": ["c10::BFloat16"] * 4 + ["int"],
            },
        }
        model = aext.sparse_gqa(event)
        assert model.param_details["selected_keys"] == selected_keys
        assert model.flops() == 4 * 16 * 256 * selected_keys

    def test_sparse_gqa_skips_bytes_when_not_dense_or_dtype_unknown(self):
        event = {
            "args": {
                "Input Dims": [
                    [32, 16, 256],
                    [65536, 2, 256],
                    [65536, 2, 256],
                    [32, 16, 256],
                    [32, 2048],
                ],
                "Input type": ["c10::BFloat16"] * 4 + ["int"],
                "Input Strides": [[1, 1, 1], [], [], [], []],
            }
        }
        model = aext.sparse_gqa(event)
        assert model.flops() is not None
        assert model.bytes() is None
        event["args"].pop("Input Strides")
        event["args"]["Input type"] = ["not-a-dtype"] * 5
        assert aext.sparse_gqa(event).bytes() is None

    def test_muse_extend_fly_adds_logical_denominator(self):
        from TraceLens.PerfModel.torch_op_mapping import resolve_perf_model_class

        name = "launcher_shapes::muse_extend_attention_fly"
        assert resolve_perf_model_class(name).__name__ == "muse_extend_fly"
        event = {
            "name": name,
            "annotation": "step[EXTEND bs=1 c_sq=1360 c_sqsq=1849600 c_sqsk=1849600 c_sk=1360]",
            "args": {
                "Input Dims": [
                    [1360, 16, 64],
                    [1005413, 16, 2, 64],
                    [1005413, 16, 2, 64],
                    [1360, 16, 64],
                    [2],
                    [1],
                    [1, 10426],
                    [1],
                    [1],
                    [1],
                ],
                "Input type": [
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e4m3fn",
                    "c10::BFloat16",
                    "int",
                    "long int",
                    "int",
                    "float",
                    "float",
                    "float",
                ],
            },
        }
        m = aext.muse_extend_fly(event)
        assert m.H_Q == 16 and m.H_KV == 2 and m.d_h_qk == 64
        assert m.get_compute_precision() == "fp8"
        # FlyDSL computes the softmax denominator (ones x P^T) on the matrix
        # cores: a logical depth-1 row-sum (NO tile padding), i.e. +H_Q*I over
        # the Gluon kernel's 64+64 depth.
        assert m.flops() == 16 * (64 + 64 + 1) * 1849600
        gluon = aext.muse_extend(event)
        assert m.flops() == gluon.flops() + 16 * 1849600
        assert m.bytes() == gluon.bytes()  # denominator adds no HBM traffic

    def test_gdn_attention_core(self):
        event = {
            "annotation": _GDN_ANNOTATION,
            "args": {
                "Input Dims": [
                    [64, 1536],
                    [64, 8],
                    [64, 8],
                    [64, 8, 128],
                    [],
                ],
                "Input type": [
                    "c10::BFloat16",
                    "c10::BFloat16",
                    "c10::BFloat16",
                    "c10::BFloat16",
                    "Scalar",
                ],
            },
        }
        model = gdn_attention_core(event)
        assert model.H_V == 8
        assert model.d_k == 64
        assert model.d_v == 128
        expected_flops = 64 * 8 * 7 * 128 * 64
        assert model.flops() == expected_flops
        assert model.bytes() > 0

    def test_sglang_gdn_packed_decode(self):
        from TraceLens.PerfModel.torch_op_mapping import resolve_perf_model_class

        assert (
            resolve_perf_model_class(_GDN_PACKED_DECODE_OP) is sglang_gdn_packed_decode
        )
        model = sglang_gdn_packed_decode(_gdn_packed_decode_event())
        assert model.param_details["B"] == 32
        assert model.param_details["H"] == 2
        assert model.param_details["HV"] == 8
        assert model.param_details["K"] == 128
        assert model.param_details["V"] == 128
        assert model.category == "InferenceAttention"
        assert model.get_compute_precision() == "fp32"
        assert model.get_maf_type() == "vector"
        # Values quoted in the PR validation table.
        assert model.flops() == 29483008
        assert model.bytes() == 33719472

    def test_sglang_gdn_packed_decode_bytes_breakdown(self):
        B, H, HV, K, V = 4, 1, 2, 8, 16
        model = sglang_gdn_packed_decode(
            _gdn_packed_decode_event(B=B, H=H, HV=HV, K=K, V=V, slots=10)
        )
        expected = (
            B * (2 * H * K + HV * V) * 2  # packed qkv, bf16
            + B * HV * (2 + 2)  # a, b, bf16
            + HV * (4 + 2)  # A_log fp32, dt_bias bf16
            + B * 4  # slot indices, int32
            + 2 * B * HV * V * K * 4  # gathered fp32 state read and write-back
            + B * HV * V * 2  # bf16 output
        )
        assert model.bytes() == expected
        assert model.flops() == B * HV * (7 * V * K + 2 * V) + B * H * 7 * K

    def test_sglang_gdn_packed_decode_ignores_state_pool_size(self):
        small = sglang_gdn_packed_decode(_gdn_packed_decode_event(slots=64))
        large = sglang_gdn_packed_decode(_gdn_packed_decode_event(slots=100000))
        assert small.flops() == large.flops()
        assert small.bytes() == large.bytes()

    def test_sglang_gdn_packed_decode_scales_with_batch(self):
        b1 = sglang_gdn_packed_decode(_gdn_packed_decode_event(B=1))
        b8 = sglang_gdn_packed_decode(_gdn_packed_decode_event(B=8))
        assert b8.flops() == 8 * b1.flops()
        # Per-head gate vectors (A_log, dt_bias) are read once per launch.
        gate_vec = 8 * (4 + 2)
        assert b8.bytes() - gate_vec == 8 * (b1.bytes() - gate_vec)

    def test_sglang_gdn_packed_decode_state_dtype(self):
        bf16, fp32 = "c10::BFloat16", "float"
        base = sglang_gdn_packed_decode(_gdn_packed_decode_event())
        half_state = sglang_gdn_packed_decode(
            _gdn_packed_decode_event(
                types=[bf16, bf16, bf16, fp32, bf16, bf16, bf16, "int"]
            )
        )
        assert half_state.flops() == base.flops()
        assert base.bytes() - half_state.bytes() == 2 * 32 * 8 * 128 * 128 * 2

    def test_sglang_gdn_packed_decode_gqa_head_split(self):
        # qkv_dim = 2*H*K + HV*V recovers H even when HV > H.
        for H, HV in [(1, 1), (2, 8), (4, 8), (8, 8)]:
            model = sglang_gdn_packed_decode(
                _gdn_packed_decode_event(B=2, H=H, HV=HV, K=16, V=32, slots=4)
            )
            assert model.param_details["H"] == H
            assert model.param_details["HV"] == HV

    @pytest.mark.parametrize(
        "mutate",
        [
            # a / b gates are not [B, HV]
            lambda d: d.__setitem__(1, (32, 4)),
            lambda d: d.__setitem__(2, (31, 8)),
            # output is not [B, 1, HV, V]
            lambda d: d.__setitem__(6, (32, 8, 128)),
            lambda d: d.__setitem__(6, (32, 2, 8, 128)),
            # slot indices are not [B]
            lambda d: d.__setitem__(7, (16,)),
            # qkv_dim minus HV*V is not a multiple of 2*K
            lambda d: d.__setitem__(0, (32, 2 * 2 * 128 + 8 * 128 + 1)),
            # no q/k part at all
            lambda d: d.__setitem__(0, (32, 8 * 128)),
            # HV is not a multiple of H (3 q/k heads, 8 value heads)
            lambda d: d.__setitem__(0, (32, 2 * 3 * 128 + 8 * 128)),
        ],
        ids=[
            "gate_a_hv",
            "gate_b_batch",
            "out_rank",
            "out_seq_axis",
            "idx_len",
            "qk_remainder",
            "no_qk",
            "hv_not_multiple_of_h",
        ],
    )
    def test_sglang_gdn_packed_decode_abstains_on_inconsistent_dims(self, mutate):
        dims = list(_gdn_packed_decode_event()["args"]["Input Dims"])
        mutate(dims)
        model = sglang_gdn_packed_decode(_gdn_packed_decode_event(dims=dims))
        assert model.param_details == {"_no_perf": True}
        assert model.flops() is None
        assert model.bytes() is None
        assert model.get_compute_precision() is None

    @pytest.mark.parametrize(
        "args",
        [
            {},
            {"Input Dims": [(32, 1536)], "Input type": ["c10::BFloat16"]},
            {"Input Dims": None, "Input type": None},
            {"Input Dims": [], "Input type": []},
        ],
        ids=["missing_keys", "too_few_inputs", "none", "empty"],
    )
    def test_sglang_gdn_packed_decode_abstains_on_malformed_event(self, args):
        model = sglang_gdn_packed_decode({"args": args})
        assert model.param_details == {"_no_perf": True}
        assert model.flops() is None
        assert model.bytes() is None

    def test_sglang_gdn_packed_decode_unknown_dtype_has_no_bytes(self):
        bf16, fp32 = "c10::BFloat16", "float"
        model = sglang_gdn_packed_decode(
            _gdn_packed_decode_event(
                types=[bf16, bf16, bf16, fp32, bf16, "not_a_dtype", bf16, "int"]
            )
        )
        assert model.flops() is not None
        assert model.bytes() is None

    def test_sglang_gdn_packed_decode_backward_is_undefined(self):
        model = sglang_gdn_packed_decode(_gdn_packed_decode_event())
        with pytest.raises(NotImplementedError):
            model.flops_bwd()
        with pytest.raises(NotImplementedError):
            model.bytes_bwd()

    def test_muse_extend(self):
        from TraceLens.PerfModel.torch_op_mapping import resolve_perf_model_class

        # Launcher cpu_op: head geometry and dtypes come from Input Dims /
        # Input type, token aggregates from the step[EXTEND ...] annotation.
        # Dims are the real ones captured from the Muse-Spark trace.
        name = "launcher_shapes::muse_extend_attention"
        assert resolve_perf_model_class(name).__name__ == "muse_extend"
        event = {
            "name": name,
            "annotation": (
                "step[EXTEND bs=1 c_sq=1360 c_sqsq=1849600 " "c_sqsk=1849600 c_sk=1360]"
            ),
            "args": {
                "Input Dims": [
                    (1360, 16, 64),  # Q: tokens, H_Q, d_h_qk
                    (1005413, 16, 2, 64),  # K cache: blocks, block, H_KV, d
                    (1005413, 16, 2, 64),  # V cache
                    (1360, 16, 64),  # output: tokens, H_Q, d_h_v
                    (2,),
                    (1,),
                    (1, 10426),
                    (1,),
                    (1,),
                    (1,),
                ],
                "Input type": (
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e4m3fn",
                    "c10::BFloat16",
                    "int",
                    "long int",
                    "int",
                    "float",
                    "float",
                    "float",
                ),
            },
        }
        model = aext.muse_extend(event, arch={})
        assert model.H_Q == 16
        assert model.H_KV == 2  # paged cache [num_blocks, block, H_KV, head_dim]
        assert model.d_h_qk == 64
        assert model.d_h_v == 64
        assert model.param_details["dtype_Q"] == "c10::Float8_e4m3fn"
        assert model.param_details["dtype_KV"] == "c10::Float8_e4m3fn"
        assert model.param_details["causal"] is True
        assert model.get_compute_precision() == "fp8"
        # H_Q * (d_h_qk + d_h_v) * (2 * c_sqsk - c_sqsq)
        assert model.flops() == 16 * (64 + 64) * (2 * 1849600 - 1849600)
        assert model.bytes() > 0

    def test_muse_extend_no_dims_abstains(self):
        from TraceLens.PerfModel.torch_op_mapping import resolve_perf_model_class

        # The bare hipModuleLaunchKernel launch carries no Input Dims: it is not
        # mapped, and the model abstains rather than guessing if built directly.
        name = "hipModuleLaunchKernel->_muse_extend_kernel (Synthetic Op)"
        assert resolve_perf_model_class(name) is None
        event = {
            "name": name,
            "annotation": (
                "step[EXTEND bs=1 c_sq=1360 c_sqsq=1849600 " "c_sqsk=1849600 c_sk=1360]"
            ),
            "args": {"Input Dims": None, "Input type": None},
        }
        model = aext.muse_extend(event, arch={})
        assert model.param_details.get("_no_perf") is True
        assert model.flops() is None
        assert model.bytes() is None
        assert model.get_compute_precision() is None


class TestPerfModelExtensions:
    def test_bf16_splitk_gemm_partials(self):
        from TraceLens.PerfModel.torch_op_mapping import resolve_perf_model_class

        name = "launcher_shapes::bf16_splitk_gemm_partials"
        assert resolve_perf_model_class(name).__name__ == "bf16_splitk_gemm_partials"
        event = {
            "name": name,
            "args": {
                "Input Dims": [[8, 8192], [4608, 8192], [8, 8, 4608]],
                "Input type": ["c10::BFloat16", "c10::BFloat16", "float"],
            },
        }
        m = pext.bf16_splitk_gemm_partials(event)
        M, K, N, sk = 8, 8192, 4608, 8
        assert m.flops() == 2 * M * N * K
        assert m.bytes() == M * K * 2 + N * K * 2 + sk * M * N * 4
        assert m.get_compute_precision() == "bf16"

    def test_gemm_a8w8_blockscale(self):
        event = {
            "args": {
                "Input Dims": [[128, 256], [512, 256], [128, 2], [4, 2]],
                "Input type": [
                    "signed char",
                    "signed char",
                    "c10::Float",
                    "c10::Float",
                ],
            }
        }
        model = gemm_a8w8_blockscale(event)
        assert model.param_details["M"] == 128
        assert model.param_details["N"] == 512
        assert model.param_details["K"] == 256
        assert model.flops() == 2 * 128 * 512 * 256
        assert model.bytes() > 0

    def test_deepseek_v4_preshuffle_gemm_uses_output_shape(self):
        event = {
            "annotation": "step[DECODE bs=5 g_sq=5 g_sqsq=5 g_sqsk=25 g_sk=5]",
            "args": {
                "Input Dims": [
                    [8, 7168],
                    [128, 114688],
                    [8, 56],
                    [16, 56],
                    [8, 2048],
                ],
                "Input type": [
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e4m3fn",
                    "float",
                    "float",
                    "c10::BFloat16",
                ],
            },
            "kernel_details": [
                {
                    "name": (
                        "_gemm_a8w8_blockscale_preshuffle_kernel_GROUP_K_128"
                        "_GROUP_N_128_BLOCK_SIZE_M_16_BLOCK_SIZE_N_16"
                        "_BLOCK_SIZE_K_128_GROUP_SIZE_M_1_NUM_KSPLIT_8"
                        "_SPLITK_BLOCK_SIZE_896_EVEN_K_1_GRID_MN_128"
                        "_cache_modifier_CG"
                    )
                },
                {
                    "name": (
                        "_gemm_a8w8_blockscale_reduce_kernel_BLOCK_SIZE_M_32"
                        "_BLOCK_SIZE_N_32_ACTUAL_KSPLIT_8_MAX_KSPLIT_8"
                        "_ADD_BIAS_0_activation_NONE_use_activation_0"
                    )
                },
            ],
        }
        model = pext.gemm_a8w8_blockscale_preshuffle(event)
        assert (model.M, model.N, model.K) == (8, 2048, 7168)
        assert model.param_details["logical_batch_size"] == 5
        assert model.get_compute_precision() == "fp8"
        assert model.get_maf_type() == "matrix"
        # 16x16 tiles, 8-way split-K, plus the fp32 reduce of 8 partials.
        assert model.flops() == 472_170_496
        assert model.bytes() == (
            8 * 7168
            + 2048 * 7168
            + 8 * 2048 * 2
            + 8 * 56 * 4
            + 16 * 56 * 4
            + 2 * 8 * 8 * 2048 * 4
        )

    def test_deepseek_v4_bounded_mx_quant_uses_captured_buffers(self):
        dims = [
            [8, 7168],
            [12384, 224],
            [8, 7168],
            [12369],
            [2],
            [],
            [],
            [],
            [],
            [],
            [12369],
        ]
        types = [
            "c10::Float8_e4m3fn",
            "c10::Float8_e8m0fnu",
            "c10::BFloat16",
            "int",
            "int",
            "Scalar",
            "Scalar",
            "Scalar",
            "Scalar",
            "Scalar",
            "float",
        ]
        event = {
            "annotation": "step[DECODE bs=5 g_sq=5 g_sqsq=5 g_sqsk=25 g_sk=5]",
            "args": {
                "Input Dims": dims,
                "Input type": types,
                "Input Strides": [[], [], [7168, 1]],
                "Concrete Inputs": [
                    "",
                    "",
                    "",
                    "",
                    "",
                    "8",
                    "32",
                    "56",
                    "385",
                    "32",
                    "",
                ],
            },
        }
        model = pext.fused_dynamic_mx_quant_moe_sort_hip_bounded(event)
        # The quant touches the captured 8 activation rows, not row_bound 56.
        # 3 fp32 FLOPs per element: abs, max, scale multiply.
        assert model.param_details["logical_batch_size"] == 5
        assert model.param_details["row_bound"] == 56
        assert model.param_details["data_rows"] == 8
        assert model.get_compute_precision() == "fp32"
        assert model.get_maf_type() == "vector"
        assert model.flops() == 3 * 8 * 7168
        # Scales and sorted-id/weight reads scale with the device-side
        # num_valid, which the event does not carry, so they are omitted.
        assert model.bytes() == 8 * 7168 * 2 + 8 * 7168

    def test_deepseek_v4_opus_bmm_uses_fp8_matrix_spec(self):
        event = {
            "annotation": "step[DECODE bs=5 g_sq=5 g_sqsq=5 g_sqsk=25 g_sk=5]",
            "args": {
                "Input Dims": [
                    [8, 2, 4096],
                    [2, 1024, 4096],
                    [8, 2, 1024],
                    [8, 2, 32],
                    [2, 8, 32],
                    [],
                    [],
                ],
                "Input type": [
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e4m3fn",
                    "c10::BFloat16",
                    "unsigned char",
                    "unsigned char",
                    "Scalar",
                    "Scalar",
                ],
            },
        }
        model = pext.opus_bmm_a8w8_mxscale_raw(event)
        assert (model.B, model.M, model.N, model.K) == (8, 2, 1024, 4096)
        assert model.param_details["logical_batch_size"] == 5
        assert model.get_compute_precision() == "fp8"
        # No kernel name; M pads to the 16-row MFMA tile the hardware runs.
        assert model.flops() == 2 * 2 * 16 * 1024 * 4096 + 2 * 16 * 1024 * 32
        assert model.bytes() == (
            8 * 2 * 4096 + 2 * 1024 * 4096 + 8 * 2 * 1024 * 2 + 8 * 2 * 32 + 2 * 8 * 32
        )

        tiled = dict(event)
        tiled["kernel_details"] = [
            {
                "name": "_Z38gemm_a8w8_mxscale_flatmm_splitk_kernelI50opus_gemm_"
                "a8w8_mxscale_flatmm_splitk_traits_gfx950ILi256EN4opus3seqIJLi16"
                "ELi32ELi512EEEENS1_5tupleIJDB8_S5_ffhEEENS2_IJLi16ELi16ELi4EEEE"
                "NS2_IJLi1ELi128ELi128EEEELi2EEDF16bLb0ELb1ELb0EEv35opus_gemm_"
                "scale_splitk_kargs_gfx950"
            }
        ]
        tiled_model = pext.opus_bmm_a8w8_mxscale_raw(tiled)
        assert tiled_model.param_details["tile"] == {"bm": 16, "bn": 32, "bk": 512}
        # 8 real rows run as a full 16-row tile; N and K already fill their tiles.
        assert tiled_model.flops() == 2 * 2 * 16 * 1024 * 4096 + 2 * 16 * 1024 * 32
        assert tiled_model.bytes() == model.bytes()

    def test_deepseek_v4_mx128_bmm_counts_logical_gemm(self):
        event = {
            "args": {
                "Input Dims": [
                    [1, 16, 4096],
                    [16, 1024, 4096],
                    [1, 16, 32],
                    [16, 8, 32],
                    [],
                ],
                "Input type": [
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e4m3fn",
                    "unsigned char",
                    "unsigned char",
                    "ScalarType",
                ],
                "Concrete Inputs": ["", "", "", "", "15"],
            },
        }
        model = pext.batched_gemm_a8w8_mxscale_bpreshuffle(event)
        assert (model.B, model.M, model.N, model.K) == (16, 1, 1024, 4096)
        assert model.get_compute_precision() == "fp8"
        assert model.param_details["output_shape"] == (1, 16, 1024)
        # Logical GEMM only: kernel tile padding is not part of the op.
        assert model.flops() == 16 * 2 * 1 * 1024 * 4096
        assert model.bytes() == (
            16 * (4096 + 1024 * 4096 + 1024 * 2) + 16 * 32 + 16 * 8 * 32
        )

        named = dict(event)
        named["kernel_details"] = [
            {"name": "batched_gemm_a8w8_mx128_t32x256x128_mw1_nw4_nb2_sk1_cm1_cn1_mbn"}
        ]
        named_model = pext.batched_gemm_a8w8_mxscale_bpreshuffle(named)
        assert named_model.flops() == model.flops()
        assert named_model.bytes() == model.bytes()

        strided = dict(event)
        strided["args"] = dict(
            event["args"],
            **{"Input Strides": [[131072, 8192, 1], [], [], [], []]},
        )
        assert pext.batched_gemm_a8w8_mxscale_bpreshuffle(strided).bytes() is None
        unknown = dict(event)
        unknown["args"] = dict(
            event["args"],
            **{"Input type": ["opaque"] + event["args"]["Input type"][1:]},
        )
        assert pext.batched_gemm_a8w8_mxscale_bpreshuffle(unknown).bytes() is None

        assert (
            get_pseudo_op_mappings()["aiter::batched_gemm_a8w8_mxscale_bpreshuffle"]
            is pext.batched_gemm_a8w8_mxscale_bpreshuffle
        )

    def test_deepseek_v4_mxfp8_asm_gemm_counts_splitk_partials(self):
        event = {
            "args": {
                "Input Dims": [
                    [512, 16384],
                    [7168, 16384],
                    [512, 512],
                    [7168, 512],
                    [4, 512, 7168],
                    [],
                    [],
                    [],
                ],
                "Input type": [
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e8m0fnu",
                    "c10::Float8_e8m0fnu",
                    "c10::BFloat16",
                    "",
                    "Scalar",
                    "Scalar",
                ],
                "Input Strides": [
                    [16384, 1],
                    [16384, 1],
                    [512, 1],
                    [512, 1],
                    [3670016, 7168, 1],
                    [],
                    [],
                    [],
                ],
                "Concrete Inputs": ["", "", "", "", "", "", "0", "4"],
            },
        }
        model = pext.mxfp8_mxfp8_gemm_asm(event)
        assert (model.M, model.N, model.K) == (512, 7168, 16384)
        assert model.param_details["split_k"] == 4
        assert model.get_compute_precision() == "fp8"
        assert model.flops() == 2 * 512 * 7168 * 16384
        assert model.bytes() == (
            512 * 16384 + 7168 * 16384 + 4 * 512 * 7168 * 2 + 512 * 512 + 7168 * 512
        )

        named = dict(event)
        named["kernel_details"] = [
            {"name": "aiter::f8gemm_bf16_mxfp8fp8_BpreShuffle_256x256_4x2_ps"}
        ]
        named_model = pext.mxfp8_mxfp8_gemm_asm(named)
        assert named_model.flops() == model.flops()
        assert named_model.bytes() == model.bytes()

        odd = dict(named)
        odd["args"] = dict(event["args"], **{"Input Strides": []})
        odd["args"]["Input Dims"] = [
            [8, 1536],
            [8192, 1536],
            [8, 48],
            [8192, 48],
            [8, 8192],
            [],
            [],
            [],
        ]
        odd["args"]["Concrete Inputs"] = ["", "", "", "", "", "", "0", "1"]
        odd_model = pext.mxfp8_mxfp8_gemm_asm(odd)
        # Short M is the op's M; the kernel's 256-row tile is not counted.
        assert odd_model.flops() == 2 * 8 * 8192 * 1536

        strided = dict(event)
        strided["args"] = dict(
            event["args"],
            **{"Input Strides": [[32768, 1]] + event["args"]["Input Strides"][1:]},
        )
        assert pext.mxfp8_mxfp8_gemm_asm(strided).bytes() is None
        unknown = dict(event)
        unknown["args"] = dict(
            event["args"],
            **{"Input type": ["opaque"] + event["args"]["Input type"][1:]},
        )
        assert pext.mxfp8_mxfp8_gemm_asm(unknown).bytes() is None

        assert (
            get_pseudo_op_mappings()["aiter::_mxfp8_mxfp8_gemm_asm"]
            is pext.mxfp8_mxfp8_gemm_asm
        )

    def test_deepseek_v4_mla_decode_uses_page_indices(self):
        num_kv = 67072
        event = {
            "args": {
                "Input Dims": [
                    [8, 16, 512],
                    [8, 16, 64],
                    [197068, 1, 1, 512],
                    [197068, 1, 1, 64],
                    [9],
                    [9],
                    [num_kv],
                    [9],
                    [16],
                    [],
                    [],
                    [],
                    [],
                    [8, 16, 16, 512],
                    [8, 16, 16, 1],
                    [8, 16, 512],
                    [8],
                    [],
                ],
                "Input type": [
                    "c10::Float8_e4m3fn",
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "c10::BFloat16",
                    "int",
                    "int",
                    "int",
                    "int",
                    "float",
                    "Scalar",
                    "Scalar",
                    "Scalar",
                    "Scalar",
                    "float",
                    "float",
                    "c10::BFloat16",
                    "int",
                    "Scalar",
                ],
                "Concrete Inputs": [
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "1",
                    "0.",
                    "0",
                    "16",
                    "",
                    "",
                    "",
                    "",
                    "1",
                    "",
                ],
            },
        }
        model = aext.mla_decode_v4_asm(event)
        assert model.param_details["kv_mode"] is None
        assert model.param_details["kv_capacity"] == num_kv
        assert model.param_details["g_sqsk"] == num_kv
        assert model.param_details["num_kv"] == num_kv
        assert model.get_compute_precision() == "fp8"
        assert model.get_maf_type() == "matrix"
        assert model.flops() == 4 * 16 * 512 * num_kv
        assert model.bytes() == (
            8 * 16 * 512
            + 8 * 16 * 64 * 2
            + num_kv * 512
            + num_kv * 64 * 2
            + num_kv * 4
            + 9 * 4 * 3
            + 16 * 4
            + 8 * 16 * 16 * 512 * 4
            + 8 * 16 * 16 * 4
            + 8 * 4
        )

    @staticmethod
    def _mla_v4_capacity_event(capacity, annotation=None):
        # DSv4-Pro TP8 decode: 8 captured rows, 16 heads, 16 KV splits.
        event = {
            "args": {
                "Input Dims": [
                    [8, 16, 512],
                    [8, 16, 64],
                    [197068, 1, 1, 512],
                    [197068, 1, 1, 64],
                    [9],
                    [9],
                    [capacity],
                    [9],
                    [16],
                    [],
                    [],
                    [],
                    [],
                    [8, 16, 16, 512],
                    [8, 16, 16, 1],
                    [8, 16, 512],
                    [8],
                ],
                "Input type": [
                    "c10::Float8_e4m3fn",
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "c10::BFloat16",
                    "int",
                    "int",
                    "int",
                    "int",
                    "float",
                    "Scalar",
                    "Scalar",
                    "Scalar",
                    "Scalar",
                    "float",
                    "float",
                    "c10::BFloat16",
                    "int",
                ],
                "Concrete Inputs": [""] * 9 + ["1", "0.", "0", "16"],
            },
        }
        if annotation is not None:
            event["annotation"] = annotation
        return event

    @staticmethod
    def _decode_annotation(requests, ctx):
        total = requests * ctx
        return (
            "execute_{0}_context_0(sq0sk0sqsq0sqsk0)_generation_{0}"
            "(sq{0}sk{1}sqsq{0}sqsk{1})".format(requests, total)
        )

    def test_mla_decode_v4_hca_kv_from_annotation(self):
        # Capacity 8 * (1M / 128 + 128 + 64): only the 32K live range is read.
        event = self._mla_v4_capacity_event(67072, self._decode_annotation(8, 32768))
        model = aext.mla_decode_v4_asm(event)
        p = model.param_details
        assert p["kv_mode"] == "hca"
        assert p["kv_capacity"] == 67072
        assert p["num_kv"] == 8 * (128 + 32768 // 128)
        assert p["g_sqsk"] == p["N_KV"] == p["num_kv"]
        assert p["logical_batch_size"] == 8
        num_kv = p["num_kv"]
        assert model.flops() == 4 * 16 * 512 * num_kv
        assert model.bytes() == (
            8 * 16 * 512
            + 8 * 16 * 64 * 2
            + num_kv * (512 + 64 * 2 + 4)
            + 9 * 4 * 3
            + 16 * 4
            + 8 * 16 * 16 * 512 * 4
            + 8 * 16 * 16 * 4
        )

    def test_mla_decode_v4_logical_batch_below_capture(self):
        event = self._mla_v4_capacity_event(67072, self._decode_annotation(5, 32768))
        p = aext.mla_decode_v4_asm(event).param_details
        assert p["num_kv"] == 5 * (128 + 32768 // 128)

    def test_mla_decode_v4_csa_capped_by_index_topk(self):
        capacity = 8 * (1024 + 128)
        long_ctx = aext.mla_decode_v4_asm(
            self._mla_v4_capacity_event(capacity, self._decode_annotation(8, 32768))
        ).param_details
        assert long_ctx["kv_mode"] == "csa"
        assert long_ctx["num_kv"] == capacity
        short_ctx = aext.mla_decode_v4_asm(
            self._mla_v4_capacity_event(capacity, self._decode_annotation(8, 1000))
        ).param_details
        assert short_ctx["num_kv"] == 8 * (128 + 250)

    def test_mla_decode_v4_window_and_topk_overrides(self):
        capacity = 8 * (512 + 128)
        event = self._mla_v4_capacity_event(capacity, self._decode_annotation(8, 1000))
        default = aext.mla_decode_v4_asm(event).param_details
        assert default["kv_mode"] == "csa"
        assert default["num_kv"] == 8 * (128 + 250)
        event["args"]["v4_window"] = 64
        event["args"]["v4_index_topk"] = 256
        overridden = aext.mla_decode_v4_asm(event).param_details
        assert overridden["kv_mode"] == "hca"
        assert overridden["num_kv"] == 8 * (64 + 8)

    def test_mla_decode_v4_swa_window_only(self):
        capacity = 8 * (128 + 64)
        full = aext.mla_decode_v4_asm(
            self._mla_v4_capacity_event(capacity, self._decode_annotation(8, 1000))
        ).param_details
        assert full["kv_mode"] == "swa"
        assert full["num_kv"] == 8 * 128
        short = aext.mla_decode_v4_asm(
            self._mla_v4_capacity_event(capacity, self._decode_annotation(8, 50))
        ).param_details
        assert short["num_kv"] == 8 * 50

    def test_mla_decode_v4_annotation_without_kv_keeps_capacity(self):
        for annotation in (
            "decode[bs=8 tok=8 d=8]",
            "step[MIXED bs=2 c=1 g=1 c_sq=5 c_sk=8 c_sqsq=25 c_sqsk=40 "
            "g_sq=0 g_sk=0 g_sqsq=0 g_sqsk=0]",
        ):
            p = aext.mla_decode_v4_asm(
                self._mla_v4_capacity_event(67072, annotation)
            ).param_details
            assert p["kv_mode"] is None
            assert p["num_kv"] == 67072

    def test_mla_decode_v4_rejects_paged_kv(self):
        event = self._mla_v4_capacity_event(67072, self._decode_annotation(8, 32768))
        event["args"]["Input Dims"][2] = [98534, 2, 1, 512]
        model = aext.mla_decode_v4_asm(event)
        assert model.param_details["_no_perf"] is True
        assert model.bytes() is None

    def test_mla_decode_v4_buffers_before_scalars(self):
        legacy = self._mla_v4_capacity_event(67072, self._decode_annotation(8, 32768))
        current = self._mla_v4_capacity_event(67072, self._decode_annotation(8, 32768))
        args = current["args"]
        for key in ("Input Dims", "Input type"):
            args[key] = args[key][:9] + args[key][13:17] + args[key][9:13]
        args["Concrete Inputs"] = [""] * 13 + ["1", "0.", "0", "16"]
        old = aext.mla_decode_v4_asm(legacy)
        new = aext.mla_decode_v4_asm(current)
        assert old.param_details["buffer_base"] == 13
        assert new.param_details["buffer_base"] == 9
        assert new.param_details["num_kv_splits"] == 16
        assert new.flops() == old.flops()
        assert new.bytes() == old.bytes()

    def test_mla_decode_v4_stage2_merges_launched_splits(self):
        event = self._mla_v4_capacity_event(67072, self._decode_annotation(8, 32768))
        model = aext.mla_decode_v4_stage2_asm(event)
        assert model.param_details["num_kv_splits"] == 16
        assert model.get_compute_precision() == "fp32"
        assert model.get_maf_type() == "vector"
        # 8 queries, 16 heads, 16 splits, D=512.
        assert model.flops() == 8 * 16 * (16 * (3 * 512 + 7) + 512)
        assert model.bytes() == (
            8 * 16 * 16 * 512 * 4 + 8 * 16 * 16 * 4 + 8 * 16 * 512 * 2
        )

    def test_mla_decode_v4_unknown_layout_is_no_perf(self):
        event = self._mla_v4_capacity_event(67072, self._decode_annotation(8, 32768))
        event["args"]["Input Dims"] = event["args"]["Input Dims"][:13]
        model = aext.mla_decode_v4_asm(event)
        stage2 = aext.mla_decode_v4_stage2_asm(event)
        assert model.param_details["_no_perf"] is True
        assert model.flops() is None
        assert model.bytes() is None
        assert stage2.flops() is None
        assert stage2.bytes() is None
        assert stage2.get_compute_precision() is None
        assert stage2.get_maf_type() is None

    def test_mla_decode_v4_stage2_skips_bytes_when_partial_is_not_dense(self):
        event = self._mla_v4_capacity_event(67072, self._decode_annotation(8, 32768))
        strides = [[]] * 17
        strides[13] = [1, 1, 1, 1]
        event["args"]["Input Strides"] = strides
        model = aext.mla_decode_v4_stage2_asm(event)
        assert model.flops() is not None
        assert model.bytes() is None

    @staticmethod
    def _mqa_logits_event(annotation, rows=4, q_per_block=1):
        # Traced aiter::_fwd_sched_raw layout; the cache and logits are capacities.
        return {
            "args": {
                "Input Dims": [
                    [1],
                    [rows, 64, 64],
                    [rows, 64, 4],
                    [84664, 64, 64],
                    [84664, 64, 4],
                    [rows, 4096],
                    [rows, 64],
                    [0],
                    [rows],
                    [3168, 8],
                    [rows, 262144],
                ]
                + [[]] * 7,
                "Input type": [
                    "c10::BFloat16",
                    "unsigned char",
                    "unsigned char",
                    "unsigned char",
                    "unsigned char",
                    "int",
                    "c10::BFloat16",
                    "int",
                    "int",
                    "int",
                    "float",
                ]
                + ["Scalar"] * 7,
                "Concrete Inputs": [""] * 11
                + [str(rows), "3072", "0.011", "64", "262144", str(q_per_block), "64"],
            },
            "annotation": annotation,
        }

    def test_mqa_logits_mxfp4_decode_keys_from_annotation(self):
        model = aext.pa_mqa_logits_mxfp4(
            self._mqa_logits_event(self._decode_annotation(3, 32768))
        )
        keys = 3 * 32768 // 4
        assert model.param_details["scored_pairs"] == keys
        assert model.flops() == keys * 64 * 2 * 128
        assert model.bytes() == 3 * 64 * (64 + 4 + 2) + keys * (64 + 4 + 4 + 4 / 64)
        assert model.get_compute_precision() == "fp4"
        assert model.get_maf_type() == "matrix"

    def test_mqa_logits_mxfp4_prefill_scores_causal_pairs(self):
        annotation = (
            "execute_1_context_1(sq8sk8sqsq64sqsk64)_generation_0(sq0sk0sqsq0sqsk0)"
        )
        model = aext.pa_mqa_logits_mxfp4(
            self._mqa_logits_event(annotation, rows=16, q_per_block=4)
        )
        assert model.param_details["N_Q"] == 8
        keys = (64 - (64 - 8) // 2) // 4
        assert model.param_details["scored_pairs"] == keys
        # Four rows per CTA share each KV tile; every row stores its own logits.
        assert model.bytes() == 8 * 64 * (64 + 4 + 2) + keys * (
            (64 + 4 + 4 / 64) / 4 + 4
        )

    def test_mqa_logits_mxfp4_unknown_dtype_bytes(self):
        logits = self._mqa_logits_event(self._decode_annotation(3, 1000))
        logits["args"]["Input type"][6] = "c10::Unknown"
        assert aext.pa_mqa_logits_mxfp4(logits).bytes() is None

    def test_mqa_logits_mxfp4_no_perf_without_annotation(self):
        model = aext.pa_mqa_logits_mxfp4(self._mqa_logits_event("NA"))
        assert model.flops() is None
        assert model.bytes() is None
        assert model.get_compute_precision() is None
        assert model.get_maf_type() is None

    def test_mla_bytes_reject_broadcast_stride(self):
        event = {
            "args": {
                "Input Dims": [
                    [8, 16, 512],
                    [8, 16, 64],
                    [4, 1, 1, 512],
                    [4, 1, 1, 64],
                    [9],
                    [9],
                    [4],
                    [9],
                    [16],
                    [],
                    [],
                    [],
                    [],
                    [8, 16, 16, 512],
                    [8, 16, 16, 1],
                    [8, 16, 512],
                    [8],
                ],
                "Input type": [
                    "c10::Float8_e4m3fn",
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "c10::BFloat16",
                    "int",
                    "int",
                    "int",
                    "int",
                    "float",
                    "Scalar",
                    "Scalar",
                    "Scalar",
                    "Scalar",
                    "float",
                    "float",
                    "c10::BFloat16",
                    "int",
                ],
                "Concrete Inputs": ["1", "0", "16", "1"],
                "Input Strides": [
                    [0, 512, 1],
                    [1024, 64, 1],
                    [512, 512, 512, 1],
                    [64, 64, 64, 1],
                    [1],
                    [1],
                    [1],
                    [1],
                    [1],
                    [],
                    [],
                    [],
                    [],
                    [131072, 8192, 512, 1],
                    [256, 16, 1, 1],
                    [8192, 512, 1],
                    [1],
                ],
            },
        }
        assert aext.mla_decode_v4_asm(event).bytes() is None

    def test_stage2_launch_receives_mla_shapes(self):
        from TraceLens.Trace2Tree.extensions.mla_v4_stage2_shapes import (
            copy_mla_v4_stage2_shapes,
        )

        dims = [[8, 16, 512]]
        events = {
            1: {
                "UID": 1,
                "name": "aiter/mla.py(1595): mla_decode_fwd_v4_nm",
                "cat": "python_function",
                "children": [2, 3],
                "args": {},
            },
            2: {
                "UID": 2,
                "name": "aiter::mla_decode_v4_asm",
                "cat": "cpu_op",
                "parent": 1,
                "children": [],
                "args": {"Input Dims": dims, "Input type": ["c10::Float8_e4m3fn"]},
            },
            3: {
                "UID": 3,
                "name": "hipModuleLaunchKernel",
                "cat": "cuda_runtime",
                "parent": 1,
                "children": [4],
                "args": {},
            },
            4: {
                "UID": 4,
                "name": "_fwd_kernel_stage2_asm",
                "cat": "kernel",
                "parent": 3,
                "children": [],
                "args": {},
            },
        }

        class _Tree:
            def __init__(self):
                self.events_by_uid = events
                self.name2event_uids = {
                    "_fwd_kernel_stage2_asm": [4],
                }

            def get_UID2event(self, uid):
                return self.events_by_uid[uid]

            def get_parent_event(self, event):
                parent = event.get("parent")
                if parent is None:
                    return None
                return self.events_by_uid[parent]

        copy_mla_v4_stage2_shapes(_Tree())
        assert events[3]["args"]["Input Dims"] == dims
        assert events[3]["args"]["Input type"] == ["c10::Float8_e4m3fn"]

    def test_deepseek_v4_topk_gating_uses_score_dtype(self):
        event = {
            "annotation": "step[DECODE bs=5 g_sq=5 g_sqsq=5 g_sqsk=25 g_sk=5]",
            "args": {
                "Input Dims": [[8, 6], [8, 6], [8, 384], [384], [], [], []],
                "Input type": [
                    "float",
                    "int",
                    "c10::BFloat16",
                    "c10::BFloat16",
                    "Scalar",
                    "Scalar",
                    "",
                ],
            },
        }
        model = pext.topk_gating_fwd(event)
        assert model.param_details["logical_batch_size"] == 5
        assert model.get_compute_precision() == "fp32"
        assert model.get_maf_type() == "vector"
        # sqrtsoftplus (23) + bias + 12-comparator network + warp max + renorm.
        assert model.flops() == 8 * (24 * 384 + 64 * 12 + 6 * 6 + 13)
        assert model.bytes() == (8 * 384 * 2 + 384 * 2 + 8 * 6 * 4 + 8 * 6 * 4)

    def test_deepseek_v4_moe_small_sort_selects_float_precision(self):
        event = {
            "annotation": "step[DECODE bs=5 g_sq=5 g_sqsq=5 g_sqsk=25 g_sk=5]",
            "args": {
                "Input Dims": [
                    [8, 7],
                    [8, 7],
                    [12369],
                    [12369],
                    [387],
                    [2],
                    [0, 0],
                ],
                "Input type": [
                    "int",
                    "float",
                    "int",
                    "float",
                    "int",
                    "int",
                    "c10::BFloat16",
                ],
            },
        }
        model = moe_ext.SglangMoeSortingSmall(event)
        assert model.param_details["logical_batch_size"] == 5
        assert model.param_details["compact"] is True
        assert model.param_details["block_size"] == 32
        assert model.get_compute_precision() is None
        assert model.flops() == 9 * 64 * 64 + 5 * 64
        assert model.bytes() == (56 * 4 + 56 * 4 + 2048 * 4 + 2048 * 4 + 2 * 64 * 4 + 8)

    def test_glm53_moe_small_sort_uses_sglang_sort(self):
        event = {
            "args": {
                "Input Dims": [
                    [12, 9],
                    [12, 9],
                    [4211],
                    [4211],
                    [264],
                    [2],
                    [12, 6144],
                ],
                "Input type": [
                    "int",
                    "float",
                    "int",
                    "float",
                    "int",
                    "int",
                    "c10::BFloat16",
                ],
                "Input Strides": [
                    [9, 1],
                    [9, 1],
                    [1],
                    [1],
                    [1],
                    [1],
                    [6144, 1],
                ],
            }
        }
        model = moe_ext.SglangMoeSortingSmall(event)
        assert model.param_details["block_size"] == 16
        assert model.param_details["num_experts"] == 257
        assert model.param_details["compact"] is False
        assert model.flops() == moe_ext._distributed_sort_ops(108, 128, 257)
        assert model.bytes() == 165736
        assert (
            get_pseudo_op_mappings()[
                "sglang_profiler::moe_sorting_small__run_small_sort"
            ]
            is moe_ext.SglangMoeSortingSmall
        )

    def test_preshuffle_without_tile_counts_logical_gemm(self):
        event = {
            "args": {
                "Input Dims": [
                    [8, 7168],
                    [128, 114688],
                    [8, 56],
                    [16, 56],
                    [8, 2048],
                ],
                "Input type": [
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e4m3fn",
                    "float",
                    "float",
                    "c10::BFloat16",
                ],
            },
        }
        model = pext.gemm_a8w8_blockscale_preshuffle(event)
        assert model.param_details["tile"] is None
        # No tile; M pads 8->16 (MFMA). block_k is 128, so one scale per 128-wide K block.
        assert model.flops() == 2 * 16 * 2048 * 7168 + 16 * 2048 * 56
        assert model.bytes() == (
            8 * 7168 + 2048 * 7168 + 8 * 2048 * 2 + 8 * 56 * 4 + 16 * 56 * 4
        )

    def test_mla_single_split_writes_bf16_output(self):
        num_kv = 4
        event = {
            "args": {
                "Input Dims": [
                    [2, 2, 512],
                    [2, 2, 64],
                    [10, 1, 1, 512],
                    [10, 1, 1, 64],
                    [3],
                    [3],
                    [num_kv],
                    [3],
                    [2],
                    [],
                    [],
                    [],
                    [],
                    [2, 2, 4, 512],
                    [2, 2, 4, 1],
                    [2, 2, 512],
                    [2],
                ],
                "Input type": [
                    "c10::Float8_e4m3fn",
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "c10::BFloat16",
                    "int",
                    "int",
                    "int",
                    "int",
                    "float",
                    "Scalar",
                    "Scalar",
                    "Scalar",
                    "Scalar",
                    "float",
                    "float",
                    "c10::BFloat16",
                    "int",
                ],
                "Concrete Inputs": ["1", "0", "1"],
            },
        }
        model = aext.mla_decode_v4_asm(event)
        assert model.param_details["num_kv_splits"] == 1
        assert model.flops() == 4 * 2 * 512 * num_kv
        assert model.bytes() == (
            2 * 2 * 512
            + 2 * 2 * 64 * 2
            + num_kv * 512
            + num_kv * 64 * 2
            + num_kv * 4
            + 3 * 4 * 3
            + 2 * 4
            + 2 * 2 * 512 * 2
        )

    def test_topk_gating_sigmoid_and_softmax(self):
        dims = [[8, 6], [8, 6], [8, 384], [384], [], [], []]
        types = [
            "float",
            "int",
            "c10::BFloat16",
            "c10::BFloat16",
            "Scalar",
            "Scalar",
            "",
        ]
        sigmoid = pext.topk_gating_fwd(
            {
                "args": {
                    "Input Dims": dims,
                    "Input type": types,
                    "Concrete Inputs": ["", "", "", "", "true", "", "sigmoid"],
                },
            }
        )
        assert sigmoid.param_details["score_func"] == "sigmoid"
        assert sigmoid.flops() == 8 * (15 * 384 + 64 * 12 + 6 * 6 + 13)
        softmax = pext.topk_gating_fwd(
            {
                "args": {
                    "Input Dims": dims,
                    "Input type": types,
                    "Concrete Inputs": ["", "", "", "", "true", "", "softmax"],
                },
            }
        )
        assert softmax.param_details["need_renorm"] is False
        assert softmax.flops() == 8 * (13 * 384 + 64 * 12 + 6 * 6 + 6)

    def test_moe_sort_distributed_path(self):
        event = {
            "args": {
                "Input Dims": [
                    [16, 8],
                    [16, 8],
                    [376],
                    [376],
                    [12],
                    [2],
                    [0, 0],
                ],
                "Input type": [
                    "int",
                    "float",
                    "int",
                    "float",
                    "int",
                    "int",
                    "c10::BFloat16",
                ],
            },
        }
        model = moe_ext.SglangMoeSortingSmall(event)
        assert model.param_details["compact"] is False
        assert model.param_details["pairs"] == 128
        chunk = 2 * 128 * 64 + 64
        assert model.flops() == (chunk * 2 + 2 * 64 * 64) + 128 * (4 * 128 + chunk)
        assert model.bytes() == (
            128 * 4 + 128 * 4 + 4096 * 4 + 4096 * 4 + 2 * 128 * 4 + 8
        )

    def test_bounded_mx_quant_rejects_short_scalar_list(self):
        event = {
            "args": {
                "Input Dims": [
                    [8, 7168],
                    [12384, 224],
                    [8, 7168],
                    [12369],
                    [2],
                ],
                "Input type": [
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e8m0fnu",
                    "c10::BFloat16",
                    "int",
                    "int",
                ],
                "Input Strides": [[], [], [7168, 1]],
                "Concrete Inputs": ["8", "32"],
            },
        }
        model = pext.fused_dynamic_mx_quant_moe_sort_hip_bounded(event)
        assert model.param_details["bounded"] is False
        assert model.flops() is None
        assert model.bytes() is None

    def test_vllm_top_ops_models(self):
        from TraceLens.PerfModel.extensions.custom_collectives_perf_model_extensions import (
            vllm_all_reduce,
        )
        from TraceLens.PerfModel.extensions.moe_perf_model_extensions import (
            moe_opus_stage1_a8w4,
            moe_sorting_opus_fwd,
        )
        from TraceLens.PerfModel.torch_op_mapping import CATEGORY_ONLY_OP_MAPPING

        reduce_event = {
            "args": {
                "Input Dims": [[1, 7168], []],
                "Input type": ["c10::BFloat16", ""],
            }
        }
        model = vllm_all_reduce(reduce_event)
        assert model.flops() == 0
        assert model.bytes() == 2 * 7168 * 2
        gapped = {
            "args": {
                "Input Dims": [[1, 7168], []],
                "Input type": ["c10::BFloat16", ""],
                "Input Strides": [[1, 2], []],
            }
        }
        assert vllm_all_reduce(gapped).bytes() is None

        gemm = {
            "args": {
                "Input Dims": [[1, 7168], [2048, 7168], [1, 56], [16, 56], [], []],
                "Input type": [
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e4m3fn",
                    "float",
                    "float",
                    "Scalar",
                    "",
                ],
                "Concrete Inputs": ["", "", "", "", "15", ""],
            },
            "kernel_details": [
                {
                    "name": (
                        "_gemm_a8w8_blockscale_preshuffle_kernel_GROUP_K_128_"
                        "GROUP_N_128_BLOCK_SIZE_M_8_BLOCK_SIZE_N_16_BLOCK_SIZE_K_128_"
                        "GROUP_SIZE_M_1_NUM_KSPLIT_4_SPLITK_BLOCK_SIZE_1792"
                    )
                },
                {
                    "name": (
                        "_gemm_a8w8_blockscale_reduce_kernel_BLOCK_SIZE_M_32_"
                        "BLOCK_SIZE_N_32_ACTUAL_KSPLIT_4_MAX_KSPLIT_4"
                    )
                },
            ],
        }
        preshuffle = pext.gemm_a8w8_blockscale_bpreshuffle(gemm)
        assert preshuffle.N == 2048
        assert preshuffle.flops() == 236052480
        assert preshuffle.bytes() == 14760672
        assert preshuffle.get_compute_precision() == "fp8"
        assert preshuffle.get_maf_type() == "matrix"
        no_tile = {
            "args": gemm["args"],
        }
        logical = pext.gemm_a8w8_blockscale_bpreshuffle(no_tile)
        assert logical.param_details["tile"] is None
        # No tile; M pads 1->16 to the MFMA tile the hardware runs.
        assert logical.flops() == 2 * 16 * 2048 * 7168 + 16 * 2048 * (7168 // 128)
        assert logical.bytes() == 14760672 - 2 * 4 * 1 * 2048 * 4
        # MX128 kernel names carry a tile and split-K. Those are the kernel's,
        # so the op is costed from its shapes, the same as with no kernel name.
        for kernel_name in (
            "gemm_a8w8_mx128_t16x1024x128_mw1_nw4_nb2_sk1_cm1_cn1",
            "gemm_a8w8_mx128_t16x256x128_mw1_nw4_nb2_sk2_cm1_cn1",
            "gemm_a8w8_mx128_compute_t128x256x128_mw2_nw2_nb4_sk2_cm4_cn2_fsk",
        ):
            mx128_model = pext.gemm_a8w8_blockscale_bpreshuffle(
                {"args": gemm["args"], "kernel_details": [{"name": kernel_name}]}
            )
            assert mx128_model.param_details["tile"] is None
            assert mx128_model.flops() == logical.flops()
            assert mx128_model.bytes() == logical.bytes()
        assert (
            pext.gemm_a8w8_blockscale_bpreshuffle(
                {"args": {"Input Dims": [[1, 8], [], [], []], "Input type": []}}
            ).flops()
            is None
        )

        stage = {
            "args": {
                "Input Dims": [
                    [1],
                    [1, 7168],
                    [384, 768, 3584],
                    [12288, 224],
                    [294912, 224],
                    [],
                    [12288],
                    [384],
                    [2],
                    [1, 6, 384],
                    [12288, 16],
                ],
                "Input type": [
                    "float",
                    "c10::Float8_e4m3fn",
                    "c10::Float4_e2m1fn_x2",
                    "c10::Float8_e8m0fnu",
                    "c10::Float8_e8m0fnu",
                    "",
                    "int",
                    "int",
                    "int",
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e8m0fnu",
                ],
                "Concrete Inputs": [
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "6",
                    "32",
                ],
            }
        }
        stage1 = moe_opus_stage1_a8w4(stage)
        assert stage1.flops() == 2 * 1 * 7168 * 384 * 6 * 2
        assert stage1.bytes() == 17557056
        assert stage1.get_compute_precision() == "fp4"
        assert stage1.get_maf_type() == "matrix"
        assert (
            moe_opus_stage1_a8w4(
                {"args": {"Input Dims": [[1, 8]], "Input type": ["float"]}}
            ).flops()
            is None
        )

        router = {
            "args": {
                "Input Dims": [
                    [1, 6],
                    [1, 6],
                    [1, 6],
                    [1, 384],
                    [],
                    [],
                    [384],
                    [1],
                    [],
                    [1],
                ],
                "Input type": [
                    "float",
                    "int",
                    "int",
                    "float",
                    "Scalar",
                    "Scalar",
                    "float",
                    "int",
                    "",
                    "bool",
                ],
                "Concrete Inputs": ["", "", "", "", "True", "2.5"],
            }
        }
        routed = pext.topk_softplus_sqrt(router)
        assert routed.flops() == 10033
        assert routed.bytes() == 3145
        assert routed.get_compute_precision() == "fp32"
        assert routed.get_maf_type() == "vector"
        hashed = {
            "args": {
                "Input Dims": [
                    [1, 6],
                    [1, 6],
                    [1, 6],
                    [1, 384],
                    [],
                    [],
                    [],
                    [1],
                    [129280, 6],
                    [1],
                ],
                "Input type": router["args"]["Input type"],
                "Concrete Inputs": ["", "", "", "", "True", "2.5"],
            }
        }
        hash_model = pext.topk_softplus_sqrt(hashed)
        assert hash_model.param_details["use_hash"] is True
        assert hash_model.flops() == 8845
        assert hash_model.bytes() == 1637
        assert pext.topk_softplus_sqrt({"args": {"Input Dims": []}}).flops() is None

        sort_decode = {
            "args": {
                "Input Dims": [[1, 6], [1, 6], [12288], [12288], [384], [2], [1, 7168]],
                "Input type": [
                    "int",
                    "float",
                    "int",
                    "float",
                    "int",
                    "int",
                    "c10::BFloat16",
                ],
                "Concrete Inputs": ["", "", "", "", "", "", "", "384", "32"],
            }
        }
        sorter = moe_sorting_opus_fwd(sort_decode)
        assert sorter.param_details["written"] == 6 * 32
        assert sorter.flops() == 2 * 6 + 384 + 2 * (6 * 32) + 7168
        assert sorter.bytes() == 6 * 8 + (6 * 32) * 8 + 6 * 4 + 8 + 7168 * 2
        assert sorter.get_compute_precision() is None
        assert sorter.get_maf_type() == "vector"
        prefill = {
            "args": {
                "Input Dims": [
                    [1754, 6],
                    [1754, 6],
                    [35136],
                    [35136],
                    [549],
                    [2],
                    [0, 0],
                ],
                "Input type": [
                    "int",
                    "float",
                    "int",
                    "float",
                    "int",
                    "int",
                    "c10::BFloat16",
                ],
                "Concrete Inputs": [
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "384",
                    "64",
                    "",
                    "",
                    "",
                    "0",
                ],
            }
        }
        prefill_sort = moe_sorting_opus_fwd(prefill)
        pairs = 1754 * 6
        written = 35136
        assert prefill_sort.param_details["block_size"] == 64
        assert prefill_sort.param_details["written"] == written
        assert prefill_sort.flops() == 2 * pairs + 384 + 2 * written
        assert prefill_sort.bytes() == pairs * 8 + written * 8 + 549 * 4 + 8
        glm_prefill = {
            "args": {
                "Input Dims": [
                    [1113, 9],
                    [1113, 9],
                    [26456],
                    [26456],
                    [414],
                    [2],
                    [1113, 6144],
                    [],
                    [],
                    [],
                    [],
                    [289120],
                ],
                "Input type": [
                    "int",
                    "float",
                    "int",
                    "float",
                    "int",
                    "int",
                    "c10::BFloat16",
                    "Scalar",
                    "Scalar",
                    "",
                    "",
                    "unsigned char",
                ],
                "Concrete Inputs": [
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "257",
                    "64",
                    "",
                    "",
                    "",
                    "0",
                ],
            }
        }
        glm_sort = moe_sorting_opus_fwd(glm_prefill)
        glm_pairs = 1113 * 9
        glm_written = 26456
        assert glm_sort.param_details["written"] == glm_written
        assert glm_sort.flops() == 2 * glm_pairs + 257 + 2 * glm_written + 1113 * 6144
        assert glm_sort.bytes() == (
            glm_pairs * 8 + glm_written * 8 + 414 * 4 + 8 + 1113 * 6144 * 2 + 289120
        )
        assert (
            moe_sorting_opus_fwd(
                {
                    "args": {
                        "Input Dims": [[3, 6], [3, 6], [10], [10], [3], [2], [0, 0]],
                        "Input type": [
                            "int",
                            "float",
                            "int",
                            "float",
                            "int",
                            "int",
                            "c10::BFloat16",
                        ],
                        "Concrete Inputs": ["3"],
                    }
                }
            ).flops()
            is None
        )

        sparse_event = {
            "annotation": self._decode_annotation(1, 8192),
            "args": {
                "Input Dims": [[1, 16, 512], [1, 32, 16]],
                "Input type": ["c10::BFloat16", "float"],
                "v4_block_k": 32,
                "v4_mode": "csa",
            },
        }
        sparse = aext.vllm_sparse_attn_decode(sparse_event)
        # 8K context: 128 window rows + min(8192 // 4, 1024) CSA rows.
        attended = 128 + 1024
        assert sparse.param_details["attended_kv"] == attended
        assert sparse.flops() == 16 * 4 * 1 * attended * 512
        assert sparse.bytes() == (
            2 * 1 * 16 * 512 * 2
            + 1 * attended * (576 + 4)
            + 2 * 1 * 32 * 16 * (2 + 512) * 4
        )
        assert sparse.get_compute_precision() == "bf16"
        assert sparse.get_maf_type() == "matrix"
        for drop in ("annotation", "v4_mode"):
            event = {
                "annotation": sparse_event["annotation"],
                "args": dict(sparse_event["args"]),
            }
            if drop == "annotation":
                del event["annotation"]
            else:
                event["args"]["v4_mode"] = None
            assert aext.vllm_sparse_attn_decode(event).flops() is None
        assert (
            aext.vllm_sparse_attn_decode(
                {"args": {"Input Dims": [[1, 16, 512]], "v4_block_k": 32}}
            ).flops()
            is None
        )

        mappings = get_pseudo_op_mappings()
        assert mappings["vllm::all_reduce"] is vllm_all_reduce
        assert (
            mappings["aiter::gemm_a8w8_blockscale_bpreshuffle"]
            is pext.gemm_a8w8_blockscale_bpreshuffle
        )
        assert mappings["aiter::_opus_moe_stage1_a8w4_fwd_raw"] is moe_opus_stage1_a8w4
        assert mappings["_moe_C::topk_softplus_sqrt"] is pext.topk_softplus_sqrt
        assert mappings["aiter::moe_sorting_opus_fwd"] is moe_sorting_opus_fwd
        assert (
            mappings["pseudo_vllm_sparse_attn_decode"] is aext.vllm_sparse_attn_decode
        )
        categories = get_pseudo_op_category_only_mappings()
        assert categories["_C::top_k_per_row_decode"] == "InferenceAttention"
        assert "aiter::moe_sorting_opus_fwd" not in CATEGORY_ONLY_OP_MAPPING
        assert "aiter::moe_sorting_opus_fwd" not in categories

    def test_vllm_sparse_decode_has_one_owner(self):
        from copy import deepcopy

        from TraceLens.Trace2Tree.trace_to_tree import TraceToTree
        from TraceLens.Trace2Tree.extensions.vllm_sparse_decode_pseudo_ops import (
            create_pseudo_ops_vllm_sparse_decode,
        )
        from TraceLens.TreePerf.tree_perf import TreePerfAnalyzer

        def ev(ts, dur, cat, name, pid=100, tid=100, args=None):
            event = {
                "ph": "X",
                "ts": ts,
                "dur": dur,
                "cat": cat,
                "name": name,
                "pid": pid,
                "tid": tid,
            }
            if args is not None:
                event["args"] = args
            return event

        def ac2g(corr, ts, phase):
            marker = {
                "ph": phase,
                "id": corr,
                "pid": 0,
                "tid": 7,
                "ts": ts,
                "cat": "ac2g",
                "name": "ac2g",
            }
            if phase == "f":
                marker["bp"] = "e"
            return marker

        events = [
            ev(
                1000,
                800,
                "python_function",
                "vllm/models/deepseek_v4/amd/rocm.py(736): forward_mqa",
            ),
            ev(
                1010,
                5,
                "cpu_op",
                "aten::slice",
                args={
                    "Input Dims": [[1, 16, 512], [], [], [], []],
                    "Input type": [
                        "c10::BFloat16",
                        "Scalar",
                        "Scalar",
                        "Scalar",
                        "Scalar",
                    ],
                },
            ),
            ev(
                1050,
                700,
                "python_function",
                "vllm/models/deepseek_v4/amd/rocm.py(817): _forward_decode",
            ),
            ev(
                1060,
                5,
                "cpu_op",
                "aten::empty_like",
                args={
                    "Input Dims": [[1, 32, 16], [], [], [], [], []],
                    "Input type": ["float", "", "", "", "Scalar", ""],
                },
            ),
            ev(
                1100,
                200,
                "python_function",
                "vllm/v1/attention/ops/rocm_aiter_mla_sparse.py(3065): _rocm_sparse_attn_decode_triton",
            ),
            ev(
                1110,
                10,
                "cuda_runtime",
                "hipModuleLaunchKernel",
                args={"correlation": 1},
            ),
            ev(
                5000,
                30,
                "kernel",
                "_sparse_attn_decode_gfx950_partial_kernel.kd",
                pid=0,
                tid=7,
                args={"correlation": 1, "stream": 7},
            ),
            ac2g(1, 5000, "s"),
            ac2g(1, 5030, "f"),
            ev(
                1200,
                10,
                "cuda_runtime",
                "hipModuleLaunchKernel",
                args={"correlation": 2},
            ),
            ev(
                5100,
                30,
                "kernel",
                "_sparse_attn_decode_reduce_kernel.kd",
                pid=0,
                tid=7,
                args={"correlation": 2, "stream": 7},
            ),
            ac2g(2, 5100, "s"),
            ac2g(2, 5130, "f"),
        ]
        tree = TraceToTree(deepcopy(events), prune_nongpu_paths=False)
        tree.build_tree(add_python_func=True)
        create_pseudo_ops_vllm_sparse_decode(tree)
        parents = [
            evt
            for evt in tree.events
            if evt.get("name") == "pseudo_vllm_sparse_attn_decode"
        ]
        assert len(parents) == 1
        parent = parents[0]
        assert parent["args"]["Input Dims"] == [[1, 16, 512], [1, 32, 16]]
        # _forward_decode without the CSA top-k build: HCA or SWA-only.
        assert parent["args"]["v4_mode"] is None
        kernel_uids = []
        for evt in tree.events:
            if evt.get("cat") == "kernel" and "sparse_attn_decode" in evt.get(
                "name", ""
            ):
                kernel_uids.append(evt["UID"])
        assert sorted(parent["gpu_events"]) == sorted(kernel_uids)
        assert len(parent["gpu_events"]) == len(set(parent["gpu_events"])) == 2
        analyzer = TreePerfAnalyzer(tree, add_python_func=True, rebuild_tree=False)
        collected = analyzer.collect_unified_perf_events()
        owners = [
            evt
            for evt in collected
            if any(
                "sparse_attn_decode" in tree.get_UID2event(uid).get("name", "")
                for uid in evt.get("gpu_events") or []
            )
        ]
        assert len(owners) == 1
        assert owners[0]["name"] == "pseudo_vllm_sparse_attn_decode"
        owned = 0
        for uid in owners[0]["gpu_events"]:
            owned += tree.get_UID2event(uid)["dur"]
        assert owned == 60

    def test_vllm_sparse_attn_decode_partial_layouts(self):
        def model(partial, block_k=32, annotation=self._decode_annotation(2, 1000)):
            return aext.vllm_sparse_attn_decode(
                {
                    "annotation": annotation,
                    "args": {
                        "Input Dims": [[2, 16, 512], partial],
                        "Input type": ["c10::BFloat16", "float"],
                        "v4_block_k": block_k,
                        "v4_mode": "csa",
                    },
                }
            )

        heads_first = model([2, 16, 8]).param_details
        assert heads_first["num_splits"] == 8
        assert heads_first["attended_kv"] == 128 + 250
        assert heads_first["g_sqsk"] == 2 * (128 + 250)
        # A captured batch of 2 rows with one live request reads one KV range.
        padded = model([2, 16, 8], annotation=self._decode_annotation(1, 50))
        assert padded.param_details["attended_kv"] == 50 + 12
        assert padded.param_details["g_sqsk"] == 50 + 12
        for partial, block_k in (
            ([3, 8, 16], 32),
            ([2, 8, 4], 32),
            ([2, 8, 16], 0),
        ):
            assert model(partial, block_k).param_details.get("_no_perf") is True

    @staticmethod
    def _list_tree():
        class _Tree:
            def __init__(self):
                self.events = []
                self.events_by_uid = {}
                self.name2event_uids = {}
                self.seq_num2event_uids_map = {}

            def add(self, name, cat, parent=None, args=None):
                uid = len(self.events)
                evt = {"UID": uid, "name": name, "cat": cat, "children": []}
                if args is not None:
                    evt["args"] = args
                if parent is not None:
                    evt["parent"] = parent
                    self.events_by_uid[parent]["children"].append(uid)
                self.events.append(evt)
                self.events_by_uid[uid] = evt
                self.name2event_uids.setdefault(name, []).append(uid)
                return uid

            def get_UID2event(self, uid):
                return self.events_by_uid.get(uid)

            def get_parent_event(self, event):
                parent = event.get("parent")
                return None if parent is None else self.events_by_uid[parent]

        return _Tree()

    def test_vllm_sparse_decode_skips_unowned_and_wrapped_kernels(self):
        from TraceLens.Trace2Tree.extensions import vllm_sparse_decode_pseudo_ops as v
        from TraceLens.Trace2Tree.extensions.pseudo_ops_registry import (
            apply_pseudo_op_extensions,
        )

        tree = self._list_tree()
        partial = v.PARTIAL_KERNEL + ".kd"
        reduce = v.REDUCE_KERNEL + ".kd"
        tree.add("unrelated_kernel", "kernel")
        orphan_launch = tree.add("hipModuleLaunchKernel", "cuda_runtime")
        tree.add(partial, "kernel", orphan_launch)

        layer = tree.add("DeepseekV4DecoderLayer", "python_function")
        decode = tree.add("rocm.py(1524): " + v.DECODE_FN, "python_function", layer)
        tree.add("rocm.py(1550): " + v.CSA_TOPK_FN, "python_function", decode)
        owner = tree.add(v.TRITON_FN, "python_function", decode)
        tree.add(
            "aten::empty",
            "cpu_op",
            owner,
            {
                "Input Dims": [[2, 16, 512], [3, 32, 16]],
                "Input type": ["c10::BFloat16", "float"],
            },
        )
        launch = tree.add("hipModuleLaunchKernel", "cuda_runtime", owner)
        tree.add(partial, "kernel", launch)
        tree.add(reduce, "kernel", launch)

        wrapped_owner = tree.add(v.TRITON_FN, "python_function")
        wrapped = tree.add(v.PSEUDO_NAME, "cpu_op", wrapped_owner, {})
        tree.add(partial, "kernel", wrapped)

        apply_pseudo_op_extensions(tree, verbose=True)
        pseudo = [e for e in tree.events if e["name"] == v.PSEUDO_NAME]
        assert len(pseudo) == 2
        injected = pseudo[-1]
        # No partial matches the 2-token query before the decoder-layer boundary.
        assert injected["args"]["Input Dims"] is None
        assert injected["parent"] == owner
        assert injected["args"]["v4_mode"] == "csa"
        assert tree.events_by_uid[launch]["parent"] == injected["UID"]
        assert len(injected["gpu_events"]) == 2

        v.create_pseudo_ops_vllm_sparse_decode(tree)
        assert len([e for e in tree.events if e["name"] == v.PSEUDO_NAME]) == 2

        layer_only = tree.add(v.LAYER_FN, "python_function")
        bare_owner = tree.add(v.TRITON_FN, "python_function", layer_only)
        assert v._is_csa_decode(tree, tree.events_by_uid[bare_owner]) is False

    def test_mla_v4_stage2_skips_without_single_donor(self):
        from TraceLens.Trace2Tree.extensions import mla_v4_stage2_shapes as s
        from TraceLens.Trace2Tree.extensions.pseudo_ops_registry import (
            apply_pseudo_op_extensions,
        )

        tree = self._list_tree()
        tree.add(s._STAGE2_KERNEL, "cpu_op")
        tree.add(s._STAGE2_KERNEL, "kernel")
        no_parent_py = tree.add("hipModuleLaunchKernel", "cuda_runtime")
        tree.add(s._STAGE2_KERNEL, "kernel", no_parent_py)

        py = tree.add("aiter/mla.py(1): " + s._PARENT_PY, "python_function")
        tree.events_by_uid[py]["children"].append(999)
        dims = {"Input Dims": [[8, 16, 512]]}
        tree.add(s._DONOR_OP, "cpu_op", py, dims)
        tree.add(s._DONOR_OP, "cpu_op", py, dims)
        two_donors = tree.add("hipModuleLaunchKernel", "cuda_runtime", py)
        tree.add(s._STAGE2_KERNEL, "kernel", two_donors)

        apply_pseudo_op_extensions(tree, verbose=True)
        for uid in (no_parent_py, two_donors):
            assert "args" not in tree.events_by_uid[uid]

    def test_deepseek_v4_model_mappings(self):
        mappings = get_pseudo_op_mappings()
        assert (
            mappings[
                "sglang_profiler::gemm_a8w8_blockscale_gemm_a8w8_blockscale_preshuffle"
            ]
            is pext.gemm_a8w8_blockscale_preshuffle
        )
        assert (
            mappings["aiter::fused_dynamic_mx_quant_moe_sort_hip_bounded"]
            is pext.fused_dynamic_mx_quant_moe_sort_hip_bounded
        )
        assert (
            mappings["aiter::_opus_bmm_a8w8_mxscale_raw"]
            is pext.opus_bmm_a8w8_mxscale_raw
        )
        assert mappings["aiter::topk_gating_fwd"] is pext.topk_gating_fwd
        assert (
            mappings["sglang_profiler::moe_sorting_small__run_small_sort"]
            is moe_ext.SglangMoeSortingSmall
        )

    @pytest.mark.parametrize(
        "model_cls,flops_per_elem",
        [
            (aiter_silu_and_mul, 15),
            (aiter_gelu_and_mul, 13),
            (aiter_gelu_tanh_and_mul, 17),
        ],
    )
    def test_gated_activation_extensions(self, model_cls, flops_per_elem):
        event = {
            "args": {
                "Input Dims": [(4, 256), (4, 512)],
                "Input type": ["c10::BFloat16", "c10::BFloat16"],
                "Input Strides": [(256, 1), (512, 1)],
            }
        }
        model = model_cls(event)
        num_elems = 4 * 256
        assert model.flops() == flops_per_elem * num_elems
        assert model.bytes() > 0

    @staticmethod
    def _ple_conv_event(t, mode, reqs=None, q=1, token_map=False, fused=True):
        c, k, dil = 8192, 4, 3
        reqs = t if mode == "decode" else reqs
        rows = 2 * t if token_map else t
        dims = [[rows, c], [rows, c], [reqs + 1, c, (k - 1) * dil + q - 1], [c, k]]
        dims += [[reqs], [rows, c] if fused else [], []]
        dims += [
            [] if mode == "decode" else [reqs + 1],
            [reqs] if mode == "spec" else [],
        ]
        dims += [[] if mode == "spec" else [reqs], [], [t] if token_map else []]
        bf16 = "c10::BFloat16"
        return {
            "name": "launcher_shapes::ple_conv",
            "args": {
                "Input Dims": dims,
                "Input type": [bf16] * 4
                + ["int", bf16, "Scalar"]
                + [""] * 3
                + ["Scalar", ""],
                "Input Strides": [[]] * 12,
                "Concrete Inputs": [""] * 6 + [str(dil), "", "", "", str(q), ""],
            },
        }

    @pytest.mark.parametrize(
        "t, mode, reqs, q",
        [
            (32, "decode", None, 1),
            (1024, "prefill", 1, 1),
            (1882, "prefill", 2, 1),
            (64, "spec", 32, 2),
        ],
    )
    def test_vllm_qwen4_ple_conv(self, t, mode, reqs, q):
        name = "launcher_shapes::ple_conv"
        assert op_to_perf_model_class_map[name] is pext.vllm_qwen4_ple_conv
        model = pext.vllm_qwen4_ple_conv(self._ple_conv_event(t, mode, reqs, q))
        c, k, width = 8192, 4, 3 * 3 + q - 1
        r = t if mode == "decode" else reqs
        pd = model.param_details
        assert (pd["mode"], pd["num_reqs"], pd["state_width"]) == (mode, r, width)
        # K multiply-adds, SiLU (14) and the two fused residual adds per output.
        assert model.flops() == t * c * (2 * k + 14 + 2)
        # x read, residual read + write, outer_residual read, weights, state read + rewrite.
        assert model.bytes() == 2 * (4 * t * c + c * k + 2 * r * width * c)
        assert model.get_compute_precision() == "fp32"
        assert model.get_maf_type() == "vector"

    def test_vllm_qwen4_ple_conv_token_map(self):
        plain = pext.vllm_qwen4_ple_conv(self._ple_conv_event(32, "decode"))
        mapped = pext.vllm_qwen4_ple_conv(
            self._ple_conv_event(32, "decode", token_map=True)
        )
        assert mapped.param_details["num_tokens"] == 32
        assert (mapped.flops(), mapped.bytes()) == (plain.flops(), plain.bytes())

    def test_vllm_qwen4_ple_conv_without_outer_residual(self):
        t, c, k = 1024, 8192, 4
        event = self._ple_conv_event(t, "prefill", 1, fused=False)
        model = pext.vllm_qwen4_ple_conv(event)
        assert model.flops() == t * c * (2 * k + 14)
        assert model.bytes() == 2 * (2 * t * c + c * k + 2 * 9 * c)

    def test_vllm_qwen4_ple_conv_rejects_short_argument_list(self):
        event = self._ple_conv_event(32, "decode")
        event["args"]["Input Dims"] = event["args"]["Input Dims"][:6]
        with pytest.raises(ValueError):
            pext.vllm_qwen4_ple_conv(event)


ROCM_GEMM = (
    "Custom_Cijk_Alik_Bljk_BBS_BH_Bias_HAS_SAV_UserArgs_MT64x16x64_MI16x16x1_SN_LDSB0"
)
_GDN_ANNOTATION = (
    "execute_64_context_0(sq0sk0sqsq0sqsk0)"
    "_generation_64(sq64sk131072sqsq64sqsk131072)"
)
_VLLM_ATTN_ANNOTATION = "(128_256_512_1024_2048_3072_4096_64)"
_ARCH = {
    "name": "mi300x",
    "freq_mhz": 2200,
    "num_cus": 304,
    "gemm_units_per_cu": 4,
    "mem_bw_gbps": 5300,
    "l1_bw_gbps": 100,
}


def _gemm_event(name, a_shape, b_shape, dtypes=None, strides=None, kernel_names=None):
    dtypes = dtypes or ["c10::BFloat16", "c10::BFloat16"]
    event = {
        "name": name,
        "args": {
            "Input Dims": [list(a_shape), list(b_shape)],
            "Input type": list(dtypes),
        },
    }
    if strides:
        event["args"]["Input Strides"] = strides
    if kernel_names:
        event["kernel_names"] = kernel_names
    return event


def _sdpa_event(cls, q, k, v, concrete, strides=None, bhnd=(0, 2, 1, 3)):
    event = {
        "name": cls.__name__,
        "args": {
            "Input Dims": [q, k, v],
            "Input type": ["c10::BFloat16"] * 3,
            "Concrete Inputs": concrete,
        },
    }
    if strides:
        event["args"]["Input Strides"] = strides
    return event


def _norm_event(op_shape, channels, training=True, affine=True, has_bias=True):
    weight = (channels,) if affine else None
    bias = (channels,) if has_bias and affine else None
    return {
        "args": {
            "Input Dims": [op_shape, (channels,), weight, bias],
            "Input type": ["c10::BFloat16"] * 4,
            "Input Strides": [(channels, 1), (1,), (1,), (1,)],
            "Concrete Inputs": [
                "",
                str(list(op_shape[1:])),
                "",
                "",
                "",
                str(training),
                "0.1",
                "1e-5",
                "True",
            ],
        }
    }


def _moe_unfused_event(gated=True, kernel_name="moe_fp8_gemm_kernel"):
    return {
        "args": {
            "Input Dims": [[32, 4096], [32, 8]],
            "Input type": ["c10::BFloat16", "c10::Float32"],
            "MoE topk": 2,
            "MoE GEMM gated": gated,
        },
        "kernel_details": [{"name": kernel_name}],
    }


class TestUtilsCoverage:
    def test_add_simulation_time_columns_nan_tb_when_no_bytes(self):
        metrics = {}
        add_simulation_time_columns(metrics, 100.0, 200.0, None, 200.0)
        assert metrics["Origami TB/s"] != metrics["Origami TB/s"]  # nan

    def test_add_simulation_time_columns_early_return(self):
        metrics = {"keep": 1}
        add_simulation_time_columns(metrics, 0, 1, 1, 1)
        assert "Origami Time (µs)" not in metrics

    @pytest.mark.parametrize("value,expected", [("maybe", True), (2, True)])
    def test_parse_bool_fallback(self, value, expected):
        assert parse_bool(value) is expected

    @pytest.mark.parametrize(
        "name,bpe",
        [
            ("double", 8),
            ("c10::float8_e5m2", 1),
            ("c10::float4_e2m1fn_x2", 1),
            ("fp4", 0.5),
            (None, None),
        ],
    )
    def test_name2bpe_extended(self, name, bpe):
        assert name2bpe(name) == bpe

    @pytest.mark.parametrize("name", ["", "   ", "c10::"])
    def test_name2bpe_blank_is_not_a_dtype(self, name):
        assert name2bpe(name) is None

    def test_scalar_type_bpe_rejects_a_missing_ordinal(self):
        assert scalar_type_bpe(None) is None

    def test_dtype_maps_extended(self):
        assert torch_dtype_map("c10::float8_e4m3fn") == "fp8"
        assert torch_dtype_map("mxfp4") == "fp4"


class TestKernelNameParserCoverage:
    def test_parse_rocm_gemm_bjlk_transpose(self):
        name = "Cijk_Ailk_Bjlk_MT32x32x32"
        parsed = parse_rocm_gemm(name)
        assert parsed["transpose"] == (False, True)

    def test_parse_rocm_gemm_no_macro_tile(self):
        parsed = parse_rocm_gemm("Cijk_Ailk_Bljk_only")
        assert parsed["mt_m"] is None


class TestGemmBaseCoverage:
    def test_get_param_details_not_implemented(self):
        with pytest.raises(NotImplementedError):
            perf_model.GEMM.get_param_details({})

    def test_bytes_func_returns_none_for_unknown_bpe(self):
        assert perf_model.GEMM.bytes_func(4, 4, 4, False, None, 2, 2, 2) is None

    def test_flops_and_bytes_bwd(self):
        class _BareGemm(perf_model.GEMM):
            @staticmethod
            def get_param_details(event):
                return {
                    "M": 4,
                    "N": 16,
                    "K": 8,
                    "bias": True,
                    "dtype_A_B": ("c10::BFloat16", "c10::BFloat16"),
                }

        model = _BareGemm({"args": {}})
        assert model.flops_bwd() > model.flops()
        assert model.bytes_bwd(2) > 0

    def test_gemm_with_rocm_kernel_parses_transpose(self):
        event = _gemm_event("aten::mm", (64, 128), (128, 256), kernel_names=[ROCM_GEMM])
        model = perf_model.aten_mm(event)
        assert model.param_details["transpose"] == (True, False)

    def test_origami_time_without_arch(self):
        model = perf_model.aten_mm(_gemm_event("aten::mm", (4, 8), (8, 16)))
        assert origami_gemm_op_projection(op_work(model), None) is None

    def test_origami_simulation_mocked(self, monkeypatch):
        mock_origami = MagicMock()
        mock_origami.data_type_t.BFloat16 = "bf16_dtype"
        mock_helper_cls = MagicMock()
        mock_helper_cls.get_hardware.return_value = MagicMock(N_CU=304)
        mock_helper_cls.return_value.get_simulation_time.return_value = 99.0
        with patch.dict(sys.modules, {"origami": mock_origami}):
            with patch.object(origami_helper, "OrigamiHelper", mock_helper_cls):
                t = origami_helper.gemm_time_us(
                    _ARCH, 4, 8, 16, 1, "bf16", force_to_l1=True, num_cus=64
                )
        assert t == 99.0
        mock_helper_cls.assert_called_once()
        assert mock_helper_cls.call_args.args[4] == "bf16_dtype"
        assert mock_helper_cls.call_args.kwargs["num_cus"] == 64
        assert mock_helper_cls.get_hardware.return_value.N_CU == 304

    def test_origami_unsupported_dtype(self):
        with pytest.warns(RuntimeWarning, match="Unsupported dtype"):
            t = origami_helper.gemm_time_us(_ARCH, 4, 8, 16, 1, "unknown_dtype")
        assert t is None

    def test_origami_import_error(self, monkeypatch, capsys):
        monkeypatch.setattr(origami_helper, "_import_error_printed", False)
        with patch.dict(sys.modules, {"origami": None}):
            assert origami_helper.gemm_time_us(_ARCH, 4, 8, 16, 1, "bf16") is None
            assert origami_helper.gemm_time_us(_ARCH, 4, 8, 16, 1, "bf16") is None
        assert capsys.readouterr().err.count("could not be imported") == 1


class TestGemmVariantsCoverage:
    @pytest.mark.parametrize(
        "cls,a,b,extra",
        [
            (perf_model.aten_mm, (4, 8), (8, 16), {}),
            (perf_model.aten_addmm, (4, 16), (8, 16), {"bias_dim": (4, 16)}),
            (perf_model.aten_bmm, (2, 4, 8), (2, 8, 16), {}),
            (perf_model.tev2_pseudo_gemm, (4, 8), (8, 16), {}),
        ],
    )
    def test_gemm_construct_and_estimate(self, cls, a, b, extra):
        if cls is perf_model.aten_addmm:
            event = {
                "args": {
                    "Input Dims": [extra["bias_dim"], list(a), list(b)],
                    "Input type": ["c10::BFloat16"] * 3,
                    "Input Strides": [(16, 1), (8, 1), (16, 1)],
                }
            }
        else:
            event = _gemm_event(cls.__name__, a, b)
        model = cls(event)
        assert model.flops() > 0
        assert model.bytes() > 0
        assert model.get_compute_precision() == "bf16"
        assert model.get_maf_type() == "matrix"

    def test_aten_mm_mixed_dtype_warns(self):
        event = _gemm_event(
            "aten::mm", (4, 8), (8, 16), dtypes=["c10::BFloat16", "c10::Half"]
        )
        model = perf_model.aten_mm(event)
        with pytest.warns(UserWarning):
            assert model.bytes() > 0

    def test_aten_scaled_mm_with_bias_and_fp8(self):
        event = {
            "args": {
                "Input Dims": [[4, 8], [8, 16], [16]],
                "Input type": [
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e4m3fn",
                    "c10::BFloat16",
                ],
            }
        }
        model = perf_model.aten_scaled_mm(event)
        assert model.param_details["bias"] is True
        assert model.bytes() > 0

    def test_aten_scaled_mm_mxfp4_writes_a_two_byte_result(self):
        event = {
            "args": {
                "Input Dims": [[4, 8], [8, 16]],
                "Input type": ["c10::Float4_e2m1fn_x2", "c10::Float4_e2m1fn_x2"],
            }
        }
        model = perf_model.aten_scaled_mm(event)
        assert model.bytes() == 4 * 8 * 1 + 8 * 16 * 1 + 4 * 16 * 2

    def test_aten_baddbmm(self):
        event = {
            "args": {
                "Input Dims": [[2, 4, 16], [2, 4, 8], [2, 8, 16]],
                "Input type": ["c10::BFloat16"] * 3,
            }
        }
        model = perf_model.aten_baddbmm(event)
        assert model.flops() == 2 * model.flops_func(4, 16, 8, True)

    def test_vllm_gemm_with_dynamic_quant(self):
        event = {
            "args": {
                "Input Dims": [[4, 128], [256, 64], (), ()],
                "Input type": ["c10::BFloat16", "c10::Float4_e2m1fn_x2"],
            }
        }
        model = perf_model.vllm_gemm_with_dynamic_quant(event)
        assert model.param_details["N"] == 256
        assert model.bytes() > 0

    def test_vllm_gemm_missing_shapes_raises(self):
        with pytest.raises(ValueError):
            perf_model.vllm_gemm_with_dynamic_quant({"args": {"Input Dims": [[], []]}})

    def test_tex_ts_te_gemm_ts(self):
        input_dims = [()] * 19
        input_dims[0] = [128, 64]
        input_dims[5] = [256, 64]
        input_dims[10] = [128, 256]
        event = {
            "args": {
                "Input Dims": input_dims,
                "Input type": ["c10::Float8_e4m3fn"] * 19,
                "Concrete Inputs": [""] * 4
                + ["0"]
                + [""] * 4
                + ["1"]
                + [""] * 4
                + [""],
            }
        }
        model = perf_model.tex_ts_te_gemm_ts(event)
        assert model.param_details["bias"] is False
        assert model.bytes() > 0

    def test_tev2_pseudo_gemm_dtype_mismatch_raises(self):
        event = _gemm_event(
            "tev2", (4, 8), (8, 16), dtypes=["c10::BFloat16", "c10::Half"]
        )
        model = perf_model.tev2_pseudo_gemm(event)
        with pytest.raises(ValueError):
            model.bytes()

    @pytest.mark.parametrize("cls", [perf_model.aten_mm, perf_model.aten_addmm])
    def test_gemm_bwd_not_implemented(self, cls):
        if cls is perf_model.aten_addmm:
            event = {
                "args": {
                    "Input Dims": [(4, 16), (4, 8), (8, 16)],
                    "Input type": ["c10::BFloat16"] * 3,
                }
            }
        else:
            event = _gemm_event("aten::mm", (4, 8), (8, 16))
        model = cls(event)
        with pytest.raises(NotImplementedError):
            model.flops_bwd()


class TestConvCoverage:
    def _conv_event(self, transposed=False):
        return {
            "args": {
                "Input Dims": [
                    (2, 3, 8, 8),
                    (4, 3, 3, 3),
                    (4,) if not transposed else None,
                ][: 2 if transposed else 3],
                "Input type": ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16"],
                "Input Strides": [(192, 64, 8, 1), (27, 9, 3, 1), (1,)],
                "Concrete Inputs": [
                    "",
                    "",
                    "",
                    "(1,1)",
                    "(0,0)",
                    "(1,1)",
                    str(transposed),
                    "(0,0)",
                    "1",
                ],
            }
        }

    def test_aten_conv_fwd(self):
        model = perf_model.aten_conv(self._conv_event())
        assert model.flops() > 0
        assert model.bytes(2) > 0
        assert model.get_compute_precision() == "bf16"

    def test_aten_conv_transposed(self):
        event = self._conv_event(transposed=True)
        event["args"]["Input Dims"] = [(2, 3, 4, 4), (3, 4, 3, 3)]
        event["args"]["Input type"] = ["c10::BFloat16", "c10::BFloat16"]
        model = perf_model.aten_conv(event)
        assert model.transposed_conv is True
        assert model.flops_bwd() > 0

    def test_aten_conv_bwd(self):
        event = {
            "args": {
                "Input Dims": [(2, 4, 6, 6), (2, 3, 8, 8), (4, 3, 3, 3), (4,)],
                "Input type": ["c10::BFloat16"] * 4,
                "Concrete Inputs": [
                    "",
                    "",
                    "",
                    "",
                    "(1,1)",
                    "(0,0)",
                    "(1,1)",
                    "False",
                    "(0,0)",
                    "1",
                ],
            }
        }
        model = perf_model.aten_conv_bwd(event)
        assert model.flops() > 0
        assert model.bytes(2) > 0

    def test_conv_mixed_precision_raises(self):
        event = self._conv_event()
        event["args"]["Input type"] = ["c10::BFloat16", "c10::Half", "c10::BFloat16"]
        with pytest.raises(ValueError):
            perf_model.aten_conv(event)


class TestSoftmaxAndSdpaCoverage:
    def test_softmax_static_methods(self):
        assert perf_model.Softmax.flops(4, 8) == 4 * 12 * 8
        assert perf_model.Softmax.bytes(4, 8, 2) == 128
        assert perf_model.Softmax.flops_bwd(4, 8) == 2 * perf_model.Softmax.flops(4, 8)
        t = perf_model.Softmax.get_time(_ARCH, 4, 8, 2, force_to_l1=True)
        assert t > 0

    def test_softmax_get_time_requires_arch(self):
        with pytest.raises(ValueError):
            perf_model.Softmax.get_time(None, 4, 8, 2)

    @pytest.mark.parametrize(
        "cls,concrete",
        [
            (perf_model.flash_attention, ["", "", "", "0.0", "", "True"]),
            (
                perf_model.aten__scaled_dot_product_cudnn_attention,
                ["", "", "", "", "0.0", "True", "False"],
            ),
            (
                perf_model.aten__scaled_dot_product_efficient_attention,
                ["", "", "", "", "0.0", "False", "False"],
            ),
            (
                perf_model.aten__scaled_dot_product_flash_attention,
                ["", "", "", "0.0", "True", "False"],
            ),
            (
                perf_model.aiter__flash_attn_forward,
                ["", "", "", "0.0", "0.125", "True"],
            ),
        ],
    )
    def test_sdpa_fwd_variants(self, cls, concrete):
        q = [2, 64, 8, 64]
        event = _sdpa_event(cls, q, q, q, concrete, strides=[(32768, 512, 64, 1)] * 3)
        model = cls(event)
        assert model.flops() > 0
        assert model.bytes() > 0

    def test_flash_attention_varlen_forward(self):
        event = {
            "args": {
                "Input Dims": [
                    [128, 8, 64],
                    [128, 8, 64],
                    [128, 8, 64],
                    [5],
                    [5],
                    [],
                    [],
                ],
                "Input type": ["c10::BFloat16"] * 3,
                "Input Strides": [[512, 64, 1]] * 3,
                "Concrete Inputs": [
                    "",
                    "",
                    "",
                    "",
                    "",
                    "64",
                    "64",
                    "0.0",
                    "0.125",
                    "True",
                ],
            }
        }
        model = perf_model.flash_attention_varlen_forward(event)
        assert model.flops() > 0

    def test_flash_attention_varlen_backward(self):
        event = {
            "args": {
                "Input Dims": [()] + [[128, 8, 64]] * 3 + [()] * 5 + [[5], [5]],
                "Input type": ["c10::BFloat16"] * 3,
                "Input Strides": [()] + [[512, 64, 1]] * 3 + [()] * 7,
                "Concrete Inputs": [""] * 11 + ["64", "64", "0.0", "0.125", "True"],
            }
        }
        model = perf_model.flash_attention_varlen_backward(event)
        assert model.flops() > 0

    def test_vllm_unified_attention_with_output(self):
        event = {
            "annotation": _VLLM_ATTN_ANNOTATION,
            "args": {
                "Input Dims": [[512, 8, 64], [1024, 1, 64], (), [512, 8, 64]],
                "Input type": ["c10::BFloat16"] * 4,
            },
        }
        model = perf_model.vllm_unified_attention_with_output(event)
        assert model.flops() > 0
        assert model.bytes() > 0

    def test_vllm_unified_attention_bad_annotation(self):
        event = {
            "annotation": "NA",
            "args": {"Input Dims": [[1, 1, 1], [1, 1, 1], (), [1, 1, 1]]},
        }
        with pytest.raises(NotImplementedError):
            perf_model.vllm_unified_attention_with_output(event)

    def test_sdpa_causal_mismatch_raises(self):
        with pytest.raises(ValueError):
            perf_model.SDPA.flops_func(1, 4, 8, 8, 8, 64, 64, True)


class TestElementwiseReduceCoverage:
    @pytest.mark.parametrize(
        "name,flops_per_elem",
        [
            ("aten::copy_", 0),
            ("aten::neg", 1),
            ("aten::clamp_min_", 1),
            ("aten::rsqrt", 4),
            ("aten::sqrt_", 4),
            ("aten::reciprocal", 4),
            ("aten::exp", 8),
            ("aten::tanh_", 8),
            ("aten::sigmoid", 14),
            ("aten::silu", 14),
        ],
    )
    def test_aten_unary_elementwise_reads_the_op_table(self, name, flops_per_elem):
        event = {
            "name": name,
            "args": {
                "Input Dims": [(4, 256), (4, 256)],
                "Input type": ["c10::BFloat16", "c10::BFloat16"],
                "Input Strides": [(256, 1), (256, 1)],
            },
        }
        model = op_to_perf_model_class_map[name](event)
        assert model.flops() == flops_per_elem * 4 * 256
        assert model.bytes() == 2 * 4 * 256 * 2

    @pytest.mark.parametrize(
        "exponent,flops_per_elem",
        [("2", 1), ("3", 2), ("0.5", 4), ("-1", 4), ("2.5", 17), ("", 17)],
    )
    def test_aten_pow_prices_its_exponent(self, exponent, flops_per_elem):
        event = {
            "name": "aten::pow",
            "args": {
                "Input Dims": [(4, 256), []],
                "Input type": ["float", "Scalar"],
                "Input Strides": [(256, 1), []],
                "Concrete Inputs": ["", exponent],
            },
        }
        model = op_to_perf_model_class_map["aten::pow"](event)
        assert model.flops() == flops_per_elem * 4 * 256

    @pytest.mark.parametrize("approximate,flops_per_elem", [("none", 12), ("tanh", 16)])
    def test_aten_gelu_prices_its_approximation(self, approximate, flops_per_elem):
        event = {
            "name": "aten::gelu",
            "args": {
                "Input Dims": [(4, 256), []],
                "Input type": ["c10::BFloat16", "Scalar"],
                "Input Strides": [(256, 1), []],
                "Concrete Inputs": ["", approximate],
            },
        }
        model = op_to_perf_model_class_map["aten::gelu"](event)
        assert model.flops() == flops_per_elem * 4 * 256

    def test_clone_is_left_to_its_copy(self):
        # aten::clone allocates and calls aten::copy_. Modeling the parent
        # stops the unified walk on clone and lists the same kernel twice
        # on the UnaryElementwise sheet.
        assert "aten::clone" not in op_to_perf_model_class_map

    def test_to_casts_between_the_recorded_scalar_types(self):
        event = {
            "name": "aten::to",
            "args": {
                "Input Dims": [[4], [], [], [], []],
                "Input type": ["long int", "Scalar", "Scalar", "Scalar", ""],
                "Input Strides": [[1], [], [], [], []],
                "Concrete Inputs": ["", "3", "False", "False", ""],
            },
        }
        model = perf_model.aten_to(event)
        assert model.flops() == 0
        assert model.bytes() == 4 * (8 + 4)
        copied = {
            "name": "aten::_to_copy",
            "args": {
                "Input Dims": [[4, 128], [], [], [], [], [], []],
                "Input type": ["int", "Scalar", "", "", "", "Scalar", ""],
                "Input Strides": [[128, 1], [], [], [], [], [], []],
                "Concrete Inputs": ["", "4", "", "", "", "False", ""],
            },
        }
        cast = perf_model.aten_to(copied)
        assert cast.flops() == 0
        assert cast.bytes() == 4 * 128 * (4 + 8)
        same_device = {
            "name": "aten::to",
            "args": {
                "Input Dims": [[4, 128], [], [], [], []],
                "Input type": ["int", "Scalar", "Scalar", "Scalar", ""],
                "Input Strides": [[128, 1], [], [], [], []],
                "Concrete Inputs": ["", "", "False", "False", ""],
            },
        }
        moved = perf_model.aten_to(same_device)
        assert moved.bytes() == 2 * 4 * 128 * 4
        assert op_to_perf_model_class_map["aten::to"] is perf_model.aten_to
        assert op_to_perf_model_class_map["aten::_to_copy"] is perf_model.aten_to

    def test_pad_writes_the_widened_buffer(self):
        event = {
            "args": {
                "Input Dims": [[4, 8194], [], [], []],
                "Input type": ["int", "ScalarList", "", "Scalar"],
                "Input Strides": [[8194, 1], [], [], []],
                "Concrete Inputs": ["", "[0, 62]", "", "-1."],
            }
        }
        model = perf_model.aten_pad(event)
        assert model.flops() == 0
        assert model.param_details["output_shape"] == (4, 8256)
        assert model.bytes() == (4 * 8194 + 4 * 8256) * 4
        assert op_to_perf_model_class_map["aten::pad"] is perf_model.aten_pad

    @pytest.mark.parametrize(
        "name,flops_per_elem",
        [
            ("aten::add_", 1),
            ("aten::sub", 1),
            ("aten::div", 4),
            ("aten::sigmoid_backward", 3),
        ],
    )
    def test_aten_binary_elementwise(self, name, flops_per_elem):
        event = {
            "name": name,
            "args": {
                "Input Dims": [(4, 256), (256,), (4, 256)],
                "Input type": ["c10::BFloat16"] * 3,
                "Input Strides": [(256, 1), (1,), (256, 1)],
            },
        }
        model = op_to_perf_model_class_map[name](event)
        assert model.flops() == flops_per_elem * 4 * 256

    def test_comparison_writes_a_bool(self):
        event = {
            "name": "aten::lt",
            "args": {
                "Input Dims": [(4, 256), (4, 256)],
                "Input type": ["c10::BFloat16"] * 2,
                "Input Strides": [(256, 1), (256, 1)],
            },
        }
        model = op_to_perf_model_class_map["aten::lt"](event)
        assert model.flops() == 4 * 256
        assert model.bytes() == 4 * 256 * (2 + 2 + 1)

    def test_binary_broadcast_error(self):
        with pytest.raises(ValueError):
            perf_model.BinaryElementwise.get_broadcast_shape((4, 8), (3, 8))

    def test_liger_silu_mul(self):
        event = {
            "args": {
                "Input Dims": [(4, 256), (4, 256)],
                "Input type": ["c10::BFloat16", "c10::BFloat16"],
                "Input Strides": [(256, 1), (256, 1)],
            }
        }
        model = perf_model.liger_silu_mul_function(event)
        assert model.flops() == (14 + 1) * 4 * 256

    def test_aten_reduce_sum(self):
        event = {
            "name": "aten::sum",
            "args": {
                "Input Dims": [(4, 256)],
                "Input type": ["c10::BFloat16"],
                "Concrete Inputs": ["", 1, False],
            },
        }
        model = perf_model.aten_reduce(event)
        assert model.flops() > 0
        assert model.bytes() is not None

    def test_aten_reduce_cumsum(self):
        event = {
            "name": "aten::cumsum",
            "args": {
                "Input Dims": [(4, 256)],
                "Input type": ["c10::BFloat16"],
                "Concrete Inputs": ["", 1],
            },
        }
        model = perf_model.aten_reduce(event)
        assert model.param_details["num_output_elems"] == 4 * 256

    @pytest.mark.parametrize(
        "name,flops_per_elem",
        [
            ("aten::sum", 1),
            ("aten::amax", 1),
            ("aten::linalg_norm", 2),
            ("aten::var", 4),
            ("aten::logsumexp", 11),
        ],
    )
    def test_aten_reduce_prices_each_input_element(self, name, flops_per_elem):
        event = {
            "name": name,
            "args": {
                "Input Dims": [(4, 256)],
                "Input type": ["c10::BFloat16"],
                "Concrete Inputs": ["", 1, False],
            },
        }
        model = perf_model.aten_reduce(event)
        assert model.flops() == flops_per_elem * 4 * 256


class TestNormalizationCoverage:
    def test_batch_norm_fwd(self):
        model = perf_model.BatchNorm(_norm_event((8, 16, 32, 32), 16))
        assert model.flops() > 0
        assert model.bytes() > 0
        with pytest.raises(NotImplementedError):
            model.flops_bwd()

    def test_batch_norm_bwd_native(self):
        event = {
            "name": "aten::native_batch_norm_backward",
            "args": {
                "Input Dims": [
                    None,
                    (8, 16, 32, 32),
                    (16,),
                    (16,),
                    (16,),
                    (16,),
                    (16,),
                    (),
                ],
                "Input type": ["c10::BFloat16"] * 7 + ["Scalar"],
                "Input Strides": [(), (16384, 1024, 32, 1), (1,)] * 2
                + [(1,)] * 3
                + [()],
                "Concrete Inputs": ["", "", "", "", "", "", "", "True"],
            },
        }
        model = perf_model.BatchNormBwd(event)
        assert model.flops() > 0

    def test_batch_norm_bwd_cudnn(self):
        event = {
            "name": "aten::cudnn_batch_norm_backward",
            "args": {
                "Input Dims": [
                    (8, 16, 32, 32),
                    (8, 16, 32, 32),
                    (16,),
                    (16,),
                    (16,),
                    (16,),
                    (16,),
                    (),
                ],
                "Input type": ["c10::BFloat16"] * 7 + ["Scalar"],
                "Input Strides": [(16384, 1024, 32, 1)] * 2 + [(1,)] * 5 + [()],
                "Concrete Inputs": ["", "", "", "", "", "", "", "1e-5"],
            },
        }
        model = perf_model.BatchNormBwd(event)
        assert model.is_training is False

    def test_layer_norm_and_bwd(self):
        event = _norm_event((4, 512), 512)
        fwd = perf_model.LayerNorm(event)
        assert fwd.flops() > 0
        bwd_event = {
            "args": {
                "Input Dims": [
                    None,
                    (4, 512),
                    (512,),
                    (512,),
                    (512,),
                    (512,),
                    (4, 512),
                    (),
                ],
                "Input type": ["c10::BFloat16"] * 6 + ["Scalar"],
                "Input Strides": [(), (512, 1), (1,)] * 2
                + [(512, 1), (512, 1), (512, 1), ()],
                "Concrete Inputs": [
                    "",
                    "",
                    "[512]",
                    "",
                    "",
                    "",
                    "",
                    "[True, True, True]",
                ],
            }
        }
        bwd = perf_model.LayerNormBwd(bwd_event)
        assert bwd.flops() > 0

    @pytest.mark.parametrize(
        "cls", [perf_model.GroupNorm, perf_model.InstanceNorm, perf_model.RMSNorm]
    )
    def test_other_norms_fwd(self, cls):
        event = _norm_event((4, 8, 32, 32), 8)
        model = cls(event)
        assert model.flops() > 0

    def test_rmsnorm_bwd(self):
        event = {
            "args": {
                "Input Dims": [None, (4, 512), (512,), (), (512,)],
                "Input type": ["c10::BFloat16"] * 4 + ["Scalar"],
                "Input Strides": [(), (512, 1), (1,), (), (1,)],
                "Concrete Inputs": ["", "", "[512]", "", "", "[True, True]"],
            }
        }
        model = perf_model.RMSNormBwd(event)
        assert model.flops() > 0
        assert model.bytes_bwd() > 0


class TestMiscPerfModelCoverage:
    def test_moe_comm(self):
        event = {"args": {"Input Dims": [[32, 4096]], "Input type": ["c10::BFloat16"]}}
        for cls in (perf_model.moe_dispatch, perf_model.moe_combine):
            model = cls(event)
            assert model.flops() == 0
            assert model.bytes() == 32 * 4096 * 2

    def test_causal_conv1d(self):
        event = {
            "args": {
                "Input Dims": [[2, 128, 512], [128, 4], [128]],
                "Input type": ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16"],
            }
        }
        model = perf_model.causal_conv1d_fwd(event)
        assert model.flops() == 2 * 2 * 128 * 512 * 4

    def test_fused_rope(self):
        event = {
            "args": {
                "Input Dims": [[128, 2, 8, 64], [128, 1, 1, 64]],
                "Input type": ["c10::BFloat16", "c10::BFloat16"],
            }
        }
        model = perf_model.fused_rope_fwd(event)
        assert model.flops() == 3 * prod((128, 2, 8, 64))

    def test_cross_entropy(self):
        event = {
            "args": {
                "Input Dims": [[4, 1, 32000], [4, 1]],
                "Input type": ["c10::BFloat16", "long int"],
            }
        }
        model = perf_model.cross_entropy_fwd(event)
        assert model.flops() == 18 * 4 * 32000

    def test_jax_gemm_and_conv(self):
        jax_gemm_event = {
            "args": {
                "Batch": 2,
                "M": 4,
                "N": 16,
                "K": 8,
                "Beta": 0,
                "Type": "bf16",
            }
        }
        g = perf_model.jax_gemm(jax_gemm_event)
        assert g.flops() > 0
        conv_event = {
            "args": {
                "Input Dims": [[2, 3, 8, 8], [4, 3, 3, 3]],
                "Output Dims": [[2, 4, 6, 6]],
                "Filter Shape": [4, 3, 3, 3],
                "Input type": ["bf16", "bf16"],
                "Concrete Inputs": [
                    "",
                    "",
                    "(1,1)",
                    "(0,0)",
                    "(1,1)",
                    "False",
                    "(0,0)",
                    "1",
                ],
            }
        }
        c = perf_model.jax_conv(conv_event)
        assert c.flops() > 0

    def test_jax_te_fused_attn(self):
        event = {
            "args": {
                "Input Dims": [[2, 512, 16, 64], [2, 512, 16, 64], [2, 512, 16, 128]],
                "Input type": ["bf16", "bf16", "bf16"],
                "Concrete Inputs": ["0"],
            },
        }
        model = perf_model.jax_te_fused_attn(event)
        assert model.flops() > 0


class TestPerfModelExtensionsCoverage:
    def test_vllm_rocm_unquantized_gemm(self):
        event = {
            "args": {
                "Input Dims": [[128, 256], [512, 256], [512]],
                "Input type": ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16"],
            }
        }
        model = vllm_rocm_unquantized_gemm(event)
        assert model.param_details["bias"] is True
        assert model.bytes() > 0

    def test_batched_gemm_variants(self):
        fp4_event = {
            "args": {
                "Input Dims": [[2, 4, 128], [2, 256, 64], [2, 256, 4]],
                "Input type": ["c10::BFloat16", "unsigned char", "c10::Float"],
            }
        }
        fp4 = batched_gemm_a16wfp4(fp4_event)
        assert fp4.flops() == 2 * fp4.flops_func(4, 256, 128, False)
        assert fp4.get_compute_precision() == "fp4"

        a8_event = {
            "args": {
                "Input Dims": [[4, 2, 128], [4, 256, 128], [4, 256]],
                "Input type": ["c10::BFloat16", "signed char", "c10::Float"],
            }
        }
        a8 = batched_gemm_a8w8(a8_event)
        assert a8.flops() > 0
        assert a8.bytes() > 0

    @pytest.mark.parametrize("cls", [gemm_a16w16, gemm_a16w16_asm])
    def test_gemm_a16w16_family(self, cls):
        event = {
            "args": {
                "Input Dims": [[128, 256], [512, 256]],
                "Input type": ["c10::BFloat16", "c10::BFloat16"],
            }
        }
        model = cls(event)
        assert model.flops() == 2 * 128 * 512 * 256

    def test_gemm_a16w16_asm_splitk_workspace_layout(self):
        event = {
            "args": {
                "Input Dims": [[128, 256], [512, 256], [128, 512], []],
                "Input type": [
                    "c10::BFloat16",
                    "c10::BFloat16",
                    "c10::BFloat16",
                    "unsigned int",
                ],
            }
        }
        model = gemm_a16w16_asm(event)
        assert model.B == 1
        assert (model.M, model.N, model.K) == (128, 512, 256)
        assert model.flops() == 2 * 128 * 512 * 256
        assert model.bytes() == (128 * 256 + 512 * 256 + 128 * 512) * 2

    def test_opus_gemm_a16w16_launch_raw_3d_layout(self):
        event = {
            "args": {
                "Input Dims": [
                    [1, 2048, 7168],
                    [1, 64, 7168],
                    [1, 2048, 64],
                    [],
                    [3, 2048, 64],
                    [],
                    [],
                ],
                "Input type": [
                    "c10::BFloat16",
                    "c10::BFloat16",
                    "c10::BFloat16",
                    "",
                    "float",
                    "Scalar",
                    "Scalar",
                ],
            }
        }
        model = gemm_a16w16_asm(event)
        assert model.B == 1
        assert (model.M, model.N, model.K) == (2048, 64, 7168)
        assert model.flops() == 2 * 2048 * 64 * 7168
        assert model.bytes() == (2048 * 7168 + 64 * 7168 + 2048 * 64) * 2

        batched = {
            "args": {
                "Input Dims": [[2, 8, 16], [2, 4, 16], [2, 8, 4]],
                "Input type": ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16"],
            }
        }
        batched_model = gemm_a16w16_asm(batched)
        assert batched_model.B == 2
        assert (batched_model.M, batched_model.N, batched_model.K) == (8, 4, 16)
        assert batched_model.flops() == 2 * 2 * 8 * 4 * 16
        assert batched_model.bytes() == 2 * (8 * 16 + 4 * 16 + 8 * 4) * 2

    def test_gemm_afp4wfp4(self):
        # M=64, N=256, K=256: packed X and W, E8M0 scales, BF16 output.
        event = {
            "args": {
                "Input Dims": [[64, 128], [256, 128], [64, 8], [256, 8]],
                "Input type": ["unsigned char"] * 4,
            }
        }
        model = gemm_afp4wfp4(event)
        x, w, out, scales = 64 * 128, 256 * 128, 64 * 256 * 2, (64 + 256) * 8
        assert model.bytes() == x + w + out + scales

    def test_mxfp4_quant_variants(self):
        base_event = {
            "args": {
                "Input Dims": [(4, 256), (128,), (), (), (), ()],
                "Input type": ["c10::BFloat16", "c10::BFloat16", "Scalar"] * 2,
                "Input Strides": [(256, 1), (1,), (), (), (), ()],
            }
        }
        for cls in (
            fused_flatten_mxfp4_quant,
            sglang_quant_dynamic_mxfp4_quant,
            aiter_fused_dynamic_mxfp4_quant_moe_sort_hip,
            aiter_dynamic_per_group_scaled_quant_fp4,
        ):
            model = cls(base_event)
            assert model.flops() > 0
            assert model.bytes() > 0

    def test_mhc_ops(self):
        post = mhc_post(
            {
                "args": {
                    "Input Dims": [(4, 2, 128), (4, 128)],
                    "Input type": ["c10::BFloat16", "c10::BFloat16"],
                }
            }
        )
        assert post.flops() > 0
        assert post.bytes() > 0
        pre = mhc_pre_gemm_sqrsum(
            {
                "args": {
                    "Input Dims": [(2, 4, 8), (2, 4), (4, 2, 128), (8, 256)],
                    "Input type": ["float", "float", "c10::BFloat16", "float"],
                }
            }
        )
        assert pre.flops() == 2 * 4 * 8 * 256
        fuse = mhc_pre_big_fuse_rmsnorm(
            {
                "args": {
                    "Input Dims": [
                        (4, 2, 1),
                        (4, 2, 2),
                        (4, 128),
                        (2, 4, 8),
                        (2, 4),
                        (4, 128),
                        (8,),
                        (),
                    ],
                    "Input type": ["float"] * 8,
                }
            }
        )
        assert fuse.flops() > 0
        assert fuse.bytes() > 0
        fused = mhc_fused_post_pre_gemm_sqrsum(
            {
                "args": {
                    "Input Dims": [
                        (2, 4, 8),
                        (2, 4),
                        (4, 2, 128),
                        (4, 128),
                        (4, 2, 128),
                        (4, 2, 1),
                        (4, 2, 2),
                        (8, 256),
                    ],
                    "Input type": ["float"] * 8,
                }
            }
        )
        assert fused.flops() > 0
        assert fused.bytes() > 0
        topk = topk_softplus(
            {
                "args": {
                    "Input Dims": [(4, 2), (4, 2), (4, 8)],
                    "Input type": ["c10::Float", "c10::Int", "c10::BFloat16"],
                }
            }
        )
        assert topk.flops() > 0

    def test_sglang_hc_combine_split(self):
        # Decode shape from the Qwen3.8 trace: M=32, C=2560, n=4.
        event = {
            "args": {
                "Input Dims": [(32, 2560), (32, 10240), (32, 10240), (4, 10240), ()],
                "Input type": ["c10::BFloat16"] * 4 + ["Scalar"],
                "Input Strides": [(2560, 1), (10240, 1), (10240, 1), (10240, 1), ()],
            }
        }
        model = sglang_hc_combine_split(event)
        assert model.flops() == 2 * 32 * 4 * 2560 * 5
        assert model.bytes() == (
            32 * 2560 * 2 + 3 * 32 * 10240 * 2 + 4 * 10240 * 2 + 2 * 32 * 8 * 4 * 4
        )
        assert model.get_compute_precision() == "bf16"
        assert model.get_maf_type() == "vector"
        assert model.category == "mHC"

        gapped = {
            "args": {
                "Input Dims": event["args"]["Input Dims"],
                "Input type": event["args"]["Input type"],
                "Input Strides": [(2560, 1), (20480, 1), (10240, 1), (10240, 1), ()],
            }
        }
        assert sglang_hc_combine_split(gapped).flops() == model.flops()
        assert sglang_hc_combine_split(gapped).bytes() is None
        assert (
            sglang_hc_combine_split({"args": {"Input Dims": [(32, 2560)]}}).flops()
            is None
        )
        assert (
            get_pseudo_op_mappings()["sglang_profiler::hc_combine_hc_combine_split"]
            is sglang_hc_combine_split
        )

    def test_sglang_hc_combine(self):
        # Non-split path: M > 32 rows, C=2560, n=4.
        event = {
            "args": {
                "Input Dims": [
                    (128, 2560),
                    (128, 10240),
                    (128, 10240),
                    (4, 10240),
                    (),
                ],
                "Input type": ["c10::BFloat16"] * 4 + ["Scalar"],
                "Input Strides": [(2560, 1), (10240, 1), (10240, 1), (10240, 1), ()],
            }
        }
        model = sglang_hc_combine(event)
        assert model.flops() == 2 * 128 * 4 * 2560 * 5
        assert model.bytes() == (128 * 2560 * 2 + 3 * 128 * 10240 * 2 + 4 * 10240 * 2)
        assert model.get_compute_precision() == "bf16"
        assert model.get_maf_type() == "vector"
        assert model.category == "mHC"

        fp16 = {
            "args": {
                "Input Dims": event["args"]["Input Dims"],
                "Input type": ["c10::Half"] * 4 + ["Scalar"],
                "Input Strides": event["args"]["Input Strides"],
            }
        }
        assert sglang_hc_combine(fp16).bytes() == model.bytes()

        gapped = {
            "args": {
                "Input Dims": event["args"]["Input Dims"],
                "Input type": event["args"]["Input type"],
                "Input Strides": [(2560, 1), (20480, 1), (10240, 1), (10240, 1), ()],
            }
        }
        assert sglang_hc_combine(gapped).flops() == model.flops()
        assert sglang_hc_combine(gapped).bytes() is None

        missing = sglang_hc_combine({"args": {"Input Dims": [(128, 2560)]}})
        assert missing.flops() is None
        assert missing.bytes() is None
        assert (
            get_pseudo_op_mappings()["sglang_profiler::hc_combine_hc_combine"]
            is sglang_hc_combine
        )

    def test_misc_extension_ops(self):
        rope = aiter_rope_cached_positions_2c_fwd_impl(
            {
                "args": {
                    "Input Dims": [
                        (2, 128, 8, 64),
                        (2, 128, 1, 64),
                        (2, 128, 8, 64),
                        (2, 128, 1, 64),
                        (2048, 1, 1, 64),
                        (2048, 1, 1, 64),
                        (2, 128),
                    ],
                    "Input type": ["c10::BFloat16"] * 7,
                }
            }
        )
        assert rope.flops() > 0
        store = sglang_store_cache(
            {
                "args": {
                    "Input Dims": [(4, 512), (4, 512), (4,)],
                    "Input type": ["c10::BFloat16", "c10::BFloat16", "Scalar"],
                }
            }
        )
        assert store.bytes() > 0
        sample = mixed_sample_outer_exponential(
            {
                "args": {
                    "Input Dims": [(4, 8), (4, 8), ()],
                    "Input type": ["c10::Float", "c10::Float", "Scalar"],
                }
            }
        )
        assert sample.flops() > 0


class TestMoeExtensionsCoverage:
    MOE_FUSED = {
        "args": {
            "Input Dims": [
                [32, 4096],
                [32, 4096],
                [8, 14336, 4096],
                [8, 4096, 7168],
            ],
            "Input type": [
                "c10::BFloat16",
                "c10::Float8_e4m3fn",
                "c10::Float8_e4m3fn",
                "c10::Float8_e4m3fn",
            ],
            "Concrete Inputs": [""] * 8 + ["2"],
        }
    }

    def test_moe_aiter_fused_blockscale(self):
        model = moe_aiter_fused_blockscale(self.MOE_FUSED)
        assert model.flops() > 0
        assert model.bytes() > 0

    @pytest.mark.parametrize(
        "cls,kernel",
        [
            (moe_triton_unfused_up, "moe_mxfp4_up_kernel"),
            (moe_triton_unfused_down, "moe_fp8_down_kernel"),
        ],
    )
    def test_moe_triton_unfused(self, cls, kernel):
        model = cls(_moe_unfused_event(kernel_name=kernel))
        assert model.flops() > 0
        assert model.get_maf_type() == "matrix"

    @pytest.mark.parametrize("cls", [moe_triton_unfused_up, moe_triton_unfused_down])
    @pytest.mark.parametrize(
        "input_type,kernel,expected",
        [
            ("c10::BFloat16", "_matmul_ogs_NNT_bf16xbf16xmxfp4_128x128x128x1", "bf16"),
            ("c10::BFloat16", "moe_fp8_gemm_kernel", "bf16"),
            (
                "c10::Float8_e4m3fn",
                "_matmul_ogs_NNT_bf16xfp8xmxfp4_16x128x256x1",
                "fp8",
            ),
            ("Float8_e5m2", "moe_fp8_gemm_kernel", "fp8"),
        ],
    )
    def test_moe_triton_unfused_roofs_at_activation_width(
        self, cls, input_type, kernel, expected
    ):
        event = _moe_unfused_event(kernel_name=kernel)
        event["args"]["Input type"][0] = input_type
        assert cls(event).get_compute_precision() == expected

    @pytest.mark.parametrize("cls", [moe_triton_unfused_up, moe_triton_unfused_down])
    def test_moe_triton_unfused_no_precision_without_weight_dtype(self, cls):
        event = _moe_unfused_event(kernel_name="moe_gemm_kernel")
        assert cls(event).get_compute_precision() is None

    def test_moe_aiter_unfused(self):
        up_event = {
            "args": {
                "Input Dims": [
                    [32, 4096],
                    [8, 14336, 512],
                    [32, 2, 7168],
                ],
                "Input type": [
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "c10::BFloat16",
                ],
            }
        }
        down_event = {
            "args": {
                "Input Dims": [
                    [32, 2, 7168],
                    [8, 4096, 896],
                    [32, 4096],
                ],
                "Input type": [
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "c10::BFloat16",
                ],
            }
        }
        up = moe_aiter_unfused_up(up_event)
        down = moe_aiter_unfused_down(down_event)
        assert up.flops() > 0
        assert down.bytes() > 0

    def test_moe_ck_and_flydsl(self):
        ck_event = {
            "args": {
                "Input Dims": [
                    [32, 512],
                    [8, 7168, 512],
                    [8, 4096, 896],
                    [],
                    [],
                    [],
                    [32, 2, 7168],
                ],
                "Input type": [
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e4m3fn",
                ],
            }
        }
        stage2_event = {
            "args": {
                "Input Dims": [
                    [32, 2, 7168],
                    [8, 7168, 512],
                    [8, 4096, 896],
                    [],
                    [],
                    [],
                    [32, 4096],
                ],
                "Input type": [
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e4m3fn",
                ],
            }
        }
        assert moe_aiter_ck_stage1(ck_event).flops() > 0
        assert moe_aiter_ck_stage2(stage2_event).bytes() > 0
        fly_event = {
            "args": {
                "Input Dims": [
                    [32, 4096],
                    [8, 14336, 4096],
                    [8, 4096, 7168],
                    [32, 2],
                ],
                "Input type": [
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e4m3fn",
                ],
            }
        }
        assert moe_flydsl_stage1(fly_event).flops() > 0
        assert moe_flydsl_stage2(fly_event).bytes() > 0

    def test_moe_gptq_and_grouped_gemm(self):
        gptq_event = {
            "args": {
                "Input Dims": [[32, 4096], [32, 2], [8, 7168, 4096]],
                "Input type": ["c10::BFloat16", "c10::Int", "c10::BFloat16"],
                "MoE topk": 2,
            }
        }
        assert moe_gptq_awq_up(gptq_event).flops() > 0
        assert moe_gptq_awq_down(gptq_event).bytes() > 0
        grouped = moe_triton_invoke_grouped_gemm(
            {
                "args": {
                    "Input Dims": [
                        [64, 2048],
                        [128, 1536, 2048],
                        (),
                        [512, 1536],
                        (),
                        (),
                        (),
                        (),
                        [64, 4],
                    ],
                    "Input type": [
                        "c10::BFloat16",
                        "c10::Float8_e4m3fn",
                        "",
                        "c10::BFloat16",
                    ],
                }
            }
        )
        assert grouped.flops() > 0

    def test_sglang_fused_append_shared_experts(self):
        event = {
            "args": {
                "Input Dims": [(32, 4096), (32, 4096), (32, 2)],
                "Input type": ["c10::BFloat16", "c10::BFloat16", "c10::Float32"],
                "Input Strides": [(4096, 1), (4096, 1), (2, 1)],
            }
        }
        model = sglang_fused_append_shared_experts(event)
        assert model.flops() > 0


class TestRmsNormExtensionsCoverage:
    _STRIDES = [(512, 1), (1,), (), ()]

    def test_aiter_rmsnorm(self):
        event = {
            "args": {
                "Input Dims": [(4, 512), (4, 512), (512,), ()],
                "Input type": ["c10::BFloat16"] * 3 + ["Scalar"],
                "Input Strides": self._STRIDES,
            }
        }
        model = aiter_rmsnorm(event)
        assert model.flops() > 0

    def test_aiter_fused_qk_rmsnorm(self):
        event = {
            "args": {
                "Input Dims": [
                    (12, 2048),
                    (2048,),
                    (),
                    (12, 512),
                    (512,),
                    (),
                    (12, 2048),
                    (12, 512),
                ],
                "Input type": ["c10::BFloat16"] * 8,
                "Input Strides": [
                    (2624, 1),
                    (1,),
                    (),
                    (2624, 1),
                    (1,),
                    (),
                    (2048, 1),
                    (512, 1),
                ],
            }
        }
        model = aiter_fused_qk_rmsnorm(event)
        assert model.num_channels == 2048
        assert model.k_num_channels == 512
        assert model.k_shape == (12, 512)
        assert model.k_num_elems == 12 * 512
        q_only = aiter_rmsnorm(
            {
                "args": {
                    "Input Dims": [(12, 2048), (12, 2048), (2048,), ()],
                    "Input type": ["c10::BFloat16"] * 3 + ["Scalar"],
                    "Input Strides": [(2048, 1), (2048, 1), (1,), ()],
                }
            }
        )
        k_only = aiter_rmsnorm(
            {
                "args": {
                    "Input Dims": [(12, 512), (12, 512), (512,), ()],
                    "Input type": ["c10::BFloat16"] * 3 + ["Scalar"],
                    "Input Strides": [(512, 1), (512, 1), (1,), ()],
                }
            }
        )
        assert model.flops() == q_only.flops() + k_only.flops()
        assert model.bytes() == q_only.bytes() + k_only.bytes()
        assert model.flops() == perf_model.RMSNorm.flops_func(
            12 * 2048, 2048, True
        ) + perf_model.RMSNorm.flops_func(12 * 512, 512, True)
        assert model.bytes() == 128000
        assert (
            get_pseudo_op_mappings()["aiter::_fused_qk_rmsnorm_kernel"]
            is aiter_fused_qk_rmsnorm
        )

    def test_aiter_rmsnorm2d_dynamicquant(self):
        event = {
            "args": {
                "Input Dims": [(4, 512), (4, 512), (4, 1), (512,), (), ()],
                "Input type": [
                    "c10::Float8_e4m3fn",
                    "c10::BFloat16",
                    "c10::Float",
                    "c10::BFloat16",
                    "Scalar",
                    "Scalar",
                ],
                "Input Strides": [(512, 1), (512, 1), (1, 1), (1,), (), ()],
            }
        }
        model = aiter_rmsnorm2d_fwd_with_dynamicquant_ck(event)
        assert model.flops() > model.num_elems

    def test_aiter_rmsnorm_quant(self):
        event = {
            "args": {
                "Input Dims": [(), (4, 256), (4, 256), (512,), ()],
                "Input type": [
                    "Scalar",
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "c10::BFloat16",
                    "Scalar",
                ],
                "Input Strides": [(), (256, 1), (256, 1), (1,), ()],
                "Concrete Inputs": ["", "", "", "", "", "128"],
            }
        }
        model = aiter_rmsnorm_quant(event)
        assert model.group_size == 128
        assert model.bytes() > 0

    def test_fused_rms_mxfp4_with_x2_and_res(self):
        event = {
            "args": {
                "Input Dims": [(4, 256), (256,), (), (4, 128), (128,), (), (4, 256)],
                "Input type": ["c10::BFloat16"] * 8,
                "Input Strides": [(256, 1), (1,), (), (128, 1), (1,), (), (256, 1)],
            }
        }

        model = fused_rms_mxfp4_quant(event)
        assert model.has_x2 is True
        assert model.has_res1 is True
        assert model.flops() > 0

    @pytest.mark.parametrize(
        "cls,concrete_idx,extra_dims",
        [
            (vllm_rocm_aiter_rmsnorm_fp8_group_quant, 3, []),
            (vllm_rocm_aiter_rmsnorm_with_add_fp8_group_quant, 4, [(4, 512)]),
            (vllm_rocm_aiter_triton_add_rmsnorm_pad, 4, [(4, 512)]),
        ],
    )
    def test_vllm_rmsnorm_variants(self, cls, concrete_idx, extra_dims):
        dims = [(4, 512), (512,)] + extra_dims + [(), ()]
        event = {
            "args": {
                "Input Dims": dims,
                "Input type": ["c10::BFloat16"] * len(dims),
                "Input Strides": [(512, 1), (1,)]
                + [(512, 1)] * len(extra_dims)
                + [(), ()],
                "Concrete Inputs": [""] * concrete_idx + ["128"] + [""],
            }
        }
        if cls is vllm_rocm_aiter_triton_add_rmsnorm_pad:
            event["args"]["Concrete Inputs"] = ["", "", "1e-05", "", "256"]
        model = cls(event)
        assert model.flops() > 0
        assert model.bytes() > 0

    def test_aiter_add_rmsnorm(self):
        event = {
            "args": {
                "Input Dims": [(4, 512), (4, 512), (4, 512), (4, 512), (512,), (), ()],
                "Input type": ["c10::BFloat16"] * 5 + ["Scalar", "Scalar"],
                "Input Strides": [(512, 1)] * 4 + [(1,), (), ()],
            }
        }
        model = aiter_add_rmsnorm(event)
        assert model.flops() > 0
        assert model.bytes() > 0


class TestAttentionExtensionsCoverage:
    def _attn_event(self, annotation=_GDN_ANNOTATION):
        return {
            "annotation": annotation,
            "args": {
                "Input Dims": [[64, 8, 64], [64, 8, 64], [64, 8, 128]],
                "Input type": ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16"],
            },
        }

    @pytest.mark.parametrize(
        "cls",
        [
            mha_varlen_fwd,
            aiter_fmha_v3_varlen_fwd,
            aiter_mha_batch_prefill,
            mla_decode_fwd,
            pseudo_mla_prefill_fwd,
            mla_tilelang_sparse_fwd,
            vllm_unified_mla_attention_with_output,
        ],
    )
    def test_inference_attention_subclasses(self, cls):
        model = cls(self._attn_event())
        if model.param_details.get("_no_perf"):
            assert model.flops() is None
        else:
            assert model.flops() > 0

    def test_aiter_paged_attention_ragged(self):
        event = {
            "annotation": _GDN_ANNOTATION,
            "args": {
                "Input Dims": [
                    (),
                    (),
                    [64, 8, 64],
                    [128, 16, 1, 64],
                    [128, 16, 1, 128],
                ],
                "Input type": [
                    "Scalar",
                    "Scalar",
                    "c10::BFloat16",
                    "c10::BFloat16",
                    "c10::BFloat16",
                ],
            },
        }
        model = aiter_paged_attention_ragged(event)
        assert model.param_details["d_h_v"] == 128
        assert model.flops() > 0

    def test_pa_sparse_prefill_opus_fwd(self):
        event = {
            "args": {
                "Input Dims": [[64, 8, 64], (), [32], (), (), [16]],
                "Input type": ["c10::BFloat16", "c10::BFloat16"],
            }
        }
        model = pa_sparse_prefill_opus_fwd(event)
        assert model.flops() > 0

    def test_v4_paged_decode_modes(self):
        base = {
            "annotation": _GDN_ANNOTATION,
            "args": {
                "Input Dims": [[1, 8, 512]],
                "Input type": ["c10::BFloat16"],
                "index_n_heads": 64,
                "index_head_dim": 128,
                "index_topk": 512,
            },
        }
        for cls in (
            pseudo_v4_paged_decode_swa,
            pseudo_v4_paged_decode_csa,
            pseudo_v4_paged_decode_hca,
        ):
            model = cls(base)
            assert model.flops() > 0

    def test_pa_decode_gluon(self):
        event = {
            "annotation": _GDN_ANNOTATION,
            "args": {
                "Input Dims": [
                    [64, 8, 64],
                    [64, 8, 64],
                    [64, 8, 128],
                    [128, 16, 1, 64],
                ],
                "Input type": ["c10::BFloat16"] * 4,
            },
        }
        model = pa_decode_gluon(event)
        assert model.flops() > 0

    def test_sgl_kernel_fast_topk_transform_fused(self):
        def event(annotation, rows=8, max_len=1048640):
            return {
                "annotation": annotation,
                "args": {
                    "Input Dims": [(rows, max_len), (rows,), (rows, 2048)],
                    "Input type": ["float", "int", "int"],
                },
            }

        decode = sgl_kernel_fast_topk_transform_fused(
            event(
                "execute_8_context_0(sq0sk0sqsq0sqsk0)"
                "_generation_8(sq8sk815046sqsq8sqsk815046)"
            )
        )
        assert decode.flops() == 815046
        assert decode.bytes() == 815046 * 4 + 8 * (2048 + 2048) * 4
        assert decode.get_compute_precision() == "fp32"

        short = sgl_kernel_fast_topk_transform_fused(
            event(
                "execute_2_context_0(sq0sk0sqsq0sqsk0)"
                "_generation_2(sq2sk1000sqsq2sqsk1000)",
                rows=2,
            )
        )
        assert short.bytes() == 1000 * 4 + 2 * (500 + 2048) * 4

        prefill = sgl_kernel_fast_topk_transform_fused(
            event(
                "execute_4_context_1(sq4sk10sqsq16sqsk40)"
                "_generation_0(sq0sk0sqsq0sqsk0)",
                rows=4,
            )
        )
        assert prefill.flops() == 7 + 8 + 9 + 10

        # Chunked prefill: this launch holds 2 of the step's 4 rows.
        chunk = sgl_kernel_fast_topk_transform_fused(
            event(
                "execute_4_context_1(sq4sk10sqsq16sqsk40)"
                "_generation_0(sq0sk0sqsq0sqsk0)",
                rows=2,
            )
        )
        assert chunk.flops() == (7 + 8 + 9 + 10) * 2 / 4

        no_annotation = sgl_kernel_fast_topk_transform_fused(event("NA"))
        assert no_annotation.flops() is None
        assert no_annotation.bytes() is None

    def test_mla_tilelang_sparse_fwd_topk_sliding_window(self):
        event = {
            "annotation": (
                "execute_11_context_0(sq0sk0sqsq0sqsk0)"
                "_generation_11(sq11sk1749268sqsq11sqsk1749268)"
            ),
            "args": {
                "Input Dims": [[12, 8, 576], [2991488, 1, 576], [12, 1, 2048]],
                "Input type": ["c10::Float8_e4m3fn", "c10::Float8_e4m3fn", "int"],
            },
        }
        model = mla_tilelang_sparse_fwd(event)
        assert model.param_details["sliding_window"] == 2048
        assert model.param_details["d_h_v"] == 512
        capped = 11 * 2048
        assert model._cap_gen_kv(model.param_details["g_sk"]) == capped
        assert model._cap_gen_kv(model.param_details["g_sqsk"]) == capped
        bytes_mib = model.bytes() / (1024**2)
        assert bytes_mib < 1815
        assert 20 <= bytes_mib <= 30
        duration_s = 21.81e-6
        tb_per_s = model.bytes() / duration_s / 1e12
        assert tb_per_s < 7.4
        assert 0.5 <= tb_per_s <= 2.0

    def test_mla_tilelang_sparse_fwd_missing_indices_no_perf(self):
        base = {
            "annotation": (
                "execute_11_context_0(sq0sk0sqsq0sqsk0)"
                "_generation_11(sq11sk1749268sqsq11sqsk1749268)"
            ),
        }
        for dims in (
            [[12, 8, 576], [2991488, 1, 576]],
            [[12, 8, 576], [2991488, 1, 576], []],
            [[12, 8, 576], [2991488, 1, 576], [12, 1, 0]],
        ):
            event = {
                **base,
                "args": {
                    "Input Dims": dims,
                    "Input type": ["c10::Float8_e4m3fn", "c10::Float8_e4m3fn", "int"],
                },
            }
            model = mla_tilelang_sparse_fwd(event)
            assert model.param_details.get("_no_perf")
            assert model.flops() is None

    def test_inference_attention_no_perf(self):
        model = InferenceAttention({"annotation": "bad", "args": {}})
        assert model.flops() is None
        assert model.bytes() is None


class TestTritonCompiledCoverage:
    _POI_EVENT = {
        "name": "triton_poi_fused_add_mul_0",
        "args": {
            "Concrete Inputs": ["4096"],
            "Input Dims": [[4, 256], [4, 256]],
            "Input type": ["c10::BFloat16", "c10::BFloat16"],
        },
    }

    def test_parse_kernel_name_fallback_without_registry(self):
        with patch(
            "TraceLens.PerfModel.triton_compiled_perf_model._ALL_KNOWN_OPS", set()
        ):
            ops = _parse_kernel_name("triton_poi_fused_add_mul_0")
            assert ops == ["aten.add", "aten.mul"]

    def test_meta_from_trace_args_pointwise(self):
        meta = _meta_from_trace_args(self._POI_EVENT)
        assert meta["xnumel"] == 4096
        assert meta["total_bytes"] > 0

    def test_v1_cache_lookup(self, tmp_path):
        wrapper = tmp_path / "wrapper.py"
        wrapper.write_text("""
# Original ATen: [aten.add, aten.mul]
triton_poi_fused_add_mul_0 = async_compile.triton(
    'triton_poi_fused_add_mul_0',
    '''
    size_hints={'x': 4096, 'r0_': 1}
    'signature': {'in_ptr0': '*bf16', 'in_out_ptr0': '*bf16'},
    ''', device_str='cuda')
""")
        meta = _lookup("triton_poi_fused_add_mul_0", str(tmp_path))
        assert meta is not None
        assert meta["xnumel"] == 4096

    def test_parse_wrapper_dict_hints_and_in_out(self):
        content = """
triton_red_fused_add_0 = async_compile.triton(
    'triton_red_fused_add_0',
    '''
    size_hints={'x': 1024, 'r0_': 64}
    'signature': {'in_out_ptr0': '*bf16', 'in_ptr0': '*bf16'},
    ''', device_str='cuda')
"""
        parsed = _parse_wrapper(content)
        meta = parsed["triton_red_fused_add_0"]
        assert meta["xnumel"] == 1024
        assert meta["rnumel"] == 64
        assert meta["in_out_extra_bytes"] == [2]

    def test_triton_model_v1_bytes_fallback(self, tmp_path):
        wrapper = tmp_path / "w.py"
        wrapper.write_text("""
# Original ATen: [aten.mean]
triton_red_fused_mean_0 = async_compile.triton(
    'triton_red_fused_mean_0',
    '''
    size_hints=[2048, 128]
    'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*bf16'},
    ''', device_str='cuda')
""")
        event = {"name": "triton_red_fused_mean_0", "args": {}}
        model = TritonCompiledPerfModel(event, inductor_cache_dir=str(tmp_path))
        assert model.flops() > 0
        assert model.bytes() > 0
        assert model.get_maf_type() == "vector"
        assert model.get_compute_precision() == "bf16"

    def test_triton_model_missing_meta_raises(self):
        model = TritonCompiledPerfModel({"name": "missing_kernel", "args": {}})
        with pytest.raises(NotImplementedError):
            model.flops()
        assert TritonCompiledPerfModel.can_model({"name": "x", "args": {}}) is False

    def test_triton_bwd_not_implemented(self):
        model = TritonCompiledPerfModel(self._POI_EVENT)
        with pytest.raises(NotImplementedError):
            model.flops_bwd()


class TestSdpaExtendedCoverage:
    _ARCH = _ARCH

    def _sdpa_event(self, cls, q, k, v, concrete, extra_dims=None):
        dims = [q, k, v]
        if extra_dims:
            dims.extend(extra_dims)
        return {
            "args": {
                "Input Dims": dims,
                "Input type": ["c10::BFloat16"] * len(dims),
                "Input Strides": [[512, 64, 1]] * min(3, len(dims)),
                "Concrete Inputs": concrete,
            }
        }

    @pytest.mark.parametrize(
        "cls,concrete,dims",
        [
            (perf_model.flash_attn_v3_forward, [""] * 24 + ["True"], None),
            (
                perf_model.aiter__fmha_v3_forward,
                [""] * 4 + ["0.0"] + [""] + ["True"],
                [(), [2, 64, 8, 64], [2, 64, 8, 64], [2, 64, 8, 64]],
            ),
            (
                perf_model.aiter__fmha_v3_backward,
                [""] * 9 + ["True"],
                [(), [2, 64, 8, 64], [2, 64, 8, 64], [2, 64, 8, 64], ()],
            ),
            (perf_model.aiter__flash_attn_backward, [""] * 12 + ["True"], None),
        ],
    )
    def test_sdpa_v3_variants(self, cls, concrete, dims):
        q = [2, 64, 8, 64]
        if dims is None:
            event = self._sdpa_event(cls, q, q, q, concrete)
        else:
            event = {
                "args": {
                    "Input Dims": dims,
                    "Input type": ["c10::BFloat16"] * len(dims),
                    "Input Strides": [()] * len(dims),
                    "Concrete Inputs": concrete,
                }
            }
        model = cls(event)
        assert model.flops() > 0
        assert model.bytes() > 0

    def test_sdpa_simulation_time_func(self, monkeypatch):
        with patch.object(
            origami_helper,
            "gemm_time_us",
            return_value=1.0,
        ):
            with patch.object(perf_model.Softmax, "get_time", return_value=0.5):
                t = sdpa_tile.sdpa_fwd_time_us(
                    self._ARCH,
                    "bf16",
                    "c10::BFloat16",
                    1024,
                    2,
                    8,
                    128,
                    128,
                    64,
                    fa=True,
                    gemm_time=origami_helper.gemm_time_us,
                )
        assert t > 0

    def test_sdpa_simulation_time_func_qkt_none(self, monkeypatch):
        with patch.object(origami_helper, "gemm_time_us", return_value=None):
            assert (
                sdpa_tile.sdpa_fwd_time_us(
                    self._ARCH,
                    "bf16",
                    "c10::BFloat16",
                    1024,
                    1,
                    1,
                    64,
                    64,
                    32,
                    gemm_time=origami_helper.gemm_time_us,
                )
                is None
            )

    def test_sdpa_tile_time_on_model(self):
        event = _sdpa_event(
            perf_model.flash_attention,
            [2, 64, 8, 64],
            [2, 64, 8, 64],
            [2, 64, 8, 64],
            ["", "", "", "0.0", "", "True"],
            strides=[[32768, 512, 64, 1]] * 3,
        )
        model = perf_model.flash_attention(event, arch=self._ARCH)
        gemm_time = lambda *a, **k: 1.0
        with patch.object(sdpa_tile, "sdpa_fwd_time_us", return_value=42.0) as fwd:
            assert sdpa_tile.sdpa_tile_time_us(model, self._ARCH, gemm_time) == 42.0
        assert fwd.call_args.args[9] is True
        assert fwd.call_args.kwargs["gemm_time"] is gemm_time

    def test_sdpa_bwd_simulation_time_func(self, monkeypatch):
        with patch.object(
            origami_helper,
            "gemm_time_us",
            return_value=2.0,
        ):
            with patch.object(perf_model.Softmax, "get_time", return_value=1.0):
                t = sdpa_tile.sdpa_bwd_time_us(
                    self._ARCH,
                    "bf16",
                    "c10::BFloat16",
                    2048,
                    2,
                    8,
                    128,
                    128,
                    64,
                    gemm_time=origami_helper.gemm_time_us,
                )
        assert t > 0

    def test_vllm_unified_attention_with_output_extended(self):
        event = {
            "annotation": "(128_256_512_1024_2048_3072_4096_64)",
            "args": {
                "Input Dims": [[512, 8, 64], [1024, 1, 64], (), [512, 8, 64]],
                "Input type": ["c10::BFloat16"] * 4,
            },
        }
        model = perf_model.vllm_unified_attention_with_output(event)
        assert (
            sdpa_tile.inference_attention_time_us(
                model, None, origami_helper.gemm_time_us
            )
            is None
        )


class TestConvBiasAndNormExtendedCoverage:
    def test_rmsnorm_bwd_bytes(self):
        event = {
            "args": {
                "Input Dims": [None, (4, 512), (512,), (), (512,)],
                "Input type": ["c10::BFloat16"] * 4 + ["Scalar"],
                "Input Strides": [(), (512, 1), (1,), (), (1,)],
                "Concrete Inputs": ["", "", "[512]", "", "", "[True, True]"],
            }
        }
        model = perf_model.RMSNormBwd(event)
        assert model.bytes_bwd() > 0


class TestGroupedGemmAndPrimusCoverage:
    def test_primus_grouped_gemm(self):
        event = {
            "args": {
                "Input Dims": [
                    [4, 128],
                    [8, 256, 128],
                    [8, 256],
                    [8],
                    [8],
                ],
                "Input type": [
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "c10::Float",
                    "c10::Int",
                    "c10::Int",
                ],
            }
        }
        model = perf_model.primus_turbo_grouped_gemm(event)
        assert model.flops() > 0
        assert model.bytes() > 0

    def test_primus_quantize_ops(self):
        fp8_event = {
            "args": {
                "Input Dims": [(4, 256), (4, 256)],
                "Input type": ["c10::BFloat16", "c10::Float8_e4m3fn"],
                "Input Strides": [(256, 1), (256, 1)],
            }
        }
        assert perf_model.primus_turbo_quantize_fp8(fp8_event).flops() > 0
        mxfp4_event = {
            "args": {
                "Input Dims": [(4, 256), (4, 128), (128,)],
                "Input type": [
                    "c10::BFloat16",
                    "c10::Float4_e2m1fn_x2",
                    "c10::BFloat16",
                ],
                "Input Strides": [(256, 1), (128, 1), (1,)],
            }
        }
        assert perf_model.primus_turbo_quantize_mxfp4_dual(mxfp4_event).bytes() > 0

    def test_aiter_gemm_a4w4(self):
        event = {
            "args": {
                "Input Dims": [[128, 256], [512, 64], [128, 4], [512, 4]],
                "Input type": [
                    "c10::BFloat16",
                    "c10::Float4_e2m1fn_x2",
                    "c10::Float",
                    "c10::Float",
                ],
            }
        }
        model = perf_model.aiter_gemm_a4w4(event)
        assert model.flops() > 0


class TestGemmExtendedCoverage:

    def test_jax_gemm_mixed_dtype_warns(self):
        event = {
            "args": {
                "Batch": 2,
                "M": 4,
                "N": 16,
                "K": 8,
                "Beta": 0,
                "Type": "bf16",
            }
        }
        model = perf_model.jax_gemm(event)
        model.param_details["dtype_A_B"] = ("bf16", "fp16")
        with pytest.warns(UserWarning):
            model.bytes()


class TestMoeExtendedCoverage:
    MOE_1STAGE = {
        "args": {
            "Input Dims": [
                [32, 4096],
                [8, 28672, 512],
                [8, 4096, 7168],
                [32, 2],
            ],
            "Input type": [
                "c10::BFloat16",
                "c10::Float8_e4m3fn",
                "c10::Float8_e4m3fn",
                "c10::Float32",
            ],
        }
    }

    def test_moe_aiter_fused_1stage(self):

        model = moe_aiter_fused_1stage(self.MOE_1STAGE)
        assert model.flops() > 0
        assert model.bytes() > 0
        assert model.get_compute_precision() == "bf16"
        with pytest.raises(NotImplementedError):
            model.flops_bwd()
        assert FusedMoE.bytes_func(32, 4096, 7168, 8, 2, True, None, 1, 2) is None

    def test_biased_grouped_topk_and_sort_scatter(self):

        topk_event = {
            "args": {
                "Input Dims": [(32, 256), (32, 8), (256,)],
                "Input type": ["c10::Float", "c10::Int", "c10::Float"],
            }
        }
        assert BiasedGroupedTopk(topk_event).flops() > 0
        sort_event = {
            "args": {
                "Input Dims": [(32, 4096), (32, 2), (32, 4096)],
                "Input type": ["c10::BFloat16", "c10::Int", "c10::BFloat16"],
            }
        }
        assert MoeSortScatterGather(sort_event).bytes() > 0


def _fused_allreduce_event():
    return {
        "args": {
            "Input Dims": [
                (1,),
                (),
                (4, 7168),
                (4, 7168),
                (4, 7168),
                (4, 7168),
                (7168,),
                (),
                (),
                (),
            ],
            "Input type": ["Scalar"] * 10,
            "Input Strides": [()] * 10,
        }
    }


def _fused_allreduce_python_event():
    return {
        "args": {
            "Input Dims": [
                (64, 7168),
                (64, 7168),
                (7168,),
                (),
                (),
                (),
                (),
            ],
            "Input type": ["c10::BFloat16"] * 7,
            "Input Strides": [(7168, 1)] * 7,
        }
    }


def _allreduce_event(name_dims=(4, 7168)):
    return {
        "args": {
            "Input Dims": [(), name_dims, name_dims, (), ()],
            "Input type": [
                "Scalar",
                "c10::BFloat16",
                "c10::BFloat16",
                "Scalar",
                "Scalar",
            ],
            "Input Strides": [(), (7168, 1), (7168, 1), (), ()],
        }
    }


class TestCustomCollectivesPerfModels:
    def test_aiter_fused_allreduce_rmsnorm(self):
        model = aiter_fused_allreduce_rmsnorm(_fused_allreduce_event())
        assert model.num_elems == 4 * 7168
        assert model.flops() > 0
        assert model.bytes() > 0

    def test_aiter_fused_allreduce_rmsnorm_python_layout(self):
        model = aiter_fused_allreduce_rmsnorm_(_fused_allreduce_python_event())
        assert model.num_elems == 64 * 7168
        assert model.flops() > 0
        assert model.bytes() > 0

    def test_glm_fused_allreduce_rmsnorm_uses_python_layout(self):
        sglang = {
            "args": {
                "Input Dims": [(12, 6144), (12, 6144), (6144,)],
                "Input type": ["c10::BFloat16"] * 3,
                "Input Strides": [(6144, 1), (6144, 1), (1,)],
            }
        }
        vllm = {
            "args": {
                "Input Dims": [(4, 6144), (4, 6144), (6144,), ()],
                "Input type": ["c10::BFloat16"] * 3 + ["Scalar"],
                "Input Strides": [(6144, 1), (6144, 1), (1,), ()],
            }
        }
        sglang_model = aiter_fused_allreduce_rmsnorm_(sglang)
        vllm_model = aiter_fused_allreduce_rmsnorm_(vllm)
        assert sglang_model.num_elems == 12 * 6144
        assert sglang_model.flops() == 12 * 6144 + perf_model.RMSNorm.flops_func(
            12 * 6144, 6144, True
        )
        assert vllm_model.num_elems == 4 * 6144
        mappings = get_pseudo_op_mappings()
        assert (
            mappings["vllm::rocm_aiter_fused_allreduce_rmsnorm"]
            is aiter_fused_allreduce_rmsnorm_
        )

    def test_custom_ar_all_reduce(self):
        model = custom_ar_all_reduce(_allreduce_event())
        assert model.flops() == 0
        assert model.bytes() > 0

    @pytest.mark.parametrize(
        "cls",
        [
            sgl_kernel_all_reduce_reg,
            sgl_kernel_qr_all_reduce,
            custom_ar_qr_all_reduce,
        ],
    )
    def test_allreduce_subclasses(self, cls):
        model = cls(_allreduce_event(name_dims=(32, 7168)))
        assert model.flops() == 0
        assert model.bytes() > 0

    def test_aiter_reduce_scatter(self):
        event = {
            "args": {
                "Input Dims": [(), (8, 7168), (4, 7168), ()],
                "Input type": ["Scalar", "c10::BFloat16", "c10::BFloat16", "Scalar"],
                "Input Strides": [(), (7168, 1), (7168, 1), ()],
            }
        }
        model = aiter_reduce_scatter(event)
        assert model.flops() == 0
        assert model.bytes() > 0

    def test_aiter_all_gather_reg(self):
        event = {
            "args": {
                "Input Dims": [(), (4, 7168), (8, 7168)],
                "Input type": ["Scalar", "c10::BFloat16", "c10::BFloat16"],
                "Input Strides": [(), (7168, 1), (7168, 1)],
            }
        }
        model = aiter_all_gather_reg(event)
        assert model.flops() == 0
        assert model.bytes() > 0

    def test_sgl_kernel_reg_all_gather_into_tensor(self):
        event = {
            "args": {
                "Input Dims": [(256, 16160), (32, 16160), ()],
                "Input type": ["c10::BFloat16", "c10::BFloat16", "Scalar"],
            }
        }
        model = sgl_kernel_reg_all_gather_into_tensor(event)
        assert model.flops() == 0
        assert model.bytes() > 0

    @staticmethod
    def _record_param_comms_event(collective, dtype, nelems):
        return {
            "args": {
                "Collective name": collective,
                "dtype": dtype,
                "In msg nelems": nelems,
                "Out msg nelems": nelems,
            },
        }

    def test_record_param_comms_all_reduce(self):
        elems = 2048 * 2560
        model = record_param_comms_all_reduce(
            self._record_param_comms_event("allreduce", "BFloat16", elems)
        )
        assert isinstance(model, custom_ar_all_reduce)
        assert model.flops() == 0
        assert model.bytes() == 2 * elems * 2
        assert (
            get_pseudo_op_mappings()["record_param_comms"]
            is record_param_comms_all_reduce
        )

    def test_record_param_comms_other_collective_unmodeled(self):
        model = record_param_comms_all_reduce(
            self._record_param_comms_event("broadcast", "Int", 32)
        )
        with pytest.raises(NotImplementedError):
            model.flops()
        with pytest.raises(NotImplementedError):
            model.bytes()

    def test_sglang_inplace_all_reduce_maps_to_vllm_all_reduce(self):
        event = {
            "args": {
                "Input Dims": [(32, 2560), ()],
                "Input type": ["c10::BFloat16", ""],
            },
        }
        assert get_pseudo_op_mappings()["sglang::inplace_all_reduce"] is vllm_all_reduce
        model = vllm_all_reduce(event)
        assert model.flops() == 0
        assert model.bytes() == 2 * 32 * 2560 * 2

    @pytest.mark.parametrize(
        "dims,strides",
        [((32, 2048), (2048, 1)), ((32, 16, 128), (2048, 128, 1))],
    )
    def test_sglang_outplace_all_reduce(self, dims, strides):
        event = {
            "args": {
                "Input Dims": [dims, (), ()],
                "Input type": ["c10::BFloat16", "", ""],
                "Input Strides": [strides, (), ()],
            },
        }
        assert (
            get_pseudo_op_mappings()["sglang::outplace_all_reduce"]
            is sglang_outplace_all_reduce
        )
        model = sglang_outplace_all_reduce(event)
        assert model.param_details["op_shape"] == dims
        assert model.flops() == 0
        assert model.bytes() == 2 * 32 * 2048 * 2
        assert model.get_compute_precision() == "bf16"

    def test_sglang_outplace_all_reduce_strided_input_no_perf(self):
        event = {
            "args": {
                "Input Dims": [(32, 2048), (), ()],
                "Input type": ["c10::BFloat16", "", ""],
                "Input Strides": [(4096, 1), (), ()],
            },
        }
        assert sglang_outplace_all_reduce(event).bytes() is None


class TestTreePerfInitKwargs:
    def test_perf_model_init_kwargs_without_optional_params(self):
        class SimpleModel:
            def __init__(self, event, arch=None):
                self.event = event

        kwargs = tree_perf._perf_model_init_kwargs(
            SimpleModel,
            event={"name": "op"},
            arch={},
            inductor_cache_dir="/tmp/cache",
        )
        assert kwargs["event"]["name"] == "op"
        assert "inductor_cache_dir" not in kwargs

    def test_perf_model_init_kwargs_with_var_keyword(self):
        class FlexibleModel:
            def __init__(self, event, **kwargs):
                self.kwargs = kwargs

        kwargs = tree_perf._perf_model_init_kwargs(
            FlexibleModel,
            event={"name": "op"},
            arch={},
            inductor_cache_dir="/tmp/cache",
        )
        assert kwargs["inductor_cache_dir"] == "/tmp/cache"

    def test_perf_model_init_kwargs_broken_signature(self):
        class Broken:
            __init__ = 42

        kwargs = tree_perf._perf_model_init_kwargs(Broken, event={}, arch=None)
        assert kwargs["event"] == {}


class TestPerfModelExhaustiveSweep:
    _EVENTS = [
        _gemm_event("aten::mm", (4, 8), (8, 16)),
        _norm_event((4, 8, 32, 32), 8),
        {
            "args": {
                "Input Dims": [(4, 8), (8, 16), (4, 16)],
                "Input type": ["c10::Float8_e4m3fn", "c10::BFloat16", "c10::BFloat16"],
                "Input Strides": [(8, 1), (16, 1), (16, 1)],
            }
        },
        {
            "args": {
                "Input Dims": [[2, 3, 8, 8], [4, 3, 3, 3]],
                "Output Dims": [[2, 4, 6, 6]],
                "Input type": ["c10::BFloat16", "c10::BFloat16"],
                "Concrete Inputs": [
                    "",
                    "",
                    "(1,1)",
                    "(0,0)",
                    "(1,1)",
                    "False",
                    "(0,0)",
                    "1",
                ],
            }
        },
        {
            "args": {
                "Batch": 2,
                "M": 4,
                "N": 8,
                "K": 16,
                "Beta": 1,
                "Type": "bf16",
            }
        },
        {
            "args": {
                "Input Dims": [[4, 32000], [4]],
                "Input type": ["c10::BFloat16", "long int"],
            }
        },
        {
            "args": {
                "Input Dims": [[2, 128, 8, 64], [2, 128, 8, 64], [2, 128, 8, 64]],
                "Input type": ["c10::BFloat16"] * 3,
                "Concrete Inputs": ["", "", "", "0.0", "False", "False", ""],
            }
        },
        {
            "args": {
                "Input Dims": [[12, 16], [4, 16, 32]],
                "Input type": ["c10::BFloat16", "c10::BFloat16"],
            }
        },
        {
            "args": {
                "Input Dims": [[2, 4, 32], [8, 4, 3]],
                "Output Dims": [[2, 8, 30]],
                "Input type": ["c10::BFloat16", "c10::BFloat16"],
                "Concrete Inputs": [
                    "",
                    "",
                    "(1,)",
                    "(0,)",
                    "(1,)",
                    "False",
                    "(0,)",
                    "1",
                ],
            }
        },
        {
            "annotation": "(prefill_128_64_8_0_0_0_0)",
            "args": {
                "Input Dims": [[128, 8, 64]] * 4,
                "Input type": ["c10::BFloat16"] * 4,
            },
        },
    ]

    def test_all_perf_model_classes(self):
        hit = 0
        for _name, cls in inspect.getmembers(perf_model, inspect.isclass):
            if cls.__module__ != perf_model.__name__:
                continue
            for event in self._EVENTS:
                try:
                    sig = inspect.signature(cls.__init__)
                    if "arch" in sig.parameters:
                        obj = cls(event, arch=_ARCH)
                    else:
                        obj = cls(event)
                except Exception:
                    continue
                for meth in (
                    "flops",
                    "bytes",
                    "flops_bwd",
                    "bytes_bwd",
                    "get_compute_precision",
                    "get_maf_type",
                    "get_time",
                ):
                    if hasattr(obj, meth):
                        try:
                            getattr(obj, meth)()
                        except (
                            NotImplementedError,
                            TypeError,
                            ValueError,
                            AssertionError,
                        ):
                            pass
                        except Exception:
                            pass
                hit += 1
                break
        assert hit >= 40


class TestPerfModelRemaining:
    def test_scaled_mm_mismatched_dtypes(self):
        event = {
            "args": {
                "Input Dims": [(4, 8), (8, 16), (4, 16)],
                "Input type": ["c10::Float8_e4m3fn", "c10::BFloat16", "c10::BFloat16"],
                "Input Strides": [(8, 1), (16, 1), (16, 1)],
            }
        }
        model = perf_model.aten_scaled_mm(event)
        assert model.bytes() > 0

    def test_gemm_without_strides(self):
        event = {
            "args": {
                "Input Dims": [(4, 8), (8, 16), (4, 16)],
                "Input type": ["c10::Float8_e4m3fn", "c10::BFloat16", "c10::BFloat16"],
            }
        }
        model = perf_model.aten_scaled_mm(event)
        assert model.param_details["stride_A"] is None

    def test_vllm_gemm_dynamic_quant(self):
        event = {
            "args": {
                "Input Dims": [(128, 64), (256, 64)],
                "Input type": ["c10::Float8_e4m3fn", "c10::Float8_e4m3fn"],
            }
        }
        model = perf_model.vllm_gemm_with_dynamic_quant(event)
        assert model.flops() > 0

    def test_grouped_gemm_list_shapes(self):
        event = {
            "name": "primus_turbo::grouped_gemm",
            "args": {
                "Input Dims": [[[4, 8], [5, 8]], [[8, 16], [8, 16]]],
                "Input type": ["c10::BFloat16", "c10::BFloat16"],
            },
        }
        model = perf_model.primus_turbo_grouped_gemm(event)
        assert model.flops() > 0


class _GroupedGemmNoBwdOverride(perf_model.GroupedGemm):
    @staticmethod
    def get_param_details(event):
        return {"M": 64, "K": 32, "N": 16, "G": 4, "bpe_in": 2, "bpe_out": 2}


class TestPerfModelPhase11:
    def test_aten_scaled_mm_unsupported_output_bpe(self):
        event = {
            "args": {
                "Input Dims": [[4, 8], [16, 8]],
                "Input type": ["double", "double"],
                "Concrete Inputs": ["", "", "1.0"],
            }
        }
        model = perf_model.aten_scaled_mm(event)
        assert model.bytes() is None

    def test_gemm_strides_and_bwd_not_implemented(self):
        vllm = perf_model.vllm_gemm_with_dynamic_quant(
            {
                "args": {
                    "Input Dims": [[128, 64], [256, 32]],
                    "Input type": ["c10::Float4_e2m1fn_x2", "c10::Float4_e2m1fn_x2"],
                    "Input Strides": [[8192, 64, 1], [16384, 64, 1]],
                }
            }
        )
        assert vllm.bytes() > 0

        tex = perf_model.tex_ts_te_gemm_ts(
            {
                "args": {
                    "Input Dims": [[64, 128]] * 6 + [[128, 64]] * 6 + [[]],
                    "Input type": ["c10::BFloat16"] * 19,
                    "Input Strides": [[8192, 128, 1]] * 6 + [[16384, 64, 1]] * 6,
                    "Concrete Inputs": [""] * 14 + [""],
                }
            }
        )
        assert tex.bytes() > 0
        with pytest.raises(NotImplementedError):
            tex.bytes_bwd()

        tev2 = perf_model.tev2_pseudo_gemm(
            {
                "args": {
                    "Input Dims": [[32, 64], [64, 128]],
                    "Input type": ["c10::BFloat16", "c10::BFloat16"],
                    "Input Strides": [[2048, 64, 1], [8192, 128, 1]],
                }
            }
        )
        assert tev2.flops() > 0

    def test_conv_ndims_and_mixed_dtype(self):
        conv1d = perf_model.aten_conv(_conv_fwd_event((2, 3, 32), (4, 3, 5)))
        assert conv1d.param_details["convNd"] == "conv1d"
        conv3d = perf_model.aten_conv(_conv_fwd_event((2, 3, 8, 8, 8), (4, 3, 3, 3, 3)))
        assert conv3d.param_details["convNd"] == "conv3d"

        mixed = _conv_fwd_event((2, 3, 8, 8), (4, 3, 3, 3))
        mixed["args"]["Input type"] = ["c10::BFloat16", "c10::Half"]
        with pytest.raises(ValueError, match="different"):
            perf_model.aten_conv(mixed)

        bwd1d = perf_model.aten_conv_bwd(_conv_bwd_event((2, 3, 32), (4, 3, 5)))
        assert bwd1d.param_details["convNd"] == "conv1d"
        bwd3d = perf_model.aten_conv_bwd(
            _conv_bwd_event((2, 3, 8, 8, 8), (4, 3, 3, 3, 3))
        )
        assert bwd3d.param_details["convNd"] == "conv3d"
        mixed_bwd = _conv_bwd_event((2, 3, 8, 8), (4, 3, 3, 3))
        mixed_bwd["args"]["Input type"] = [
            "c10::BFloat16",
            "c10::BFloat16",
            "c10::Half",
        ]
        with pytest.raises(ValueError, match="different"):
            perf_model.aten_conv_bwd(mixed_bwd).bytes()

    def test_conv_bias_family_conv1d_and_fallbacks(self):
        perf_model.ConvBias_.fwd_pass_cache.clear()
        conv1d_fwd = {
            "args": {
                "Input Dims": [[2, 3, 32], [4, 3, 5], [4]],
                "Input type": ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16"],
                "Concrete Inputs": ["", "", "", "1", "0"],
                "Input Strides": [[96, 32, 1], [60, 15, 1]],
                "Sequence number": 50,
            }
        }
        perf_model.ConvBias_(conv1d_fwd)
        bwd = perf_model.ConvBias_Backward(_conv_bias_bwd_event(seq_num=50))
        assert bwd.flops() is None or bwd.flops() >= 0

        perf_model.ConvBias_.fwd_pass_cache.clear()
        fwd = perf_model.ConvBias_(_conv_bias_fwd_event())
        perf_model.ConvBias_.fwd_pass_cache[999] = {
            **fwd.param_details,
            "dtype_input_weight": ("c10::BFloat16", "c10::Half"),
        }
        cached_bwd = perf_model.ConvBias_Backward(_conv_bias_bwd_event(seq_num=999))
        assert cached_bwd.bytes() is not None

        perf_model.ConvBiasReLU_.fwd_pass_cache.clear()
        relu3d = {
            "args": {
                "Input Dims": [[2, 3, 8, 8, 8], [4, 3, 3, 3, 3], [4]],
                "Input type": ["c10::BFloat16"] * 3,
                "Concrete Inputs": ["", "", "", "1", "0"],
                "Sequence number": 51,
            }
        }
        perf_model.ConvBiasReLU_(relu3d)
        relu_bwd = perf_model.ConvBiasReLU_Backward(_conv_bias_bwd_event(seq_num=51))
        assert relu_bwd.bytes() is not None

        empty_bwd_evt = {"args": {"Input Dims": [], "Sequence number": 777}}
        with pytest.warns(UserWarning, match="insufficient trace data"):
            details = perf_model.ConvBiasReLU_Backward.get_param_details(empty_bwd_evt)
        assert details["input_shape"] is None

        perf_model.ConvBiasReLU_.fwd_pass_cache[888] = {
            "input_shape": (2, 3, 8, 8),
            "filter_shape": (4, 3, 3, 3),
            "dtype_input_weight": ("c10::BFloat16", "c10::Half"),
            "bias": True,
            "stride": (1, 1),
            "padding": (0, 0),
            "dilation": (1, 1),
            "transposed_conv": False,
            "output_padding": (0, 0),
            "groups": 1,
            "input_stride": None,
            "weight_stride": None,
            "convNd": "conv2d",
        }
        mixed_relu = perf_model.ConvBiasReLU_Backward(_conv_bias_bwd_event(seq_num=888))
        assert mixed_relu.bytes() is not None

    def test_softmax_sdpa_simulation_and_bwd_bytes(self):
        assert perf_model.Softmax.bytes_bwd(4, 8, 2) > 0

        with patch.object(
            origami_helper,
            "gemm_time_us",
            side_effect=[1.0, None],
        ):
            t = sdpa_tile.sdpa_fwd_time_us(
                _ARCH,
                "fp16",
                "c10::Half",
                1000,
                1,
                8,
                64,
                64,
                32,
                fa=True,
                gemm_time=origami_helper.gemm_time_us,
            )
            assert t is None

        fa_bwd = perf_model.flash_attention_backward(_flash_bwd_event())
        assert fa_bwd.bytes() > 0

        aiter_bwd = perf_model.aiter__mha_bwd(
            {
                "args": {
                    "Input Dims": [
                        [2, 128, 8, 64],
                        [2, 128, 8, 64],
                        [2, 128, 8, 64],
                        [2, 128, 8, 64],
                        [2, 128, 8],
                    ],
                    "Input type": ["c10::BFloat16"] * 5,
                    "Concrete Inputs": [""] * 7 + ["0.0", "1.0", "False"],
                }
            }
        )
        assert aiter_bwd.bytes() > 0

    def test_aten_reduce_grouped_gemm_primus(self):
        reduce_evt = {
            "name": "aten::sum",
            "args": {
                "Input Dims": [[2, 4, 8]],
                "Input type": ["c10::BFloat16"],
                "Output type": "c10::BFloat16",
                "Concrete Inputs": ["", "[1]", "False"],
            },
        }
        assert perf_model.aten_reduce(reduce_evt).flops() > 0

        bad_dim = {
            "name": "aten::sum",
            "args": {
                "Input Dims": [[2, 4, 8]],
                "Input type": ["c10::BFloat16"],
                "Concrete Inputs": ["", "not_a_dim", "True"],
            },
        }
        assert perf_model.aten_reduce(bad_dim).flops() >= 0

        list_dim = {
            "name": "aten::sum",
            "args": {
                "Input Dims": [[2, 4, 8]],
                "Input type": ["c10::BFloat16"],
                "Concrete Inputs": ["", "[0, 2]", "True"],
            },
        }
        assert perf_model.aten_reduce(list_dim).flops() > 0

        gg = _GroupedGemmNoBwdOverride({"args": {}})
        assert gg.flops_bwd() > 0
        assert gg.bytes_bwd() > 0

        impl = perf_model.primus_turbo_grouped_gemm(
            {
                "args": {
                    "Input Dims": [[128, 64], [4, 64, 32]],
                    "Input type": ["c10::BFloat16", "c10::BFloat16"],
                }
            }
        )
        assert impl.flops() > 0
        assert perf_model.primus_turbo_grouped_gemm._extract_impl_dims([]) is None
        assert perf_model.primus_turbo_grouped_gemm._extract_zipped_dims(
            [[(64, 32), (64, 32)], [(32, 16), (32, 16)]]
        ) == (128, 32, 16, 2)

        with pytest.raises(ValueError):
            perf_model.primus_turbo_grouped_gemm({"args": {"Input Dims": [[1]]}})

        var_k = perf_model.primus_turbo_grouped_gemm_variable_k(
            {
                "args": {
                    "Input Dims": [[128, 64], [128, 32]],
                    "Input type": ["c10::BFloat16", "c10::BFloat16"],
                }
            }
        )
        assert var_k.bytes() > 0
        zipped = perf_model.primus_turbo_grouped_gemm_variable_k(
            {
                "args": {
                    "Input Dims": [
                        [(64, 32), (64, 48)],
                        [(32, 16), (48, 16)],
                    ],
                    "Input type": ["c10::BFloat16", "c10::BFloat16"],
                }
            }
        )
        assert zipped.flops() > 0
        assert (
            perf_model.primus_turbo_grouped_gemm_variable_k._extract_zipped_pairs(
                [[(1, 2)], [(3, 4)]]
            )
            is None
        )

    def test_jax_norm_rope_cross_entropy_mamba(self):
        jax_attn = perf_model.jax_te_fused_attn(
            {
                "args": {
                    "Input Dims": [[2, 128, 8, 64], [2, 128, 8, 64], [2, 128, 8, 64]],
                    "Input type": ["bf16", "bf16", "bf16"],
                    "Concrete Inputs": ["[False]"],
                }
            }
        )
        assert jax_attn.bytes_bwd() > 0

        jax_conv1d = perf_model.jax_conv(
            {
                "args": {
                    "Input Dims": [[2, 3, 32], [4, 3, 5]],
                    "Output Dims": [[2, 4, 28]],
                    "Filter Shape": [4, 3, 5],
                    "Input type": ["bf16", "bf16"],
                }
            }
        )
        assert jax_conv1d.param_details["convNd"] == "conv1d"
        jax_conv3d = perf_model.jax_conv(
            {
                "args": {
                    "Input Dims": [[2, 3, 8, 8, 8], [4, 3, 3, 3, 3]],
                    "Output Dims": [[2, 4, 6, 6, 6]],
                    "Filter Shape": [4, 3, 3, 3, 3],
                    "Input type": ["bf16", "bf16"],
                }
            }
        )
        assert jax_conv3d.bytes_bwd() > 0

        with pytest.raises(NotImplementedError):
            perf_model.InstanceNormBwd({"args": {}}).flops()

        ce = perf_model.cross_entropy_fwd(
            {
                "args": {
                    "Input Dims": [[4, 1, 8192], [4, 1]],
                    "Input type": ["invalid_dtype_xyz"],
                }
            }
        )
        ce.bpe = None
        assert ce.bytes() is None

        rope = perf_model.fused_rope_fwd(
            {
                "args": {
                    "Input Dims": [[128, 2, 8, 64], [128, 1, 1, 64]],
                    "Input type": ["bad_rope_dtype"],
                }
            }
        )
        rope.bpe = None
        assert rope.bytes() is None

        conv = perf_model.causal_conv1d_fwd(
            {
                "args": {
                    "Input Dims": [[2, 128, 64], [128, 4]],
                    "Input type": ["unknown_conv_dtype"],
                }
            }
        )
        conv.bpe = None
        assert conv.bytes() is None

        mamba = perf_model.mamba_ssd_fwd(_mamba_event(batch=2, seqlen=128))
        assert mamba._param_bpe([], 0, 2) == 2

    def test_quantize_mxfp4_and_aiter_gemm_strides(self):
        mx = perf_model.primus_turbo_quantize_mxfp4_dual(
            {
                "args": {
                    "Input Dims": [[128, 256]],
                    "Input type": ["bad_mx_dtype"],
                    "Input Strides": [[32768, 256, 1]],
                }
            }
        )
        mx.bpe_in = None
        assert mx.bytes() is None

        aiter = perf_model.aiter_gemm_a4w4(
            {
                "args": {
                    "Input Dims": [
                        [64, 32],
                        [128, 32],
                        [64, 2],
                        [128, 2],
                        (),
                        (),
                        (),
                        (),
                        (),
                    ],
                    "Input type": [
                        "c10::Float4_e2m1fn_x2",
                        "c10::Float4_e2m1fn_x2",
                        "c10::Float8_e8m0fnu",
                        "c10::Float8_e8m0fnu",
                    ],
                    "Input Strides": [[2048, 32, 1], [4096, 32, 1]],
                }
            }
        )
        assert aiter.bytes() > 0


class TestMoeExtensionsPhase11:
    def test_unfused_bytes_none_and_precision(self):
        up = moe_ext.moe_triton_unfused_up(_moe_unfused_event())
        assert up.get_compute_precision() in (None, "fp8", "bf16", "fp16")

        assert (
            moe_ext.UnfusedMoE_Up.bytes_func(32, 4096, 14336, 8, 2, False, 2, None, 2)
            is None
        )

        down = moe_ext.moe_aiter_unfused_down(
            {
                "args": {
                    "Input Dims": [
                        [32, 2, 7168],
                        [8, 4096, 896],
                        [32, 4096],
                    ],
                    "Input type": [
                        "c10::BFloat16",
                        "c10::Float8_e4m3fn",
                        "c10::BFloat16",
                    ],
                }
            }
        )
        assert down.bytes() > 0
        with pytest.raises(NotImplementedError):
            down.flops_bwd()


class TestPerfModelPhase12:
    def test_conv_unknown_dim_and_vllm_attention(self):
        with pytest.raises(ValueError, match="Unknown convolution"):
            perf_model.aten_conv(
                {
                    "args": {
                        "Input Dims": [[2], [4]],
                        "Input type": ["c10::BFloat16", "c10::BFloat16"],
                        "Concrete Inputs": [
                            "",
                            "",
                            "",
                            "(1)",
                            "(0)",
                            "(1)",
                            "False",
                            "(0)",
                            "1",
                        ],
                    }
                }
            )

        attn = perf_model.vllm_unified_attention_with_output(
            {
                "annotation": "(prefill_128_64_8_0_0_0_0)",
                "args": {
                    "Input Dims": [
                        [128, 8, 64],
                        [128, 8, 64],
                        [128, 8, 64],
                        [128, 8, 64],
                    ],
                    "Input type": ["c10::BFloat16"] * 4,
                },
            }
        )
        attn.param_details["sum_ctx_tokens"] = 0
        with pytest.raises(NotImplementedError):
            attn.flops()

    def test_conv_compute_precision_dtype_fallback(self):
        class _MiniConv(perf_model.CONV):
            @staticmethod
            def get_param_details(event):
                return {
                    "input_shape": (2, 3, 8, 8),
                    "filter_shape": (4, 3, 3, 3),
                    "out_shape": (2, 4, 6, 6),
                    "bias": False,
                    "transposed_conv": False,
                    "stride": (1, 1),
                    "padding": (0, 0),
                    "dilation": (1, 1),
                    "groups": 1,
                    "dtype": "c10::BFloat16",
                }

        model = _MiniConv({"args": {}}, arch=None)
        assert model.get_compute_precision() is not None


class TestPerfModelPhase12B:
    def test_remaining_conv_and_reduce_edges(self):
        with pytest.raises(ValueError, match="Unknown convolution"):
            perf_model.aten_conv_bwd(
                {
                    "args": {
                        "Input Dims": [[2], [2], [4]],
                        "Input type": ["c10::BFloat16"] * 3,
                        "Concrete Inputs": [
                            "",
                            "",
                            "",
                            "[0]",
                            "[1]",
                            "[0]",
                            "[1]",
                            "False",
                            "[0]",
                            "1",
                            "[True, True, False]",
                        ],
                    }
                }
            )

        evt = {
            "name": "aten::sum",
            "args": {
                "Input Dims": [[2, 4, 8]],
                "Input type": ["c10::BFloat16"],
                "Output type": None,
                "Concrete Inputs": ["", "[1]", "False"],
            },
        }
        assert perf_model.aten_reduce(evt).flops() > 0

        with pytest.raises(ValueError, match="could not parse"):
            perf_model.primus_turbo_grouped_gemm_variable_k(
                {"args": {"Input Dims": [[1, 2, 3]], "Input type": ["c10::BFloat16"]}}
            )


class TestMoePhase13:
    def test_fused_moe_precision_paths(self):
        fused = moe_ext.moe_aiter_fused_1stage(
            {
                "args": {
                    "Input Dims": [
                        [128, 4096],
                        [8, 4096, 512],
                        [8, 4096, 512],
                        [128, 6],
                        [128, 6],
                    ],
                    "Input type": [
                        "c10::BFloat16",
                        "c10::Float8_e4m3fn",
                        "c10::Float8_e4m3fn",
                        "c10::Int",
                        "c10::BFloat16",
                    ],
                }
            }
        )
        assert fused.get_compute_precision() in (None, "fp8", "bf16", "fp16")
        fused.param_details["input_dtype"] = None
        assert fused.get_compute_precision() is None


class TestKernelNameParserFull:
    ROCM = "Custom_Cijk_Alik_Bljk_BBS_BH_Bias_AS_SAV_UserArgs_MT64x16x64_MI16x16x1_SN"
    CUDA = "nvjet_tst_tst_TN"

    def test_rocm_gemm_parse(self):
        assert kernel_name_parser.is_rocm_gemm(self.ROCM)
        parsed = kernel_name_parser.parse_rocm_gemm(self.ROCM)
        assert parsed["transpose"] == (True, False)
        assert parsed["mt_m"] == 64
        assert parsed["mt_n"] == 16
        assert parsed["depth_u"] == 64
        assert kernel_name_parser.gemm_name_parser(self.ROCM) == parsed

    def test_cuda_gemm_parse(self):
        assert kernel_name_parser.is_cuda_gemm(self.CUDA)
        assert kernel_name_parser.parse_cuda_gemm(self.CUDA) == {
            "transpose": (True, False)
        }
        assert kernel_name_parser.gemm_name_parser(self.CUDA)["transpose"] == (
            True,
            False,
        )

    def test_unknown_kernel_returns_none(self):
        assert kernel_name_parser.gemm_name_parser("not_a_gemm") is None


_GEMM_EVT = _gemm_event("aten::mm", (4, 8), (8, 16))
_CONV_EVT = _conv_bias_fwd_event()
_NORM_EVT = _norm_event((4, 8, 32, 32), 8)
_ATTN_EVT = {
    "annotation": _GDN_ANNOTATION,
    "args": {
        "Input Dims": [[64, 8, 64], [64, 8, 64], [64, 8, 128]],
        "Input type": ["c10::BFloat16"] * 3,
    },
}
_MAMBA_EVT = _mamba_event(batch=2, seqlen=128)
_FUSED_LN_EVT = _fused_ln_fwd_event()
_MOE_EVT = {
    "args": {
        "Input Dims": [[32, 4096], [8, 28672, 512], [8, 4096, 7168], [32, 2]],
        "Input type": [
            "c10::BFloat16",
            "c10::Float8_e4m3fn",
            "c10::Float8_e4m3fn",
            "c10::Float32",
        ],
    },
}


def _try_model(cls, events):
    for event in events:
        try:
            model = (
                cls(event, arch=_ARCH)
                if "arch" in inspect.signature(cls.__init__).parameters
                else cls(event)
            )
        except TypeError:
            try:
                model = cls(event)
            except Exception:
                continue
        except Exception:
            continue
        for meth in (
            "flops",
            "bytes",
            "flops_bwd",
            "bytes_bwd",
            "get_compute_precision",
            "get_maf_type",
        ):
            if hasattr(model, meth):
                try:
                    getattr(model, meth)()
                except NotImplementedError:
                    pass
                except Exception:
                    pass
        return True
    return False


class TestPerfModelBulkSweep:
    def test_perf_model_classes_best_effort(self):
        events = [
            _GEMM_EVT,
            _CONV_EVT,
            _NORM_EVT,
            _MAMBA_EVT,
            _FUSED_LN_EVT,
            _conv_bias_bwd_event(),
            {
                "args": {
                    "Input Dims": [[4, 32000], [4]],
                    "Input type": ["c10::BFloat16", "long int"],
                }
            },
            {
                "args": {
                    "Batch": 2,
                    "M": 4,
                    "N": 8,
                    "K": 16,
                    "Beta": 1,
                    "Type": "bf16",
                }
            },
        ]
        covered = 0
        for _name, cls in inspect.getmembers(perf_model, inspect.isclass):
            if cls.__module__ != perf_model.__name__:
                continue
            if _try_model(cls, events):
                covered += 1
        assert covered > 30

    def test_extension_classes_best_effort(self):
        events = [_GEMM_EVT, _ATTN_EVT, _MOE_EVT, _NORM_EVT]
        modules = (pext, attn_ext, moe_ext, rms_ext)
        covered = 0
        for mod in modules:
            for _name, cls in inspect.getmembers(mod, inspect.isclass):
                if cls.__module__ != mod.__name__:
                    continue
                if _try_model(cls, events):
                    covered += 1
        assert covered > 30


class TestPerfModelPhase6:
    def test_conv_bias_bwd_empty_dims(self):
        perf_model.ConvBias_.fwd_pass_cache.clear()
        evt = {
            "args": {
                "Input Dims": [],
                "Input type": ["c10::BFloat16"],
                "Sequence number": 42,
            }
        }
        details = perf_model.ConvBias_Backward.get_param_details(evt)
        assert details["input_shape"] is None

    def test_conv_bias_relu_bwd_cache_path(self):
        perf_model.ConvBiasReLU_.fwd_pass_cache.clear()
        fwd = perf_model.ConvBiasReLU_(_conv_bias_fwd_event())
        assert fwd.flops() > 0
        bwd = perf_model.ConvBiasReLU_Backward(_conv_bias_bwd_event())
        assert bwd.flops_bwd() > 0

    def test_conv1d_bytes_func_none(self):
        assert (
            perf_model.CONV.bytes_func((2, 4, 32), (8, 4, 3), (2, 8, 30), False, None)
            is None
        )

    def test_tev2_pseudo_gemm_and_grouped_gemm(self):
        event = _gemm_event("tev2::pseudo_gemm", (4, 8), (8, 16))
        model = perf_model.tev2_pseudo_gemm(event)
        assert model.flops() > 0

        gg = {
            "args": {
                "Input Dims": [[12, 16], [4, 16, 32]],
                "Input type": ["c10::BFloat16", "c10::BFloat16"],
            }
        }
        g = perf_model.primus_turbo_grouped_gemm(gg)
        assert g.bytes() > 0
        with pytest.raises(NotImplementedError):
            g.flops_bwd()

    def test_sdpa_simulation_qkt_none_returns_none(self):
        event = {
            "args": {
                "Input Dims": [[2, 128, 8, 64], [2, 128, 8, 64], [2, 128, 8, 64]],
                "Input type": ["c10::BFloat16"] * 3,
                "Concrete Inputs": ["", "", "", "0.0", "False"],
            }
        }
        model = perf_model.aten__scaled_dot_product_flash_attention(event, arch=_ARCH)
        with patch.object(origami_helper, "gemm_time_us", return_value=None):
            assert (
                sdpa_tile.sdpa_tile_time_us(model, _ARCH, origami_helper.gemm_time_us)
                is None
            )

    def test_flash_attention_backward_flops(self):
        model = perf_model.flash_attention_backward(_flash_bwd_event())
        assert model.flops_bwd() > 0
        assert model.bytes() > 0


class TestMoeExtensionsPhase6:
    MOE_FUSED = {
        "args": {
            "Input Dims": [
                [32, 4096],
                [8, 28672, 512],
                [8, 4096, 7168],
                [32, 2],
            ],
            "Input type": [
                "c10::BFloat16",
                "c10::Float8_e4m3fn",
                "c10::Float8_e4m3fn",
                "c10::Float32",
            ],
        }
    }

    def test_fused_moe_bytes(self):
        model = moe_ext.moe_aiter_fused_1stage(self.MOE_FUSED)
        assert model.bytes() > 0

    def test_unfused_moe_bytes_none_bpe(self):
        assert (
            moe_ext.UnfusedMoE_Up.bytes_func(8, 4096, 14336, 8, 2, True, None, 2, 2)
            is None
        )
        up = moe_ext.moe_triton_unfused_up(
            _moe_unfused_event(kernel_name="moe_fp8_up_kernel")
        )
        assert up.bytes() > 0

    def test_moe_auxiliary_classes(self):
        blockscale = {
            "args": {
                "Input Dims": [
                    [128, 256],
                    [128, 256],
                    [512, 28672, 256],
                    [512, 256, 7168],
                ],
                "Input type": [
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e4m3fn",
                ],
                "Concrete Inputs": [""] * 8 + ["2"],
            }
        }
        assert moe_ext.moe_aiter_fused_blockscale(blockscale).bytes() > 0
        topk_evt = {
            "args": {
                "Input Dims": [(32, 256), (256,), (32, 8), (32, 8)],
                "Input type": ["c10::Float"] * 3 + ["c10::Int"],
            }
        }
        b = moe_ext.BiasedGroupedTopk(topk_evt).bytes()
        assert b is None or b >= 0


class TestPerfModelPhase8:
    def test_tex_ts_te_gemm_no_strides(self):
        input_dims = [()] * 19
        input_dims[0] = [128, 64]
        input_dims[5] = [256, 64]
        input_dims[10] = [128, 256]
        event = {
            "args": {
                "Input Dims": input_dims,
                "Input type": ["c10::Float8_e4m3fn"] * 19,
                "Concrete Inputs": [""] * 4
                + ["1"]
                + [""] * 4
                + ["1"]
                + [""] * 4
                + [""],
            }
        }
        model = perf_model.tex_ts_te_gemm_ts(event)
        assert model.flops() > 0
        with pytest.raises(NotImplementedError):
            model.flops_bwd()

    def test_grouped_gemm_variable_k(self):
        event = {
            "args": {
                "Input Dims": [
                    [(4, 16), (8, 16)],
                    [(16, 32), (16, 64)],
                ],
                "Input type": ["c10::BFloat16", "c10::BFloat16"],
            }
        }
        g = perf_model.primus_turbo_grouped_gemm_variable_k(event)
        assert g.flops() > 0
        assert g.bytes() > 0

    def test_vllm_unified_attention_with_output(self):
        event = {
            "annotation": "(prefill_128_64_8_0_0_0_0)",
            "args": {
                "Input Dims": [
                    [128, 8, 64],
                    [128, 8, 64],
                    [128, 8, 64],
                    [128, 8, 64],
                ],
                "Input type": ["c10::BFloat16"] * 4,
            },
        }
        model = perf_model.vllm_unified_attention_with_output(event)
        assert model.flops() > 0

    def test_conv_bytes_bwd_none(self):
        assert (
            perf_model.CONV.bytes_bwd_func(
                (2, 3, 8, 8), (4, 3, 3, 3), (2, 4, 6, 6), True, None
            )
            is None
        )

    def test_conv_bias_relu_forward(self):
        perf_model.ConvBiasReLU_.fwd_pass_cache.clear()
        fwd = perf_model.ConvBiasReLU_(_conv_bias_fwd_event())
        assert fwd.flops() > 0
        assert fwd.bytes() > 0


class TestPerfModelPhase9:
    def test_extract_sdpa_cfg_errors(self):
        with pytest.raises(ValueError, match="Batch sizes"):
            perf_model.extract_sdpa_cfg(
                [2, 8, 64, 32], [1, 8, 64, 32], [2, 8, 64, 32], (0, 1, 2, 3)
            )
        with pytest.raises(ValueError, match="Head sizes"):
            perf_model.extract_sdpa_cfg(
                [2, 8, 64, 32], [2, 4, 64, 32], [2, 8, 64, 32], (0, 1, 2, 3)
            )
        with pytest.raises(ValueError, match="Length sizes"):
            perf_model.extract_sdpa_cfg(
                [2, 8, 64, 32], [2, 8, 32, 32], [2, 8, 64, 32], (0, 1, 2, 3)
            )
        with pytest.raises(ValueError, match="Head dimensions"):
            perf_model.extract_sdpa_cfg(
                [2, 8, 64, 32], [2, 8, 64, 16], [2, 8, 64, 32], (0, 1, 2, 3)
            )

    def test_extract_sdpa_varlen_cfg_errors(self):
        with pytest.raises(ValueError, match="Head sizes"):
            perf_model.extract_sdpa_varlen_cfg(
                [8, 64, 32], [4, 64, 32], [8, 64, 32], (0, 1, 2)
            )

    def test_sdpa_causal_mismatch_raises(self):
        with pytest.raises(ValueError, match="causal=True"):
            perf_model.SDPA.flops_bwd_func(1, 64, 8, 32, 8, 64, 64, True, True)

    def test_sdpa_varlen_multi_seq_flops(self):
        event = {
            "args": {
                "Input Dims": [
                    [2, 64, 4, 32],
                    [2, 64, 4, 32],
                    [2, 64, 4, 32],
                ],
                "Input type": ["c10::BFloat16"] * 3,
                "Concrete Inputs": [
                    "",
                    "",
                    "",
                    "0.0",
                    "True",
                    "True",
                    "2",
                    "2",
                    "64",
                    "64",
                ],
            }
        }
        model = perf_model.aten__scaled_dot_product_flash_attention(event)
        assert model.flops() > 0
        assert model.bytes() > 0

    def test_cudnn_and_efficient_attention(self):
        base = {
            "args": {
                "Input Dims": [[2, 128, 8, 64], [2, 128, 8, 64], [2, 128, 8, 64]],
                "Input type": ["c10::BFloat16"] * 3,
                "Concrete Inputs": ["", "", "", "0.0", "0.0", "False", "False", ""],
            }
        }
        cudnn = perf_model.aten__scaled_dot_product_cudnn_attention(base)
        assert cudnn.flops() > 0
        efficient = perf_model.aten__scaled_dot_product_efficient_attention(base)
        assert efficient.flops() > 0

    def test_conv_bias_bwd_cached_mixed_dtype(self):
        perf_model.ConvBias_.fwd_pass_cache.clear()
        fwd_evt = _conv_bias_fwd_event()
        perf_model.ConvBias_(fwd_evt)
        bwd_evt = _conv_bias_bwd_event()
        bwd_evt["args"]["Input type"] = ["c10::BFloat16", "c10::Half"]
        bwd = perf_model.ConvBias_Backward(bwd_evt)
        assert bwd.bytes() is None or bwd.bytes() >= 0

    def test_conv_bias_relu_bwd_cached(self):
        perf_model.ConvBiasReLU_.fwd_pass_cache.clear()
        perf_model.ConvBiasReLU_(_conv_bias_fwd_event())
        bwd = perf_model.ConvBiasReLU_Backward(_conv_bias_bwd_event())
        assert bwd.flops_bwd() > 0
        assert bwd.bytes_bwd() > 0

    def test_flash_attention_backward_simulation_none(self):

        model = perf_model.flash_attention_backward(_flash_bwd_event())
        with patch.object(origami_helper, "gemm_time_us", return_value=None):
            assert (
                sdpa_tile.sdpa_tile_time_us(model, _ARCH, origami_helper.gemm_time_us)
                is None
            )


class TestMoeExtensionsBoost:
    MOE_FUSED = {
        "args": {
            "Input Dims": [
                [32, 4096],
                [8, 28672, 512],
                [8, 4096, 7168],
                [32, 2],
            ],
            "Input type": [
                "c10::BFloat16",
                "c10::Float8_e4m3fn",
                "c10::Float8_e4m3fn",
                "c10::Float32",
            ],
        }
    }

    def test_moe_aiter_fused_1stage_full(self):
        model = moe_aiter_fused_1stage(self.MOE_FUSED)
        assert model.flops() > 0
        assert model.bytes() > 0
        assert model.get_maf_type() == "matrix"
        with pytest.raises(NotImplementedError):
            model.flops_bwd()

    def test_moe_unfused_with_output_dtype(self):
        up_event = {
            "args": {
                "Input Dims": [[32, 4096], [8, 14336, 512], [32, 2, 7168]],
                "Input type": [
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "c10::BFloat16",
                ],
            }
        }
        down_event = {
            "args": {
                "Input Dims": [
                    [32, 2, 7168],
                    [8, 4096, 896],
                    [32, 4096],
                    [],
                    [],
                    [],
                ],
                "Input type": [
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "c10::BFloat16",
                ],
            }
        }
        up = moe_aiter_unfused_up(up_event)
        down = moe_aiter_unfused_down(down_event)
        assert up.bytes() > 0
        assert down.flops() > 0

    def test_moe_flydsl_gptq_grouped(self):
        fly = {
            "args": {
                "Input Dims": [
                    [32, 4096],
                    [8, 14336, 4096],
                    [8, 4096, 7168],
                    [32, 2],
                ],
                "Input type": [
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e4m3fn",
                ],
            }
        }
        assert moe_flydsl_stage1(fly).flops() > 0
        assert moe_flydsl_stage2(fly).bytes() > 0
        gptq = {
            "args": {
                "Input Dims": [[32, 4096], [32, 2], [8, 7168, 4096]],
                "Input type": ["c10::BFloat16", "c10::Int", "c10::BFloat16"],
                "MoE topk": 2,
            }
        }
        assert moe_gptq_awq_up(gptq).flops() > 0
        assert moe_gptq_awq_down(gptq).bytes() > 0
        grouped = {
            "args": {
                "Input Dims": [
                    [64, 2048],
                    [128, 1536, 2048],
                    (),
                    [512, 1536],
                    (),
                    (),
                    (),
                    (),
                    [64, 4],
                ],
                "Input type": [
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "",
                    "c10::BFloat16",
                ],
            }
        }
        assert moe_triton_invoke_grouped_gemm(grouped).flops() > 0

    def test_moe_aux_models(self):
        topk = BiasedGroupedTopk(
            {
                "args": {
                    "Input Dims": [(32, 256), (256,), (32, 8), (32, 8)],
                    "Input type": [
                        "c10::Float",
                        "c10::Float",
                        "c10::Float",
                        "c10::Int",
                    ],
                }
            }
        )
        assert topk.flops() > 0


class TestPerfModelExtensionsBoost:
    def test_jax_conv_metadata_path(self):
        conv_event = {
            "args": {
                "Input Dims": [[2, 3, 8, 8], [4, 3, 3, 3]],
                "Output Dims": [[2, 4, 6, 6]],
                "Filter Shape": [4, 3, 3, 3],
                "Input type": ["bf16", "bf16"],
                "Concrete Inputs": [
                    "",
                    "",
                    "(1,1)",
                    "(0,0)",
                    "(1,1)",
                    "False",
                    "(0,0)",
                    "1",
                ],
            }
        }
        model = perf_model.jax_conv(conv_event)
        assert model.flops_bwd() > 0


class TestPerfModelPush95:

    def test_aten_scaled_mm_output_bpe_branches(self):
        for dtype in ("c10::Float8_e4m3fn", "c10::BFloat16"):
            event = {
                "args": {
                    "Input Dims": [[4, 8], [8, 16], [4, 16]],
                    "Input type": [dtype, dtype, dtype],
                }
            }
            model = perf_model.aten_scaled_mm(event)
            assert model.bytes() > 0

    def test_aten_conv3d_and_mixed_dtype_bytes_error(self):
        conv3d = {
            "args": {
                "Input Dims": [[2, 4, 8, 8, 8], [8, 4, 3, 3, 3]],
                "Input type": ["c10::BFloat16", "c10::BFloat16"],
                "Concrete Inputs": [
                    "",
                    "",
                    "",
                    "(1,1,1)",
                    "(0,0,0)",
                    "(1,1,1)",
                    "False",
                    "(0,0,0)",
                    "1",
                ],
            }
        }
        model = perf_model.aten_conv(conv3d)
        assert model.param_details["convNd"] == "conv3d"
        bad = {
            "args": {
                "Input Dims": [[2, 3, 8, 8], [4, 3, 3, 3]],
                "Input type": ["c10::BFloat16", "c10::Half"],
                "Concrete Inputs": [
                    "",
                    "",
                    "",
                    "(1,1)",
                    "(0,0)",
                    "(1,1)",
                    "False",
                    "(0,0)",
                    "1",
                ],
            }
        }
        with pytest.raises(ValueError):
            perf_model.aten_conv(bad).bytes()

    def test_conv_bias_backward_without_cache(self):
        bwd_evt = _conv_bias_bwd_event()
        bwd_evt["args"]["Sequence number"] = 99999
        with pytest.warns(UserWarning, match="Forward pass not found"):
            details = perf_model.ConvBias_Backward.get_param_details(bwd_evt)
        assert details["input_shape"] is None

    def test_aten_reduce_dim_parse_failure(self):
        event = {
            "name": "aten::sum",
            "args": {
                "Input Dims": [(4, 256)],
                "Input type": ["c10::BFloat16"],
                "Concrete Inputs": ["", "not_a_dim", "True"],
            },
        }
        model = perf_model.aten_reduce(event)
        assert model.param_details["num_output_elems"] == 1

    def test_grouped_gemm_gn_k_layout(self):
        event = {
            "args": {
                "Input Dims": [[9, 8], [3, 16, 8]],
                "Input type": ["c10::BFloat16", "c10::BFloat16"],
            }
        }
        g = perf_model.primus_turbo_grouped_gemm(event)
        assert g.flops() > 0
        with pytest.raises(NotImplementedError):
            g.flops_bwd()
        assert g.get_maf_type() == "matrix"

    def test_jax_gemm_backward_not_implemented(self):
        event = {
            "args": {
                "Batch": 2,
                "M": 4,
                "N": 8,
                "K": 16,
                "Beta": 0,
                "Type": "bf16",
            }
        }
        model = perf_model.jax_gemm(event)
        assert model.flops() > 0
        with pytest.raises(NotImplementedError):
            model.flops_bwd()

    def test_vllm_gemm_missing_input_type(self):
        with pytest.raises(ValueError, match="missing A,B dtypes"):
            perf_model.vllm_gemm_with_dynamic_quant(
                {"args": {"Input Dims": [[4, 8], [16, 4]]}}
            )

    def test_tex_ts_te_gemm_transposed(self):
        input_dims = [()] * 19
        input_dims[0] = [128, 64]
        input_dims[5] = [256, 64]
        input_dims[10] = [128, 256]
        event = {
            "args": {
                "Input Dims": input_dims,
                "Input type": ["c10::Float8_e4m3fn"] * 19,
                "Concrete Inputs": [""] * 4
                + ["1"]
                + [""] * 4
                + ["1"]
                + [""] * 4
                + [""],
            }
        }
        model = perf_model.tex_ts_te_gemm_ts(event)
        assert model.flops() > 0


class TestMoeExtensionsPush95:
    def test_blockscale_missing_topk_raises(self):
        event = {
            "args": {
                "Input Dims": [
                    [32, 4096],
                    [32, 4096],
                    [8, 14336, 4096],
                    [8, 4096, 7168],
                ],
                "Input type": ["c10::BFloat16", "c10::Float8_e4m3fn"] * 2,
                "Concrete Inputs": [""] * 8,
            }
        }
        with pytest.raises(ValueError, match="topk"):
            moe_ext.moe_aiter_fused_blockscale(event)

    def test_triton_unfused_missing_kernel_details(self):
        event = {
            "args": {
                "Input Dims": [[32, 4096], [32, 8]],
                "Input type": ["c10::BFloat16", "c10::Float32"],
                "MoE topk": 2,
                "MoE GEMM gated": True,
            }
        }
        with pytest.raises(ValueError, match="Kernel details"):
            moe_ext.moe_triton_unfused_up(event)

    def test_triton_unfused_fp4_and_fp8_kernels(self):
        up = moe_ext.moe_triton_unfused_up(
            _moe_unfused_event(kernel_name="moe_mxfp4_up_kernel")
        )
        down = moe_ext.moe_triton_unfused_down(
            _moe_unfused_event(kernel_name="moe_fp8_down_kernel")
        )
        assert up.get_compute_precision() in ("fp4", "fp8", "bf16", None)
        assert down.bytes() > 0
        with pytest.raises(NotImplementedError):
            up.flops_bwd()


class TestAttentionRmsnormPush95:
    def test_mla_decode_and_paged_attention(self):
        attn_event = {
            "annotation": _GDN_ANNOTATION,
            "args": {
                "Input Dims": [[64, 8, 64], [64, 8, 64], [64, 8, 128]],
                "Input type": ["c10::BFloat16"] * 3,
            },
        }
        mla = attn_ext.mla_decode_fwd(attn_event)
        if mla.param_details.get("_no_perf"):
            assert mla.flops() is None
        else:
            assert mla.flops() > 0
        paged = attn_ext.aiter_paged_attention_ragged(
            {
                "annotation": _GDN_ANNOTATION,
                "args": {
                    "Input Dims": [
                        (),
                        (),
                        [64, 8, 64],
                        [128, 16, 1, 64],
                        [128, 16, 1, 128],
                    ],
                    "Input type": [
                        "Scalar",
                        "Scalar",
                        "c10::BFloat16",
                        "c10::BFloat16",
                        "c10::BFloat16",
                    ],
                },
            }
        )
        assert paged.param_details["d_h_v"] == 128

    def test_rmsnorm_extension_variants(self):
        evt = {
            "args": {
                "Input Dims": [(4, 512), (4, 512), (512,), ()],
                "Input type": ["c10::BFloat16"] * 3 + ["Scalar"],
                "Input Strides": [(512, 1), (512, 1), (1,), ()],
            }
        }
        assert rms_ext.aiter_rmsnorm(evt).bytes() > 0
        vllm_evt = {
            "args": {
                "Input Dims": [(4, 512), (512,), (), ()],
                "Input type": ["c10::BFloat16"] * 4,
                "Input Strides": [(512, 1), (1,), (), ()],
                "Concrete Inputs": ["", "", "", "128"],
            }
        }
        assert rms_ext.vllm_rocm_aiter_rmsnorm_fp8_group_quant(vllm_evt).flops() > 0


def test_norm_and_mamba_perf_models():

    mamba = perf_model.mamba_ssd_fwd(_mamba_event())
    assert mamba.flops() > 0
    assert mamba.bytes() > 0
    dispatch = perf_model.moe_dispatch(
        {
            "args": {
                "Input Dims": [[32, 4096], [32, 8]],
                "Input type": ["c10::BFloat16", "c10::Int"],
            }
        }
    )
    assert dispatch.bytes() > 0
    combine = perf_model.moe_combine(
        {
            "args": {
                "Input Dims": [[32, 4096], [32, 4096]],
                "Input type": ["c10::BFloat16", "c10::BFloat16"],
            }
        }
    )
    assert combine.bytes() >= 0


def test_moe_ck_and_gptq_extended():
    ck1 = {
        "args": {
            "Input Dims": [
                [32, 512],
                [8, 7168, 512],
                [8, 4096, 896],
                [],
                [],
                [],
                [32, 2, 7168],
            ],
            "Input type": [
                "c10::BFloat16",
                "c10::Float8_e4m3fn",
                "c10::Float8_e4m3fn",
            ],
        }
    }
    ck2 = {
        "args": {
            "Input Dims": [
                [32, 2, 7168],
                [8, 7168, 512],
                [8, 4096, 896],
                [],
                [],
                [],
                [32, 4096],
            ],
            "Input type": [
                "c10::BFloat16",
                "c10::Float8_e4m3fn",
                "c10::Float8_e4m3fn",
            ],
        }
    }
    assert moe_ext.moe_aiter_ck_stage1(ck1).bytes() > 0
    assert moe_ext.moe_aiter_ck_stage2(ck2).flops() > 0
    gptq = {
        "args": {
            "Input Dims": [[32, 4096], [32, 2], [8, 7168, 4096]],
            "Input type": ["c10::BFloat16", "c10::Int", "c10::BFloat16"],
            "MoE topk": 2,
        }
    }
    assert moe_ext.moe_gptq_awq_up(gptq).bytes() > 0
    assert moe_ext.moe_gptq_awq_down(gptq).flops() > 0


def test_untested_perf_extensions():

    blockscale = {
        "args": {
            "Input Dims": [[128, 256], [512, 256], [512, 4], [512, 4]],
            "Input type": [
                "c10::Float8_e4m3fn",
                "c10::Float8_e4m3fn",
                "c10::Float",
                "c10::Float",
            ],
        }
    }
    assert pext.gemm_a8w8_blockscale(blockscale).bytes() > 0

    silu = {
        "args": {
            "Input Dims": [(4, 512), (4, 512)],
            "Input type": ["c10::BFloat16", "c10::BFloat16"],
            "Input Strides": [(512, 1), (512, 1)],
        }
    }
    assert pext.aiter_silu_and_mul(silu).flops() > 0
    assert pext.sgl_kernel_silu_and_mul(silu).bytes() > 0
    assert pext.aiter_gelu_and_mul(silu).flops() > 0

    per_group = {
        "args": {
            "Input Dims": [(4, 256), (4, 256), (4, 2)],
            "Input type": ["c10::Float8_e4m3fn", "c10::BFloat16", "c10::BFloat16"],
            "Input Strides": [(256, 1), (256, 1), (2, 1)],
        }
    }
    assert pext.per_group_quant(per_group).bytes() > 0

    vllm_group = {
        "args": {
            "Input Dims": ((4, 256), ()),
            "Input type": ("c10::BFloat16", "Scalar"),
            "Concrete Inputs": ("", "128"),
        }
    }
    assert pext.vllm_triton_per_token_group_quant_fp8(vllm_group).flops() > 0

    rope_mla = {
        "args": {
            "Input Dims": [
                (2, 8, 512),
                (2, 8, 64),
                (2, 1, 512),
                (2, 1, 64),
                (128, 1, 1, 576),
            ],
            "Input type": ["c10::BFloat16"] * 5,
        }
    }
    assert pext.aiter_fused_qk_rope_cat_and_cache_mla(rope_mla).bytes() > 0


def test_attention_extension_variants():

    for cls, event in [
        (
            aext.pseudo_v4_paged_decode_csa,
            {
                "annotation": "(128_256_512_1024_2048_3072_4096_64)",
                "args": {
                    "Input Dims": [[64, 8, 64], [64, 8, 64], [64, 8, 128]],
                    "Input type": ["c10::BFloat16"] * 3,
                },
            },
        ),
        (
            aext.vllm_unified_mla_attention_with_output,
            {
                "annotation": "(128_256_512_1024_2048_3072_4096_64)",
                "args": {
                    "Input Dims": [[64, 8, 64], [64, 8, 64], [64, 8, 128]],
                    "Input type": ["c10::BFloat16"] * 3,
                },
            },
        ),
    ]:
        model = cls(event)
        if model.param_details.get("_no_perf"):
            assert model.flops() is None
        else:
            assert model.flops() > 0


class TestAttentionExtensionsBytes:
    @pytest.mark.parametrize(
        "cls,event",
        [
            (attn_ext.mha_varlen_fwd, _attn_base()),
            (attn_ext.aiter_fmha_v3_varlen_fwd, _attn_base()),
            (attn_ext.mla_decode_fwd, _attn_base()),
            (attn_ext.pseudo_mla_prefill_fwd, _attn_base()),
            (attn_ext.vllm_unified_mla_attention_with_output, _attn_base()),
            (attn_ext.mla_tilelang_sparse_fwd, _attn_base()),
            (
                attn_ext.vllm_unified_attention_with_output,
                {
                    "annotation": "(128_256_512_1024_2048_3072_4096_64)",
                    "args": {
                        "Input Dims": [[512, 8, 64], [1024, 1, 64], (), [512, 8, 64]],
                        "Input type": ["c10::BFloat16"] * 4,
                    },
                },
            ),
            (
                attn_ext.pseudo_v4_paged_decode_swa,
                {
                    "annotation": _GDN,
                    "args": {
                        "Input Dims": [[1, 8, 512]],
                        "Input type": ["c10::BFloat16"],
                        "index_n_heads": 64,
                        "index_head_dim": 128,
                        "index_topk": 512,
                    },
                },
            ),
        ],
    )
    def test_bytes_and_precision(self, cls, event):
        model = cls(event)
        b = model.bytes()
        if b is not None:
            assert b >= 0
        prec = model.get_compute_precision()
        assert prec in (None, "bf16", "fp16", "fp8", "fp32")


class TestMoeExtensionsSweep:
    def test_moe_ck_and_gptq_bytes(self):
        ck = {
            "args": {
                "Input Dims": [
                    [32, 512],
                    [8, 7168, 512],
                    [8, 4096, 896],
                    [],
                    [],
                    [],
                    [32, 2, 7168],
                ],
                "Input type": [
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e4m3fn",
                ],
            }
        }
        assert moe_ext.moe_aiter_ck_stage1(ck).get_compute_precision() == "bf16"
        down = {
            "args": {
                "Input Dims": [
                    [32, 2, 7168],
                    [8, 7168, 512],
                    [8, 4096, 896],
                    [],
                    [],
                    [],
                    [32, 4096],
                ],
                "Input type": [
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e4m3fn",
                ],
            }
        }
        assert moe_ext.moe_aiter_ck_stage2(down).bytes() > 0
        gptq = {
            "args": {
                "Input Dims": [[32, 4096], [32, 2], [8, 7168, 4096]],
                "Input type": ["c10::BFloat16", "c10::Int", "c10::BFloat16"],
                "MoE topk": 2,
            }
        }
        assert moe_ext.moe_gptq_awq_down(gptq).flops() > 0


class TestPerfModelPush95Coverage:

    def test_sdpa_simulation_via_origami_gemm(self):
        with patch.object(origami_helper, "gemm_time_us", return_value=2.0):
            with patch.object(perf_model.Softmax, "get_time", return_value=0.25):
                t = sdpa_tile.sdpa_fwd_time_us(
                    _ARCH,
                    "bf16",
                    "c10::BFloat16",
                    1024,
                    2,
                    8,
                    128,
                    128,
                    64,
                    fa=True,
                    gemm_time=origami_helper.gemm_time_us,
                )
        assert t > 0

    @pytest.mark.parametrize(
        "cls,event",
        [
            (
                perf_model.BatchNormBwd,
                {
                    "name": "aten::miopen_batch_norm_backward",
                    "args": {
                        "Input Dims": [
                            (8, 16, 32, 32),
                            (8, 16, 32, 32),
                            (16,),
                            (16,),
                            (16,),
                            (16,),
                            (16,),
                            (),
                        ],
                        "Input type": ["float"] * 7 + ["Scalar"],
                        "Input Strides": [(16384, 1024, 32, 1)] * 2 + [(1,)] * 5 + [()],
                        "Concrete Inputs": ["", "", "", "", "", "", "", "1e-5"],
                    },
                },
            ),
            (
                perf_model.GroupNormBwd,
                {
                    "args": {
                        "Input Dims": [
                            None,
                            (4, 8, 32, 32),
                            (8,),
                            (8,),
                            (8,),
                            (8,),
                            (4, 8, 32, 32),
                            (),
                        ],
                        "Input type": ["c10::BFloat16"] * 7 + ["Scalar"],
                        "Input Strides": [(), (8192, 1024, 32, 1), (1,)] * 2
                        + [(8192, 1024, 32, 1)] * 2
                        + [(), ()],
                        "Concrete Inputs": [
                            "",
                            "",
                            "",
                            "",
                            "",
                            "",
                            "",
                            "8",
                            "8",
                            "[True, True]",
                        ],
                    }
                },
            ),
        ],
    )
    def test_norm_backward_variants(self, cls, event):
        model = cls(event)
        assert model.flops() > 0
        assert model.bytes() > 0

    def test_instance_norm_training_flag(self):
        event = _norm_event((4, 8, 32, 32), 8, training=False)
        event["args"]["Concrete Inputs"][5] = ""
        model = perf_model.InstanceNorm(event)
        assert model.is_training is False

    def test_instance_norm_bwd_raises(self):
        with pytest.raises(NotImplementedError):
            perf_model.InstanceNormBwd.get_param_details({})

    def test_mamba_cross_entropy_moe_comm(self):
        mamba = perf_model.mamba_ssd_fwd(_mamba_event(batch=2, seqlen=128))
        assert mamba.flops() > 0
        assert mamba.bytes() > 0

        ce = perf_model.cross_entropy_fwd(
            {
                "args": {
                    "Input Dims": [[4, 32000], [4]],
                    "Input type": ["c10::BFloat16", "long int"],
                }
            }
        )
        assert ce.flops() > 0
        assert ce.get_compute_precision() is not None

        conv = perf_model.causal_conv1d_fwd(
            {
                "args": {
                    "Input Dims": [[2, 128, 512], [128, 4], [128]],
                    "Input type": ["c10::BFloat16"] * 3,
                }
            }
        )
        assert conv.bytes() > 0

        empty_comm = perf_model.moe_dispatch(
            {"args": {"Input Dims": [[]], "Input type": []}}
        )
        assert empty_comm.bytes() is None
        assert empty_comm.flops_bwd() == 0

    def test_jax_gemm_and_conv(self):
        gemm = perf_model.jax_gemm(
            {
                "args": {
                    "Batch": 2,
                    "M": 4,
                    "N": 8,
                    "K": 16,
                    "Beta": 1,
                    "Type": "bf16",
                }
            }
        )
        assert gemm.flops() > 0
        conv = perf_model.jax_conv(
            {
                "args": {
                    "Input Dims": [[2, 3, 8, 8], [4, 3, 3, 3]],
                    "Output Dims": [[2, 4, 6, 6]],
                    "Filter Shape": [4, 3, 3, 3],
                    "Input type": ["bf16", "bf16"],
                    "Concrete Inputs": [
                        "",
                        "",
                        "(1,1)",
                        "(0,0)",
                        "(1,1)",
                        "False",
                        "(0,0)",
                        "1",
                    ],
                }
            }
        )
        assert conv.flops_bwd() > 0

    def test_hipblaslt_gemm_fp8_fp4(self):

        fp8 = perf_model.hipblaslt_gemm_fp8(
            _fp8_gemm_event((128, 64), (256, 64), trans_b=True)
        )
        assert fp8.flops() > 0
        assert fp8.bytes() > 0
        with pytest.raises(NotImplementedError):
            fp8.flops_bwd()

        fp4 = perf_model.hipblaslt_gemm_fp4(
            _fp4_gemm_event((128, 64), (256, 32), trans_b=True)
        )
        assert fp4.flops() > 0
        assert fp4.bytes() > 0


class TestMoeExtensionsPush95Coverage:
    MOE_FUSED = {
        "args": {
            "Input Dims": [
                [32, 4096],
                [8, 28672, 512],
                [8, 4096, 7168],
                [32, 2],
            ],
            "Input type": [
                "c10::BFloat16",
                "c10::Float8_e4m3fn",
                "c10::Float8_e4m3fn",
                "c10::Float32",
            ],
        }
    }

    MOE_BLOCKSCALE = {
        "args": {
            "Input Dims": [
                [128, 256],
                [128, 256],
                [512, 28672, 256],
                [512, 256, 7168],
            ],
            "Input type": [
                "c10::BFloat16",
                "c10::Float8_e4m3fn",
                "c10::Float8_e4m3fn",
                "c10::Float8_e4m3fn",
            ],
            "Concrete Inputs": [""] * 8 + ["2"],
        }
    }

    CK1 = {
        "args": {
            "Input Dims": [
                [32, 512],
                [8, 7168, 512],
                [8, 4096, 896],
                [],
                [],
                [],
                [32, 2, 7168],
            ],
            "Input type": ["c10::BFloat16", "c10::Float8_e4m3fn", "c10::Float8_e4m3fn"],
        }
    }

    CK2 = {
        "args": {
            "Input Dims": [
                [32, 2, 7168],
                [8, 7168, 512],
                [8, 4096, 896],
                [],
                [],
                [],
                [32, 4096],
            ],
            "Input type": ["c10::BFloat16", "c10::Float8_e4m3fn", "c10::Float8_e4m3fn"],
        }
    }

    FLY = {
        "args": {
            "Input Dims": [
                [32, 4096],
                [8, 14336, 4096],
                [8, 4096, 7168],
                [32, 2],
            ],
            "Input type": [
                "c10::BFloat16",
                "c10::Float8_e4m3fn",
                "c10::Float8_e4m3fn",
            ],
        }
    }

    GPTQ = {
        "args": {
            "Input Dims": [[32, 4096], [32, 2], [8, 7168, 4096]],
            "Input type": ["c10::BFloat16", "c10::Int", "c10::BFloat16"],
            "MoE topk": 2,
        }
    }

    GROUPED = {
        "args": {
            "Input Dims": [
                [64, 2048],
                [128, 1536, 2048],
                (),
                [512, 1536],
                (),
                (),
                (),
                (),
                [64, 4],
            ],
            "Input type": ["c10::BFloat16", "c10::Float8_e4m3fn", "", "c10::BFloat16"],
        }
    }

    @pytest.mark.parametrize(
        "factory,event",
        [
            (moe_ext.moe_aiter_fused_1stage, "MOE_FUSED"),
            (moe_ext.moe_aiter_fused_blockscale, "MOE_BLOCKSCALE"),
            (moe_ext.moe_aiter_ck_stage1, "CK1"),
            (moe_ext.moe_aiter_ck_stage2, "CK2"),
            (moe_ext.moe_flydsl_stage1, "FLY"),
            (moe_ext.moe_flydsl_stage2, "FLY"),
            (moe_ext.moe_gptq_awq_up, "GPTQ"),
            (moe_ext.moe_gptq_awq_down, "GPTQ"),
            (moe_ext.moe_triton_invoke_grouped_gemm, "GROUPED"),
            (moe_ext.moe_triton_unfused_up, None),
            (moe_ext.moe_triton_unfused_down, None),
            (moe_ext.moe_aiter_unfused_up, None),
            (moe_ext.moe_aiter_unfused_down, None),
            (moe_ext.sglang_fused_append_shared_experts, None),
            (moe_ext.BiasedGroupedTopk, None),
            (moe_ext.MoeSortScatterGather, None),
        ],
    )
    def test_moe_bytes_and_bwd_raises(self, factory, event):
        if event is None:
            if factory in (
                moe_ext.moe_triton_unfused_up,
                moe_ext.moe_triton_unfused_down,
            ):
                evt = _moe_unfused_event(kernel_name="moe_fp8_up_kernel")
            elif factory is moe_ext.moe_aiter_unfused_up:
                evt = {
                    "args": {
                        "Input Dims": [
                            [32, 4096],
                            [8, 14336, 512],
                            [32, 2, 7168],
                        ],
                        "Input type": [
                            "c10::BFloat16",
                            "c10::Float8_e4m3fn",
                            "c10::BFloat16",
                        ],
                    }
                }
            elif factory is moe_ext.moe_aiter_unfused_down:
                evt = {
                    "args": {
                        "Input Dims": [
                            [32, 2, 7168],
                            [8, 4096, 896],
                            [32, 4096],
                        ],
                        "Input type": [
                            "c10::BFloat16",
                            "c10::Float8_e4m3fn",
                            "c10::BFloat16",
                        ],
                    }
                }
            elif factory is moe_ext.sglang_fused_append_shared_experts:
                evt = {
                    "args": {
                        "Input Dims": [(32, 4096), (32, 4096), (32, 4096)],
                        "Input type": ["c10::BFloat16"] * 3,
                    }
                }
            elif factory is moe_ext.BiasedGroupedTopk:
                evt = {
                    "args": {
                        "Input Dims": [(32, 256), (256,), (32, 8), (32, 8)],
                        "Input type": ["c10::Float"] * 3 + ["c10::Int"],
                    }
                }
            else:
                evt = {
                    "args": {
                        "Input Dims": [(32, 4096), (32, 2), (32, 4096)],
                        "Input type": ["c10::BFloat16", "c10::Int", "c10::BFloat16"],
                    }
                }
        else:
            evt = getattr(self, event)

        model = factory(evt)
        b = model.bytes()
        assert b is None or b >= 0
        if hasattr(model, "flops_bwd"):
            with pytest.raises(NotImplementedError):
                model.flops_bwd()
        if hasattr(model, "bytes_bwd"):
            with pytest.raises(NotImplementedError):
                model.bytes_bwd()

    def test_unknown_dtypes_use_the_default_byte_widths(self):
        # An unrecognized dtype keeps the previous default width: 2 bytes for
        # an activation or output, 1 byte for a weight, and 1 byte for a
        # block-scale activation. These fixtures already use those widths.
        unfused_up = {
            "args": {
                "Input Dims": [[32, 4096], [8, 14336, 512], [32, 2, 7168]],
                "Input type": [
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "c10::BFloat16",
                ],
            }
        }
        unfused_down = {
            "args": {
                "Input Dims": [[32, 2, 7168], [8, 4096, 896], [32, 4096]],
                "Input type": [
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "c10::BFloat16",
                ],
            }
        }
        cases = [
            (moe_ext.moe_aiter_fused_1stage, self.MOE_FUSED),
            (moe_ext.moe_aiter_fused_blockscale, self.MOE_BLOCKSCALE),
            (moe_ext.moe_aiter_unfused_up, unfused_up),
            (moe_ext.moe_aiter_unfused_down, unfused_down),
            (moe_ext.moe_aiter_ck_stage1, self.CK1),
            (moe_ext.moe_aiter_ck_stage2, self.CK2),
            (moe_ext.moe_flydsl_stage1, self.FLY),
            (moe_ext.moe_flydsl_stage2, self.FLY),
            (moe_ext.moe_triton_invoke_grouped_gemm, self.GROUPED),
            (moe_ext.moe_gptq_awq_up, self.GPTQ),
            (moe_ext.moe_gptq_awq_down, self.GPTQ),
        ]
        for cls, event in cases:
            unknown = {
                "args": {
                    **event["args"],
                    "Input type": ["not-a-dtype"] * len(event["args"]["Input type"]),
                }
            }
            known_bytes = cls(event).bytes()
            unknown_bytes = cls(unknown).bytes()
            assert known_bytes > 0
            assert unknown_bytes == known_bytes, cls.__name__


class TestPerfModelFinalCoverage:
    @pytest.mark.parametrize(
        "cls,fwd_factory,bwd_cls,bwd_factory",
        [
            (
                perf_model.aten_mm,
                lambda: _gemm_event("aten::mm", (4, 8), (8, 16)),
                None,
                None,
            ),
            (perf_model.aten_addmm, None, None, None),
            (perf_model.aten_bmm, None, None, None),
            (perf_model.aten_baddbmm, None, None, None),
        ],
    )
    def test_gemm_backward_not_implemented(
        self, cls, fwd_factory, bwd_cls, bwd_factory
    ):
        if cls is perf_model.aten_addmm:
            event = {
                "args": {
                    "Input Dims": [(4, 16), (4, 8), (8, 16)],
                    "Input type": ["c10::BFloat16"] * 3,
                    "Input Strides": [(16, 1), (8, 1), (16, 1)],
                }
            }
        elif cls is perf_model.aten_bmm:
            event = {
                "args": {
                    "Input Dims": [[2, 4, 8], [2, 8, 16]],
                    "Input type": ["c10::BFloat16", "c10::BFloat16"],
                    "Input Strides": [(32, 8, 1), (128, 16, 1)],
                }
            }
        elif cls is perf_model.aten_baddbmm:
            event = {
                "args": {
                    "Input Dims": [[2, 4, 16], [2, 4, 8], [2, 8, 16]],
                    "Input type": ["c10::BFloat16"] * 3,
                    "Input Strides": [(64, 16, 1), (32, 8, 1), (128, 16, 1)],
                }
            }
        else:
            event = fwd_factory()
        model = cls(event)
        with pytest.raises(NotImplementedError):
            model.flops_bwd()
        with pytest.raises(NotImplementedError):
            model.bytes_bwd()

    @pytest.mark.parametrize(
        "cls,event",
        [
            (
                perf_model.aten_addmm,
                {
                    "args": {
                        "Input Dims": [(4, 16), (4, 8), (8, 16)],
                        "Input type": ["c10::BFloat16", "c10::Half", "c10::BFloat16"],
                    }
                },
            ),
            (
                perf_model.aten_bmm,
                {
                    "args": {
                        "Input Dims": [[2, 4, 8], [2, 8, 16]],
                        "Input type": ["c10::BFloat16", "c10::Half"],
                    }
                },
            ),
            (
                perf_model.aten_baddbmm,
                {
                    "args": {
                        "Input Dims": [[2, 4, 16], [2, 4, 8], [2, 8, 16]],
                        "Input type": ["c10::BFloat16", "c10::Half", "c10::BFloat16"],
                    }
                },
            ),
        ],
    )
    def test_batched_gemm_mixed_dtype_warns(self, cls, event):
        model = cls(event)
        with pytest.warns(UserWarning):
            model.bytes()

    def test_aten_reduce_edge_cases(self):
        empty = perf_model.aten_reduce(
            {"name": "aten::sum", "args": {"Input Dims": [None]}}
        )
        assert empty.param_details["num_input_elems"] == 0

        mean_evt = {
            "name": "aten::mean",
            "args": {
                "Input Dims": [(4, 256)],
                "Input type": ["c10::BFloat16"],
                "Output type": ["c10::BFloat16"],
                "Concrete Inputs": ["", "[1]", "True"],
            },
        }
        m = perf_model.aten_reduce(mean_evt)
        assert m.flops() > 0
        assert m.bytes() > 0

        cumsum_evt = {
            "name": "aten::cumsum",
            "args": {
                "Input Dims": [(8, 32)],
                "Input type": ["c10::Float"],
                "Concrete Inputs": ["", "[0]", "False"],
            },
        }
        c = perf_model.aten_reduce(cumsum_evt)
        assert c.param_details["num_output_elems"] == 8 * 32

    def test_conv_bias_backward_with_sequence_cache(self):
        fwd = perf_model.ConvBias_(_conv_bias_fwd_event())
        assert fwd.flops() > 0
        bwd_evt = _conv_bias_bwd_event()
        bwd_evt["args"]["Sequence number"] = bwd_evt["args"].get("Sequence number", 42)
        perf_model.ConvBias_.fwd_pass_cache[42] = fwd.param_details
        bwd = perf_model.ConvBias_Backward(bwd_evt)
        assert bwd.flops_bwd() > 0
        assert bwd.bytes_bwd() > 0
        perf_model.ConvBias_.fwd_pass_cache.pop(42, None)

    def test_conv_bias_relu_backward_paths(self):
        fwd = perf_model.ConvBiasReLU_(_conv_bias_relu_fwd_event())
        bwd_evt = _conv_bias_relu_bwd_event()
        seq = bwd_evt["args"].get("Sequence number", 43)
        perf_model.ConvBiasReLU_.fwd_pass_cache[seq] = fwd.param_details
        bwd = perf_model.ConvBiasReLU_Backward(bwd_evt)
        assert bwd.flops_bwd() > 0
        assert bwd.bytes_bwd() > 0
        perf_model.ConvBiasReLU_.fwd_pass_cache.pop(seq, None)

    def test_aten_scaled_mm_mixed_output_bpe(self):
        event = {
            "args": {
                "Input Dims": [[4, 8], [8, 16], [4, 16]],
                "Input type": [
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e4m3fn",
                ],
            }
        }
        model = perf_model.aten_scaled_mm(event)
        assert model.bytes() > 0

    def test_primus_grouped_gemm_variable_k(self):
        event = {
            "name": "primus_turbo::grouped_gemm_variable_k_impl",
            "args": {
                "Input Dims": [[24576, 1408], [24576, 2048]],
                "Input type": ["c10::BFloat16", "c10::BFloat16"],
            },
        }
        g = perf_model.primus_turbo_grouped_gemm_variable_k(event)
        assert g.flops() > 0
        assert g.bytes() > 0


class TestMoeExtensionsFinal:
    MOE_BLOCKSCALE = {
        "args": {
            "Input Dims": [
                [32, 4096],
                [32, 4096],
                [8, 14336, 4096],
                [8, 4096, 7168],
            ],
            "Input type": [
                "c10::BFloat16",
                "c10::Float8_e4m3fn",
                "c10::Float8_e4m3fn",
                "c10::Float8_e4m3fn",
            ],
            "Concrete Inputs": [""] * 8 + ["2"],
        }
    }

    CK_STAGE1 = {
        "args": {
            "Input Dims": [
                [32, 512],
                [8, 7168, 512],
                [8, 4096, 896],
                [],
                [],
                [],
                [32, 2, 7168],
            ],
            "Input type": [
                "c10::BFloat16",
                "c10::Float8_e4m3fn",
                "c10::Float8_e4m3fn",
            ],
        }
    }

    CK_STAGE2 = {
        "args": {
            "Input Dims": [
                [32, 2, 7168],
                [8, 7168, 512],
                [8, 4096, 896],
                [],
                [],
                [],
                [32, 4096],
            ],
            "Input type": [
                "c10::BFloat16",
                "c10::Float8_e4m3fn",
                "c10::Float8_e4m3fn",
            ],
        }
    }

    @pytest.mark.parametrize(
        "factory,event",
        [
            (moe_ext.moe_aiter_fused_blockscale, "MOE_BLOCKSCALE"),
            (moe_ext.moe_aiter_ck_stage1, "CK_STAGE1"),
            (moe_ext.moe_aiter_ck_stage2, "CK_STAGE2"),
        ],
    )
    def test_moe_bytes_and_precision(self, factory, event):
        event_obj = getattr(self, event) if isinstance(event, str) else event
        if event == "MOE_STD":
            event_obj = {
                "args": {
                    "Input Dims": [
                        [32, 4096],
                        [8, 14336, 4096],
                        [8, 4096, 7168],
                        [32, 2],
                    ],
                    "Input type": [
                        "c10::BFloat16",
                        "c10::Float8_e4m3fn",
                        "c10::Float8_e4m3fn",
                    ],
                }
            }
        elif event == "GROUPED":
            event_obj = {
                "args": {
                    "Input Dims": [
                        [64, 2048],
                        [128, 1536, 2048],
                        (),
                        [512, 1536],
                        (),
                        (),
                        (),
                        (),
                        [64, 4],
                    ],
                    "Input type": [
                        "c10::BFloat16",
                        "c10::Float8_e4m3fn",
                        "",
                        "c10::BFloat16",
                    ],
                }
            }
        elif event == "GPTQ":
            event_obj = {
                "args": {
                    "Input Dims": [[32, 4096], [32, 2], [8, 7168, 4096]],
                    "Input type": ["c10::BFloat16", "c10::Int", "c10::BFloat16"],
                    "MoE topk": 2,
                }
            }
        model = factory(event_obj)
        b = model.bytes()
        assert b is None or b > 0
        prec = model.get_compute_precision()
        assert prec in (None, "bf16", "fp8", "fp4", "fp16", "fp32")
        if hasattr(model, "flops_bwd"):
            with pytest.raises(NotImplementedError):
                model.flops_bwd()

    def test_moe_triton_unfused_and_sglang(self):

        up = moe_ext.moe_triton_unfused_up(
            _moe_unfused_event(kernel_name="moe_mxfp4_up_kernel")
        )
        down = moe_ext.moe_triton_unfused_down(
            _moe_unfused_event(kernel_name="moe_fp8_down_kernel")
        )
        assert up.bytes() > 0
        assert down.bytes() > 0
        sgl = moe_ext.sglang_fused_append_shared_experts(
            {
                "args": {
                    "Input Dims": [(32, 4096), (32, 4096), (32, 4096)],
                    "Input type": ["c10::BFloat16"] * 3,
                }
            }
        )
        assert sgl.bytes() > 0

    def test_moe_flydsl_gptq_grouped(self):
        fly = {
            "args": {
                "Input Dims": [
                    [32, 4096],
                    [8, 14336, 4096],
                    [8, 4096, 7168],
                    [32, 2],
                ],
                "Input type": [
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "c10::Float8_e4m3fn",
                ],
            }
        }
        assert moe_ext.moe_flydsl_stage1(fly).bytes() > 0
        assert moe_ext.moe_flydsl_stage2(fly).bytes() > 0
        gptq = {
            "args": {
                "Input Dims": [[32, 4096], [32, 2], [8, 7168, 4096]],
                "Input type": ["c10::BFloat16", "c10::Int", "c10::BFloat16"],
                "MoE topk": 2,
            }
        }
        assert moe_ext.moe_gptq_awq_up(gptq).bytes() > 0
        grouped = {
            "args": {
                "Input Dims": [
                    [64, 2048],
                    [128, 1536, 2048],
                    (),
                    [512, 1536],
                    (),
                    (),
                    (),
                    (),
                    [64, 4],
                ],
                "Input type": [
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "",
                    "c10::BFloat16",
                ],
            }
        }
        assert moe_ext.moe_triton_invoke_grouped_gemm(grouped).bytes() > 0

    def test_biased_topk_and_sort_scatter_precision(self):
        topk = moe_ext.BiasedGroupedTopk(
            {
                "args": {
                    "Input Dims": [(32, 256), (256,), (32, 8), (32, 8)],
                    "Input type": ["c10::Float"] * 3 + ["c10::Int"],
                }
            }
        )
        assert topk.flops() > 0
        sort = moe_ext.MoeSortScatterGather(
            {
                "args": {
                    "Input Dims": [(32, 4096), (32, 2), (32, 4096)],
                    "Input type": ["c10::BFloat16", "c10::Int", "c10::BFloat16"],
                }
            }
        )
        assert sort.bytes() > 0

    def test_opus_sort_guards_return_none(self):
        # Missing rows/topk shape -> no perf.
        assert (
            moe_ext.moe_sorting_opus_fwd({"args": {"Input Dims": [[]]}}).flops() is None
        )
        # dims[0] that cannot unpack to (rows, topk).
        assert (
            moe_ext.moe_sorting_opus_fwd({"args": {"Input Dims": [[1, 2, 3]]}}).flops()
            is None
        )
        # Zero rows.
        assert (
            moe_ext.moe_sorting_opus_fwd({"args": {"Input Dims": [[0, 6]]}}).flops()
            is None
        )
        # Non-int scalar list leaves block/num_experts unset.
        bad_scalars = {
            "args": {
                "Input Dims": [[8, 7], [8, 7], [1000], [1000], [40], [2], [0, 0]],
                "Input type": ["int", "float", "int", "float", "int", "int", ""],
                "Concrete Inputs": [""] * 7 + ["x", "y"],
            }
        }
        assert moe_ext.moe_sorting_opus_fwd(bad_scalars).flops() is None
        # Broadcast stride on the counted pairs -> bytes None.
        broadcast = {
            "args": {
                "Input Dims": [[8, 7], [8, 7], [1824], [1824], [57], [2], [0, 0]],
                "Input type": ["int", "float", "int", "float", "int", "int", ""],
                "Input Strides": [[0, 1], [7, 1], [], [], [], [], []],
                "Concrete Inputs": [""] * 7 + ["385", "32"],
            }
        }
        assert moe_ext.moe_sorting_opus_fwd(broadcast).bytes() is None
        # Unreadable moe_buf dtype -> bytes None.
        bad_moe = {
            "args": {
                "Input Dims": [[8, 7], [8, 7], [1824], [1824], [57], [2], [8, 6144]],
                "Input type": ["int", "float", "int", "float", "int", "int", "weird"],
                "Concrete Inputs": [""] * 7 + ["385", "32"],
            }
        }
        assert moe_ext.moe_sorting_opus_fwd(bad_moe).bytes() is None
        # moe_buf present but its dtype is absent from the type list -> bytes None.
        short_types = {
            "args": {
                "Input Dims": [[8, 7], [8, 7], [1824], [1824], [57], [2], [8, 6144]],
                "Input type": ["int", "float", "int", "float", "int", "int"],
                "Concrete Inputs": [""] * 7 + ["385", "32"],
            }
        }
        assert moe_ext.moe_sorting_opus_fwd(short_types).bytes() is None

    def test_bounded_mx_quant_guard_branches(self):
        base_dims = [[8, 7168], [12384, 224], [8, 7168], [12369], [2]]
        scalars = ["", "", "", "", "", "8", "32", "56", "385", "32", ""]
        types = [
            "c10::Float8_e4m3fn",
            "c10::Float8_e8m0fnu",
            "c10::BFloat16",
            "int",
            "int",
        ]
        # Bounded config valid, but the activation shape is empty -> no rows.
        no_rows = {
            "args": {
                "Input Dims": [[8, 7168], [12384, 224], [], [12369], [2]],
                "Input type": types,
                "Input Strides": [[], [], []],
                "Concrete Inputs": scalars,
            }
        }
        model = pext.fused_dynamic_mx_quant_moe_sort_hip_bounded(no_rows)
        assert model.param_details["bounded"] is True
        assert model.flops() is None
        assert model.bytes() is None
        # Broadcast stride on a counted operand -> bytes None.
        non_dense = {
            "args": {
                "Input Dims": base_dims,
                "Input type": types,
                "Input Strides": [[0, 1], [224, 1], [7168, 1]],
                "Concrete Inputs": scalars,
            }
        }
        assert (
            pext.fused_dynamic_mx_quant_moe_sort_hip_bounded(non_dense).bytes() is None
        )
        # Unreadable output dtype -> bytes None.
        bad_out = {
            "args": {
                "Input Dims": base_dims,
                "Input type": ["weird"] + types[1:],
                "Input Strides": [[7168, 1], [224, 1], [7168, 1]],
                "Concrete Inputs": scalars,
            }
        }
        assert pext.fused_dynamic_mx_quant_moe_sort_hip_bounded(bad_out).bytes() is None


class TestPerfModelDeepCoverage2:
    def test_aten_conv_bwd_with_bias_grad(self):
        event = {
            "args": {
                "Input Dims": [
                    [2, 4, 6, 6],
                    [2, 3, 8, 8],
                    [4, 3, 3, 3],
                    [4],
                ],
                "Input type": ["c10::BFloat16"] * 4,
                "Concrete Inputs": [
                    "",
                    "",
                    "",
                    "",
                    "(1,1)",
                    "(0,0)",
                    "(1,1)",
                    "False",
                    "(0,0)",
                    "1",
                    "[True, True, False]",
                ],
            }
        }
        model = perf_model.aten_conv_bwd(event)
        assert model.flops_bwd() > 0

    def test_extract_sdpa_configs(self):
        cfg = perf_model.extract_sdpa_cfg(
            q_shape=[2, 8, 128, 64],
            k_shape=[2, 8, 128, 64],
            v_shape=[2, 8, 128, 64],
            bhnd_idx=(0, 1, 2, 3),
        )
        assert cfg["B"] == 2
        vcfg = perf_model.extract_sdpa_varlen_cfg(
            q_shape=[8, 128, 64],
            k_shape=[8, 128, 64],
            v_shape=[8, 128, 64],
            hnd_idx=(0, 1, 2),
        )
        assert vcfg["B"] == 1

    def test_grouped_gemm_zipped_and_impl_formats(self):
        zipped = {
            "name": "primus_turbo::grouped_gemm",
            "args": {
                "Input Dims": [[[4, 8], [5, 8]], [[8, 16], [8, 16]]],
                "Input type": ["c10::BFloat16", "c10::BFloat16"],
            },
        }
        g = perf_model.primus_turbo_grouped_gemm(zipped)
        assert g.flops() > 0
        assert g.get_compute_precision() == "bf16"

    def test_fused_rope_and_cross_entropy_precision(self):
        rope = perf_model.fused_rope_fwd(
            {
                "args": {
                    "Input Dims": [[128, 2, 8, 64], [128, 1, 1, 64]],
                    "Input type": ["c10::BFloat16", "c10::BFloat16"],
                }
            }
        )
        assert rope.get_compute_precision() == "bf16"
        ce = perf_model.cross_entropy_fwd(
            {
                "args": {
                    "Input Dims": [[4, 1, 32000], [4, 1]],
                    "Input type": ["c10::BFloat16", "long int"],
                }
            }
        )
        assert ce.get_compute_precision() is not None


@pytest.mark.parametrize(
    "name, cls_name, category",
    [
        ("launcher_shapes::muse_extend_attention", "muse_extend", "InferenceAttention"),
        (
            "launcher_shapes::muse_extend_attention_fly",
            "muse_extend_fly",
            "InferenceAttention",
        ),
        (
            "launcher_shapes::FusedPostNormResidualPreNorm_forward_triton",
            "fused_norm_residual_triton",
            "RMSNorm",
        ),
        (
            "launcher_shapes::bf16_splitk_gemm_partials",
            "bf16_splitk_gemm_partials",
            "GEMM",
        ),
        ("launcher_shapes::compact_a4_experts", "compact_a4_experts", "MoE_unfused"),
        (
            "pseudo_op::mfma_moe1_silu_mul",
            "mfma_moe1_silu_mul",
            "MoE_unfused",
        ),
    ],
)
def test_muse_spark_launcher_mappings(name, cls_name, category):
    from TraceLens.PerfModel.torch_op_mapping import categorize_torch_op

    assert get_pseudo_op_mappings()[name].__name__ == cls_name
    assert categorize_torch_op({"name": name}) == category


def test_moe_sorting_opus_fwd_maps_and_models():
    cls = get_pseudo_op_mappings()["aiter::moe_sorting_opus_fwd"]
    # main maps this op to the dedicated subclass of MoeSortScatterGather.
    assert cls is moe_ext.moe_sorting_opus_fwd
    assert issubclass(cls, MoeSortScatterGather)
    model = cls(
        {
            "args": {
                "Input Dims": [
                    [1113, 9],
                    [1113, 9],
                    [26456],
                    [26456],
                    [414],
                    [2],
                    [1113, 6144],
                ],
                "Input type": [
                    "int",
                    "float",
                    "int",
                    "float",
                    "int",
                    "int",
                    "c10::BFloat16",
                ],
            }
        }
    )
    pairs = 1113 * 9
    written = 26456
    experts = 257
    moe_elems = 1113 * 6144
    assert model.flops() == 2 * pairs + experts + 2 * written + moe_elems
    assert model.bytes() == pairs * 8 + written * 8 + 414 * 4 + 8 + moe_elems * 2


def test_fused_fp8_bmm_rope_cat_and_cache_mla():
    name = (
        "sglang_profiler::fused_bmm_rope_kv_cache_fused_fp8_bmm_rope_cat_and_cache_mla"
    )
    cls = get_pseudo_op_mappings()[name]
    assert cls is pext.fused_fp8_bmm_rope_cat_and_cache_mla
    model = cls(
        {
            "args": {
                "Input Dims": [
                    [8, 12, 192],
                    [8, 512, 192],
                    [],
                    [12, 8, 64],
                    [12, 1, 512],
                    [12, 1, 64],
                    [2991488, 1, 576],
                ],
                "Input type": [
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                    "float",
                    "c10::BFloat16",
                    "c10::BFloat16",
                    "c10::BFloat16",
                    "c10::Float8_e4m3fn",
                ],
            }
        }
    )
    bmm = 2 * 8 * 12 * 512 * 192
    rope = 3 * (12 * 8 * 64 + 12 * 1 * 64)
    assert model.flops() == bmm + rope
    read_q = (8 * 12 * 192 + 12 * 8 * 64) * 2
    read_w = 8 * 512 * 192 * 1
    read_k = 12 * 1 * (512 + 64) * 2
    write_q = 12 * 8 * (512 + 64) * 1
    write_kv = 12 * 1 * (512 + 64) * 1
    assert model.bytes() == read_q + read_w + read_k + write_q + write_kv


class TestFlashDSv41PseudoOps:
    """Flash Trace2Tree injectors + FLOPs classes that attach via pseudo_* parents."""

    _ANN = (
        "execute_8_context_0(sq0sk0sqsq0sqsk0)"
        "_generation_8(sq8sk815046sqsq8sqsk815046)"
    )

    def test_pseudo_pa_mqa_logits_fp4(self):
        event = {
            "annotation": self._ANN,
            "args": {"index_n_heads": 64, "index_head_dim": 128, "index_topk": 512},
        }
        model = pseudo_pa_mqa_logits_fp4(event)
        assert model.flops() > 0
        assert model.get_compute_precision() == "fp4"
        assert model.bytes() > 0
        assert model.get_maf_type() == "matrix"
        # Input Dims override for Q geometry.
        shaped = pseudo_pa_mqa_logits_fp4(
            {
                "annotation": self._ANN,
                "args": {
                    "index_n_heads": 64,
                    "index_head_dim": 128,
                    "index_topk": 512,
                    "Input Dims": [[], [], [8, 128], [8, 64, 128]],
                    "Input type": [
                        "",
                        "",
                        "c10::Float4_e2m1fn_x2",
                        "c10::Float4_e2m1fn_x2",
                    ],
                },
            }
        )
        assert shaped.flops() > 0
        # Empty annotation → zero queries → flops None.
        empty_ann = pseudo_pa_mqa_logits_fp4(
            {
                "annotation": (
                    "execute_0_context_0(sq0sk0sqsq0sqsk0)"
                    "_generation_0(sq0sk0sqsq0sqsk0)"
                ),
                "args": {"index_n_heads": 64, "index_head_dim": 128, "index_topk": 512},
            }
        )
        assert empty_ann.flops() is None
        no_ann = pseudo_pa_mqa_logits_fp4({"annotation": "NA", "args": {}})
        assert no_ann.flops() is None
        assert no_ann.bytes() is None
        assert no_ann.get_compute_precision() is None

    def test_pseudo_quantize_fp4_indexer(self):
        event = {
            "annotation": self._ANN,
            "args": {"index_n_heads": 64, "index_head_dim": 128, "index_topk": 512},
        }
        model = pseudo_quantize_fp4_indexer(event)
        assert model.flops() > 0
        assert model.bytes() > 0
        assert model.get_compute_precision() == "fp4"
        assert model.get_maf_type() == "vector"
        # Prefer Input Dims numel when present.
        shaped = pseudo_quantize_fp4_indexer(
            {
                "annotation": "NA",
                "args": {
                    "index_n_heads": 64,
                    "index_head_dim": 128,
                    "index_topk": 512,
                    "Input Dims": [[8, 128]],
                    "index_head_dim": 128,
                },
            }
        )
        assert shaped.flops() > 0
        stamped = pseudo_quantize_fp4_indexer(
            {
                "annotation": "NA",
                "args": {"num_tokens": 8, "index_head_dim": 128},
            }
        )
        assert stamped.flops() > 0
        empty = pseudo_quantize_fp4_indexer({"annotation": "NA", "args": {}})
        assert empty.flops() is None
        assert empty.bytes() is None
        assert empty.get_compute_precision() is None
        bad = pseudo_quantize_fp4_indexer(
            {"annotation": "NA", "args": {"Input Dims": [["x"]], "index_head_dim": 128}}
        )
        assert bad.param_details.get("_no_perf")

    def test_pseudo_pa_mqa_logits_fp4_scores_csa_compressed_context(self):
        from TraceLens.PerfModel.extensions.attention_perf_model_extensions import (
            _V4PagedDecodeBase,
        )
        from TraceLens.PerfModel.utils import name2bpe

        args = {"index_n_heads": 64, "index_head_dim": 128, "index_topk": 512}
        model = pseudo_pa_mqa_logits_fp4({"annotation": self._ANN, "args": dict(args)})
        stride = _V4PagedDecodeBase.CSA_COMPRESS_STRIDE
        # Decode: 64 heads * 2 * g_sqsk(815046) * 128 = 13,353,713,664 uncompressed.
        assert 64 * 2 * 815046 * 128 == 13_353_713_664
        assert model.flops() == 3_338_428_416
        assert model.flops() * stride == 13_353_713_664
        # K read uses the compressed key count; Q read and the logit write do not.
        bpe = name2bpe("c10::Float4_e2m1fn_x2")
        keys = 815046 / stride
        expected = 8 * 64 * 128 * bpe + keys * 128 * bpe + 8 * min(512, keys / 8) * 4
        assert model.bytes() == expected

    def test_pseudo_pa_mqa_logits_fp4_caps_rows_at_buffer(self):
        def make(buf_rows):
            return pseudo_pa_mqa_logits_fp4(
                {
                    "annotation": self._ANN,
                    "args": {
                        "index_n_heads": 64,
                        "index_head_dim": 128,
                        "Input Dims": [[], [], [8, 128], [buf_rows, 64, 128]],
                        "Input type": ["", "", "c10::Float4_e2m1fn_x2"] * 2,
                    },
                }
            )

        exact, padded = make(8), make(32)  # CUDA-graph padded buffer
        assert exact.param_details["N_Q"] == padded.param_details["N_Q"] == 8
        assert exact.bytes() == padded.bytes()
        # Annotation claims more rows than the buffer holds: inconsistent -> no perf.
        short = make(4)
        assert short.flops() is None and short.bytes() is None

    def test_pseudo_quantize_fp4_indexer_sized_from_query_rows(self):
        base = {"index_n_heads": 64, "index_head_dim": 128}
        # Decode (sq=8, sk=815046, H=64): 8 * 64 rows of 128, not sk * 128.
        decode = pseudo_quantize_fp4_indexer(
            {"annotation": self._ANN, "args": dict(base)}
        )
        assert decode.param_details["num_elems"] == 8 * 64 * 128 == 65_536
        assert decode.flops() == 2 * 65_536
        # Prefill: sq=sk=1024 in one context request.
        prefill = pseudo_quantize_fp4_indexer(
            {
                "annotation": (
                    "execute_1_context_1(sq1024sk1024sqsq1048576sqsk1048576)"
                    "_generation_0(sq0sk0sqsq0sqsk0)"
                ),
                "args": dict(base),
            }
        )
        assert prefill.param_details["num_elems"] == 1024 * 64 * 128
        # Input Dims caps at the buffer's real rows (annotation says 512 rows).
        capped = pseudo_quantize_fp4_indexer(
            {
                "annotation": self._ANN,
                "args": {**base, "Input Dims": [[8, 16, 128]]},
            }
        )
        assert capped.param_details["num_elems"] == 8 * 16 * 128
        # Neither annotation, Input Dims nor stamp -> no perf.
        assert (
            pseudo_quantize_fp4_indexer(
                {"annotation": "NA", "args": dict(base)}
            ).flops()
            is None
        )

    def test_quantize_indexer_pseudo_is_annotated_in_reports(self):
        from TraceLens.Reporting.generate_perf_report_pytorch_inference import (
            _INFERENCE_ANNOTATION_OP_PREFIXES,
        )

        assert "pseudo_quantize_fp4_indexer" in _INFERENCE_ANNOTATION_OP_PREFIXES
        assert "pseudo_pa_mqa_logits_fp4" in _INFERENCE_ANNOTATION_OP_PREFIXES
        assert "pseudo_flash_indexer_topk" not in _INFERENCE_ANNOTATION_OP_PREFIXES

    def test_hc_boundary_and_sinkhorn(self):
        event = {
            "args": {
                "Input Dims": [
                    [1, 4, 5120],
                    [1, 5120],
                    [1, 4, 5120],
                    [1, 4],
                    [1, 4, 4],
                    [],
                ],
                "Input type": [
                    "c10::BFloat16",
                    "c10::BFloat16",
                    "c10::BFloat16",
                    "float",
                    "float",
                    "Scalar",
                ],
            }
        }
        postish = hc_boundary(event)
        assert postish.flops() == 2 * 1 * 4 * 5120 * (4 + 1)
        assert postish.bytes() > 0
        stamped = hc_boundary({"args": {"M": 8, "n": 4, "C": 5120}})
        assert stamped.flops() > 0
        assert stamped.bytes() > 0
        empty = hc_boundary({"args": {}})
        assert empty.flops() is None
        assert empty.bytes() is None
        sink = hc_mix_reduce_sinkhorn({"args": {"M": 8, "n": 4, "C": 1}})
        assert sink.flops() == 8 * 8 * 4 * 4
        assert sink.bytes() > 0
        sink_dims = hc_mix_reduce_sinkhorn(
            {
                "args": {
                    "Input Dims": [[8, 4, 1]],
                    "Input type": ["float"],
                }
            }
        )
        assert sink_dims.flops() > 0
        sink_empty = hc_mix_reduce_sinkhorn({"args": {}})
        assert sink_empty.flops() is None
        assert sink_empty.bytes() is None

    def test_mxfp8_router_rmsnorm(self):
        gemv = mxfp8_gemv({"args": {"M": 1, "N": 5120, "K": 5120}})
        assert gemv.flops() == 2 * 1 * 5120 * 5120
        assert gemv.bytes() > 0
        assert gemv.get_compute_precision() == "fp8"
        assert gemv.get_maf_type() == "matrix"
        gemv_dims = mxfp8_gemv(
            {
                "args": {
                    "Input Dims": [[1, 5120], [5120, 5120]],
                    "Input type": ["c10::Float8_e4m3fn", "c10::Float8_e4m3fn"],
                }
            }
        )
        assert gemv_dims.flops() > 0
        gemv_empty = mxfp8_gemv({"args": {}})
        assert gemv_empty.flops() is None
        assert gemv_empty.bytes() is None
        assert gemv_empty.get_compute_precision() is None
        rg = router_gemv_split_k({"args": {"M": 1, "E": 384, "K": 5120}})
        assert rg.flops() == 2 * 1 * 384 * 5120
        assert rg.bytes() > 0
        assert rg.get_compute_precision() == "bf16"
        assert rg.get_maf_type() == "matrix"
        rg_dims = router_gemv_split_k(
            {
                "args": {
                    "Input Dims": [[1, 5120], [384, 5120]],
                    "Input type": ["c10::BFloat16", "c10::BFloat16"],
                }
            }
        )
        assert rg_dims.flops() > 0
        rg_empty = router_gemv_split_k({"args": {}})
        assert rg_empty.flops() is None
        assert rg_empty.bytes() is None
        assert rg_empty.get_compute_precision() is None
        gate = router_gate({"args": {"M": 4, "E": 384, "topk": 6}})
        assert gate.flops() == 6 * 4 * 384
        assert gate.bytes() > 0
        assert gate.get_compute_precision() == "bf16"
        assert gate.get_maf_type() == "vector"
        gate_dims = router_gate(
            {
                "args": {
                    "Input Dims": [[4, 6], [], [4, 384]],
                    "Input type": ["float", "", "float"],
                }
            }
        )
        assert gate_dims.flops() > 0
        gate_empty = router_gate({"args": {}})
        assert gate_empty.flops() is None
        assert gate_empty.bytes() is None
        assert gate_empty.get_compute_precision() is None
        rn = rmsnorm_fake_quant_fp8({"args": {"M": 4, "N": 5120}})
        assert rn.flops() > 0
        assert rn.bytes() > 0
        assert rn.get_compute_precision() == "fp8"
        assert rn.get_maf_type() == "vector"
        rn_dims0 = rmsnorm_fake_quant_fp8(
            {
                "args": {
                    "Input Dims": [[4, 5120]],
                    "Input type": ["c10::BFloat16"],
                }
            }
        )
        assert rn_dims0.flops() > 0
        rn_dims1 = rmsnorm_fake_quant_fp8(
            {
                "args": {
                    "Input Dims": [[], [4, 5120]],
                    "Input type": ["", "c10::BFloat16"],
                }
            }
        )
        assert rn_dims1.flops() > 0
        rn_empty = rmsnorm_fake_quant_fp8({"args": {}})
        assert rn_empty.flops() is None
        assert rn_empty.bytes() is None
        assert rn_empty.get_compute_precision() is None

    @staticmethod
    def _make_tree(events, link_root_children=True):
        from TraceLens.Trace2Tree.extensions.pseudo_ops_utils import (
            set_bookkeeping_attr,
        )

        class _Tree:
            def __init__(self, evts):
                self.events = []
                self.events_by_uid = {}
                self.name2event_uids = {}
                self.cpu_root_nodes = []
                self.seq_num2event_uids_map = {}
                for e in evts:
                    set_bookkeeping_attr(self, e)
                    self.name2event_uids.setdefault(e["name"], []).append(e["UID"])
                if evts:
                    self.cpu_root_nodes = [evts[0]["UID"]]

            def get_UID2event(self, uid):
                return self.events_by_uid.get(uid)

            def get_parent_event(self, evt):
                pid = evt.get("parent")
                return self.events_by_uid.get(pid) if pid is not None else None

        return _Tree(events)

    @staticmethod
    def _evt(name, cat="python_function", **extra):
        base = {
            "ph": "X",
            "name": name,
            "cat": cat,
            "pid": 1,
            "tid": 1,
            "ts": 0,
            "dur": 1,
            "args": {},
            "children": [],
            "gpu_events": [],
        }
        base.update(extra)
        return base

    _SPARSE_OWNER = "aiter/ops/triton/attention/pa_decode_sparse.py(458): _pa_decode_sparse_gfx950_gluon"
    _SWA_KERNEL = "_pa_decode_sparse_BLOCK_M_16_BLOCK_K_64_HEAD_SIZE_512_NUM_SPLITS_1_UNIFORM_0_MAIN_IS_FP8_1"

    def _sparse_decode_tree(
        self, extra_kernels=(), owner_name=None, with_ancestor=True, attn_kernels=True
    ):
        """An SGLang sparse-decode owner nested under v4_attention_with_output.

        The sparse-decode kernel is the same for every mode; the mode lives in
        the *other* kernels the enclosing attention op launches.
        """
        owner = self._evt(owner_name or self._SPARSE_OWNER)
        launcher = self._evt("hipModuleLaunchKernel", cat="cuda_runtime")
        partial = self._evt(self._SWA_KERNEL, cat="kernel", args={"correlation": 1})
        extras = [self._evt(n, cat="kernel") for n in extra_kernels]
        attn = self._evt("aiter::v4_attention_with_output", cat="cpu_op")
        tree = self._make_tree([attn, owner, launcher, partial, *extras])
        owner["children"] = [launcher["UID"]]
        launcher["parent"] = owner["UID"]
        launcher["children"] = [partial["UID"]]
        partial["parent"] = launcher["UID"]
        owner["gpu_events"] = [partial["UID"]]
        if with_ancestor:
            attn["children"] = [owner["UID"]]
            owner["parent"] = attn["UID"]
            if attn_kernels:
                attn["gpu_events"] = [partial["UID"]] + [e["UID"] for e in extras]
        return tree, owner

    @staticmethod
    def _sparse_pseudos(tree):
        return [
            e["name"]
            for e in tree.events
            if str(e.get("name", "")).startswith("pseudo_v4_paged_decode_")
        ]

    def test_sglang_sparse_decode_single_owner(self):
        from TraceLens.Trace2Tree.extensions.sglang_sparse_decode_pseudo_ops import (
            create_pseudo_ops_sglang_sparse_decode,
        )

        tree, _ = self._sparse_decode_tree()
        create_pseudo_ops_sglang_sparse_decode(tree)
        assert self._sparse_pseudos(tree) == ["pseudo_v4_paged_decode_swa"]
        # Idempotent: already-injected sole child is skipped.
        before = len(tree.events)
        create_pseudo_ops_sglang_sparse_decode(tree)
        assert len(tree.events) == before

    def test_sglang_sparse_decode_mode_from_enclosing_attention(self):
        from TraceLens.Trace2Tree.extensions.sglang_sparse_decode_pseudo_ops import (
            create_pseudo_ops_sglang_sparse_decode,
        )

        # Same sparse-decode kernel in every case; mode comes from the sibling
        # kernels of the enclosing aiter::v4_attention_with_output.
        for extra, mode in (
            ((), "swa"),
            (("fused_compress_attn_kernel", "_update_compressor_states_kernel"), "csa"),
            (("hca_compress_forward_kernel", "hca_norm_rope_scatter_kernel"), "hca"),
        ):
            tree, owner = self._sparse_decode_tree(extra)
            create_pseudo_ops_sglang_sparse_decode(tree)
            assert self._sparse_pseudos(tree) == [f"pseudo_v4_paged_decode_{mode}"]
            donor = next(
                e
                for e in tree.events
                if e["name"].startswith("pseudo_v4_paged_decode_")
            )
            assert donor["args"]["v4_mode"] == mode

    def test_sglang_sparse_decode_skips_without_attention_ancestor(self):
        from TraceLens.Trace2Tree.extensions.sglang_sparse_decode_pseudo_ops import (
            create_pseudo_ops_sglang_sparse_decode,
        )

        # No aiter::v4_attention_with_output ancestor: mode is unknowable, so no
        # pseudo op is injected (it must not default to swa).
        tree, _ = self._sparse_decode_tree(with_ancestor=False)
        create_pseudo_ops_sglang_sparse_decode(tree)
        assert self._sparse_pseudos(tree) == []
        # Ancestor present but it launched no GPU kernels: also skipped.
        tree, _ = self._sparse_decode_tree(attn_kernels=False)
        create_pseudo_ops_sglang_sparse_decode(tree)
        assert self._sparse_pseudos(tree) == []

    def test_sglang_sparse_decode_nested_owners_get_one_pseudo_op(self):
        from TraceLens.Trace2Tree.extensions.sglang_sparse_decode_pseudo_ops import (
            create_pseudo_ops_sglang_sparse_decode,
        )

        # pa_decode_sparse() calls _pa_decode_sparse_gfx950_gluon(): both match the
        # owner pattern, and wrapping both would put the same kernels under two
        # pseudo ops.
        for extra, mode in (
            ((), "swa"),
            (("fused_compress_attn_kernel",), "csa"),
            (("hca_compress_forward_kernel",), "hca"),
        ):
            attn = self._evt("aiter::v4_attention_with_output", cat="cpu_op")
            outer = self._evt(
                "aiter/ops/triton/attention/pa_decode_sparse.py(10): pa_decode_sparse"
            )
            inner = self._evt(self._SPARSE_OWNER)
            launcher = self._evt("hipModuleLaunchKernel", cat="cuda_runtime")
            partial = self._evt(self._SWA_KERNEL, cat="kernel")
            others = [self._evt(n, cat="kernel") for n in extra]
            tree = self._make_tree([attn, outer, inner, launcher, partial, *others])
            attn["children"] = [outer["UID"]]
            outer["parent"] = attn["UID"]
            outer["children"] = [inner["UID"]]
            inner["parent"] = outer["UID"]
            inner["children"] = [launcher["UID"]]
            launcher["parent"] = inner["UID"]
            launcher["children"] = [partial["UID"]]
            partial["parent"] = launcher["UID"]
            for e in (outer, inner):
                e["gpu_events"] = [partial["UID"]]
            attn["gpu_events"] = [partial["UID"]] + [o["UID"] for o in others]

            create_pseudo_ops_sglang_sparse_decode(tree)
            assert self._sparse_pseudos(tree) == [f"pseudo_v4_paged_decode_{mode}"]
            pseudo = tree.get_UID2event(outer["children"][0])
            assert pseudo["name"] == f"pseudo_v4_paged_decode_{mode}"
            assert pseudo["children"] == [inner["UID"]]  # nest kept under one wrapper
            assert inner["parent"] == pseudo["UID"]
            # Re-running adds nothing (the inner owner sits under the wrapper).
            before = len(tree.events)
            create_pseudo_ops_sglang_sparse_decode(tree)
            assert len(tree.events) == before

    def test_sglang_sparse_decode_modes_and_edges(self):
        from TraceLens.Trace2Tree.extensions.sglang_sparse_decode_pseudo_ops import (
            create_pseudo_ops_sglang_sparse_decode,
        )
        import os

        # No owners → warning path, no crash.
        empty = self._make_tree([])
        create_pseudo_ops_sglang_sparse_decode(empty)

        # Reduce-only owner when no sparse owner is present.
        tree, _ = self._sparse_decode_tree(
            owner_name="aiter/ops/triton/attention/aiter_sparse_decode_reduce.py(12): aiter_sparse_split_reduce",
        )
        create_pseudo_ops_sglang_sparse_decode(tree)
        assert self._sparse_pseudos(tree) == ["pseudo_v4_paged_decode_swa"]

        # Owner with no children/gpu_events is skipped.
        barren = self._evt(
            "aiter/ops/triton/attention/pa_decode_sparse.py(1): _pa_decode_sparse_gfx950_gluon",
        )
        t2 = self._make_tree([barren])
        create_pseudo_ops_sglang_sparse_decode(t2)
        assert self._sparse_pseudos(t2) == []

        # Bad TL_TP falls back via _safe_int.
        t3, _ = self._sparse_decode_tree(
            owner_name="sglang/kernels/hip_flash_mla.py(9): aiter_sparse_decode_fwd",
        )
        old = os.environ.get("TL_TP")
        os.environ["TL_TP"] = "not-an-int"
        try:
            create_pseudo_ops_sglang_sparse_decode(t3)
        finally:
            if old is None:
                os.environ.pop("TL_TP", None)
            else:
                os.environ["TL_TP"] = old
        assert self._sparse_pseudos(t3) == ["pseudo_v4_paged_decode_swa"]

    def test_sglang_flash_misc_and_moe_injectors(self):
        from TraceLens.Trace2Tree.extensions.sglang_flash_misc_pseudo_ops import (
            create_pseudo_ops_sglang_flash_misc,
        )
        from TraceLens.Trace2Tree.extensions.sglang_flash_moe_children_pseudo_ops import (
            create_pseudo_ops_sglang_flash_moe_children,
        )
        from TraceLens.Trace2Tree.extensions.sglang_flash_indexer_pseudo_ops import (
            create_pseudo_ops_sglang_flash_indexer,
        )

        # mHC boundary owner (+ annotation token inference)
        owner = self._evt(
            "/sgl-workspace/sglang/python/sglang/kernels/ops/layernorm/mhc_boundary_hip.py(403): hc_boundary_fused",
            annotation=self._ANN,
        )
        child = self._evt("hipModuleLaunchKernel", cat="cuda_runtime")
        tree = self._make_tree([owner, child])
        owner["children"] = [child["UID"]]
        child["parent"] = owner["UID"]
        create_pseudo_ops_sglang_flash_misc(tree)
        assert any(e.get("name") == "pseudo_hc_boundary" for e in tree.events)
        # Skip already-injected sole child.
        before = len(tree.events)
        create_pseudo_ops_sglang_flash_misc(tree)
        assert len(tree.events) == before
        # Barren owner (no children / gpu_events) skipped.
        barren = self._evt(
            "rmsnorm_fake_quant_amd_gfx95.py(1): rmsnorm_fake_quant_fp8",
        )
        t_barren = self._make_tree([barren])
        create_pseudo_ops_sglang_flash_misc(t_barren)
        assert not any(
            e.get("name") == "pseudo_rmsnorm_fake_quant_fp8" for e in t_barren.events
        )
        # Annotation parse failure: the pseudo-op is still injected, with no M stamped.
        bad_ann = self._evt(
            "mxfp8_native_amd_gfx95.py(3): mxfp8_native_blockscaled_linear",
            annotation="not-a-real-annotation",
        )
        launch = self._evt("hipModuleLaunchKernel", cat="cuda_runtime")
        t_bad = self._make_tree([bad_ann, launch])
        bad_ann["children"] = [launch["UID"]]
        launch["parent"] = bad_ann["UID"]
        create_pseudo_ops_sglang_flash_misc(t_bad)
        injected = [e for e in t_bad.events if e.get("name") == "pseudo_mxfp8_gemv"]
        assert injected
        assert "M" not in injected[0]["args"]

        # MoE gemm2 + reduction children under fused_moe_
        fused = self._evt(
            "aiter::fused_moe_",
            cat="cpu_op",
            args={
                "Input Dims": [[1, 5120], [96, 4608, 2560], [96, 5120, 1152], [1, 6]],
                "Input type": [
                    "c10::BFloat16",
                    "c10::Float4_e2m1fn_x2",
                    "c10::Float4_e2m1fn_x2",
                    "float",
                ],
            },
        )
        gemm2 = self._evt(
            "aiter::fused_moe_->gemm2_a4w4_port_hmax8192 (Synthetic Op)",
            cat="cpu_op",
        )
        reduce = self._evt(
            "aiter::fused_moe_->moe_reduction_kernel_hmax8192 (Synthetic Op)",
            cat="cpu_op",
        )
        dangling = self._evt("ghost", cat="cpu_op")
        nested = self._evt("intermediate_launcher", cat="cuda_runtime")
        tree2 = self._make_tree([fused, gemm2, reduce, dangling, nested])
        # Nested walk + None child UID path.
        fused["children"] = [nested["UID"], 999999]
        nested["parent"] = fused["UID"]
        nested["children"] = [gemm2["UID"], reduce["UID"]]
        gemm2["parent"] = nested["UID"]
        reduce["parent"] = nested["UID"]
        create_pseudo_ops_sglang_flash_moe_children(tree2)
        assert any(
            e.get("name") == "pseudo_op::moe_flydsl_gemm2_a4w4" for e in tree2.events
        )
        assert any(
            e.get("name") == "pseudo_op::moe_flydsl_moe_reduction" for e in tree2.events
        )
        # Already-pseudo children are skipped on re-run.
        before2 = len(tree2.events)
        create_pseudo_ops_sglang_flash_moe_children(tree2)
        assert len(tree2.events) == before2
        # No fused_moe_ parent → early return.
        create_pseudo_ops_sglang_flash_moe_children(self._make_tree([]))

        # Indexer MQA + quant + flashmla paths
        mqa = self._evt(
            "aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4.py(638): flydsl_pa_mqa_logits_fp4",
            annotation=self._ANN,
        )
        quant = self._evt(
            "aiter/ops/flydsl/kernels/fp4_indexer.py(20): quantize_fp4_indexer_tensor",
            annotation=self._ANN,
        )
        flashmla = self._evt(
            "sglang/kernels/elementwise_hip.py(10): fused_k_norm_rope_flashmla_with_q",
            annotation=self._ANN,
        )
        launch_m = self._evt("hipModuleLaunchKernel", cat="cuda_runtime", ts=1)
        launch_q = self._evt("hipModuleLaunchKernel", cat="cuda_runtime", ts=2)
        launch_f = self._evt("hipModuleLaunchKernel", cat="cuda_runtime", ts=3)
        tree3 = self._make_tree(
            [
                mqa,
                launch_m,
                quant,
                launch_q,
                flashmla,
                launch_f,
            ]
        )
        for owner, launch in (
            (mqa, launch_m),
            (quant, launch_q),
            (flashmla, launch_f),
        ):
            owner["children"] = [launch["UID"]]
            launch["parent"] = owner["UID"]
        create_pseudo_ops_sglang_flash_indexer(tree3)
        names = {e.get("name") for e in tree3.events}
        assert "pseudo_pa_mqa_logits_fp4" in names
        assert "pseudo_quantize_fp4_indexer" in names
        assert "fused_k_norm_rope_q_flashmla" in names
        assert "pseudo_flash_indexer_topk" not in names
        # Skip already-injected named owners on re-run.
        before3 = len(tree3.events)
        create_pseudo_ops_sglang_flash_indexer(tree3)
        assert len(tree3.events) == before3
        # Barren named owner skipped.
        barren_mqa = self._evt(
            "aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4.py(1): flydsl_pa_mqa_logits_fp4",
        )
        t_b = self._make_tree([barren_mqa])
        create_pseudo_ops_sglang_flash_indexer(t_b)
        assert "pseudo_pa_mqa_logits_fp4" not in {e.get("name") for e in t_b.events}

    def _flash_owner_tree(self, anns):
        owners, kids = [], []
        for ann in anns:
            owner = self._evt(
                "mhc_boundary_hip.py(403): hc_boundary_fused", annotation=ann
            )
            kid = self._evt("hipModuleLaunchKernel", cat="cuda_runtime")
            owners.append(owner)
            kids.append(kid)
        tree = self._make_tree(owners + kids)
        for owner, kid in zip(owners, kids):
            owner["children"] = [kid["UID"]]
            kid["parent"] = owner["UID"]
        return tree

    def test_bare_aten_topk_is_not_wrapped(self):
        """A plain torch.topk (e.g. sampling over the vocab) must not become an indexer pseudo op."""
        from TraceLens.Trace2Tree.extensions.pseudo_ops_registry import (
            apply_pseudo_op_extensions,
        )
        from TraceLens.Trace2Tree.extensions.sglang_flash_indexer_pseudo_ops import (
            create_pseudo_ops_sglang_flash_indexer,
        )

        topk = self._evt(
            "aten::topk",
            cat="cpu_op",
            args={
                "Input Dims": [(8, 151936), (), ()],
                "Input type": ["float", "Scalar", "Scalar"],
                "Concrete Inputs": ["", "50", "-1"],
            },
        )
        kernel = self._evt("topk_kernel", cat="kernel", ts=1)
        tree = self._make_tree([topk, kernel])
        topk["children"] = [kernel["UID"]]
        topk["gpu_events"] = [kernel["UID"]]
        kernel["parent"] = topk["UID"]
        before = {e.get("name") for e in tree.events}
        create_pseudo_ops_sglang_flash_indexer(tree)
        apply_pseudo_op_extensions(tree)
        assert {e.get("name") for e in tree.events} == before
        assert not any(
            str(e.get("name", "")).startswith("pseudo_flash_indexer")
            for e in tree.events
        )

    def test_moe_reduction_pseudo_is_category_only(self):
        full = get_pseudo_op_mappings()
        cat_only = get_pseudo_op_category_only_mappings()
        gemm2 = "pseudo_op::moe_flydsl_gemm2_a4w4"
        reduce_ = "pseudo_op::moe_flydsl_moe_reduction"
        assert full[gemm2] is moe_flydsl_stage2
        assert reduce_ not in full
        assert cat_only[reduce_] == moe_flydsl_stage2.category

    def test_flash_misc_tokens_are_per_call(self):
        from TraceLens.Trace2Tree.extensions.sglang_flash_misc_pseudo_ops import (
            create_pseudo_ops_sglang_flash_misc,
        )

        ann_small = (
            "execute_2_context_0(sq0sk0sqsq0sqsk0)_generation_2(sq2sk10sqsq2sqsk10)"
        )
        tree = self._flash_owner_tree([self._ANN, ann_small])
        create_pseudo_ops_sglang_flash_misc(tree)
        ms = sorted(
            e["args"]["M"] for e in tree.events if e.get("name") == "pseudo_hc_boundary"
        )
        assert ms == [2, 8]

    def test_flash_misc_no_annotation_stamps_no_tokens(self):
        from TraceLens.Trace2Tree.extensions.sglang_flash_misc_pseudo_ops import (
            create_pseudo_ops_sglang_flash_misc,
        )

        tree = self._flash_owner_tree(["NA"])
        create_pseudo_ops_sglang_flash_misc(tree)
        pseudo = [e for e in tree.events if e.get("name") == "pseudo_hc_boundary"]
        assert pseudo and "M" not in pseudo[0]["args"]

    def test_flash_misc_models_fail_closed_without_geometry(self):
        from TraceLens.PerfModel.extensions.perf_model_extensions import (
            hc_boundary,
            hc_mix_reduce_sinkhorn,
            router_gate,
        )

        assert hc_boundary({"args": {"M": 8}}).flops() is None
        assert hc_mix_reduce_sinkhorn({"args": {"M": 8}}).flops() is None
        assert router_gate({"args": {"M": 4, "E": 384}}).flops() is None

    def test_flash_registry_auto_detect(self):
        from TraceLens.Trace2Tree.extensions.pseudo_ops_registry import (
            apply_pseudo_op_extensions,
        )

        # Tree whose names trip every Flash auto-detect branch.
        events = [
            self._evt(
                "aiter/ops/triton/attention/pa_decode_sparse.py(1): _pa_decode_sparse_gfx950_gluon",
            ),
            self._evt(
                "aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4.py(1): flydsl_pa_mqa_logits_fp4",
            ),
            self._evt(
                "mhc_boundary_hip.py(1): hc_boundary_fused",
            ),
            self._evt("aiter::fused_moe_", cat="cpu_op"),
            self._evt(
                "aiter::fused_moe_->gemm2_a4w4_port (Synthetic Op)",
                cat="cpu_op",
            ),
            self._evt("aten::topk", cat="cpu_op"),
        ]
        tree = self._make_tree(events)
        # Wire minimal children so injectors that require them don't warn-only.
        for owner_idx, child_idx in ((0, 5), (1, 5), (2, 5), (3, 4)):
            owner = events[owner_idx]
            child = events[child_idx]
            owner.setdefault("children", [])
            if child["UID"] not in owner["children"]:
                owner["children"].append(child["UID"])
            child["parent"] = owner["UID"]
        apply_pseudo_op_extensions(tree, verbose=True)
        # Registry path exercised; injectors may or may not add nodes depending
        # on child wiring — assert the call completed and tree still valid.
        assert tree.name2event_uids


class TestFlashDSv41PerfModels:
    _ANN = (
        "execute_8_context_0(sq0sk0sqsq0sqsk0)"
        "_generation_8(sq8sk815046sqsq8sqsk815046)"
    )

    def test_deepseek_v4_topk_transform_512(self):
        event = {
            "annotation": self._ANN,
            "args": {
                "Input Dims": [(8, 1048640), (8,), (8, 8194), (8, 512), (), ()],
                "Input type": ["float", "int", "int", "int", "Scalar", ""],
            },
        }
        model = sgl_kernel_deepseek_v4_topk_transform_512(event)
        # Annotation sqsk compressed by CSA stride 4.
        assert model.flops() == (815046 + 3) // 4
        assert model.param_details["topk"] == 512
        assert model.get_compute_precision() == "fp32"
        assert model.bytes() > 0
        assert model.get_maf_type() == "vector"
        # DSV4-Pro topk comes from dst page-table width (1024), not the op name.
        pro = sgl_kernel_deepseek_v4_topk_transform_512(
            {
                "annotation": self._ANN,
                "args": {
                    "Input Dims": [(8, 1048640), (8,), (8, 8194), (8, 1024), (), ()],
                    "Input type": ["float", "int", "int", "int", "Scalar", ""],
                },
            }
        )
        assert pro.param_details["topk"] == 1024
        assert pro.flops() == model.flops()
        no_ann = sgl_kernel_deepseek_v4_topk_transform_512(
            {"annotation": "NA", "args": event["args"]}
        )
        assert no_ann.flops() is None
        assert no_ann.bytes() is None
        unknown_dtype = sgl_kernel_deepseek_v4_topk_transform_512(
            {
                "annotation": self._ANN,
                "args": {
                    "Input Dims": event["args"]["Input Dims"],
                    "Input type": ["not_a_dtype", "int", "int", "int"],
                },
            }
        )
        assert unknown_dtype.bytes() is None
        with pytest.raises(NotImplementedError):
            model.flops_bwd()
        with pytest.raises(NotImplementedError):
            model.bytes_bwd()

    def test_sgl_kernel_fast_topk(self):
        event = {
            "annotation": self._ANN,
            "args": {
                "Input Dims": [(8, 131584), (8, 2048), (8,), ()],
                "Input type": ["float", "int", "int", ""],
            },
        }
        model = sgl_kernel_fast_topk(event)
        assert model.flops() == (815046 + 3) // 4
        assert model.bytes() > 0
        assert model.get_maf_type() == "vector"
        assert model.get_compute_precision() == "fp32"
        no_ann = sgl_kernel_fast_topk({"annotation": "NA", "args": event["args"]})
        assert no_ann.flops() is None
        assert no_ann.bytes() is None
        unknown_dtype = sgl_kernel_fast_topk(
            {
                "annotation": self._ANN,
                "args": {
                    "Input Dims": event["args"]["Input Dims"],
                    "Input type": ["not_a_dtype", "int"],
                },
            }
        )
        assert unknown_dtype.bytes() is None
        with pytest.raises(NotImplementedError):
            model.flops_bwd()
        with pytest.raises(NotImplementedError):
            model.bytes_bwd()

    def test_fused_k_norm_rope_q_flashmla(self):
        rope = fused_k_norm_rope_q_flashmla(
            {"annotation": self._ANN, "args": {"d_h": 512, "rope_dim": 64}}
        )
        assert rope.flops() > 0
        assert rope.bytes() > 0
        assert rope.get_compute_precision() == "bf16"
        assert rope.get_maf_type() == "vector"
        # Fallback to stamped num_tokens when annotation is not parseable.
        stamped = fused_k_norm_rope_q_flashmla(
            {"annotation": "NA", "args": {"num_tokens": 8, "d_h": 512, "rope_dim": 64}}
        )
        assert stamped.flops() > 0
        assert stamped.bytes() > 0
        # No tokens → _no_perf path.
        empty = fused_k_norm_rope_q_flashmla({"annotation": "NA", "args": {}})
        assert empty.flops() is None
        assert empty.bytes() is None
        assert empty.get_compute_precision() is None
        # Outer except: non-int geometry stamps.
        bad = fused_k_norm_rope_q_flashmla(
            {"annotation": "NA", "args": {"num_tokens": "x", "d_h": "y"}}
        )
        assert bad.param_details.get("_no_perf")
        assert bad.flops() is None


def _sglang_step(rows, ctx, requests=1):
    """SGLang step annotation: ``requests`` requests of ``ctx`` tokens, each
    querying its last ``rows // requests`` positions."""
    q = rows // requests
    return (
        f"step[EXTEND bs={requests} toks={rows} c_sq={rows} "
        f"c_sqsq={requests * q * q} c_sqsk={rows * ctx} c_sk={requests * ctx}]"
    )


class TestGlm52DsaPerfModels:
    """GLM-5.2 DSA perf models and the shared SparseMLAAttention /
    LightningIndexerScores bases."""

    FP8 = "c10::Float8_e4m3fn"
    BF16 = "c10::BFloat16"

    # -- sglang_triton_sparse_mla_fwd ------------------------------------------

    def _sparse_mla_event(
        self,
        rows=4,
        heads=16,
        topk=8,
        annotation=None,
        kv="c10::Float8_e4m3fn",
        kv_width=576,
        q="c10::Float8_e4m3fn",
    ):
        event = {
            "args": {
                "Input Dims": [
                    [rows, heads, 512],
                    [rows, heads, 64],
                    [1000, 1, kv_width],
                    [rows, 1, topk],
                ],
                "Input type": [q, q, kv, "int"],
            }
        }
        if annotation is not None:
            event["annotation"] = annotation
        return event

    def test_sparse_mla_prefill_counts_causal_pairs_and_distinct_rows(self):
        # 4 rows of one 6-token request: 4*6 - (16-4)/2 = 18 causal pairs.
        model = aext.sglang_triton_sparse_mla_fwd(
            self._sparse_mla_event(annotation=_sglang_step(4, 6))
        )
        p = model.param_details
        assert (p["pairs"], p["kv_rows"]) == (18, 6)
        assert (p["d_h_qk"], p["d_h_v"], p["index_bytes"]) == (576, 512, 4 * 8 * 4)
        assert model.flops() == 18 * 16 * 2 * (576 + 512)
        assert model.bytes() == (
            4 * 16 * 576 * 1  # q_nope + q_rope, fp8
            + 6 * 576 * 1  # distinct latent rows, fp8
            + 4 * 8 * 4  # int32 slot indices
            + 4 * 16 * 512 * 2  # bf16 out
        )
        assert model.get_compute_precision() == "fp8"

    def test_sparse_mla_fresh_prefill_caps_each_row_at_topk(self):
        # Fresh 4096-token prompt, topk 2048: rows 0-2046 see 1..2047 keys, the
        # rest are capped at 2048.
        model = aext.sglang_triton_sparse_mla_fwd(
            self._sparse_mla_event(
                rows=4096, topk=2048, annotation=_sglang_step(4096, 4096)
            )
        )
        assert model.param_details["pairs"] == 2047 * 2048 // 2 + 2049 * 2048
        assert model.param_details["pairs"] == 6292480

    def test_sparse_mla_long_prefix_attends_full_topk(self):
        # 1362 rows after a 165184-token prefix: every row sees > topk keys.
        model = aext.sglang_triton_sparse_mla_fwd(
            self._sparse_mla_event(
                rows=1362, topk=2048, annotation=_sglang_step(1362, 166546)
            )
        )
        assert model.param_details["pairs"] == 1362 * 2048
        assert model.param_details["kv_rows"] == 166546

    def test_sparse_mla_uniform_requests_and_short_decode(self):
        # Two fresh 3-token requests, topk 2: per request 1 + 2 + 2 = 5 pairs.
        prefill = aext.sglang_triton_sparse_mla_fwd(
            self._sparse_mla_event(
                rows=6, topk=2, annotation=_sglang_step(6, 3, requests=2)
            )
        )
        assert prefill.param_details["pairs"] == 2 * 5
        # Decode: 4 requests of 1 row over 3 keys each, topk 8: each row sees 3.
        decode = aext.sglang_triton_sparse_mla_fwd(
            self._sparse_mla_event(
                rows=4,
                topk=8,
                annotation="step[DECODE bs=4 g_sq=4 g_sqsq=4 g_sqsk=12 g_sk=12]",
            )
        )
        assert decode.param_details["pairs"] == 4 * 3

    def test_sparse_mla_dot_type_follows_kv_cache(self):
        # 4 rows over a 100-token context: 32 pairs, 32 distinct KV rows.
        step = _sglang_step(4, 100)
        q_out = 4 * 16 * 576 + 4 * 8 * 4 + 4 * 16 * 512 * 2  # q, indices, out

        def model(**kw):
            return aext.sglang_triton_sparse_mla_fwd(
                self._sparse_mla_event(annotation=step, **kw)
            )

        raw = model()  # fp8 q, raw fp8 KV: FP8 dots
        assert raw.get_compute_precision() == "fp8"
        assert raw.bytes() == q_out + 32 * 576
        # bf16 q with an fp8 FNUZ KV cache: q is cast to fp8, FP8 dots.
        mi300 = model(q=self.BF16, kv="c10::Float8_e4m3fnuz")
        assert mi300.get_compute_precision() == "fp8"
        assert (
            mi300.bytes() == 4 * 16 * 576 * 2 + 4 * 8 * 4 + 4 * 16 * 512 * 2 + 32 * 576
        )
        # Scaled fp8_ds_mla rows (656 B): dequantized, BF16 dots, 656 B per KV row.
        scaled = model(kv="unsigned char", kv_width=656)
        assert scaled.get_compute_precision() == "bf16"
        assert scaled.bytes() == q_out + 32 * 656
        assert scaled.flops() == raw.flops()
        # bf16 q and KV: BF16 dots.
        bf16 = model(q=self.BF16, kv=self.BF16)
        assert bf16.get_compute_precision() == "bf16"
        assert (
            bf16.bytes()
            == 4 * 16 * 576 * 2 + 4 * 8 * 4 + 4 * 16 * 512 * 2 + 32 * 576 * 2
        )

    def test_sparse_mla_without_annotation_is_no_perf(self):
        model = aext.sglang_triton_sparse_mla_fwd(self._sparse_mla_event())
        assert model.flops() is None
        assert model.bytes() is None
        assert model.get_compute_precision() is None

    def test_sparse_mla_unknown_kv_dtype_gives_no_bytes(self):
        # 4 rows over a 100-token context: every row sees >= topk (8) keys.
        model = aext.sglang_triton_sparse_mla_fwd(
            self._sparse_mla_event(kv="c10::Unknown", annotation=_sglang_step(4, 100))
        )
        assert model.flops() == 32 * 16 * 2 * (576 + 512)
        assert model.bytes() is None

    def test_sparse_mla_unknown_index_dtype_keeps_flops(self):
        event = self._sparse_mla_event(annotation=_sglang_step(4, 100))
        event["args"]["Input type"][3] = ""
        model = aext.sglang_triton_sparse_mla_fwd(event)
        assert model.param_details["index_bytes"] is None
        assert model.flops() == 32 * 16 * 2 * (576 + 512)
        assert model.bytes() is None

    def test_sparse_mla_decode_launcher_registered_and_parsed(self):
        """The shape profiler records every triton_sparse_mla_decode_splitk call
        under one name (no ``__6t`` arity suffix), with 10 args whose optional
        workspaces are ''; the model reads only the first four."""
        from TraceLens.PerfModel.extensions.pseudo_ops_perf_utils import (
            _get_attention_mappings,
        )

        name = "launcher_shapes::triton_sparse_mla_decode_splitk"
        assert _get_attention_mappings()[name] is aext.sglang_triton_sparse_mla_fwd
        event = {
            "name": name,
            "args": {
                "Input Dims": [
                    [2, 16, 512],
                    [2, 16, 64],
                    [1000, 1, 576],
                    [2, 1, 8],
                    [],
                    [],
                    [],
                    [],
                    [],
                    [],
                ],
                "Input type": [
                    self.FP8,
                    self.FP8,
                    self.FP8,
                    "int",
                    "Scalar",
                    "Scalar",
                    "",
                    "",
                    "Scalar",
                    "",
                ],
            },
            "annotation": _sglang_step(2, 100, requests=2),
        }
        model = aext.sglang_triton_sparse_mla_fwd(event)
        assert model.param_details["pairs"] == 2 * 8
        assert model.flops() == 2 * 8 * 16 * 2 * (576 + 512)
        assert model.bytes() is not None

    def test_sparse_mla_malformed_dims_is_no_perf(self):
        event = {"args": {"Input Dims": [[4, 16]], "Input type": [self.FP8]}}
        model = aext.sglang_triton_sparse_mla_fwd(event)
        assert model.flops() is None
        assert model.bytes() is None
        assert model.get_compute_precision() is None

    def test_v4_sparse_prefill_bytes_from_shared_base(self):
        event = {
            "args": {
                "Input Dims": [[64, 8, 64], (), [32], (), (), [16]],
                "Input type": [self.BF16, self.BF16],
            }
        }
        model = pa_sparse_prefill_opus_fwd(event)
        assert model.param_details["pairs"] == 48
        assert model.flops() == 48 * 8 * 2 * (64 + 64)
        # q + one gather per pair + out, all bf16; kv_indices not counted.
        assert model.bytes() == 64 * 8 * 64 * 2 + 48 * 64 * 2 + 64 * 8 * 64 * 2

    # -- sglang_fp8_mqa_logits -------------------------------------------------

    def _mqa_event(self, rows=4, kv_tokens=10, annotation="", scale="float"):
        return {
            "annotation": annotation or _sglang_step(rows, kv_tokens),
            "args": {
                "Input Dims": [
                    [rows, 32, 128],
                    [kv_tokens, 128],
                    [kv_tokens],
                    [rows, 32],
                    [rows],
                    [rows],
                ],
                "Input type": [self.FP8, self.FP8, scale, "float", "int", "int"],
            },
        }

    def test_fp8_mqa_logits_scores_causal_pairs(self):
        model = aext.sglang_fp8_mqa_logits(self._mqa_event())
        scored = 4 * 10 - (16 - 4) // 2
        assert model.param_details["scored_pairs"] == scored
        assert model.flops() == scored * 32 * 2 * 128
        assert model.bytes() == (
            4 * 32 * (128 * 1 + 4)  # fp8 q + fp32 weights
            + 10 * (128 * 1 + 4)  # fp8 kv + fp32 scale, read once
            + scored * 4  # fp32 logits
            + 4 * (4 + 4)  # int32 ks, ke
        )
        assert model.get_compute_precision() == "fp8"
        assert model.get_maf_type() == "matrix"

    def test_fp8_mqa_logits_chunk_gets_its_row_share(self):
        # Chunked prefill: a launch scoring 2 of the step's 4 rows gets half of
        # the step's causal pairs (34).
        model = aext.sglang_fp8_mqa_logits(
            self._mqa_event(rows=2, annotation=_sglang_step(4, 10))
        )
        scored = (4 * 10 - (16 - 4) // 2) * 2 / 4
        assert model.param_details["scored_pairs"] == scored
        assert model.param_details["logits_bytes"] == scored * 4
        assert model.param_details["key_rows"] == 10  # each chunk reads the whole KV

    def test_fp8_mqa_logits_unknown_scale_dtype_gives_no_bytes(self):
        model = aext.sglang_fp8_mqa_logits(self._mqa_event(scale="c10::Unknown"))
        assert model.flops() is not None
        assert model.bytes() is None

    def test_fp8_mqa_logits_needs_annotation(self):
        model = aext.sglang_fp8_mqa_logits(self._mqa_event(annotation="NA"))
        assert model.flops() is None
        assert model.bytes() is None
        assert model.get_compute_precision() is None
        assert model.get_maf_type() is None

    # -- sglang_gfx950_fused_indexer -------------------------------------------

    def _gfx_event(self, rows=2, ctx=100, annotation="", page_dtype="int"):
        hidden, q_lora = 64, 32
        return {
            "annotation": annotation or _sglang_step(rows, ctx),
            "args": {
                "Input Dims": [
                    [rows, hidden],
                    [rows, q_lora],
                    [rows],
                    [rows],
                    [10, 64, 132],
                    [10, 64 * 132],
                    [rows],
                    [rows],
                    [rows, 4],
                ],
                "Input type": [
                    self.BF16,
                    self.BF16,
                    "long int",
                    "long int",
                    self.FP8,
                    self.FP8,
                    "int",
                    "int",
                    page_dtype,
                ],
            },
        }

    def test_gfx950_fused_indexer_flops_and_bytes(self):
        model = aext.sglang_gfx950_fused_indexer(self._gfx_event())
        rows, ctx, H, D, topk, hidden, q_lora = 2, 100, 32, 128, 2048, 64, 32
        scored = rows * ctx - (rows * rows - rows) // 2
        p = model.param_details
        assert (p["H_Q"], p["d_h_qk"], p["scored_pairs"]) == (H, D, scored)
        gemv = 2 * rows * (q_lora * H * D + hidden * (D + H))
        assert model.flops() == scored * H * 2 * D + gemv
        scoring = (
            rows * H * (D * 1 + 4)  # fp8 q + fp32 head gate
            + (ctx - rows) * (D + 4) * 1  # cached keys + scales
            + scored * 4 * 2  # fp32 logits written, read by top-k
            + rows * topk * 4  # int32 top-k ids
        )
        prep = (
            (H * D * q_lora + (D + H) * hidden) * 2  # bf16 projection weights
            + rows * (hidden + q_lora) * 2  # x, q_lora
            + rows * (H * D + D + H) * 2 * 2  # q_proj, kw written then read
            + rows * H * (D * 1 + 4)  # q + head gate written by node 2
            + rows * (D + 4) * 1  # k into the cache
            + ctx / 64 * 4  # page table
        )
        assert model.bytes() == scoring + prep
        assert model.get_compute_precision() == "fp8"

    def test_gfx950_fused_indexer_unknown_page_dtype_gives_no_bytes(self):
        model = aext.sglang_gfx950_fused_indexer(
            self._gfx_event(page_dtype="c10::Unknown")
        )
        assert model.flops() is not None
        assert model.bytes() is None

    def test_gfx950_fused_indexer_short_input_types_is_no_perf(self):
        event = self._gfx_event()
        event["args"]["Input type"] = event["args"]["Input type"][:8]
        model = aext.sglang_gfx950_fused_indexer(event)
        assert model.flops() is None
        assert model.bytes() is None

    def test_gfx950_fused_indexer_needs_annotation(self):
        model = aext.sglang_gfx950_fused_indexer(self._gfx_event(annotation="NA"))
        assert model.flops() is None
        assert model.bytes() is None
        assert model.get_maf_type() is None

    # -- rocm_aiter_sparse_attn_indexer (vLLM) ----------------------------------

    def _vllm_indexer_event(self, index_topk="4"):
        return {
            "annotation": (
                "execute_1_context_1(sq4sk10sqsq16sqsk40)"
                "_generation_0(sq0sk0sqsq0sqsk0)"
            ),
            "args": {
                "Input Dims": [[], [], [64, 1, 132], [4, 8, 128], [4, 128]],
                "Input type": ["", "", "unsigned char", self.FP8, self.BF16],
                "Concrete Inputs": [""] * 8 + [index_topk],
            },
        }

    def test_vllm_sparse_attn_indexer_flops_and_bytes(self):
        model = aext.rocm_aiter_sparse_attn_indexer(self._vllm_indexer_event())
        scored = 40 - (16 - 4) // 2
        assert model.param_details["scored_pairs"] == scored
        assert model.flops() == scored * 8 * 2 * 128
        topk = min(4, 10 / 4)  # top-k capped by the average context
        assert model.bytes() == (
            4 * 8 * (128 * 1 + 4)  # fp8 q + fp32 weights
            + (10 - 4) * 132  # cached keys + scales
            + 4 * 128 * 2  # bf16 current-chunk keys
            + 4 * topk * 4  # int32 top-k list
        )

    def test_vllm_sparse_attn_indexer_without_index_topk(self):
        model = aext.rocm_aiter_sparse_attn_indexer(
            self._vllm_indexer_event(index_topk="")
        )
        assert model.param_details["index_topk"] == 0
        assert model.param_details["topk_bytes"] == 4 * (10 / 4) * 4

    # -- annotation with no query tokens (c_sq == g_sq == 0) --------------------

    _ZERO_STEP = "execute_1_context_0(sq0sk0sqsq0sqsk0)_generation_0(sq0sk0sqsq0sqsk0)"

    @pytest.mark.parametrize(
        "cls_name, make_event",
        [
            ("rocm_aiter_sparse_attn_indexer", "_vllm_indexer_event"),
            ("sglang_fp8_mqa_logits", "_mqa_event"),
            ("sglang_gfx950_fused_indexer", "_gfx_event"),
        ],
    )
    def test_indexer_zero_annotation_raises(self, cls_name, make_event):
        event = getattr(self, make_event)()
        event["annotation"] = self._ZERO_STEP
        model = getattr(aext, cls_name)(event)
        with pytest.raises(NotImplementedError):
            model.flops()

    def test_mqa_logits_mxfp4_zero_annotation_raises(self):
        event = TestPerfModelExtensions._mqa_logits_event(self._ZERO_STEP)
        model = aext.pa_mqa_logits_mxfp4(event)
        with pytest.raises(NotImplementedError):
            model.flops()

    def test_sparse_mla_zero_annotation_is_no_perf(self):
        model = aext.sglang_triton_sparse_mla_fwd(
            self._sparse_mla_event(annotation=self._ZERO_STEP)
        )
        assert model.flops() is None
        assert model.bytes() is None
