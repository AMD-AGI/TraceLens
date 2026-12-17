###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Utils. for perf. model pseudo-op extensions.
"""

from .. import perf_model as _core_perf_model
from . import (
    moe_perf_model_extensions,
    attention_perf_model_extensions,
    perf_model_extensions,
    primus_flux_perf_model_extensions,
    rmsnorm_perf_model_extensions,
    custom_collectives_perf_model_extensions,
    gsplat_perf_model_extensions,
)


def _get_moe_mappings():
    """MoE op registrations."""
    return {
        # MoE pseudo ops - Fused
        "pseudo_op::moe_aiter_fused_1stage": moe_perf_model_extensions.moe_aiter_fused_1stage,
        # MoE aiter 2 stage (cktile)
        "aiter::moe_cktile2stages_gemm1_ck": moe_perf_model_extensions.moe_aiter_unfused_up,
        "aiter::moe_cktile2stages_gemm2_ck": moe_perf_model_extensions.moe_aiter_unfused_down,
        # MoE aiter 2 stage (ck)
        "aiter::ck_moe_stage1": moe_perf_model_extensions.moe_aiter_ck_stage1,
        "aiter::ck_moe_stage2": moe_perf_model_extensions.moe_aiter_ck_stage2,
        # MoE - AITER FP8 block-scale fused (direct CPU op, no pseudo-op needed)
        "aiter::fmoe_fp8_blockscale_g1u1": moe_perf_model_extensions.moe_aiter_fused_blockscale,
        "aiter::fmoe_g1u1": moe_perf_model_extensions.moe_aiter_fused_blockscale,
        # MoE pseudo ops - Unfused Triton (2-stage: up and down)
        "pseudo_op::moe_triton_unfused_up": moe_perf_model_extensions.moe_triton_unfused_up,
        "pseudo_op::moe_triton_unfused_down": moe_perf_model_extensions.moe_triton_unfused_down,
        # MoE - GPTQ/AWQ quantized unfused implementation (vllm::outplace_fused_experts)
        "pseudo_op::moe_gptq_awq_up": moe_perf_model_extensions.moe_gptq_awq_up,
        "pseudo_op::moe_gptq_awq_down": moe_perf_model_extensions.moe_gptq_awq_down,
        # MoE flydsl two-stage (under aiter::fused_moe_)
        "pseudo_op::moe_flydsl_stage1": moe_perf_model_extensions.moe_flydsl_stage1,
        "pseudo_op::moe_flydsl_stage2": moe_perf_model_extensions.moe_flydsl_stage2,
        "sglang_profiler::fused_moe_triton_kernels_invoke_fused_moe_kernel": moe_perf_model_extensions.moe_triton_invoke_grouped_gemm,
        "aiter::biased_grouped_topk_hip": moe_perf_model_extensions.BiasedGroupedTopk,
        "sglang_profiler::topk__post_process_topk_ids": moe_perf_model_extensions.sglang_fused_append_shared_experts,
        "aiter::moe_sorting_fwd": moe_perf_model_extensions.MoeSortScatterGather,
        "aiter::mxfp4_moe_sort_hip": moe_perf_model_extensions.MoeSortScatterGather,
        "sglang_profiler::moe_sorting_small__run_small_sort": moe_perf_model_extensions.SglangMoeSortingSmall,
        "sglang_profiler::fused_moe_triton_kernels_fused_append_shared_experts": moe_perf_model_extensions.sglang_fused_append_shared_experts,
        "aiter::_opus_moe_stage1_a8w4_fwd_raw": moe_perf_model_extensions.moe_opus_stage1_a8w4,
        "aiter::moe_sorting_opus_fwd": moe_perf_model_extensions.moe_sorting_opus_fwd,
        "sgl_kernel::moe_align_block_size": moe_perf_model_extensions.sgl_kernel_moe_align_block_size,
        "aiter::topk_softplus": perf_model_extensions.topk_softplus,
        "aiter::topk_gating_fwd": perf_model_extensions.topk_gating_fwd,
        "_moe_C::topk_softplus_sqrt": perf_model_extensions.topk_softplus_sqrt,
        "aiter::_topk_softmax": perf_model_extensions.aiter_topk_softmax,
    }


def _get_attention_mappings():
    """Attention op registrations."""
    return {
        "vllm::unified_attention_with_output": attention_perf_model_extensions.vllm_unified_attention_with_output,
        "vllm::rocm_aiter_sparse_attn_indexer": attention_perf_model_extensions.rocm_aiter_sparse_attn_indexer,
        "aiter::mha_varlen_fwd": attention_perf_model_extensions.mha_varlen_fwd,
        # Prefer the annotation-aware inference extension when annotations are
        # present; it falls back to the core SDPA model for plain training rows.
        "aiter::fmha_v3_varlen_fwd": attention_perf_model_extensions.aiter_fmha_v3_varlen_fwd,
        "aiter::mha_batch_prefill": attention_perf_model_extensions.aiter_mha_batch_prefill,
        "sglang_profiler::attention_paged_attention_ragged": attention_perf_model_extensions.aiter_paged_attention_ragged,
        "pseudo_mla_decode_fwd": attention_perf_model_extensions.mla_decode_fwd,
        "pseudo_mla_prefill_fwd": attention_perf_model_extensions.pseudo_mla_prefill_fwd,
        "aiter::pa_decode_gluon": attention_perf_model_extensions.pa_decode_gluon,
        "aiter::mla_decode_v4_asm": attention_perf_model_extensions.mla_decode_v4_asm,
        "hipModuleLaunchKernel->_sparse_gqa_chunk_prefill (Synthetic Op)": attention_perf_model_extensions.sparse_gqa,
        "hipModuleLaunchKernel->_fwd_kernel_stage2_asm (Synthetic Op)": attention_perf_model_extensions.mla_decode_v4_stage2_asm,
        "pseudo_vllm_sparse_attn_decode": attention_perf_model_extensions.vllm_sparse_attn_decode,
        # DeepSeek-V4 sparse paged decode (mode-specific pseudo ops)
        "pseudo_v4_paged_decode_swa": attention_perf_model_extensions.pseudo_v4_paged_decode_swa,
        "pseudo_v4_paged_decode_csa": attention_perf_model_extensions.pseudo_v4_paged_decode_csa,
        "pseudo_v4_paged_decode_hca": attention_perf_model_extensions.pseudo_v4_paged_decode_hca,
        "aiter::pa_sparse_prefill_opus_fwd": attention_perf_model_extensions.pa_sparse_prefill_opus_fwd,
        "sglang_profiler::tilelang_kernel_tilelang_sparse_fwd": attention_perf_model_extensions.mla_tilelang_sparse_fwd,
        "sgl_kernel::fast_topk_transform_fused": attention_perf_model_extensions.sgl_kernel_fast_topk_transform_fused,
        # SGLang DSA (GLM-5.2) launchers recorded by the generic shape profiler
        "launcher_shapes::_triton_sparse_mla_fwd_splitk": attention_perf_model_extensions.sglang_triton_sparse_mla_fwd,
        "launcher_shapes::triton_sparse_mla_decode_splitk": attention_perf_model_extensions.sglang_triton_sparse_mla_fwd,
        "launcher_shapes::fp8_mqa_logits": attention_perf_model_extensions.sglang_fp8_mqa_logits,
        "launcher_shapes::Gfx950FusedIndexer_run": attention_perf_model_extensions.sglang_gfx950_fused_indexer,
        "vllm::gdn_attention_core": attention_perf_model_extensions.gdn_attention_core,
        "aiter::linear_attention_with_output_base": attention_perf_model_extensions.gdn_attention_core,
        "sglang_profiler::fused_recurrent_fused_recurrent_gated_delta_rule_packed_decode": attention_perf_model_extensions.sglang_gdn_packed_decode,
        # DeepSeek-V4 MXFP4 indexer logits
        # SGLang Trace2Tree pseudo parents (injectors)
        "pseudo_pa_mqa_logits_fp4": attention_perf_model_extensions.pseudo_pa_mqa_logits_fp4,
        "pseudo_quantize_fp4_indexer": attention_perf_model_extensions.pseudo_quantize_fp4_indexer,
        # Indexer TopK FLOPs only via injected pseudo parent — never bare aten::topk.
        "pseudo_flash_indexer_topk": attention_perf_model_extensions.pseudo_flash_indexer_topk,
        "pseudo_hc_boundary": perf_model_extensions.hc_boundary,
        "pseudo_hc_mix_reduce_sinkhorn": perf_model_extensions.hc_mix_reduce_sinkhorn,
        "pseudo_mxfp8_gemv": perf_model_extensions.mxfp8_gemv,
        "pseudo_router_gemv_split_k": perf_model_extensions.router_gemv_split_k,
        "pseudo_router_gate": perf_model_extensions.router_gate,
        "pseudo_rmsnorm_fake_quant_fp8": rmsnorm_perf_model_extensions.rmsnorm_fake_quant_fp8,
        "pseudo_op::moe_flydsl_gemm2_a4w4": moe_perf_model_extensions.moe_flydsl_stage2,
        "pseudo_op::moe_flydsl_moe_reduction": moe_perf_model_extensions.moe_flydsl_stage2,
        # Direct cpu_op maps (landed with #1176)
        "aiter::_fwd_sched_raw": attention_perf_model_extensions.pa_mqa_logits_mxfp4,
        "sgl_kernel::deepseek_v4_topk_transform_512": attention_perf_model_extensions.sgl_kernel_deepseek_v4_topk_transform_512,
        "sgl_kernel::fast_topk": attention_perf_model_extensions.sgl_kernel_fast_topk,
        "fused_k_norm_rope_q_flashmla": attention_perf_model_extensions.fused_k_norm_rope_q_flashmla,
        # FlydSL Flash Attention (Flux v26.7 training)
        "flux_flydsl::attn_fwd": primus_flux_perf_model_extensions.flux_flydsl_attn_fwd,
        "flux_flydsl::attn_fwd_split": primus_flux_perf_model_extensions.flux_flydsl_attn_fwd_split,
        "flux_flydsl::attn_bwd": primus_flux_perf_model_extensions.flux_flydsl_attn_bwd,
        "flux_flydsl::attn_bwd_split": primus_flux_perf_model_extensions.flux_flydsl_attn_bwd_split,
    }


def _get_gemm_mappings():
    """GEMM and quantized GEMM op registrations."""
    return {
        "aiter::batched_gemm_a16wfp4_": perf_model_extensions.batched_gemm_a16wfp4,
        "sglang_profiler::fp8_utils_gemm_a8w8_blockscale": perf_model_extensions.gemm_a8w8_blockscale,
        "sglang_profiler::gemm_a8w8_blockscale_gemm_a8w8_blockscale": perf_model_extensions.gemm_a8w8_blockscale,
        "sglang_profiler::gemm_a8w8_blockscale_gemm_a8w8_blockscale_preshuffle": perf_model_extensions.gemm_a8w8_blockscale_preshuffle,
        "aiter::gemm_a8w8_blockscale_bpreshuffle": perf_model_extensions.gemm_a8w8_blockscale_bpreshuffle,
        "vllm::rocm_aiter_triton_gemm_a8w8_blockscale": perf_model_extensions.gemm_a8w8_blockscale,
        "aiter::gemm_a8w8_blockscale_ck": perf_model_extensions.gemm_a8w8_blockscale,
        "aiter::gemm_a8w8_blockscale_cktile": perf_model_extensions.gemm_a8w8_blockscale,
        "aiter::gemm_a8w8_blockscale_bpreshuffle_ck": perf_model_extensions.gemm_a8w8_blockscale,
        "aiter::gemm_a8w8_blockscale_bpreshuffle_cktile": perf_model_extensions.gemm_a8w8_blockscale,
        "aiter::flatmm_a8w8_blockscale_asm": perf_model_extensions.gemm_a8w8_blockscale,
        "aiter::gfx950_a8w8_blockscale_asm": perf_model_extensions.gemm_a8w8_blockscale,
        "aiter::gemm_a8w8_ck": perf_model_extensions.gemm_a8w8_blockscale,
        "aiter::gemm_a8w8_bpreshuffle_ck": perf_model_extensions.gemm_a8w8_blockscale,
        "aiter::gemm_a8w8_bpreshuffle": perf_model_extensions.gemm_a8w8_blockscale,
        "vllm::_rocm_aiter_preshuffled_per_token_w8a8_gemm": perf_model_extensions.gemm_a8w8_blockscale,
        "aiter::_gemm_a8w8_blockscale_bpreshuffle_asm": perf_model_extensions.gemm_a8w8_blockscale,
        "vllm::rocm_unquantized_gemm": perf_model_extensions.vllm_rocm_unquantized_gemm,
        "aiter::gemm_a16w16": perf_model_extensions.gemm_a16w16,
        "aiter::fused_dynamic_mx_quant_moe_sort_hip": perf_model_extensions.fused_dynamic_mx_quant_moe_sort_hip,
        "aiter::fused_dynamic_mx_quant_moe_sort_hip_bounded": perf_model_extensions.fused_dynamic_mx_quant_moe_sort_hip_bounded,
        "aiter::_opus_bmm_a8w8_mxscale_raw": perf_model_extensions.opus_bmm_a8w8_mxscale_raw,
        "aiter::batched_gemm_a8w8_mxscale_bpreshuffle": perf_model_extensions.batched_gemm_a8w8_mxscale_bpreshuffle,
        "aiter::_mxfp8_mxfp8_gemm_asm": perf_model_extensions.mxfp8_mxfp8_gemm_asm,
        "aiter::fused_qk_rope_concat_and_cache_mla": perf_model_extensions.fused_qk_rope_concat_and_cache_mla,
        "aiter::gemm_a16w16_atomic_": perf_model_extensions.gemm_a16w16_atomic_,
        "aiter::_gemm_a16w16_asm": perf_model_extensions.gemm_a16w16_asm,
        "aiter::_opus_gemm_a16w16_launch_raw": perf_model_extensions.gemm_a16w16_asm,
        "sglang_profiler::gemm_kernels_flydsl_hgemm": perf_model_extensions.gemm_a16w16_atomic_,
        "aiter::gemm_afp4wfp4_": perf_model_extensions.gemm_afp4wfp4,
        "aiter::_opus_bmm_a8w8_mxscale_raw": perf_model_extensions.opus_bmm_a8w8_mxscale_raw,
        "sglang_profiler::batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant_batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant": perf_model_extensions.batched_gemm_a8w8,
        "primus_turbo::gemm_fp4_impl": _core_perf_model.gemm_fp4_impl,
        "primus_turbo::grouped_gemm_fp4_glu_impl": _core_perf_model.primus_turbo_grouped_gemm_fp4_glu,
        "primus_turbo::grouped_gemm_fp4_impl": _core_perf_model.primus_turbo_grouped_gemm_fp4,
        "primus_turbo::grouped_gemm_fp4_dglu_impl": _core_perf_model.primus_turbo_grouped_gemm_fp4_dglu,
        "primus_turbo::grouped_gemm_fp4_variable_k_impl": _core_perf_model.primus_turbo_grouped_gemm_variable_k_fp4,
        "primus_turbo::grouped_gemm_fp4_variable_k_accum_impl": _core_perf_model.primus_turbo_grouped_gemm_variable_k_accum_fp4,
        "primus_flux::a6w4_mm_qa": primus_flux_perf_model_extensions.a6w4_mm_qa,
        "primus_flux::a6w4_mm_qa_prequant_w": primus_flux_perf_model_extensions.a6w4_mm_qa_prequant_w,
    }


def _get_norm_mappings():
    """RMSNorm and normalization op registrations."""
    return {
        "aiter::rms_norm": rmsnorm_perf_model_extensions.aiter_rms_norm,
        "aiter::rmsnorm": rmsnorm_perf_model_extensions.aiter_rmsnorm,
        "aiter::rmsnorm2d_fwd_ck": rmsnorm_perf_model_extensions.aiter_rms_norm,
        "aiter::rmsnorm2d_fwd_with_add_ck": rmsnorm_perf_model_extensions.aiter_rmsnorm2d_fwd_with_add_ck,
        "aiter::add_rmsnorm": rmsnorm_perf_model_extensions.aiter_rmsnorm2d_fwd_with_add_ck,
        "aiter::rmsnorm2d_fwd_with_dynamicquant_ck": rmsnorm_perf_model_extensions.aiter_rmsnorm2d_fwd_with_dynamicquant_ck,
        "aiter::_fused_qk_rmsnorm_kernel": rmsnorm_perf_model_extensions.aiter_fused_qk_rmsnorm,
        "vllm::rocm_aiter_rmsnorm_fp8_group_quant": rmsnorm_perf_model_extensions.vllm_rocm_aiter_rmsnorm_fp8_group_quant,
        "vllm::rocm_aiter_rmsnorm_with_add_fp8_group_quant": rmsnorm_perf_model_extensions.vllm_rocm_aiter_rmsnorm_with_add_fp8_group_quant,
        "vllm::rocm_aiter_triton_add_rmsnorm_pad": rmsnorm_perf_model_extensions.vllm_rocm_aiter_triton_add_rmsnorm_pad,
        "sglang_profiler::fused_mxfp4_quant_fused_rms_mxfp4_quant": rmsnorm_perf_model_extensions.fused_rms_mxfp4_quant,
        "aiter::_fuse_rmsnorm_fp4_quant": rmsnorm_perf_model_extensions.fused_rms_mxfp4_quant,
        "sglang_profiler::grouped_gemma_rmsnorm_grouped_gemma_rmsnorm": rmsnorm_perf_model_extensions.GroupedGemmaRMSNorm,
        "sglang_profiler::minimax_m3_rmsnorm_gemma_fused_add_rmsnorm": rmsnorm_perf_model_extensions.sglang_gemma_fused_add_rmsnorm,
        "sglang_profiler::hc_triton_hc_combine_norm": rmsnorm_perf_model_extensions.sglang_hc_combine_norm,
        ## Fused RMSNorm + per-group dynamic FP8 quant.
        "aiter::rmsnorm_quant": rmsnorm_perf_model_extensions.aiter_rmsnorm_quant,
        "aiter::fused_add_rmsnorm_pad_": rmsnorm_perf_model_extensions.vllm_rocm_aiter_triton_add_rmsnorm_pad,
        ## AITER GroupNorm (same math as aten::group_norm, different event layout)
        "aiter::_groupnorm_run": _core_perf_model.GroupNorm,
    }


def _get_collective_mappings():
    """Collective communication op registrations."""
    return {
        "aiter::fused_allreduce_rmsnorm": custom_collectives_perf_model_extensions.aiter_fused_allreduce_rmsnorm,
        "aiter::fused_allreduce_rmsnorm_": custom_collectives_perf_model_extensions.aiter_fused_allreduce_rmsnorm_,
        "aiter::fused_allreduce_rmsnorm_quant_per_group": custom_collectives_perf_model_extensions.aiter_fused_allreduce_rmsnorm_quant_per_group,
        "sglang_profiler::communication_op_tensor_model_parallel_fused_allreduce_rmsnorm": custom_collectives_perf_model_extensions.aiter_fused_allreduce_rmsnorm_,
        "vllm::rocm_aiter_fused_allreduce_rmsnorm": custom_collectives_perf_model_extensions.aiter_fused_allreduce_rmsnorm_,
        "launcher_shapes::CustomAllreduce_fused_ar_rms": custom_collectives_perf_model_extensions.aiter_fused_allreduce_rmsnorm_,
        "_C_custom_ar::all_reduce": custom_collectives_perf_model_extensions.custom_ar_all_reduce,
        "aiter::reduce_scatter": custom_collectives_perf_model_extensions.aiter_reduce_scatter,
        "aiter::all_gather_reg": custom_collectives_perf_model_extensions.aiter_all_gather_reg,
        "sgl_kernel::all_reduce_reg": custom_collectives_perf_model_extensions.sgl_kernel_all_reduce_reg,
        "sgl_kernel::qr_all_reduce": custom_collectives_perf_model_extensions.sgl_kernel_qr_all_reduce,
        "sglang::reg_all_gather_into_tensor": custom_collectives_perf_model_extensions.sgl_kernel_reg_all_gather_into_tensor,
        "record_param_comms": custom_collectives_perf_model_extensions.record_param_comms_all_reduce,
        "sglang::inplace_all_reduce": custom_collectives_perf_model_extensions.vllm_all_reduce,
        "sglang::outplace_all_reduce": custom_collectives_perf_model_extensions.sglang_outplace_all_reduce,
        "_C_custom_ar::qr_all_reduce": custom_collectives_perf_model_extensions.custom_ar_qr_all_reduce,
        "vllm::all_reduce": custom_collectives_perf_model_extensions.vllm_all_reduce,
    }


def _get_misc_mappings():
    """Quantization, RoPE, activation, KV cache, and other op registrations."""
    return {
        "aiter::dynamic_per_token_scaled_quant": perf_model_extensions.per_group_quant,
        "aiter::dynamic_per_group_scaled_quant": perf_model_extensions.per_group_quant,
        "aiter::mixed_sample_outer_exponential": perf_model_extensions.mixed_sample_outer_exponential,
        "aiter::fused_dynamic_mx_quant_moe_sort_hip": perf_model_extensions.fused_dynamic_mx_quant_moe_sort_hip,
        "aiter::fused_dynamic_mx_quant_moe_sort_hip_bounded": perf_model_extensions.fused_dynamic_mx_quant_moe_sort_hip_bounded,
        "aiter::fused_qk_rope_concat_and_cache_mla": perf_model_extensions.fused_qk_rope_concat_and_cache_mla,
        "vllm::triton_per_token_group_quant_fp8": perf_model_extensions.vllm_triton_per_token_group_quant_fp8,
        "sglang_profiler::fused_mxfp4_quant_fused_flatten_mxfp4_quant": perf_model_extensions.fused_flatten_mxfp4_quant,
        "aiter::dynamic_per_tensor_quant": perf_model_extensions.per_group_quant,
        "aiter::rope_cached_positions_2c_fwd_impl": perf_model_extensions.aiter_rope_cached_positions_2c_fwd_impl,
        "sgl_kernel::rotary_embedding": perf_model_extensions.sgl_kernel_rotary_embedding,
        "aiter::silu_and_mul": perf_model_extensions.aiter_silu_and_mul,
        "_C::silu_and_mul": perf_model_extensions.aiter_silu_and_mul,
        "sgl_kernel::silu_and_mul": perf_model_extensions.sgl_kernel_silu_and_mul,
        "aiter::gelu_and_mul": perf_model_extensions.aiter_gelu_and_mul,
        "aiter::gelu_tanh_and_mul": perf_model_extensions.aiter_gelu_tanh_and_mul,
        "sglang::store_cache": perf_model_extensions.sglang_store_cache,
        "aiter::fused_qk_rope_cat_and_cache_mla": perf_model_extensions.aiter_fused_qk_rope_cat_and_cache_mla,
        "sglang_profiler::fused_bmm_rope_kv_cache_fused_fp8_bmm_rope_cat_and_cache_mla": perf_model_extensions.fused_fp8_bmm_rope_cat_and_cache_mla,
        "sglang_profiler::quant_dynamic_mxfp4_quant": perf_model_extensions.sglang_quant_dynamic_mxfp4_quant,
        "aiter::fused_dynamic_mxfp4_quant_moe_sort_hip": perf_model_extensions.aiter_fused_dynamic_mxfp4_quant_moe_sort_hip,
        "aiter::dynamic_per_group_scaled_quant_fp4": perf_model_extensions.aiter_dynamic_per_group_scaled_quant_fp4,
        "aiter::mhc_post": perf_model_extensions.mhc_post,
        "sglang_profiler::hc_combine_hc_combine": perf_model_extensions.sglang_hc_combine,
        "sglang_profiler::hc_combine_hc_combine_split": perf_model_extensions.sglang_hc_combine_split,
        "aiter::mhc_pre_gemm_sqrsum": perf_model_extensions.mhc_pre_gemm_sqrsum,
        "aiter::mhc_pre_big_fuse_rmsnorm": perf_model_extensions.mhc_pre_big_fuse_rmsnorm,
        "aiter::mhc_fused_post_pre_gemm_sqrsum": perf_model_extensions.mhc_fused_post_pre_gemm_sqrsum,
        ## gsplat 3DGS autograd ops (carry tensor shapes in the trace);
        # projection/intersect kernels are matched by substring in torch_op_mapping.
        "_SphericalHarmonics": gsplat_perf_model_extensions.gsplat_spherical_harmonics,
        "_RasterizeToPixels": gsplat_perf_model_extensions.gsplat_rasterize_to_pixels,
        "primus_flux::quantize_mxfp4_h16_dual": primus_flux_perf_model_extensions.quantize_mxfp4_h16_dual,
        ## Muse-Spark: launcher_shapes:: cpu_ops recorded by the shape profiler.
        "launcher_shapes::muse_extend_attention": attention_perf_model_extensions.muse_extend,
        "launcher_shapes::muse_extend_attention_fly": attention_perf_model_extensions.muse_extend_fly,
        "launcher_shapes::FusedPostNormResidualPreNorm_forward_triton": rmsnorm_perf_model_extensions.fused_norm_residual_triton,
        "launcher_shapes::bf16_splitk_gemm_partials": perf_model_extensions.bf16_splitk_gemm_partials,
        "launcher_shapes::compact_a4_experts": moe_perf_model_extensions.compact_a4_experts,
        # Stage-1 kernel of launcher_shapes::run_a4w4 (moe_flydsl_pseudo_ops.py).
        "pseudo_op::mfma_moe1_silu_mul": moe_perf_model_extensions.mfma_moe1_silu_mul,
        ## Qwen4 n-gram embedding (Engram) gate and short conv (vLLM).
        "launcher_shapes::ple_gate": rmsnorm_perf_model_extensions.vllm_qwen4_ple_gate,
        "launcher_shapes::ple_conv": perf_model_extensions.vllm_qwen4_ple_conv,
    }


def get_pseudo_op_mappings():
    """
    Return a dictionary mapping pseudo-op names to their performance model classes.

    Returns:
        dict: Mapping of pseudo-op names to performance model classes
    """
    pseudo_op_mappings = {}
    pseudo_op_mappings.update(_get_moe_mappings())
    pseudo_op_mappings.update(_get_attention_mappings())
    pseudo_op_mappings.update(_get_gemm_mappings())
    pseudo_op_mappings.update(_get_norm_mappings())
    pseudo_op_mappings.update(_get_collective_mappings())
    pseudo_op_mappings.update(_get_misc_mappings())
    return pseudo_op_mappings


def _get_flash_category_only_mappings():
    """Category-only fallbacks for Flash SGLang synthetic ops (FLOPs live on injected pseudo parents)."""
    return {
        # Flash SGLang Synthetic Op fallbacks (category only — FLOPs live on
        # injected pseudo parents). Exact names observed on Flash non-MTP CSVs.
        "hipModuleLaunchKernel->pa_mqa_logits_fp4_kernel_0 (Synthetic Op)": "InferenceAttention",
        "hipModuleLaunchKernel->pa_mqa_logits_fp4_prefill_kernel_0 (Synthetic Op)": "InferenceAttention",
        "hipModuleLaunchKernel->_quantize_fp4_indexer_kernel (Synthetic Op)": "GroupQuant",
        "hipModuleLaunchKernel->_pa_decode_sparse_BLOCK_M_16_BLOCK_K_64_HEAD_SIZE_512_NUM_SPLITS_1_UNIFORM_0_MAIN_IS_FP8_1 (Synthetic Op)": "InferenceAttention",
        "hipModuleLaunchKernel->_pa_decode_sparse_BLOCK_M_16_BLOCK_K_64_HEAD_SIZE_512_NUM_SPLITS_3_UNIFORM_0_MAIN_IS_FP8_1 (Synthetic Op)": "InferenceAttention",
        "hipModuleLaunchKernel->_pa_decode_sparse_BLOCK_M_16_BLOCK_K_64_HEAD_SIZE_512_NUM_SPLITS_4_UNIFORM_0_MAIN_IS_FP8_1 (Synthetic Op)": "InferenceAttention",
        "hipModuleLaunchKernel->_aiter_sparse_decode_reduce_kernel (Synthetic Op)": "InferenceAttention",
        "hipModuleLaunchKernel->_hc_boundary_partial_kernel (Synthetic Op)": "mHC",
        "hipLaunchKernel->void sglang::hc_boundary_hip::hc_boundary_prefill_kernel<true, true>(sglang::hc_boundary_hip::Params) (Synthetic Op)": "mHC",
        "hipLaunchKernel->void sglang::hc_boundary_hip::hc_boundary_prefill_kernel<false, false>(sglang::hc_boundary_hip::Params) (Synthetic Op)": "mHC",
        "hipModuleLaunchKernel->_hc_mix_reduce_sinkhorn_vec_kernel (Synthetic Op)": "mHC",
        "hipModuleLaunchKernel->_rmsnorm_fake_quant_fp8_kernel (Synthetic Op)": "RMSNorm",
        "hipModuleLaunchKernel->_router_gemv_split_k_kernel (Synthetic Op)": "MoE_aux",
        "hipModuleLaunchKernel->_router_gate_kernel (Synthetic Op)": "MoE_aux",
        "hipModuleLaunchKernel->_mxfp8_shuffled_gemm_kernel (Synthetic Op)": "GEMM",
        "hipModuleLaunchKernel->_mxfp8_quant_kernel (Synthetic Op)": "GroupQuant",
        "hipLaunchKernel->void sglang::fused_k_norm_rope_q_flashmla<__hip_bfloat16, 512l, 64l, long, 8, false>(sglang::FusedKNormRopeQFlashMLAParams) (Synthetic Op)": "FusedRoPE",
        "aten::repeat_interleave->void compute_cuda_kernel<long>(long const*, long const*, long*, long, long) (Synthetic Op)": "InferenceAttention",
        # Decode-only / CUDA-graph capture name variants (category-only).
        "hipGraphLaunch->pa_mqa_logits_fp4_kernel_0 (Synthetic Op)": "InferenceAttention",
        "hipGraphLaunch->_quantize_fp4_indexer_kernel (Synthetic Op)": "GroupQuant",
        "hipGraphLaunch->_pa_decode_sparse_BLOCK_M_16_BLOCK_K_64_HEAD_SIZE_512_NUM_SPLITS_4_UNIFORM_0_MAIN_IS_FP8_1 (Synthetic Op)": "InferenceAttention",
        "hipGraphLaunch->_aiter_sparse_decode_reduce_kernel (Synthetic Op)": "InferenceAttention",
        "hipGraphLaunch->_hc_boundary_partial_kernel (Synthetic Op)": "mHC",
        "hipGraphLaunch->_hc_mix_reduce_sinkhorn_vec_kernel (Synthetic Op)": "mHC",
        "hipGraphLaunch->_rmsnorm_fake_quant_fp8_kernel (Synthetic Op)": "RMSNorm",
        "hipGraphLaunch->_router_gemv_split_k_kernel (Synthetic Op)": "MoE_aux",
        "hipGraphLaunch->_router_gate_kernel (Synthetic Op)": "MoE_aux",
    }


def get_pseudo_op_category_only_mappings():
    """
    Return a dictionary mapping pseudo-op names to category labels only.

    These ops do not have a full performance model class but should still be
    classified (and not bucketed under "other") for category-level analysis.

    Returns:
        dict: Mapping of op names to category strings.
    """

    mappings = {
        # MoE sort/permutation aux kernels (aiter moe_op_mxfp4.py); memory-bound, negligible FLOPs, classify only.
        "aiter::fused_dynamic_mxfp4_quant_moe_sort_hip": "MoE_aux",
        "aiter::unified_attention_with_output_base->_fused_qk_rope_reshape_and_cache_kernel (Synthetic Op)": "FusedRoPE",
        "hipModuleLaunchKernel->kv_indices_generate_kernel (Synthetic Op)": "InferenceAttention",
        # Qwen4 hc_combine_norm (Triton): hyper-connection combine fused with RMSNorm.
        "hipModuleLaunchKernel->_hc_combine_norm_kernel.kd (Synthetic Op)": "RMSNorm",
        "aiter::get_mla_metadata_v1": "InferenceAttention",
        # Qwen4 hc_silu (Triton): elementwise SiLU.
        "hipModuleLaunchKernel->_hc_silu_kernel.kd (Synthetic Op)": "elementwise",
        # SGLang sparse GQA decode split kernel (qsa/sparse_attn.py); a (Synthetic Op) whose time is only the split stage of the logical op (combine is a separate kernel), classify only.
        "hipModuleLaunchKernel->_sparse_gqa_decode_split (Synthetic Op)": "InferenceAttention",
        # Qwen4 QSA sparse paged GQA split-k stage; the merge is a separate kernel.
        "hipModuleLaunchKernel->_qsa_sparse_paged_gqa_splitk_kernel.kd (Synthetic Op)": "InferenceAttention",
        # DeepSeek-V4 sparse-attention indexer; FLOPs depend on device-side KV context length, not in Input Dims, so classify only (ATOM module_dispatch_ops.py indexer_score_topk).
        "aiter::indexer_score_topk": "InferenceAttention",
        # Paged top-k walks scores[row, 0:seq_len] where seq_len is a device value, so classify only (sglang topk_v2.cuh).
        "sglang_profiler::topk_topk_transform_paged_v2": "InferenceAttention",
        # vLLM per-row top-k walks logits[row, 0:seq_len] where seq_len is a device tensor, so classify only.
        "_C::top_k_per_row_decode": "InferenceAttention",
        "hipGraphLaunch->void vllm::topKPerRowDecode<1024, true, false, true>(float const*, int const*, int*, int, int, int, int, int, float*, int, int const*) [clone .kd] (Synthetic Op)": "InferenceAttention",
        "hipGraphLaunch->void vllm::topKPerRowDecode<1024, true, true, false>(float const*, int const*, int*, int, int, int, int, int, float*, int, int const*) [clone .kd] (Synthetic Op)": "InferenceAttention",
        # Shapeless graph-launch orphan of the vLLM all-reduce; the tensor-bearing parent is modeled.
        "hipGraphLaunch->void aiter::ar_ll_gfx9<std::bfloat16_t, 8, 256>(std::bfloat16_t* const*, std::bfloat16_t*, std::bfloat16_t const*, unsigned long, int, unsigned int*, unsigned long) [clone .kd] (Synthetic Op)": "CustomCollective",
        # Fallback when the sparse partial/reduce kernels have no tensor-bearing python parent.
        "hipModuleLaunchKernel->_sparse_attn_decode_gfx950_partial_kernel.kd (Synthetic Op)": "InferenceAttention",
        "hipModuleLaunchKernel->_sparse_attn_decode_reduce_kernel.kd (Synthetic Op)": "InferenceAttention",
        "hipGraphLaunch->_sparse_attn_decode_gfx950_partial_kernel.kd (Synthetic Op)": "InferenceAttention",
        "hipGraphLaunch->_sparse_attn_decode_reduce_kernel.kd (Synthetic Op)": "InferenceAttention",
        # DeepSeek-V4 attention synthetic child ops with fixed names (no shape params).
        "aiter::v4_attention_with_output->_inverse_rope_gptj_kernel (Synthetic Op)": "FusedRoPE",
        "aiter::v4_attention_with_output->_update_compressor_states_kernel (Synthetic Op)": "InferenceAttention",
        "aiter::v4_attention_with_output->_swa_write_kernel (Synthetic Op)": "InferenceAttention",
        # DeepSeek-V4 attention synthetic child ops with shape/template params in the name; add new variants as they appear (ATOM flydsl v4 attention kernels).
        "aiter::v4_attention_with_output->qk_norm_rope_H32_D512_RD64_flydsl (Synthetic Op)": "FusedRoPE",
        "aiter::v4_attention_with_output->qk_norm_rope_H64_D512_RD64_flydsl (Synthetic Op)": "FusedRoPE",
        "aiter::v4_attention_with_output->hca_norm_rope_scatter_D512_RD64_R128_KB1_rmsbf16_flydsl (Synthetic Op)": "FusedRoPE",
        "aiter::v4_attention_with_output->fused_compress_attn_D512_RD64_R4_OVL_SS8_KB32_rmsbf16_pf_flydsl (Synthetic Op)": "InferenceAttention",
        "aiter::v4_attention_with_output->fused_compress_attn_D128_RD64_R4_OVL_SS8_KB32_Q_ue8m0_psh_rmsbf16_pf_flydsl (Synthetic Op)": "InferenceAttention",
        "aiter::v4_attention_with_output->hca_compress_forward_D512_R128_NW4_SL256_S128_flydsl (Synthetic Op)": "InferenceAttention",
        "aiter::v4_attention_with_output->hca_compress_forward_D512_R128_NW8_SL128_S128_flydsl (Synthetic Op)": "InferenceAttention",
        # DeepSeek-V4 fused all-gather (custom collective); one entry per world size/dtype template arg, add new variants as needed.
        "aiter::allgather_lastdim<std::bfloat16_t, 2>(aiter::RankData*, aiter::RankSignals, aiter::Signal*, std::bfloat16_t*, int, int, int) (Synthetic Op)": "CustomCollective",
        "aiter::allgather_lastdim<std::bfloat16_t, 4>(aiter::RankData*, aiter::RankSignals, aiter::Signal*, std::bfloat16_t*, int, int, int) (Synthetic Op)": "CustomCollective",
        # Qwen4 hc_gate_mix (Triton): sigmoid-gated mean over HC streams.
        "hipModuleLaunchKernel->_hc_gate_mix_kernel.kd (Synthetic Op)": "BinaryElementwise",
        # Qwen GDN decode state update; one kernel of the GDN attention op.
        "vllm::qwen_gdn_attention_core->fused_rearrange_sigmoid_gated_delta_rule_update_kernel.kd (Synthetic Op)": "InferenceAttention",
        # Qwen4 n-gram embedding (Engram): integer hash of each token's suffix n-grams.
        "hipModuleLaunchKernel->_ple_ngram_ids_kernel.kd (Synthetic Op)": "elementwise",
        "launcher_shapes::_ple_ngram_ids->_ple_ngram_ids_kernel.kd (Synthetic Op)": "elementwise",
        "sglang_profiler::qwen4_ngram_fused_qwen4_ngram_hash": "elementwise",
        # Qwen4 n-gram embedding row gather from a pinned host table.
        "hipModuleLaunchKernel->_lookup_ple_embedding_from_pinned_kernel.kd (Synthetic Op)": "IndexedCopy",
        "launcher_shapes::Qwen4ExpPLEEmbeddingMethod_lookup_from_pinned->_lookup_ple_embedding_from_pinned_kernel.kd (Synthetic Op)": "IndexedCopy",
    }
    mappings.update(_get_flash_category_only_mappings())
    return mappings
