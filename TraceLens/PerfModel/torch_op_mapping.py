###############################################################################
# Copyright (c) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Torch op-name mappings and categorization helpers."""

import re
from typing import Dict, Iterable, List, Mapping, MutableMapping
from typing import Optional, Pattern, Tuple

from . import perf_model
from .extensions import (
    get_pseudo_op_mappings,
    get_pseudo_op_category_only_mappings,
)

CATEGORY_ONLY_OP_MAPPING: Dict[str, str] = {
    # CONV ops not present in op_to_perf_model_class_map.
    "aten::miopen_convolution": "CONV_fwd",
    "aten::cudnn_convolution": "CONV_fwd",
    # SDPA backward ops without direct perf models in core TraceLens.
    "FlashAttnFuncBackward": "SDPA_bwd",
    "FusedAttnFuncBackward": "SDPA_bwd",
    "aten::_scaled_dot_product_cudnn_attention_backward": "SDPA_bwd",
    "aten::_scaled_dot_product_efficient_attention_backward": "SDPA_bwd",
    "aten::_scaled_dot_product_flash_attention_backward": "SDPA_bwd",
    # xFormers-style efficient attention (ROCm/older PyTorch backend).
    "aten::_efficient_attention_forward": "SDPA_fwd",
    "aten::_efficient_attention_backward": "SDPA_bwd",
    # SSM / Mamba category-only backward ops.
    "MambaSplitConv1dScanCombinedFnBackward": "SSM_bwd",
    "DaoAILab::_causal_conv1d_bwd_cpp": "SSM_bwd",
    # MoE communication category-only ops.
    "TokenPermuteMaskMap": "MoE_comm_fwd",
    # Observed in MoE token-routing traces; tracked separately because the name
    # itself is generic and may not always imply MoE communication.
    "_OperationFuserAutogradFunction": "MoE_comm_fwd",
    "MoEDispatchBackward": "MoE_comm_bwd",
    "MoECombineBackward": "MoE_comm_bwd",
    "TokenPermuteMaskMapBackward": "MoE_comm_bwd",
    "_OperationFuserAutogradFunctionBackward": "MoE_comm_bwd",
    # RoPE / CrossEntropy category-only backward ops.
    "FusedRoPEFuncBackward": "RoPE_bwd",
    "CrossEntropyFunctionBackward": "CrossEntropy_bwd",
    # MoE auxiliary ops.
    "aiter::moe_align_block_size": "MoE_aux",
    "_moe_C::moe_align_block_size": "MoE_aux",
    "aiter::fused_moe_->_fused_dynamic_mxfp4_quant_moe_sort_kernel (Synthetic Op)": "MoE_aux",
    "aiter::moe_sum": "MoE_aux",
    "aiter::topk_softmax": "MoE_aux",
    "aiter::topk_softmax_asm": "MoE_aux",
    "aiter::topk_sigmoid": "MoE_aux",
    "aiter::grouped_topk": "MoE_aux",
    "aiter::moe_fused_gate": "MoE_aux",
    # InferenceAttention extras (KV-cache writes).
    "_C_cache_ops::reshape_and_cache_flash": "InferenceAttention",
    "_C_cache_ops::concat_and_cache_mla": "InferenceAttention",
    # V4 Flash AITER attention ops (CSA/HCA fused attention + output projection).
    "aiter::v4_attention_with_output": "SDPA_fwd",
    # V4 Flash AITER Lightning Indexer (CSA sparse KV selection).
    "aiter::cp_gather_indexer_k_quant_cache": "SDPA_fwd",
    "aiter::indexer_score_topk": "SDPA_fwd",
    "aiter::_top_k_per_row_prefill": "SDPA_fwd",
    # V4 Flash AITER MoE (fused forward, expert routing).
    "aiter::moe_forward": "MoE_fused",
    "aiter::topk_use_mulblocks": "MoE_fused",
    # V4 Flash AITER GEMMs (FP8 block-scaled, BF16).
    "aiter::gemm_a8w8_blockscale_preshuffle_impl": "GEMM",
    "aiter::gemm_a16w16_": "GEMM",
    "aiter::gemm_a16w16": "GEMM",
    # V4 Flash AITER fused RMSNorm + quantization.
    "aiter::rmsnorm_quant": "NORM_fwd",
    "aiter::_aiter_rms_quant": "NORM_fwd",
    "aiter::rmsnorm": "NORM_fwd",
    # V4 Flash AITER quantization ops.
    "aiter::per_group_quant_hip": "elementwise",
    "aiter::dynamic_per_token_scaled_quant": "elementwise",
    # V4 Flash AITER elementwise ops (activation, RoPE).
    "aiter::silu_and_mul": "elementwise",
    "aiter::rope_rotate_activation": "elementwise",
}


OP_CATEGORY_PATTERNS: List[Tuple[Pattern, str]] = [
    # Fused Triton RMSNorm spells the op ``rms_norm``. This precedes the
    # ``^triton`` catch-all, which would otherwise keep the kernel unlabeled
    # for the RMSNorm series the projection costs.
    (re.compile(r".*rms_norm", re.IGNORECASE), "RMSNorm"),
    (re.compile(r"^triton"), "triton"),
    (re.compile(r"^record_param_comms"), "record_param_comms"),
    # gsplat 3DGS kernels; ".*" matches the symbol behind a launcher/synthetic prefix (re.match).
    (re.compile(r".*gsplat::projection_ewa_3dgs_packed_fwd"), "GaussianSplat"),
    (re.compile(r".*gsplat::intersect_(tile|offset)_kernel"), "GaussianSplat"),
    (
        re.compile(
            r".*->(fused_compress_attn|hca_compress_forward)_\w+ \(Synthetic Op\)"
        ),
        "InferenceAttention",
    ),
    # Device kernels of ops the registry keys by the launcher name. A graph
    # launch keeps only the kernel symbol, so the exact op name never matches.
    # rocBLAS skinny GEMM (vllm::rocm_unquantized_gemm dispatches wvSplitK).
    (re.compile(r".*wvSplitK"), "GEMM"),
    # Inkling short conv. The projection prices it as causal conv1d.
    (re.compile(r".*sconv"), "CONV_fwd"),
    # DaoAILab causal conv1d forward and single-token update, and the fused
    # post-conv epilogue. The projection prices these as CONV_fwd. The trace
    # key ``conv_`` labels the epilogue ``Conv``, which is not that series.
    (re.compile(r".*causal_conv1d_(?:fwd|update)", re.IGNORECASE), "CONV_fwd"),
    (re.compile(r".*post_conv", re.IGNORECASE), "CONV_fwd"),
    # aiter add_rmsnorm / rmsnorm device kernels. Checked before group_quant
    # so a norm fused with fp8 group quant stays a norm.
    (re.compile(r".*rmsnorm", re.IGNORECASE), "RMSNorm"),
    # moe_flydsl_stage1 / stage2. mfma_moe1 is the gated up GEMM (SiLU fused
    # into the kernel); mfma_moe2 is the down GEMM. Both are A4W4 MFMA.
    (re.compile(r".*mfma_moe"), "MoE_unfused"),
    # fused_dynamic_mx_quant_moe_sort_hip. The sort indexes are not in the cost.
    (re.compile(r".*fused_mx_quant_moe_sort"), "GroupQuant"),
    # Act-mul fused with fp8 group quant, and the device symbol of
    # dynamic_per_group_scaled_quant. The projection prices these as GroupQuant.
    (re.compile(r".*group_quant", re.IGNORECASE), "GroupQuant"),
    (re.compile(r".*per_group_scaled_quant", re.IGNORECASE), "GroupQuant"),
    # moe_sorting_opus_fwd. The graph launch spells the device entry, not the op.
    (re.compile(r".*(?:opus_moe_sorting|MoeSorting)"), "MoE_aux"),
]


_KERNEL_NAME_PREFIX = "void at::native"
_KERNEL_NAME_FALLBACK_RULES: Tuple[Tuple[str, str], ...] = (
    ("elementwise", "elementwise"),
    ("reduce", "reduce"),
    ("multi_tensor_apply", "multi_tensor_apply"),
)


def _kernel_name_fallback(row) -> Optional[str]:
    kernel_details = row.get("kernel_details")
    if not kernel_details:
        return None
    kernel_name = kernel_details[0].get("name", "")
    if not kernel_name.startswith(_KERNEL_NAME_PREFIX):
        return None
    for needle, category in _KERNEL_NAME_FALLBACK_RULES:
        if needle in kernel_name:
            return category
    return None


def get_perf_model_category(perf_model_class: type, bwd: bool = False) -> Optional[str]:
    """Return the category declared by a perf model class."""
    attr_name = "bwd_category" if bwd else "category"
    category = getattr(perf_model_class, attr_name, None)
    if bwd:
        return category
    if category is None:
        raise ValueError(
            f"perf_model_class {perf_model_class} must define a category attribute"
        )
    return category


def sheet_category_from_final_category(category: str) -> str:
    """Return the legacy sheet family for a final categorization label."""
    for suffix in ("_fwd", "_bwd"):
        if category.endswith(suffix):
            return category[: -len(suffix)]
    return category


def get_perf_model_sheet_category(perf_model_class: type) -> str:
    """Return the legacy sheet category for a perf model class."""
    sheet_category = getattr(perf_model_class, "sheet_category", None)
    if sheet_category is not None:
        return sheet_category
    return sheet_category_from_final_category(get_perf_model_category(perf_model_class))


def build_op_category_registry(
    op_to_perf_model_class_map: Mapping[str, type],
    category_only_ops: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Construct the flat ``op_name -> final category`` registry."""
    registry: Dict[str, str] = {}
    for op_name, perf_model_class in op_to_perf_model_class_map.items():
        registry[op_name] = get_perf_model_category(perf_model_class)

    if category_only_ops:
        registry.update(category_only_ops)

    return registry


def build_sheet_category_to_op_names(
    op_to_perf_model_class_map: Mapping[str, type],
) -> Dict[str, List[str]]:
    """Build the legacy ``category -> op names`` view used for report sheets."""
    sheet_category_to_op_names = {}  # type: Dict[str, List[str]]
    for op_name, perf_model_class in op_to_perf_model_class_map.items():
        sheet_category = get_perf_model_sheet_category(perf_model_class)
        sheet_category_to_op_names.setdefault(sheet_category, []).append(op_name)
    return sheet_category_to_op_names


def register_perf_model_categories(
    perf_model_extension: Mapping[str, type],
    registry: MutableMapping[str, str],
) -> None:
    """Register categories for extension-provided perf models."""
    for op_name, perf_model_class in perf_model_extension.items():
        registry[op_name] = get_perf_model_category(perf_model_class)


def register_op_categories(
    op_category_extension: Mapping[str, str],
    registry: MutableMapping[str, str],
) -> None:
    """Register explicit category-only op labels."""
    registry.update(op_category_extension)


def _categorize_torch_op_from_registry(
    row,
    registry: Mapping[str, str],
    patterns: Iterable[Tuple[Pattern, str]] = OP_CATEGORY_PATTERNS,
) -> str:
    """Return the category for ``row`` using explicit registry data."""
    name = row["name"]

    category = registry.get(name)
    if category is not None:
        return category

    for pattern, category in patterns:
        if pattern.match(name):
            return category

    fallback = _kernel_name_fallback(row)
    if fallback is not None:
        return fallback

    return "other"


op_to_perf_model_class_map = {
    "aten::mm": perf_model.aten_mm,
    "aten::addmm": perf_model.aten_addmm,
    "aten::_scaled_mm": perf_model.aten_scaled_mm,
    "trtllm::cublas_scaled_mm": perf_model.aten_scaled_mm,
    "bitsandbytes::int8_linear_matmul": perf_model.aten_scaled_mm,
    "aten::bmm": perf_model.aten_bmm,
    "tex_ts::te_gemm_ts": perf_model.tex_ts_te_gemm_ts,
    "aten::baddbmm": perf_model.aten_baddbmm,
    "vllm::gemm_with_dynamic_quant": perf_model.vllm_gemm_with_dynamic_quant,
    "FlashAttnFunc": perf_model.flash_attention,
    "flash_attn::_flash_attn_forward": perf_model.flash_attention,
    "flash_attn::_flash_attn_backward": perf_model.flash_attention_backward,
    "flash_attn::_flash_attn_varlen_forward": perf_model.flash_attention_varlen_forward,
    "flash_attn::_flash_attn_varlen_backward": perf_model.flash_attention_varlen_backward,
    "aten::_scaled_dot_product_cudnn_attention": perf_model.aten__scaled_dot_product_cudnn_attention,
    "aten::_scaled_dot_product_efficient_attention": perf_model.aten__scaled_dot_product_efficient_attention,
    "aten::_scaled_dot_product_flash_attention": perf_model.aten__scaled_dot_product_flash_attention,
    "aten::convolution": perf_model.aten_conv,
    "aten::convolution_backward": perf_model.aten_conv_bwd,
    "ConvBias_": perf_model.ConvBias_,
    "ConvBiasReLU_": perf_model.ConvBiasReLU_,
    "ConvBias_Backward": perf_model.ConvBias_Backward,
    "ConvBiasReLU_Backward": perf_model.ConvBiasReLU_Backward,
    "aiter::_flash_attn_forward": perf_model.aiter__flash_attn_forward,
    "aiter::_flash_attn_backward": perf_model.aiter__flash_attn_backward,
    "aiter::wrapper_fmha_v3_fwd": perf_model.aiter__fmha_v3_forward,
    "aiter::wrapper_fmha_v3_bwd": perf_model.aiter__fmha_v3_backward,
    "aiter::mha_fwd": perf_model.aiter__mha_fwd,
    "aiter::fmha_v3_fwd": perf_model.aiter__fmha_v3_fwd,
    "aiter::fmha_v3_bwd": perf_model.aiter__fmha_v3_bwd,
    "aiter::mha_bwd": perf_model.aiter__mha_bwd,
    "aiter::_fmha_v4_fwd": perf_model.aiter__fmha_v4_fwd,
    # aiter varlen FlashAttention (Wan 2.x training, sglang/vLLM inference). Issue #650 / #290.
    "aiter::fmha_v3_varlen_fwd": perf_model.aiter__fmha_v3_varlen_fwd,
    "aiter::fmha_v3_varlen_bwd": perf_model.aiter__fmha_v3_varlen_bwd,
    "aiter::wrapper_fmha_v3_varlen_fwd": perf_model.aiter__fmha_v3_varlen_forward,
    "aiter::wrapper_fmha_v3_varlen_bwd": perf_model.aiter__fmha_v3_varlen_backward,
    # aten dispatcher-level Flash-Attention forward (PyTorch SDPA flash backend). Issue #650.
    "aten::_flash_attention_forward": perf_model.aten___flash_attention_forward,
    "flash_attn_3::fwd": perf_model.flash_attn_v3_forward,
    "vllm::unified_attention_with_output": perf_model.vllm_unified_attention_with_output,
    "EvoformerAttention": perf_model.evoformer_attention,
    "LigerSiLUMulFunction": perf_model.liger_silu_mul_function,
    "primus_turbo::grouped_gemm": perf_model.primus_turbo_grouped_gemm,
    "primus_turbo::grouped_gemm_impl": perf_model.primus_turbo_grouped_gemm,
    "primus_turbo_cpp_extension::grouped_gemm": perf_model.primus_turbo_grouped_gemm,
    "primus_turbo::grouped_gemm_variable_k": perf_model.primus_turbo_grouped_gemm_variable_k,
    "primus_turbo::grouped_gemm_variable_k_impl": perf_model.primus_turbo_grouped_gemm_variable_k,
    "primus_turbo_cpp_extension::grouped_gemm_variable_k": perf_model.primus_turbo_grouped_gemm_variable_k,
    # TEv2 pseudo ops
    "_Linear_yfwd_mm": perf_model.tev2_pseudo_gemm,
    "_LinearBackward_xgrad_mm": perf_model.tev2_pseudo_gemm,
    "_LinearBackward_wgrad_mm": perf_model.tev2_pseudo_gemm,
    "_LayerNormLinear_yfwd_mm": perf_model.tev2_pseudo_gemm,
    "_LayerNormLinearBackward_xgrad_mm": perf_model.tev2_pseudo_gemm,
    "_LayerNormLinearBackward_wgrad_mm": perf_model.tev2_pseudo_gemm,
    # CK grouped GEMM (same layout as primus_turbo grouped GEMM)
    "primus_turbo_cpp_extension::ck_grouped_gemm": perf_model.primus_turbo_grouped_gemm,
    "primus_turbo_cpp_extension::ck_grouped_gemm_variable_k": perf_model.primus_turbo_grouped_gemm_variable_k,
    # MoE dispatch/combine (communication — bytes only, flops = 0)
    "MoEDispatch": perf_model.moe_dispatch,
    "MoECombine": perf_model.moe_combine,
    # Causal Conv1D (SSM / Mamba depthwise conv)
    "DaoAILab::_causal_conv1d_fwd_cpp": perf_model.causal_conv1d_fwd,
    # RoPE (elementwise rotation)
    "FusedRoPEFunc": perf_model.fused_rope_fwd,
    # CrossEntropy (fused softmax + nll loss)
    "CrossEntropyFunction": perf_model.cross_entropy_fwd,
    # Mamba SSD (fused conv1d + selective scan, issue #552)
    "MambaSplitConv1dScanCombinedFn": perf_model.mamba_ssd_fwd,
    # Primus FP8 ops (hipBLASLt GEMM + quantize, issue #626)
    "primus_turbo_cpp_extension::hipblaslt_gemm_fp8": perf_model.hipblaslt_gemm_fp8,
    "primus_turbo::hipblaslt_gemm_fp8": perf_model.hipblaslt_gemm_fp8,
    "primus_turbo_cpp_extension::quantize_fp8_tensorwise": perf_model.primus_turbo_quantize_fp8,
    "primus_turbo::quantize_fp8_tensorwise": perf_model.primus_turbo_quantize_fp8,
    # Primus MXFP4 ops (hipBLASLt FP4 GEMM + dual rowwise/colwise quantize, issue #637)
    "primus_turbo_cpp_extension::hipblaslt_gemm_fp4": perf_model.hipblaslt_gemm_fp4,
    "primus_turbo::hipblaslt_gemm_fp4": perf_model.hipblaslt_gemm_fp4,
    "primus_turbo_cpp_extension::quantize_mxfp4_dual": perf_model.primus_turbo_quantize_mxfp4_dual,
    "primus_turbo::quantize_mxfp4_dual": perf_model.primus_turbo_quantize_mxfp4_dual,
    "primus::quantize_mxfp4_dual": perf_model.primus_turbo_quantize_mxfp4_dual,
    # AITER MXFP4 native FP4 ASM GEMM (issue #644).
    # Both the public entry (aiter::gemm_a4w4) and the inner asm dispatch
    # (aiter::_gemm_a4w4_asm) are registered. The asm op is the leaf that
    # actually launches the kernel and gets the GPU time attribution; the
    # public entry is registered too so it is still classified as GEMM in
    # any report that iterates op names directly.
    "aiter::gemm_a4w4": perf_model.aiter_gemm_a4w4,
    "aiter::_gemm_a4w4_asm": perf_model.aiter_gemm_a4w4,
}

# Add pseudo-op extension mappings
op_to_perf_model_class_map.update(get_pseudo_op_mappings())

# Add pseudo-op category-only mappings (no perf model, just a category label).
CATEGORY_ONLY_OP_MAPPING.update(get_pseudo_op_category_only_mappings())

unary_elemwise_ops = [
    "aten::copy",
    "aten::copy_",
    "aten::clamp_min",
    "aten::clamp_min_",
    "aten::clamp_max",
    "aten::clamp_max_",
    "aten::sigmoid",
    "aten::silu",
    "aten::neg",
    "aten::abs",
    "aten::exp",
    "aten::exp_",
    "aten::log",
    "aten::tanh",
    "aten::tanh_",
    "aten::rsqrt",
    "aten::rsqrt_",
    "aten::sqrt",
    "aten::sqrt_",
    "aten::reciprocal",
    "aten::reciprocal_",
]

binary_elemwise_ops = [
    "aten::div",
    "aten::div_",
    "aten::mul",
    "aten::mul_",
    "aten::add",
    "aten::add_",
    "aten::sub",
    "aten::sub_",
    "aten::sigmoid_backward",
    "aten::threshold_backward",
]

# aten::batch_norm_backward and similar ops do not appear in traces
# add all variants here for coverage
# for fwd path, only aten:: ops validated as they are used
# for bwd path, we see native_ miopen_ and cudnn_ ops, we do not see plain version
# note that the variants have different inputs! This is handled in the perf model classes
norm_ops = {
    "aten::batch_norm": perf_model.BatchNorm,
    "aten::native_batch_norm": perf_model.BatchNorm,
    "aten::miopen_batch_norm": perf_model.BatchNorm,
    "aten::cudnn_batch_norm": perf_model.BatchNorm,
    "aten::layer_norm": perf_model.LayerNorm,
    "aten::native_layer_norm": perf_model.LayerNorm,
    "aten::miopen_layer_norm": perf_model.LayerNorm,
    "aten::cudnn_layer_norm": perf_model.LayerNorm,
    "aten::group_norm": perf_model.GroupNorm,
    "aten::native_group_norm": perf_model.GroupNorm,
    "aten::miopen_group_norm": perf_model.GroupNorm,
    "aten::cudnn_group_norm": perf_model.GroupNorm,
    "aten::instance_norm": perf_model.InstanceNorm,
    "aten::native_instance_norm": perf_model.InstanceNorm,
    "aten::miopen_instance_norm": perf_model.InstanceNorm,
    "aten::cudnn_instance_norm": perf_model.InstanceNorm,
    "aten::_fused_rms_norm": perf_model.RMSNorm,
    "aten::batch_norm_backward": perf_model.BatchNormBwd,
    "aten::native_batch_norm_backward": perf_model.BatchNormBwd,
    "aten::miopen_batch_norm_backward": perf_model.BatchNormBwd,
    "aten::cudnn_batch_norm_backward": perf_model.BatchNormBwd,
    "aten::layer_norm_backward": perf_model.LayerNormBwd,
    "aten::native_layer_norm_backward": perf_model.LayerNormBwd,
    "aten::miopen_layer_norm_backward": perf_model.LayerNormBwd,
    "aten::cudnn_layer_norm_backward": perf_model.LayerNormBwd,
    "aten::group_norm_backward": perf_model.GroupNormBwd,
    "aten::native_group_norm_backward": perf_model.GroupNormBwd,
    "aten::miopen_group_norm_backward": perf_model.GroupNormBwd,
    "aten::cudnn_group_norm_backward": perf_model.GroupNormBwd,
    "aten::instance_norm_backward": perf_model.InstanceNormBwd,
    "aten::native_instance_norm_backward": perf_model.InstanceNormBwd,
    "aten::miopen_instance_norm_backward": perf_model.InstanceNormBwd,
    "aten::cudnn_instance_norm_backward": perf_model.InstanceNormBwd,
    "aten::rms_norm_backward": perf_model.RMSNormBwd,
    "aten::native_rms_norm_backward": perf_model.RMSNormBwd,
    "aten::miopen_rms_norm_backward": perf_model.RMSNormBwd,
    "aten::cudnn_rms_norm_backward": perf_model.RMSNormBwd,
    "aten::_fused_rms_norm_backward": perf_model.RMSNormBwd,
    # Primus fused LN+modulate for MM-DiT (issue #627)
    "primus::fused_ln_modulate": perf_model.FusedLnModulate,
    "primus::fused_ln_modulate_backward": perf_model.FusedLnModulateBackward,
}


# Single-GPU reduce operations (sum, mean, max, min, norm over dimensions)
reduce_ops = [
    "aten::sum",
    "aten::mean",
    "aten::max",
    "aten::min",
    "aten::norm",
    "aten::linalg_norm",
    "aten::std",
    "aten::var",
    "aten::logsumexp",
    "aten::cumsum",
    "aten::cumprod",
    "aten::amin",
    "aten::amax",
]

replication_pad_ops = [
    "aten::replication_pad1d",
    "aten::replication_pad2d",
    "aten::replication_pad3d",
]

upsample_ops = [
    "aten::upsample_nearest1d",
    "aten::upsample_nearest2d",
    "aten::upsample_nearest3d",
]

# Bilinear upsampling (F.interpolate mode='bilinear'); same trace layout /
# bandwidth roofline as nearest, higher per-output arithmetic (4-tap blend).
bilinear_upsample_ops = [
    "aten::upsample_bilinear2d",
]

for op in unary_elemwise_ops:
    op_to_perf_model_class_map[op] = perf_model.aten_unary_elementwise
for op in ("aten::pow", "aten::pow_"):
    op_to_perf_model_class_map[op] = perf_model.aten_pow
for op in ("aten::gelu", "aten::gelu_"):
    op_to_perf_model_class_map[op] = perf_model.aten_gelu
for op in ("aten::to", "aten::_to_copy"):
    op_to_perf_model_class_map[op] = perf_model.aten_to
for op in ("aten::pad",):
    op_to_perf_model_class_map[op] = perf_model.aten_pad
for op in binary_elemwise_ops:
    op_to_perf_model_class_map[op] = perf_model.aten_binary_elementwise
for op in ("aten::eq", "aten::ne", "aten::lt", "aten::gt"):
    op_to_perf_model_class_map[op] = perf_model.aten_comparison
for op_name, op_class in norm_ops.items():
    op_to_perf_model_class_map[op_name] = op_class
for op in reduce_ops:
    op_to_perf_model_class_map[op] = perf_model.aten_reduce
for op in replication_pad_ops:
    op_to_perf_model_class_map[op] = perf_model.aten_replication_pad
for op in upsample_ops:
    op_to_perf_model_class_map[op] = perf_model.aten_upsample_nearest
for op in bilinear_upsample_ops:
    op_to_perf_model_class_map[op] = perf_model.aten_upsample_bilinear

# Embedding lookup is a gather: zero FLOPs, bytes for the gathered rows
# (read and write) plus the index vector. Bag offsets are extra index reads.
# Backward scatter-adds also re-read the updated row.
data_movement_ops = {
    "aten::embedding": perf_model.aten_embedding,
    "aten::embedding_backward": perf_model.aten_embedding_dense_backward,
    "aten::embedding_dense_backward": perf_model.aten_embedding_dense_backward,
    "aten::embedding_bag": perf_model.aten_embedding_bag,
    "aten::_embedding_bag": perf_model.aten_embedding_bag,
    "aten::_embedding_bag_forward_only": perf_model.aten_embedding_bag,
    "aten::_embedding_bag_dense_backward": perf_model.aten_embedding_bag_dense_backward,
    "aten::index_select": perf_model.aten_index_select,
    "aten::index_select_backward": perf_model.aten_index_select_backward,
    "aten::gather": perf_model.aten_gather,
    # tensor[indices], and the write side of the same indexing.
    "aten::index": perf_model.aten_index,
    "aten::index_put": perf_model.aten_index_put,
    "aten::index_put_": perf_model.aten_index_put,
    "aten::_index_put_impl_": perf_model.aten_index_put,
}
for op_name, op_class in data_movement_ops.items():
    op_to_perf_model_class_map[op_name] = op_class

# ---------------------------------------------------------------------------
# Pattern-based matchers for perf models with generated kernel names.
# Each matcher is a callable: name -> perf_model_class | None.
# ---------------------------------------------------------------------------
_perf_model_matchers: list = []


def register_perf_model_matcher(matcher):
    _perf_model_matchers.append(matcher)


def resolve_perf_model_class(name):
    cls = op_to_perf_model_class_map.get(name)
    if cls is not None:
        return cls
    for matcher in _perf_model_matchers:
        cls = matcher(name)
        if cls is not None:
            return cls
    return None


def _match_triton_compiled(name):
    if name.startswith(("triton_poi_", "triton_red_", "triton_per_")):
        from TraceLens.PerfModel.triton_compiled_perf_model import (
            TritonCompiledPerfModel,
        )

        return TritonCompiledPerfModel
    if name.startswith("triton_tem_"):
        from TraceLens.PerfModel.triton_compiled_perf_model import (
            TritonTemplateGemmPerfModel,
        )

        return TritonTemplateGemmPerfModel
    return None


register_perf_model_matcher(_match_triton_compiled)


def _match_gsplat(name):
    """Resolve gsplat 3DGS kernels by substring, for op names that embed
    template/kernel signatures (e.g. the projection ``(Synthetic Op)`` child) and
    can't be keyed exactly. Also covers suffixed variants of the
    _RasterizeToPixels / _SphericalHarmonics autograd ops."""
    from TraceLens.PerfModel.extensions import gsplat_perf_model_extensions as _g

    if "gsplat::projection_ewa_3dgs_packed_fwd" in name:
        return _g.gsplat_projection_ewa_packed
    if name.startswith("_RasterizeToPixels"):
        return _g.gsplat_rasterize_to_pixels
    if name.startswith("_SphericalHarmonics"):
        return _g.gsplat_spherical_harmonics
    return None


register_perf_model_matcher(_match_gsplat)

OP_CATEGORY_REGISTRY = build_op_category_registry(
    op_to_perf_model_class_map,
    category_only_ops=CATEGORY_ONLY_OP_MAPPING,
)


def categorize_torch_op(row):
    """
    Categorizes a row based on the 'name' and 'kernel_details' fields.

    Args:
        row (dict): A dictionary with at minimum a 'name' key. May also contain
            a 'kernel_details' key — a list of dicts each having a 'name' field
            that holds the underlying GPU kernel name.

    Returns:
        str: One of 'GEMM', 'CONV_fwd', 'CONV_bwd', 'NORM_fwd', 'NORM_bwd',
             'SDPA_fwd', 'SDPA_bwd', 'GroupedGEMM_fwd', 'GroupedGEMM_bwd',
             'MoE_fused', 'MoE_unfused',
             'SSM_fwd', 'SSM_bwd', 'MoE_comm_fwd', 'MoE_comm_bwd',
             'RoPE_fwd', 'RoPE_bwd', 'CrossEntropy_fwd', 'CrossEntropy_bwd',
             'elementwise', 'triton', 'reduce', 'multi_tensor_apply',
             'record_param_comms', or 'other'.

        Note: Backward variants and auxiliary ops (TokenPermuteMaskMap, etc.)
        are categorization-only (timing without GFLOPS or TB/s).
    """
    return _categorize_torch_op_from_registry(
        row,
        OP_CATEGORY_REGISTRY,
    )
