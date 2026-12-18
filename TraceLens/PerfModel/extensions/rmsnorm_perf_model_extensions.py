###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Performance models for RMSNorm pseudo-op extensions.
"""

from TraceLens.PerfModel.kernel_name_parser import grouped_rmsnorm_group_size
from TraceLens.PerfModel.perf_model import RMSNorm as CoreRMSNorm
from TraceLens.PerfModel.utils import name2bpe


class RMSNorm(CoreRMSNorm):
    """Extension-side RMSNorm family reported separately from generic normalization."""

    category = "RMSNorm"
    bwd_category = None
    sheet_category = "RMSNorm"


class aiter_rms_norm(RMSNorm):
    """
    Performance model for aiter::rms_norm.

    Signature: rms_norm(x, weight, variance_epsilon) -> x_normed
        x                — shape [..., hidden_dim], dtype BFloat16
        weight           — shape [hidden_dim],      dtype BFloat16 (affine scale)
        variance_epsilon — float scalar

    Expected Input Dims from trace:
        [x_shape, weight_shape, eps_scalar, ...]
        e.g. [(4, 512), (512,), (), ()]

    Expected Input type from trace:
        [dtype_x, dtype_weight, 'Scalar', ...]

    flops/bytes are inherited from RMSNorm (affine=True, training=False).
    """

    def __init__(self, event, arch=None):
        # Normalization.__init__ calls self.get_param_details and sets all attrs
        super().__init__(event, arch)

    @staticmethod
    def get_param_details(event):
        op_shape = tuple(event["args"]["Input Dims"][0])
        dtype_in = event["args"]["Input type"][0]
        stride_input = tuple(event["args"]["Input Strides"][0])
        num_channels = event["args"]["Input Dims"][1][0]  # weight.shape[0] = hidden_dim
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, None),  # output same dtype as input
            "stride_input": stride_input,
            "stride_output": None,
            "num_channels": num_channels,
            "has_bias": False,
            "is_affine": True,  # weight is always provided
            "is_training": False,
        }


class aiter_rmsnorm(RMSNorm):
    """
    Performance model for aiter::rmsnorm.

    Same roofline as aiter_rms_norm and RMSNorm, but a different bound op and profiler layout:
    explicit out tensor first (see aiter_rms_norm for aiter::rms_norm).

    RMSNorm with separate output tensor.

    Signature: rmsnorm(out, input, weight, epsilon)
        out      — shape [M, N], dtype BFloat16
        input    — shape [M, N], dtype BFloat16
        weight   — shape [N],    dtype BFloat16 (affine scale)
        epsilon  — float scalar

    Expected Input Dims from trace:
        [out_shape, input_shape, weight_shape, eps_scalar]
        e.g. [(4, 7168), (4, 7168), (7168,), ()]

    Expected Input type from trace:
        [dtype_out, dtype_input, dtype_weight, 'Scalar']

    flops/bytes are inherited from RMSNorm (affine=True, training=False).

    get_param_details uses input at index [1] and weight length at [2][0].
    """

    @staticmethod
    def get_param_details(event):
        op_shape = tuple(event["args"]["Input Dims"][1])  # input: [M, N]
        dtype_in = event["args"]["Input type"][1]
        stride_input = tuple(event["args"]["Input Strides"][1])
        num_channels = event["args"]["Input Dims"][2][0]  # weight.shape[0] = N
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, None),
            "stride_input": stride_input,
            "stride_output": None,
            "num_channels": num_channels,
            "has_bias": False,
            "is_affine": True,
            "is_training": False,
        }


class aiter_fused_qk_rmsnorm(RMSNorm):
    """
    Performance model for aiter::_fused_qk_rmsnorm_kernel.

    Fused Q+K affine RMSNorm (aiter / sglang). flops/bytes = RMSNorm(Q) + RMSNorm(K).

    Signature: _fused_qk_rmsnorm_kernel(q, q_w, q_eps, k, k_w, k_eps, q_out, k_out)
        q / q_out     — shape [M, N_q], dtype BFloat16
        q_w           — shape [N_q],    dtype BFloat16 (affine scale)
        q_eps         — float scalar
        k / k_out     — shape [M, N_k], dtype BFloat16
        k_w           — shape [N_k],    dtype BFloat16 (affine scale)
        k_eps         — float scalar

    Expected Input Dims from trace:
        [q_shape, q_w_shape, q_eps, k_shape, k_w_shape, k_eps, q_out_shape, k_out_shape]
        e.g. [(12, 2048), (2048,), (), (12, 512), (512,), (), (12, 2048), (12, 512)]

    Expected Input type from trace:
        [dtype_q, dtype_q_w, dtype_q_eps, dtype_k, dtype_k_w, dtype_k_eps, dtype_q_out, dtype_k_out]

    get_param_details uses Q at [0]/[1]; K shape/channels from [3]/[4] in __init__.
    """

    def __init__(self, event, arch=None):
        super().__init__(event, arch)
        dims = event["args"]["Input Dims"]
        self.k_shape = tuple(dims[3])
        self.k_num_channels = int(dims[4][0])
        self.k_num_elems = 1
        for d in self.k_shape:
            self.k_num_elems *= int(d)

    @staticmethod
    def get_param_details(event):
        op_shape = tuple(event["args"]["Input Dims"][0])  # q: [M, N_q]
        dtype_in = event["args"]["Input type"][0]
        stride_input = tuple(event["args"]["Input Strides"][0])
        num_channels = event["args"]["Input Dims"][1][0]  # q_weight.shape[0]
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, None),
            "stride_input": stride_input,
            "stride_output": None,
            "num_channels": num_channels,
            "has_bias": False,
            "is_affine": True,
            "is_training": False,
        }

    def flops(self):
        return super().flops() + self.flops_func(
            self.k_num_elems, self.k_num_channels, self.is_affine
        )

    def bytes(self):
        bytes_q = super().bytes()
        bytes_k = (
            self.k_num_elems * self.bpe_in
            + self.k_num_elems * self.bpe_out
            + (self.k_num_channels * self.bpe_in if self.is_affine else 0)
        )
        return bytes_q + bytes_k


class aiter_rmsnorm2d_fwd_with_dynamicquant_ck(RMSNorm):
    """
    Performance model for aiter::rmsnorm2d_fwd_with_dynamicquant_ck.

    Fused RMSNorm + per-token FP8 dynamic quantization (CK backend).
    Signature: rmsnorm2d_fwd_with_dynamicquant_ck(out, input, yscale, weight, epsilon, use_model_sensitive_rmsnorm)
        out      — shape [M, N], dtype FP8  (quantized RMSNorm output)
        input    — shape [M, N], dtype BFloat16
        yscale   — shape [M, 1], dtype FP32 (per-token dynamic scale)
        weight   — shape [N],    dtype BFloat16 (affine scale)
        epsilon  — float scalar
        use_model_sensitive_rmsnorm — int scalar

    Expected Input Dims from trace:
        [out_shape, input_shape, yscale_shape, weight_shape, eps_scalar, flag_scalar]
        e.g. [(4, 7168), (4, 7168), (4, 1), (7168,), (), ()]

    FLOPs: RMSNorm (inherited) + per-token quant (2 * num_elems: max-abs + scale).
    Bytes: read input+weight, write out (FP8) + yscale (FP32).
    """

    @staticmethod
    def get_param_details(event):
        op_shape = tuple(event["args"]["Input Dims"][1])  # input: [M, N]
        dtype_in = event["args"]["Input type"][1]  # BFloat16
        stride_input = tuple(event["args"]["Input Strides"][1])
        num_channels = event["args"]["Input Dims"][3][0]  # weight.shape[0] = N
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, None),
            "stride_input": stride_input,
            "stride_output": None,
            "num_channels": num_channels,
            "has_bias": False,
            "is_affine": True,
            "is_training": False,
        }

    def flops(self):
        # RMSNorm + per-token quant: max-abs per row + scale each element
        return super().flops() + 2 * self.num_elems

    def bytes(self):
        M = self.num_elems // self.num_channels
        N = self.num_channels
        bytes_read_x = self.num_elems * self.bpe_in  # BF16 input
        bytes_read_weight = N * self.bpe_in  # BF16 weight
        bytes_write_quant = self.num_elems * 1  # FP8 = 1 byte/elem
        bytes_write_scales = M * 1 * 4  # FP32 per-token scales [M, 1]
        return bytes_read_x + bytes_read_weight + bytes_write_quant + bytes_write_scales


class aiter_rmsnorm_quant(RMSNorm):
    """
    Performance model for aiter::rmsnorm_quant.

    Reference implementation:
        aiter/aiter/ops/rmsnorm.py

    Fused RMSNorm + per-group dynamic FP8 quantization (no residual add).
    Signature: rmsnorm_quant(out, input, scale, weight, epsilon, group_size,
        shuffle_scale, gemma_norm)
        out         — shape [M, N], dtype FP8   (quantized RMSNorm output)
        input       — shape [M, N], dtype BFloat16
        scale       — shape [M, N // group_size], dtype FP32 (per-group scale)
        weight      — shape [N],    dtype BFloat16 (affine scale)
        epsilon     — float scalar
        group_size  — int scalar (elements per quant group along N)
        shuffle_scale — bool scalar


    FLOPs: RMSNorm (inherited) + per-group quant (2 * num_elems: max-abs + scale).
    Bytes: read input (BF16) + weight (BF16), write out (FP8) + per-group FP32 scales.
    """

    def __init__(self, event, arch=None):
        super().__init__(event, arch)
        try:
            self.group_size = int(event["args"]["Concrete Inputs"][5])
        except (KeyError, IndexError, ValueError, TypeError):
            self.group_size = 0

    @staticmethod
    def get_param_details(event):
        op_shape = tuple(event["args"]["Input Dims"][1])  # input: [M, N]
        dtype_in = event["args"]["Input type"][1]  # BFloat16
        stride_input = tuple(event["args"]["Input Strides"][1])
        num_channels = event["args"]["Input Dims"][3][0]  # weight.shape[0] = N
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, None),  # output is FP8, handled in bytes()
            "stride_input": stride_input,
            "stride_output": None,
            "num_channels": num_channels,
            "has_bias": False,
            "is_affine": True,
            "is_training": False,
        }

    def flops(self):
        # RMSNorm flops + quantization: max-abs per group + scale each element
        return super().flops() + 2 * self.num_elems

    def bytes(self):
        M = self.num_elems // self.num_channels
        N = self.num_channels
        gs = self.group_size if self.group_size and self.group_size > 0 else N
        num_groups = (N + gs - 1) // gs
        bytes_read_x = self.num_elems * self.bpe_in  # BF16 input
        bytes_read_weight = N * self.bpe_in  # BF16 weight
        bytes_write_quant = self.num_elems * 1  # FP8 = 1 byte/elem
        bytes_write_scales = M * num_groups * 4  # FP32 per-group scales
        return bytes_read_x + bytes_read_weight + bytes_write_quant + bytes_write_scales


class fused_rms_mxfp4_quant(RMSNorm):
    """
    Performance model for aiter.ops.triton.quant.fused_mxfp4_quant.fused_rms_mxfp4_quant
    (surfaced in traces as sglang_profiler::fused_mxfp4_quant_fused_rms_mxfp4_quant).

    Fused (optional residual-add) + RMSNorm on x1, optional separate RMSNorm on x2,
    then MXFP4 quantization on the normalized x1 only.

    Reference implementation:
        aiter/aiter/ops/triton/quant/fused_mxfp4_quant.py:22

    Signature:
        fused_rms_mxfp4_quant(
            x1: Tensor,                       # (M, N1), bf16/fp16
            x1_weight: Tensor,                # (N1,),   bf16/fp16
            x1_epsilon: float,
            x2: Optional[Tensor] = None,      # (M, N2), bf16/fp16
            x2_weight: Optional[Tensor] = None,
            x2_epsilon: float = 0.0,
            res1: Optional[Tensor] = None,    # (M, N1), bf16/fp16
            shuffle: bool = False,
            scale_shuffle_padding: bool = False,
            output_unquantized_inp1: bool = False,
        )
        ->  (out1_fp4, out1_bs),              # (M, N1 // 2) uint8, (M, ceil(N1/32)) uint8
            out1_unquant,                     # (M, N1) bf16/fp16 (optional)
            out2,                             # (M, N2) bf16/fp16 (optional, normalized)
            out_res1                          # (M, N1) bf16/fp16 (optional, x1 + res1)

    The trace only carries shape and dtype info. We detect optional x2 / res1
    presence from the Input Dims list length and rank.

    Roofline -- FLOPs:
        RMSNorm on x1 (inherited)
        + optional residual-add (M * N1)
        + optional RMSNorm on x2 (M * N2 * RMSNorm-cost-per-elem; counted same way)
        + MXFP4 quant of x1 output (~2 * M * N1: max-abs per 32-elem block + scale)

    Roofline -- Bytes:
        read  x1, x1_weight, [res1, x2, x2_weight]
        write out1_fp4 (0.5 B/elem), out1_bs (1/32 B/elem),
              [out_res1, out2] when present

    Compute precision: BF16/FP16 (from x1 dtype). The 4-bit output is materialised
    via quant; bandwidth uses 0.5 B/elem for the FP4 packed tensor.
    """

    def __init__(self, event, arch=None):
        super().__init__(event, arch)
        input_dims = event["args"]["Input Dims"]

        self.has_res1 = False
        self.has_x2 = False
        self.n2 = 0
        # The trace layout follows the positional signature; presence is detected
        # by inspecting tensor ranks (rank-2 -> tensor present; () -> scalar/None).
        # x1 at [0], x1_weight at [1], x1_epsilon scalar at [2], x2 at [3], ...
        if len(input_dims) > 3 and len(input_dims[3]) == 2:
            self.has_x2 = True
            self.n2 = input_dims[3][1]
        if len(input_dims) > 6 and len(input_dims[6]) == 2:
            self.has_res1 = True

    @staticmethod
    def get_param_details(event):
        op_shape = tuple(event["args"]["Input Dims"][0])  # x1: (M, N1)
        dtype_in = event["args"]["Input type"][0]
        stride_input = tuple(event["args"]["Input Strides"][0])
        num_channels = event["args"]["Input Dims"][1][0]  # x1_weight.shape[0] = N1
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, None),
            "stride_input": stride_input,
            "stride_output": None,
            "num_channels": num_channels,
            "has_bias": False,
            "is_affine": True,
            "is_training": False,
        }

    def flops(self):
        M = self.num_elems // self.num_channels
        N1 = self.num_channels
        flops = super().flops()
        if self.has_res1:
            flops += M * N1
        if self.has_x2:
            # Approximate x2 RMSNorm cost: same per-elem flop intensity as x1.
            x2_elems = M * self.n2
            flops += int(super().flops() * x2_elems / max(self.num_elems, 1))
        # MXFP4 quant: max-abs per 32-elem block + per-elem scale
        flops += 2 * self.num_elems
        return flops

    def bytes(self):
        M = self.num_elems // self.num_channels
        N1 = self.num_channels
        bytes_read_x1 = self.num_elems * self.bpe_in
        bytes_read_w1 = N1 * self.bpe_in
        bytes_write_fp4 = self.num_elems * 0.5
        bytes_write_scales = (self.num_elems // 32) * 1

        total = bytes_read_x1 + bytes_read_w1 + bytes_write_fp4 + bytes_write_scales
        if self.has_res1:
            total += self.num_elems * self.bpe_in  # read residual
            total += self.num_elems * self.bpe_in  # write updated residual
        if self.has_x2:
            x2_elems = M * self.n2
            total += x2_elems * self.bpe_in  # read x2
            total += self.n2 * self.bpe_in  # read x2_weight
            total += x2_elems * self.bpe_in  # write out2
        return total


class vllm_rocm_aiter_rmsnorm_fp8_group_quant(RMSNorm):
    """
    Performance model for vllm::rocm_aiter_rmsnorm_fp8_group_quant.

    Fused RMSNorm + FP8 per-group quantization.
    Signature: (x_quant, x_quant_scales) = rmsnorm_fp8_group_quant(x, weight, eps, group_size)
        x              — shape [M, N],              dtype BFloat16
        weight         — shape [N],                 dtype BFloat16 (affine scale)
        eps            — float scalar
        group_size     — int scalar (elements per quant group along N)
        x_quant        — shape [M, N],              dtype FP8  (1 byte/elem)
        x_quant_scales — shape [M, N // group_size], dtype FP32 (4 bytes/elem)

    Expected Input Dims from trace:
        [x_shape, weight_shape, eps_scalar, group_size_scalar]
        e.g. [(4, 1536), (1536,), (), ()]

    Concrete Inputs[3] = group_size (e.g. '128')
    """

    def __init__(self, event, arch=None):
        # Normalization.__init__ sets num_elems, num_channels, bpe_in, etc.
        super().__init__(event, arch)
        self.group_size = int(event["args"]["Concrete Inputs"][3])

    @staticmethod
    def get_param_details(event):
        op_shape = tuple(event["args"]["Input Dims"][0])
        dtype_in = event["args"]["Input type"][0]
        stride_input = tuple(event["args"]["Input Strides"][0])
        num_channels = event["args"]["Input Dims"][1][0]  # weight.shape[0] = N
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, None),  # output is FP8, handled in bytes()
            "stride_input": stride_input,
            "stride_output": None,
            "num_channels": num_channels,
            "has_bias": False,
            "is_affine": True,
            "is_training": False,
        }

    def flops(self):
        # RMSNorm flops + quantization: max-abs per group + scale each element
        return super().flops() + 2 * self.num_elems

    def bytes(self):
        M = self.num_elems // self.num_channels
        N = self.num_channels
        num_groups = (N + self.group_size - 1) // self.group_size
        bytes_read_x = self.num_elems * self.bpe_in  # BF16 input
        bytes_read_weight = N * self.bpe_in  # BF16 weight
        bytes_write_quant = self.num_elems * 1  # FP8 = 1 byte/elem
        bytes_write_scales = M * num_groups * 4  # FP32 scales
        return bytes_read_x + bytes_read_weight + bytes_write_quant + bytes_write_scales


class aiter_rmsnorm2d_fwd_with_add_ck(RMSNorm):
    """
    Performance model for aiter::rmsnorm2d_fwd_with_add_ck.

    Fused residual-add + RMSNorm (CK backend).
    Signature: rmsnorm2d_fwd_with_add_ck(out, input, residual_in, residual_out, weight, epsilon, use_model_sensitive_rmsnorm)
        out                        — shape [M, N], dtype BFloat16 (RMSNorm output)
        input                      — shape [M, N], dtype BFloat16
        residual_in                — shape [M, N], dtype BFloat16
        residual_out               — shape [M, N], dtype BFloat16 (input + residual_in)
        weight                     — shape [N],    dtype BFloat16 (affine scale)
        epsilon                    — float scalar
        use_model_sensitive_rmsnorm — int scalar

    Expected Input Dims from trace:
        [out_shape, input_shape, residual_in_shape, residual_out_shape, weight_shape, eps_scalar, flag_scalar]
        e.g. [(4, 7168), (4, 7168), (4, 7168), (4, 7168), (7168,), (), ()]

    FLOPs: residual-add (num_elems) + RMSNorm (inherited from RMSNorm.flops()).
    Bytes: memory traffic per GPU (read input+residual_in+weight, write out+residual_out).
    """

    @staticmethod
    def get_param_details(event):
        op_shape = tuple(event["args"]["Input Dims"][1])  # input: [M, N]
        dtype_in = event["args"]["Input type"][1]  # BFloat16
        stride_input = tuple(event["args"]["Input Strides"][1])
        num_channels = event["args"]["Input Dims"][4][0]  # weight.shape[0] = N
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, None),
            "stride_input": stride_input,
            "stride_output": None,
            "num_channels": num_channels,
            "has_bias": False,
            "is_affine": True,
            "is_training": False,
        }

    def flops(self):
        # residual add: num_elems (input + residual_in -> residual_out)
        return self.num_elems + super().flops()

    def bytes(self):
        N = self.num_channels
        bytes_read = (
            2 * self.num_elems * self.bpe_in + N * self.bpe_in
        )  # input, residual_in, weight
        bytes_write = 2 * self.num_elems * self.bpe_in  # out, residual_out
        return bytes_read + bytes_write


class aiter_add_rmsnorm(aiter_rmsnorm2d_fwd_with_add_ck):
    """
    Performance model for aiter::add_rmsnorm.

    Fused residual-add + RMSNorm (HIP add_rmsnorm).

    Signature: add_rmsnorm(out, input, residual_in, residual_out, weight, epsilon)
        out           — shape [M, N], dtype BFloat16 (RMSNorm output)
        input         — shape [M, N], dtype BFloat16
        residual_in   — shape [M, N], dtype BFloat16
        residual_out  — shape [M, N], dtype BFloat16 (input + residual_in)
        weight        — shape [N],    dtype BFloat16 (affine scale)
        epsilon       — float scalar

    Expected Input Dims from trace:
        [out_shape, input_shape, residual_in_shape, residual_out_shape, weight_shape, eps_scalar]
        e.g. [(4, 7168), (4, 7168), (4, 7168), (4, 7168), (7168,), ()]

    FLOPs: residual-add (num_elems) + RMSNorm (inherited from RMSNorm.flops()).
    Bytes: memory traffic per GPU (read input+residual_in+weight, write out+residual_out).

    get_param_details, flops, and bytes are inherited from aiter_rmsnorm2d_fwd_with_add_ck.
    """

    pass


class vllm_rocm_aiter_rmsnorm_with_add_fp8_group_quant(RMSNorm):
    """
    Performance model for vllm::rocm_aiter_rmsnorm_with_add_fp8_group_quant.

    Fused residual-add + RMSNorm + FP8 per-group quantization.
    Signature: (x_quant, res, x_quant_scales) = op(x, residual, weight, eps, group_size)
        x              — shape [M, N],               dtype BFloat16
        residual       — shape [M, N],               dtype BFloat16
        weight         — shape [N],                  dtype BFloat16 (affine scale)
        eps            — float scalar
        group_size     — int scalar
        x_quant        — shape [M, N],               dtype FP8  (1 byte/elem)
        res            — shape [M, N],               dtype BFloat16 (x + residual)
        x_quant_scales — shape [M, N // group_size], dtype FP32 (4 bytes/elem)

    Expected Input Dims from trace:
        [x_shape, residual_shape, weight_shape, eps_scalar, group_size_scalar]
        e.g. [(4, 7168), (4, 7168), (7168,), (), ()]

    Concrete Inputs[4] = group_size (e.g. '128')
    """

    def __init__(self, event, arch=None):
        super().__init__(event, arch)
        self.group_size = int(event["args"]["Concrete Inputs"][4])

    @staticmethod
    def get_param_details(event):
        op_shape = tuple(event["args"]["Input Dims"][0])
        dtype_in = event["args"]["Input type"][0]
        stride_input = tuple(event["args"]["Input Strides"][0])
        num_channels = event["args"]["Input Dims"][2][0]  # weight.shape[0] = N
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, None),  # output is FP8, handled in bytes()
            "stride_input": stride_input,
            "stride_output": None,
            "num_channels": num_channels,
            "has_bias": False,
            "is_affine": True,
            "is_training": False,
        }

    def flops(self):
        # residual add: num_elems
        # RMSNorm: super().flops()
        # FP8 quantization: 2 * num_elems (max-abs per group + scale each elem)
        return super().flops() + 3 * self.num_elems

    def bytes(self):
        M = self.num_elems // self.num_channels
        N = self.num_channels
        num_groups = (N + self.group_size - 1) // self.group_size
        bytes_read_x = self.num_elems * self.bpe_in  # BF16 input x
        bytes_read_residual = self.num_elems * self.bpe_in  # BF16 residual (read)
        bytes_read_weight = N * self.bpe_in  # BF16 weight
        bytes_write_quant = self.num_elems * 1  # FP8 = 1 byte/elem
        bytes_write_res = self.num_elems * self.bpe_in  # BF16 updated residual
        bytes_write_scales = M * num_groups * 4  # FP32 scales
        return (
            bytes_read_x
            + bytes_read_residual
            + bytes_read_weight
            + bytes_write_quant
            + bytes_write_res
            + bytes_write_scales
        )


class vllm_rocm_aiter_triton_add_rmsnorm_pad(RMSNorm):
    """
    Performance model for vllm::rocm_aiter_triton_add_rmsnorm_pad.

    Fused residual-add + RMSNorm + zero-pad on hidden dim. The compiler fusion
    pass replaces separate add + RMSNorm + pad nodes with this single Triton kernel.
    Padding aligns hidden_dim to a multiple of x_pad_to_multiple for downstream
    AITER MoE GEMMs.

    Signature: rocm_aiter_triton_add_rmsnorm_pad(x, weight, variance_epsilon,
               residual, x_pad_to_multiple) -> (out, residual_out)
        x                  — shape [M, N],     dtype BFloat16
        weight             — shape [N],        dtype BFloat16  (affine RMSNorm scale)
        variance_epsilon   — float scalar      (e.g. 1e-5)
        residual           — shape [M, N],     dtype BFloat16
        x_pad_to_multiple  — int scalar        (e.g. 256)
        out                — shape [M, N_out], dtype BFloat16  (N_out = ceil(N / pad) * pad)
        residual_out       — shape [M, N],     dtype BFloat16  (x + residual, pre-norm)

    Expected Input Dims from trace:
        [x_shape, weight_shape, eps_scalar, residual_shape, pad_scalar]
        e.g. [(64, 2880), (2880,), (), (64, 2880), ()]

    Expected Input type from trace:
        ['c10::BFloat16', 'c10::BFloat16', 'Scalar', 'c10::BFloat16', 'Scalar']

    Concrete Inputs[2] = variance_epsilon (e.g. '1e-05')
    Concrete Inputs[4] = x_pad_to_multiple (e.g. '256')

    Roofline -- FLOPs:
        residual_add + rmsnorm (inherited from RMSNorm.flops() + num_elems for add).

    Roofline -- bytes moved:
        Read x + residual + weight; write padded output + updated residual.
    """

    def __init__(self, event, arch=None):
        self.x_pad_to_multiple = int(event["args"]["Concrete Inputs"][4])
        super().__init__(event, arch)

        N = self.num_channels
        if self.x_pad_to_multiple > 0:
            self.n_out = (
                (N + self.x_pad_to_multiple - 1)
                // self.x_pad_to_multiple
                * self.x_pad_to_multiple
            )
        else:
            self.n_out = N

    @staticmethod
    def get_param_details(event):
        op_shape = tuple(event["args"]["Input Dims"][0])
        dtype_in = event["args"]["Input type"][0]
        stride_input = tuple(event["args"]["Input Strides"][0])
        num_channels = event["args"]["Input Dims"][1][0]
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, None),
            "stride_input": stride_input,
            "stride_output": None,
            "num_channels": num_channels,
            "has_bias": False,
            "is_affine": True,
            "is_training": False,
        }

    def flops(self):
        return self.num_elems + super().flops()

    def bytes(self):
        M = self.num_elems // self.num_channels
        N = self.num_channels
        bytes_read = 2 * self.num_elems * self.bpe_in + N * self.bpe_in
        bytes_write_out = M * self.n_out * self.bpe_in
        bytes_write_res = M * N * self.bpe_in
        return bytes_read + bytes_write_out + bytes_write_res


class GroupedGemmaRMSNorm(RMSNorm):
    """
    Performance model for SGLang's grouped_gemma_rmsnorm
    (surfaced in traces as sglang_profiler::grouped_gemma_rmsnorm_grouped_gemma_rmsnorm).

    Gemma-style RMSNorm with the variance taken over each contiguous group of
    group_size elements of the last dim:
        out = input * rsqrt(mean(input^2) + eps) * (1 + weight)

    Reference implementation:
        sglang/python/sglang/kernels/ops/layernorm/grouped_gemma_rmsnorm.py

    Signature: grouped_gemma_rmsnorm(input, weight, group_size, eps=1e-6, out=None) -> out
        input      — shape [..., hidden_size], dtype BFloat16 or Float16
        weight     — shape [hidden_size],      dtype same as input (scale, applied as 1 + weight)
        group_size — int scalar (elements per variance group, divides hidden_size)
        eps        — float scalar
        out        — shape [..., hidden_size], dtype same as input (optional pre-allocated
                     output; None allocates a new tensor)

    The trace records only the tensor arguments, so group_size and eps are absent.

    Expected Input Dims from trace:
        [input_shape, weight_shape, out_shape]
        e.g. [(2048, 10240), (10240,), ()]  (out not passed)

    Expected Input type from trace:
        [dtype_input, dtype_weight, dtype_out]
        e.g. ['c10::BFloat16', 'c10::BFloat16', '']

    group_size is read from the kernel template instead:
        grouped_gemma_rmsnorm_kernel<2560l, false, __hip_bfloat16> -> group_size = 2560

    FLOPs: RMSNorm (inherited) with each group as the normalized row, plus one add
        per element for (1 + weight).
    Bytes: read input, write out, read the full [hidden_size] weight once.

    get_param_details uses input at index [0]; num_channels is group_size and
    hidden_size is the last dim of input.
    """

    @staticmethod
    def get_param_details(event):
        op_shape = tuple(event["args"]["Input Dims"][0])  # input: [..., hidden_size]
        return {
            "op_shape": op_shape,
            "dtype_in_out": (event["args"]["Input type"][0], None),
            "stride_input": tuple(event["args"]["Input Strides"][0]),
            "stride_output": None,
            "num_channels": GroupedGemmaRMSNorm._group_size(event),
            "hidden_size": op_shape[-1],
            "has_bias": False,
            "is_affine": True,
            "is_training": False,
        }

    def flops(self):
        # RMSNorm's per-group reduction, plus one extra add per element for (1 + w).
        return super().flops() + self.num_elems

    def bytes(self):
        # The weight spans the full hidden size, not one group.
        return (
            self.num_elems * (self.bpe_in + self.bpe_out)
            + self.param_details["hidden_size"] * self.bpe_in
        )

    @staticmethod
    def _group_size(event):
        for kernel in event["kernel_details"]:
            group_size = grouped_rmsnorm_group_size(kernel["name"])
            if group_size is not None:
                return group_size
        raise ValueError(f"No grouped RMSNorm kernel under {event['name']}")


class fused_norm_residual_triton(RMSNorm):
    """Perf model for ``launcher_shapes::FusedPostNormResidualPreNorm_forward_triton``
    (Muse-Spark), the shape-profiler cpu_op that launches
    ``_fused_norm_residual_triton_kernel``.

    Fused post-norm + residual-add + pre-norm:
        new_stream = stream + rmsnorm(branch) * w_post   (fp32, written back)
        out        = rmsnorm(new_stream) * w_pre         (bf16)

    Input Dims / type recorded on the cpu_op (the affine weights and the two
    outputs are modelled from the op, not recorded):
        0  stream  [M, N]  fp32
        1  branch  [M, N]  bf16

    FLOPs: residual-add (``num_elems``) + two RMSNorms (inherited, x2).
    Bytes: 2 * num_elems * (bpe_residual + bpe_hidden) + N * bpe_hidden.
    """

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"]["Input type"]
        op_shape = tuple(dims[0])  # [M, N]
        return {
            "op_shape": op_shape,
            "dtype_in_out": (types[1], types[1]),  # bf16 activation I/O
            "stride_input": tuple(event["args"]["Input Strides"][0]),
            "stride_output": None,
            "num_channels": op_shape[-1],  # N (normalized dim)
            "has_bias": False,
            "is_affine": True,
            "is_training": False,
            "_bpe_tensors": (name2bpe(types[0]), name2bpe(types[1])),
        }

    def flops(self):
        # Residual add (num_elems) + TWO RMSNorms. The kernel runs both the
        # post-norm (on branch) and the pre-norm (on new_stream); the base
        # RMSNorm.flops() is one norm, so count it twice. (Confirmed against the
        # compiled kernel: it executes ~2 norms + add worth of fp32 FLOPs; the
        # rocprofv3 TOTAL_32_OPS counter under-reports because it does not
        # double-count packed fp32 (v_pk_*) instructions -- see the PR doc.)
        return self.num_elems + 2 * super().flops()

    def bytes(self):
        bpe0, bpe1 = self.param_details["_bpe_tensors"]
        # each [M, N] tensor read once + its same-dtype output written once
        data = 2 * self.num_elems * (bpe0 + bpe1)
        weight = self.num_channels * self.bpe_out  # bf16 affine weight
        return data + weight


class sglang_gemma_fused_add_rmsnorm(RMSNorm):
    """
    Performance model for sglang_profiler::minimax_m3_rmsnorm_gemma_fused_add_rmsnorm.

    Reference implementation:
        sglang/python/sglang/kernels/ops/layernorm/minimax_m3_rmsnorm.py

    Fused residual add then Gemma RMSNorm, one Triton program per row in fp32:
        s = x + residual;  out = s * rsqrt(mean(s^2) + eps) * (1 + weight)
    Returns the normalized output and the pre-norm sum s as new tensors.

    Signature:
        def gemma_fused_add_rmsnorm(
            x: torch.Tensor,         # [0] input, bf16/fp16/fp32 [..., N], any strides
            residual: torch.Tensor,  # [1] input, same dtype as x [..., N], any strides
            weight: torch.Tensor,    # [2] input, [N] (applied as 1 + weight)
            eps: float,              # not recorded in the trace
        ) -> Tuple[torch.Tensor, torch.Tensor]  # out, residual_out: x.dtype [..., N]

    Options:
        Shape variants: any leading dims, flattened to M rows of N; strided
            x / residual rows are read in place. One kernel path; all covered.
        Dtypes: x and residual bf16, fp16 or fp32; weight any float dtype;
            both outputs take x.dtype.

    Expected Input Dims from trace:
        [x_shape, residual_shape, weight_shape]
        e.g. [(32, 4096), (32, 4096), (4096,)]

    Expected Input type from trace:
        [dtype_x, dtype_residual, dtype_weight]
        e.g. ['c10::BFloat16', 'c10::BFloat16', 'c10::BFloat16']

    Annotation: not used.

    Roofline -- FLOPs:
        M * N (residual add) + RMSNorm(M, N, affine) + M * N (1 + weight)
        Counts: residual add, square, mean, normalize, rsqrt per row, the
        (1 + weight) add and the weight multiply. Leaves out: dtype casts.

    Roofline -- bytes moved:
        bytes_read_x      = M * N * bpe_x
        bytes_read_res    = M * N * bpe_x
        bytes_read_weight = N * bpe_w
        bytes_write_out   = M * N * bpe_x
        bytes_write_res   = M * N * bpe_x
        Total             = sum of the above

    Notes:
        bpe_out == bpe_x (outputs are allocated with x.dtype); bpe_w comes
        from Input type[2] and may differ from bpe_x. Compute precision is
        fp32: the kernel upcasts every load to fp32 before the math.
    """

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        input_types = event["args"]["Input type"]
        op_shape = tuple(input_dims[0])  # x: [..., N]
        return {
            "op_shape": op_shape,
            "dtype_in_out": (input_types[0], None),
            "stride_input": tuple(event["args"]["Input Strides"][0]),
            "stride_output": None,
            "num_channels": int(input_dims[2][0]),  # weight.shape[0] = N
            "dtype_weight": input_types[2],
            "has_bias": False,
            "is_affine": True,
            "is_training": False,
        }

    def flops(self):
        # residual add and (1 + weight) add, one per element each
        return super().flops() + 2 * self.num_elems

    def bytes(self):
        bpe_w = name2bpe(self.param_details["dtype_weight"])
        return 4 * self.num_elems * self.bpe_in + self.num_channels * bpe_w

    def get_compute_precision(self):
        return "fp32"


class rmsnorm_fake_quant_fp8:
    """
    Flash SGLang fused RMSNorm + FP8 fake-quant
    (``_rmsnorm_fake_quant_fp8`` / ``rmsnorm_fake_quant_fp8``).

    Applies RMSNorm over the last dimension, then fake-quants the normalized
    activations to FP8 (for downstream MXFP8 / FP8 paths). Modeled as vector
    traffic: RMSNorm ~2N per row plus ~2 ops per element for quant.

    Approximate signature::

        rmsnorm_fake_quant_fp8(
            x,       # [M, N] (or broadcastable), typically c10::BFloat16
            weight,  # [N], typically c10::BFloat16 (affine scale)
            ...      # eps / quant params as scalars
        ) -> y       # [M, N], logical FP8 (stored/viewed per kernel)

    Geometry from ``Input Dims`` / ``Input type`` when present:
        Prefer weight/x shapes ``dims[1]`` → (M, N) with ``types[1]``, else
        ``dims[0]`` → (M, N) with ``types[0]``. Fallback: injector stamps
        ``M`` / ``num_tokens``, ``N`` / ``hidden_dim``, optional ``dtype_in``.
    """

    category = "RMSNorm"
    bwd_category = None
    sheet_category = "RMSNorm"

    def __init__(self, event, arch=None, python_path=None):
        self.event = event
        self.arch = arch
        self.python_path = python_path
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        args = event.get("args") or {}
        dims = args.get("Input Dims") or []
        types = args.get("Input type") or []
        try:
            if dims and len(dims) > 1 and dims[1] and len(dims[1]) >= 2:
                M, N = dims[1][0], dims[1][1]
                dtype_in = types[1] if len(types) > 1 else "c10::BFloat16"
            elif dims and dims[0] and len(dims[0]) >= 2:
                M, N = dims[0][0], dims[0][1]
                dtype_in = types[0] if types else "c10::BFloat16"
            else:
                M = int(args.get("M") or args.get("num_tokens") or 0)
                N = int(args.get("N") or args.get("hidden_dim") or 0)
                dtype_in = args.get("dtype_in") or "c10::BFloat16"
                if min(M, N) <= 0:
                    raise ValueError("missing rmsnorm dims")
            return {"M": M, "N": N, "num_elems": M * N, "dtype_in": dtype_in}
        except (ValueError, IndexError, KeyError, TypeError):
            return {"_no_perf": True}

    def flops(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        # RMSNorm ~2N per row + fake-quant 2 per elem
        return p["M"] * (2 * p["N"]) + 2 * p["num_elems"]

    def bytes(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        bpe = name2bpe(p["dtype_in"]) or 2
        return p["num_elems"] * bpe + p["N"] * bpe + p["num_elems"] * 1

    def get_compute_precision(self):
        if self.param_details.get("_no_perf"):
            return None
        return "fp8"

    def get_maf_type(self):
        return "vector"


class sglang_hc_combine_norm(RMSNorm):
    """
    Performance model for sglang_profiler::hc_triton_hc_combine_norm.

    Reference implementation:
        sglang/python/sglang/kernels/ops/elementwise/hc_triton.py

    Hyper-connection gated combine fused with the next sublayer's per-branch
    Gemma RMSNorm, one Triton program per (row, branch), all math in fp32:
        logit[m, c]    = sum_k normed[m, k] * inject_weight[c, k]      (k < HC * HS)
        gate[m, c]     = 2 * sigmoid(logit[m, c] / HC)
        combined[m, c] = residual[m, c] + gate[m, c] * block_output[m]   (rounded to input dtype)
        normalized     = combined * rsqrt(mean(combined^2) + eps) * (1 + norm_weight[c])
    The row's HC branches share one block output; the norm is over each
    branch's HS elements. Returns (combined, normalized), both new tensors.

    Signature:
        def hc_combine_norm(
            block_output: torch.Tensor,    # [0] input, bf16/fp16 [M, HS]
            residual: torch.Tensor,        # [1] input, same dtype [M, HC * HS]
            normed_residual: torch.Tensor, # [2] input, same dtype [M, HC * HS]
            inject_weight: torch.Tensor,   # [3] input, [HC, HC * HS]
            norm_weight: torch.Tensor,     # [4] input, [HC * HS] (applied as 1 + weight)
            eps: float,                    # not recorded in the trace
            hc_count: int,                 # HC, not recorded; inferred from Input Dims
            hidden_size: int,              # HS, power of two >= 64; inferred from Input Dims
        ) -> Tuple[torch.Tensor, torch.Tensor]  # combined, normalized: residual dtype [M, HC * HS]

    Options:
        Shape variants: any row count M (the SGLang caller uses this path for
            small M on ROCm); HC and HS come from the dims. Covered.
        Allowed values: HS a power of two >= 64, HC >= 1. Dims that do not fit
            the layout above raise ValueError (no perf).
        Dtypes: bytes use each tensor's own dtype; both outputs take the
            residual dtype. The SGLang caller only passes bf16 or fp16; this
            class does not reject other dtypes.

    Expected Input Dims from trace:
        [(M, HS), (M, HC * HS), (M, HC * HS), (HC, HC * HS), (HC * HS,)]
        e.g. [(32, 2048), (32, 8192), (32, 8192), (4, 8192), (8192,)]

    Expected Input type from trace:
        [dtype_block, dtype_residual, dtype_normed, dtype_inject, dtype_norm_weight]
        e.g. ['c10::BFloat16'] * 5

    Annotation: not used.

    Roofline -- FLOPs:
        logits  = 2 * M * HC * (HC * HS)
        combine = 2 * M * HC * HS          (gate * block + residual)
        norm    = RMSNorm over M * HC groups of HS (inherited)
        weight  = M * HC * HS              ((1 + norm_weight) add)
        Counts: the HC x (HC * HS) logit dot products, the combine, the
        Gemma RMSNorm. Leaves out: the per-(row, branch) sigmoid and gate
        scaling, dtype casts, and the cross-lane reduction adds, division
        and conversion instructions the compiler emits. The hardware 32-bit
        op counter reads about 1.8x to 2.0x this value on MI325X (HC=2 is
        the highest, since the reduction cost is fixed per program).

    Roofline -- bytes moved:
        bytes_read_block    = M * HS * bpe_block
        bytes_read_resid    = M * HC * HS * bpe_res
        bytes_read_normed   = M * HC * HS * bpe_normed
        bytes_read_inject   = HC * HC * HS * bpe_inject
        bytes_read_normw    = HC * HS * bpe_norm_weight
        bytes_write_comb    = M * HC * HS * bpe_res
        bytes_write_norm    = M * HC * HS * bpe_res
        Total               = sum of the above

    Notes:
        Each tensor is counted once; the kernel re-reads normed_residual and
        block_output once per branch from cache. The weights are inferred to
        be fetched once per XCD (each XCD has its own L2); this was not isolated
        by an experiment. Measured reads on small row counts are up to about
        1.5x the read terms (total bytes 1.0x to 1.3x). Compute precision is
        fp32 (loads are upcast, the dot products and the norm run on the vector
        unit, not MFMA).

    Vendor roofline reference:
        none found beside the kernel.
    """

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"]["Input type"]
        if len(dims) < 5 or len(types) < 5:
            raise ValueError("hc_combine_norm expects 5 tensor inputs")
        block, residual, normed, inject, norm_w = (tuple(d) for d in dims[:5])
        if len(block) != 2 or len(residual) != 2:
            raise ValueError(f"hc_combine_norm needs 2-D inputs, got {dims[:2]}")
        rows, hs = block
        hc = residual[1] // hs if hs else 0
        hc_hs = hc * hs
        if (
            hc < 1
            or hs < 64
            or hs & (hs - 1)
            or residual != (rows, hc_hs)
            or normed != (rows, hc_hs)
            or inject != (hc, hc_hs)
            or norm_w != (hc_hs,)
        ):
            raise ValueError(f"Unsupported hc_combine_norm layout: {dims[:5]}")
        return {
            "op_shape": (rows, hc_hs),
            "dtype_in_out": (types[1], types[1]),  # outputs take residual.dtype
            "stride_input": tuple(event["args"]["Input Strides"][1]),
            "stride_output": None,
            "num_channels": hs,  # RMSNorm group
            "has_bias": False,
            "is_affine": True,
            "is_training": False,
            "rows": rows,
            "hc_count": hc,
            "hidden_size": hs,
            "dtype_block": types[0],
            "dtype_normed": types[2],
            "dtype_inject": types[3],
            "dtype_norm_weight": types[4],
        }

    def flops(self):
        pd = self.param_details
        logits = 2 * pd["hc_count"] * self.num_elems  # M * HC * 2 * (HC * HS)
        combine = 2 * self.num_elems
        one_plus_w = self.num_elems
        return super().flops() + logits + combine + one_plus_w

    def bytes(self):
        pd = self.param_details
        rows, hc, hs = pd["rows"], pd["hc_count"], pd["hidden_size"]
        hc_hs = hc * hs
        read = (
            rows * hs * name2bpe(pd["dtype_block"])
            + rows * hc_hs * self.bpe_in
            + rows * hc_hs * name2bpe(pd["dtype_normed"])
            + hc * hc_hs * name2bpe(pd["dtype_inject"])
            + hc_hs * name2bpe(pd["dtype_norm_weight"])
        )
        write = 2 * rows * hc_hs * self.bpe_out
        return read + write

    def get_compute_precision(self):
        return "fp32"


class vllm_qwen4_ple_gate(RMSNorm):
    """
    Performance model for launcher_shapes::ple_gate.

    Reference implementation:
        vllm/models/qwen4_exp/common/ops/ple.py

    Qwen4 per-layer n-gram embedding (Engram) gate, one Triton program per
    (token, hyper-connection branch) row of H elements:
        k_n    = rmsnorm(key)    * (1 + norm_key_w)
        q_n    = rmsnorm(hidden) * (1 + norm_query_w)
        d      = sum(k_n * q_n) / sqrt(H)
        g      = sigmoid(sign(d) * sqrt(max(|d|, 1e-6)))
        gated  = g * value            (value broadcast over the HC branches)
        normed = rmsnorm(gated) * (1 + norm_conv_w)
    Both gated and normed are written.

    Signature:
        def ple_gate(
            key: torch.Tensor,           # [0] input, bf16/fp16 [T, HC * H], row stride may exceed HC * H
            value: torch.Tensor,         # [1] input, same dtype [T, H], row stride may exceed H
            hidden: torch.Tensor,        # [2] input, same dtype [T, HC * H], contiguous
            norm_key_w: torch.Tensor,    # [3] input, [HC * H]
            norm_query_w: torch.Tensor,  # [4] input, [HC * H]
            norm_conv_w: torch.Tensor,   # [5] input, [HC * H]
            eps: float,                  # [6] scalar, RMSNorm epsilon
        ) -> tuple[torch.Tensor, torch.Tensor]  # gated, normed: [T, HC * H], hidden dtype

    Options:
        Shape variants: one launch shape for prefill, decode and graph capture;
            this model covers all of them.
        Allowed values: HC * H a multiple of H. Dims that do not fit the
            layout raise ValueError (no perf).
        Dtypes: key, value and hidden are bf16 or fp16 (the binding rejects
            others); the weights may differ and use their own dtype.

    Expected Input Dims from trace:
        [(T, HC * H), (T, H), (T, HC * H), (HC * H,), (HC * H,), (HC * H,), ()]
        e.g. [(32, 8192), (32, 2048), (32, 8192), (8192,), (8192,), (8192,), ()]

    Expected Input type from trace:
        [dtype_act, dtype_act, dtype_act, dtype_w, dtype_w, dtype_w, 'Scalar']
        e.g. ['c10::BFloat16'] * 6 + ['Scalar']

    Annotation: not used.

    Roofline -- FLOPs:
        norms   = 3 * RMSNorm over T * HC groups of H (inherited)
        weights = 3 * T * HC * H                ((1 + w) adds)
        gate    = 2 * T * HC * H                (k_n * q_n and the dot sum)
        value   = T * HC * H                    (g * value)
        Counts: the three Gemma RMSNorms, the dot product and the gate
        multiply. Leaves out: the per-row sigmoid, sign and sqrt, and the
        dtype casts between steps.

    Roofline -- bytes moved:
        bytes_read_key    = T * HC * H * bpe_act
        bytes_read_hidden = T * HC * H * bpe_act
        bytes_read_value  = T * H * bpe_act
        bytes_read_w      = 3 * HC * H * bpe_w
        bytes_write       = 2 * T * HC * H * bpe_act    (gated, normed)
        Total             = sum of the above

    Notes:
        value is counted once although each of the HC programs of a token
        loads it; the re-reads hit cache. Only the HC * H columns of key are
        read, so its row stride does not add bytes. Compute precision is fp32
        (loads are upcast and the norms run on the vector unit).

    Vendor roofline reference:
        none found beside the kernel.
    """

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"]["Input type"]
        if len(dims) < 6 or len(types) < 6:
            raise ValueError("ple_gate expects 6 tensor inputs")
        key, value, hidden, nk, nq, ncw = (tuple(d) for d in dims[:6])
        if len(hidden) != 2 or len(value) != 2:
            raise ValueError(f"ple_gate needs 2-D activations, got {dims[:3]}")
        tokens, hc_h = hidden
        h = value[1]
        hc = hc_h // h if h else 0
        if (
            hc < 1
            or hc * h != hc_h
            or key != hidden
            or value[0] != tokens
            or not nk == nq == ncw == (hc_h,)
        ):
            raise ValueError(f"Unsupported ple_gate layout: {dims[:6]}")
        return {
            "op_shape": (tokens, hc_h),
            "dtype_in_out": (types[2], types[2]),
            "stride_input": tuple(event["args"]["Input Strides"][2]),
            "stride_output": None,
            "num_channels": h,  # RMSNorm group
            "has_bias": False,
            "is_affine": True,
            "is_training": False,
            "num_tokens": tokens,
            "hc_count": hc,
            "head_dim": h,
            "dtype_key": types[0],
            "dtype_value": types[1],
            "dtype_weights": tuple(types[3:6]),
        }

    def flops(self):
        return 3 * super().flops() + 6 * self.num_elems

    def bytes(self):
        pd = self.param_details
        tokens, hc, h = pd["num_tokens"], pd["hc_count"], pd["head_dim"]
        read = (
            self.num_elems * name2bpe(pd["dtype_key"])
            + self.num_elems * self.bpe_in
            + tokens * h * name2bpe(pd["dtype_value"])
            + sum(hc * h * name2bpe(t) for t in pd["dtype_weights"])
        )
        return read + 2 * self.num_elems * self.bpe_out

    def get_compute_precision(self):
        return "fp32"
