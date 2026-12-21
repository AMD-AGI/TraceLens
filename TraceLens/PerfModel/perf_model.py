###############################################################################
# Copyright (c) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import ast
import warnings
from math import prod

from .kernel_name_parser import gemm_name_parser
from .op_flops import OP_FLOPS_PER_ELEM, op_flops_per_elem, pow_flops_per_elem
from .utils import (
    MXFP4_GROUP_SIZE,
    name2bpe,
    optional_float,
    optional_tensor_passed,
    parse_bool,
    scalar_type_bpe,
    torch_dtype_map,
)


# 1. GEMM
class GEMM:
    """
    This is the base class for all GEMM operations.
    If you want to add a new GEMM operation, you should inherit from this class.
    """

    category = "GEMM"
    bwd_category = None

    def __init__(self, event, arch=None):
        self.event = event
        # parse kernel info (e.g. transpose) before kernel params since it can be needed
        self.parsed_kernel_info = None
        self.arch = arch
        kernel_names = []
        if "kernel_names" in event and len(event["kernel_names"]) > 0:
            kernel_names = event["kernel_names"]
        elif "kernel_details" in event and len(event["kernel_details"]) > 0:
            kernel_names = [kernel["name"] for kernel in event["kernel_details"]]
        for kernel_name in kernel_names:
            # TODO: think you really wanna pass around dicts instead of objects?
            self.parsed_kernel_info = gemm_name_parser(kernel_name)
            if self.parsed_kernel_info is not None:
                break
        self.param_details = self.get_param_details(event)
        if "B" not in self.param_details:
            self.param_details["B"] = 1

        if self.parsed_kernel_info is not None:
            self.param_details["transpose"] = self.parsed_kernel_info["transpose"]

        self.B, self.M, self.N, self.K = (
            self.param_details["B"],
            self.param_details["M"],
            self.param_details["N"],
            self.param_details["K"],
        )
        self.bias = self.param_details["bias"]

    @staticmethod
    def get_param_details(event):
        # to be implemented in the child class
        raise NotImplementedError

    @staticmethod
    def flops_func(M, N, K, bias):
        flops_matmul = 2 * M * N * K
        flops_bias = M * N if bias else 0
        return flops_matmul + flops_bias

    def flops(self):
        return self.flops_func(self.M, self.N, self.K, self.bias)

    def get_compute_precision(self):
        """Return the compute precision for this operation."""
        dtype = self.param_details.get("dtype_A_B", [None])[0]
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        """Return the MAF type for this operation (matrix for GEMM)."""
        return "matrix"

    @staticmethod
    def bytes_func(M, N, K, bias, bpe_mat1, bpe_mat2, bpe_bias, bpe_output):
        # if any of the bpe is None, we will return None
        if None in {bpe_mat1, bpe_mat2, bpe_bias, bpe_output}:
            return None
        bytes_mat1 = M * K * bpe_mat1
        bytes_mat2 = K * N * bpe_mat2
        bytes_output = M * N * bpe_output
        # to be totally accurate we should use the bias shape from profile info
        # but we just assume bias shape as 1xN
        # TODO: use profile info to get the bias shape
        bytes_bias = (N if bias else 0) * bpe_bias
        return bytes_mat1 + bytes_mat2 + bytes_output + bytes_bias

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        return self.bytes_func(
            self.M, self.N, self.K, self.bias, bpe_mat1, bpe_mat2, bpe_bias, bpe_output
        )

    """
    bwd pass for Y = X.matmul(W^T) + B
    X_grad = Y_grad.matmul(W)
    W_grad = Y_grad^T.matmul(X)
    B_grad = Y_grad.sum(dim=0)
    """

    def flops_bwd(self):
        flops_input_grad = self.flops_func(M=self.M, N=self.K, K=self.N, bias=False)
        flops_weight_grad = self.flops_func(M=self.N, N=self.K, K=self.M, bias=False)
        flops_bias_grad = self.M * self.N if self.bias else 0
        return flops_input_grad + flops_weight_grad + flops_bias_grad

    def bytes_bwd(self, bytes_per_element):
        bytes_input_grad = self.bytes_func(
            M=self.M,
            N=self.K,
            K=self.N,
            bias=False,
            bpe_mat1=bytes_per_element,
            bpe_mat2=bytes_per_element,
            bpe_bias=bytes_per_element,
            bpe_output=bytes_per_element,
        )
        bytes_weight_grad = self.bytes_func(
            M=self.N,
            N=self.K,
            K=self.M,
            bias=False,
            bpe_mat1=bytes_per_element,
            bpe_mat2=bytes_per_element,
            bpe_bias=bytes_per_element,
            bpe_output=bytes_per_element,
        )
        bytes_bias_grad = self.M * self.N if self.bias else 0
        return bytes_input_grad + bytes_weight_grad + bytes_bias_grad


class aten_mm(GEMM):
    """
    aten::mm the matrix multiplication primitive in PyTorch
    A.matmul(B)
    """

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        A_shape, B_shape = input_dims[0], input_dims[1]
        M = A_shape[0]
        N = B_shape[1]
        K = A_shape[1]

        dtype_A_B = tuple(event["args"]["Input type"][:2])
        try:
            stride_A = tuple(event["args"]["Input Strides"][0])
            stride_B = tuple(event["args"]["Input Strides"][1])
        except KeyError:
            stride_A = stride_B = None

        return {
            "M": M,
            "N": N,
            "K": K,
            "bias": False,
            "stride_A": stride_A,
            "stride_B": stride_B,
            "dtype_A_B": dtype_A_B,
        }

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        dtype_A_B = self.param_details["dtype_A_B"]
        if dtype_A_B[0] != dtype_A_B[1]:
            # raise ValueError(f"Data types of A and B are different: {dtype_A_B}")
            warnings.warn(
                f"Data types of A and B are different: {dtype_A_B} for aten_mm. "
            )
        self.bpe = name2bpe(dtype_A_B[0])
        return super().bytes(
            bpe_mat1=self.bpe,
            bpe_mat2=self.bpe,
            bpe_bias=self.bpe,  # does not matter
            bpe_output=self.bpe,
        )  # out dtype is not always provided. #TODO: use out dtype if provided

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for aten::mm is not defined.")

    def bytes_bwd(self, bytes_per_element=None):
        raise NotImplementedError("Backward pass for aten::mm is not defined.")


class aten_addmm(GEMM):
    """
    aten::addmm is the A.matmul(B) + C operation in PyTorch
    """

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        _C_shape, A_shape, B_shape = input_dims[0], input_dims[1], input_dims[2]
        M = A_shape[0]
        N = B_shape[1]
        K = A_shape[1]

        dtype_A_B = tuple(event["args"]["Input type"][1:3])
        try:
            stride_A = tuple(event["args"]["Input Strides"][1])
            stride_B = tuple(event["args"]["Input Strides"][2])
        except KeyError:
            stride_A = stride_B = None

        return {
            "M": M,
            "N": N,
            "K": K,
            "bias": True,
            "stride_A": stride_A,
            "stride_B": stride_B,
            "dtype_A_B": dtype_A_B,
        }

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        dtype_A_B = self.param_details["dtype_A_B"]
        if dtype_A_B[0] != dtype_A_B[1]:
            # raise ValueError(f"Data types of A and B are different: {dtype_A_B}")
            warnings.warn(
                f"Data types of A and B are different: {dtype_A_B} for aten_addmm. "
            )
        self.bpe = name2bpe(dtype_A_B[0])
        # setting bias bpe to be the same as the input matrices is not totally correct
        # TODO: correct later
        # TODO: similar to aten_mm, we need to use the output dtype if provided
        return super().bytes(
            bpe_mat1=self.bpe, bpe_mat2=self.bpe, bpe_bias=self.bpe, bpe_output=self.bpe
        )

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for aten::addmm is not defined.")

    def bytes_bwd(self, bytes_per_element=None):
        raise NotImplementedError("Backward pass for aten::addmm is not defined.")


class aten_scaled_mm(GEMM):
    """
    aten::scaled_mm is the scale_result(scale_a*A.matmul(scale_b*B) + bias)
    """

    @staticmethod
    def get_param_details(event):
        # ref: https://pytorch.org/cppdocs/api/function_namespaceat_1a2902105d8aed3fa448a0da42f90e2cbf.html
        input_dims = event["args"]["Input Dims"]
        A_shape, B_shape = input_dims[0], input_dims[1]
        M = A_shape[0]
        N = B_shape[1]
        K = A_shape[1]
        bias = len(input_dims) == 3

        dtype_A_B = tuple(event["args"]["Input type"][:2])
        try:
            stride_A = tuple(event["args"]["Input Strides"][0])
            stride_B = tuple(event["args"]["Input Strides"][1])
        except KeyError:
            stride_A = stride_B = None

        return {
            "M": M,
            "N": N,
            "K": K,
            "bias": bias,
            "stride_A": stride_A,
            "stride_B": stride_B,
            "dtype_A_B": dtype_A_B,
        }

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        dtype_A_B = self.param_details["dtype_A_B"]
        bpeA = name2bpe(dtype_A_B[0])
        bpeB = name2bpe(dtype_A_B[1])
        assert (
            bpeA is not None and bpeB is not None
        ), f"Data types of A and B are not supported: {dtype_A_B}"
        if bpeA != bpeB:
            # raise ValueError(f"Data types of A and B are different: {dtype_A_B}")
            warnings.warn(
                f"Data sizes of A and B are different: {dtype_A_B} for aten_scaled_mm. "
            )
        self.bpe = bpeA  # or bpeB, they are the same
        # fp8 and a packed FP4 element are one byte, and both write an
        # fp16/bf16 result. fp16, bf16, and fp32 keep the input width.
        if self.bpe is not None and self.bpe <= 1:
            out_bpe = 2
        elif self.bpe in (2, 4):
            out_bpe = self.bpe
        else:
            out_bpe = None
        return super().bytes(
            bpe_mat1=self.bpe,
            bpe_mat2=self.bpe,
            bpe_bias=self.bpe,  # does not matter
            bpe_output=out_bpe,
        )

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for aten::addmm is not defined.")

    def bytes_bwd(self, bytes_per_element=None):
        raise NotImplementedError("Backward pass for aten::addmm is not defined.")


class aten_bmm(GEMM):
    """
    aten::bmm — batch matrix multiplication
    (B, M, K) × (B, K, N) → (B, M, N)
    Inherits FLOP/byte analytics from GEMM and scales them by the batch size.
    """

    @staticmethod
    def get_param_details(event):
        """Extract B, M, N, K and metadata from the profiler event."""
        input_dims = event["args"]["Input Dims"]
        A_shape, B_shape = input_dims[0], input_dims[1]

        B_dim, M, K = A_shape  # (B, M, K)
        _, _, N = B_shape  # (B, K, N)

        dtype_A_B = tuple(event["args"]["Input type"][:2])
        try:
            stride_A = tuple(event["args"]["Input Strides"][0])
            stride_B = tuple(event["args"]["Input Strides"][1])
        except KeyError:
            stride_A = stride_B = None

        return {
            "B": B_dim,
            "M": M,
            "N": N,
            "K": K,
            "bias": False,  # aten::bmm has no implicit bias term
            "stride_A": stride_A,
            "stride_B": stride_B,
            "dtype_A_B": dtype_A_B,
        }

    # ---------------------- FLOPs / Bytes ----------------------
    def flops(self):
        """Total FLOPs for the entire batch."""
        return self.param_details["B"] * super().flops()

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        """Total DRAM traffic for the entire batch (read+write)."""
        dtype_A_B = self.param_details["dtype_A_B"]
        if dtype_A_B[0] != dtype_A_B[1]:
            # raise ValueError(f"Data types of A and B are different: {dtype_A_B}")
            warnings.warn(
                f"Data types of A and B are different: {dtype_A_B} for aten_bmm. "
            )

        bpe = name2bpe(dtype_A_B[0])
        per_batch = super().bytes(
            bpe_mat1=bpe,
            bpe_mat2=bpe,
            bpe_bias=bpe,  # not used, but keeps call signature
            bpe_output=bpe,
        )
        return None if per_batch is None else self.param_details["B"] * per_batch

    # ---------------------- Backward placeholders ----------------------
    def flops_bwd(self):
        raise NotImplementedError("Backward pass for aten::bmm is not defined.")

    def bytes_bwd(self, bytes_per_element=None):
        raise NotImplementedError("Backward pass for aten::bmm is not defined.")


class aten_baddbmm(GEMM):
    """
    aten::baddbmm — batch matrix multiplication with bias
    (B, M, K) × (B, K, N) + (B, M, N) → (B, M, N)
    Inherits FLOP/byte analytics from GEMM and scales them by the batch size.
    """

    @staticmethod
    def get_param_details(event):
        """Extract B, M, N, K and metadata from the profiler event."""
        input_dims = event["args"]["Input Dims"]
        _C_shape, A_shape, B_shape = input_dims[0], input_dims[1], input_dims[2]

        B_dim, M, K = A_shape  # (B, M, K)
        _, _, N = B_shape  # (B, K, N)

        dtype_A_B = tuple(event["args"]["Input type"][1:3])
        try:
            stride_A = tuple(event["args"]["Input Strides"][1])
            stride_B = tuple(event["args"]["Input Strides"][2])
        except KeyError:
            stride_A = stride_B = None

        return {
            "B": B_dim,
            "M": M,
            "N": N,
            "K": K,
            "bias": True,
            "stride_A": stride_A,
            "stride_B": stride_B,
            "dtype_A_B": dtype_A_B,
        }

    # ---------------------- FLOPs / Bytes ----------------------
    def flops(self):
        """Total FLOPs for the entire batch."""
        return self.param_details["B"] * super().flops()

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        """Total DRAM traffic for the entire batch (read+write)."""
        dtype_A_B = self.param_details["dtype_A_B"]
        if dtype_A_B[0] != dtype_A_B[1]:
            # raise ValueError(f"Data types of A and B are different: {dtype_A_B}")
            warnings.warn(
                f"Data types of A and B are different: {dtype_A_B} for aten_baddbmm. "
            )

        bpe = name2bpe(dtype_A_B[0])
        per_batch = super().bytes(
            bpe_mat1=bpe,
            bpe_mat2=bpe,
            bpe_bias=bpe,  # not used, but keeps call signature
            bpe_output=bpe,
        )
        return None if per_batch is None else self.param_details["B"] * per_batch

    # ---------------------- Backward placeholders ----------------------
    def flops_bwd(self):
        raise NotImplementedError("Backward pass for aten::baddbmm is not defined.")

    def bytes_bwd(self, bytes_per_element=None):
        raise NotImplementedError("Backward pass for aten::baddbmm is not defined.")


class vllm_gemm_with_dynamic_quant(GEMM):
    @staticmethod
    def get_param_details(event):
        # Extract A and B by scanning for first two 2D tensors
        input_dims = event["args"].get("Input Dims", [])
        A_shape = None
        B_shape = None
        for shape in input_dims:
            if isinstance(shape, (list, tuple)) and len(shape) == 2:
                if A_shape is None:
                    A_shape = tuple(shape)
                elif B_shape is None:
                    B_shape = tuple(shape)
                    break
        # Fallback: try first two entries if not caught above
        if (A_shape is None or B_shape is None) and len(input_dims) >= 2:
            if A_shape is None and isinstance(input_dims[0], (list, tuple)):
                A_shape = tuple(input_dims[0])
            if B_shape is None and isinstance(input_dims[1], (list, tuple)):
                B_shape = tuple(input_dims[1])

        if not A_shape or not B_shape or len(A_shape) != 2 or len(B_shape) != 2:
            raise ValueError(
                "vllm::gemm_with_dynamic_quant missing 2D A,B shapes in Input Dims"
            )

        # x: [M, K], weight: [N, K_packed] where K_packed = K // 2 (4-bit packing)
        # GEMM: output[M, N] = x[M, K] @ weight[N, K].T
        # ref: vllm/model_executor/layers/quantization/quark/schemes/quark_ocp_mx.py
        M = A_shape[0]
        K = A_shape[1]
        N = B_shape[0]

        # Dtypes
        dtype_list = event["args"].get("Input type", [])
        if not isinstance(dtype_list, (list, tuple)) or len(dtype_list) < 2:
            raise ValueError(
                "vllm::gemm_with_dynamic_quant missing A,B dtypes in 'Input type'"
            )
        dtype_A_B = tuple(dtype_list[:2])

        # Strides (optional, match style of other models)
        try:
            stride_A = tuple(event["args"]["Input Strides"][0])
            stride_B = tuple(event["args"]["Input Strides"][1])
        except KeyError:
            stride_A = stride_B = None

        return {
            "M": M,
            "N": N,
            "K": K,
            "bias": False,
            "stride_A": stride_A,
            "stride_B": stride_B,
            "dtype_A_B": dtype_A_B,
        }

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        dtype_A_B = self.param_details["dtype_A_B"]
        if dtype_A_B[0] != dtype_A_B[1]:
            warnings.warn(
                f"Data types of A and B are different: {dtype_A_B} for vllm_gemm_with_dynamic_quant. "
            )
        self.bpe = name2bpe(dtype_A_B[0])
        return super().bytes(
            bpe_mat1=self.bpe,
            bpe_mat2=self.bpe,
            bpe_bias=self.bpe,  # bias not used; keep consistent call signature
            bpe_output=self.bpe,  # use input dtype unless explicit output dtype exists in traces
        )


class tex_ts_te_gemm_ts(GEMM):
    """
    tex_ts::te_gemm_ts is a matmul op in TransformerEngine

    https://github.com/ROCm/TransformerEngine/blob/e9772d4d18b2980e8e0643c94591a94cad9bb8b7/transformer_engine/pytorch/csrc/ts_fp8_op.cpp#L244
    https://github.com/ROCm/TransformerEngine/blob/e9772d4d18b2980e8e0643c94591a94cad9bb8b7/transformer_engine/pytorch/csrc/extensions/gemm.cpp#L10

    """

    def get_param_details(self, event):
        input_dims = event["args"]["Input Dims"]

        _C_shape, A_shape, B_shape = input_dims[10], input_dims[0], input_dims[5]

        # index 4 and 9 are transa and transb respectively
        # https://github.com/ROCm/TransformerEngine/blob/e9772d4d18b2980e8e0643c94591a94cad9bb8b7/transformer_engine/pytorch/cpp_extensions/gemm.py#L248
        concrete_inputs = event["args"]["Concrete Inputs"]
        trans_a = concrete_inputs[4] == "1"
        trans_b = concrete_inputs[9] == "1"

        # https://github.com/ROCm/TransformerEngine/blob/e9772d4d18b2980e8e0643c94591a94cad9bb8b7/transformer_engine/common/gemm/cublaslt_gemm.cu#L330C17-L330C23
        if trans_a:
            M = A_shape[0]
            K = A_shape[1]
        else:
            M = A_shape[1]
            K = A_shape[0]

        if trans_b:
            N = B_shape[1]
        else:
            N = B_shape[0]

        bias_term = event["args"]["Concrete Inputs"][14]

        if bias_term == "":
            bias = False
        else:
            bias = True

        # dtype A, B, output, bias
        dtype_A_B = (
            event["args"]["Input type"][0],
            event["args"]["Input type"][5],
            event["args"]["Input type"][10],
            event["args"]["Input type"][18],
        )
        try:
            stride_A = tuple(event["args"]["Input Strides"][0])
            stride_B = tuple(event["args"]["Input Strides"][5])
        except KeyError:
            stride_A = stride_B = None

        return {
            "M": M,
            "N": N,
            "K": K,
            "bias": bias,
            "stride_A": stride_A,
            "stride_B": stride_B,
            "dtype_A_B": dtype_A_B,
        }

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        dtype_A_B = self.param_details["dtype_A_B"]
        self.bpe_mat1 = name2bpe(dtype_A_B[0])
        self.bpe_mat2 = name2bpe(dtype_A_B[1])
        self.bpe_output = name2bpe(dtype_A_B[2])
        self.bpe_bias = name2bpe(dtype_A_B[3])

        return super().bytes(
            bpe_mat1=self.bpe_mat1,
            bpe_mat2=self.bpe_mat2,
            bpe_bias=self.bpe_bias,
            bpe_output=self.bpe_output,
        )

    def flops_bwd(self):
        raise NotImplementedError(
            "Backward pass for tex_ts::te_gemm_ts is not defined."
        )

    def bytes_bwd(self, bytes_per_element=None):
        raise NotImplementedError(
            "Backward pass for tex_ts::te_gemm_ts is not defined."
        )


class tev2_pseudo_gemm(GEMM):
    # TODO: need to cleanup and reuse perf models better
    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        A_shape, B_shape = input_dims[0], input_dims[1]
        M = A_shape[0]
        N = B_shape[1]
        K = A_shape[1]

        dtype_A_B = tuple(event["args"]["Input type"][:2])
        try:
            stride_A = tuple(event["args"]["Input Strides"][0])
            stride_B = tuple(event["args"]["Input Strides"][1])
        except KeyError:
            stride_A = stride_B = None

        return {
            "M": M,
            "N": N,
            "K": K,
            "bias": False,
            "stride_A": stride_A,
            "stride_B": stride_B,
            "dtype_A_B": dtype_A_B,
        }

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        dtype_A_B = self.param_details["dtype_A_B"]
        if dtype_A_B[0] != dtype_A_B[1]:
            raise ValueError(f"Data types of A and B are different: {dtype_A_B}")
        self.bpe_in = name2bpe(dtype_A_B[0])

        # irrespective of the input dtype, the output dtype is always fp16/bf16
        self.bpe_out = 2
        return super().bytes(
            bpe_mat1=self.bpe_in,
            bpe_mat2=self.bpe_in,
            bpe_bias=self.bpe_in,  # does not matter
            bpe_output=self.bpe_out,
        )  # out dtype is not always provided. #TODO: use out dtype if provided

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for tev2_pseudo_gemm is not defined.")

    def bytes_bwd(self, bytes_per_element=None):
        raise NotImplementedError("Backward pass for tev2_pseudo_gemm is not defined.")


# 2. Convolution
class CONV:
    # Conv perf model is based on: https://github.com/pytorch/pytorch/blob/main/torch/utils/flop_counter.py
    # we will make stuff reusiable across conv1d, conv2d, and conv3d
    category = "CONV_fwd"
    bwd_category = "CONV_bwd"

    def __init__(self, event, arch=None, **kwargs):
        self.event = event
        self.param_details = self.get_param_details(event)
        self.x_shape, self.w_shape = (
            self.param_details["input_shape"],
            self.param_details["filter_shape"],
        )
        self.stride, self.padding, self.dilation, self.groups = (
            self.param_details[key]
            for key in ["stride", "padding", "dilation", "groups"]
        )
        self.bias = self.param_details["bias"]
        self.transposed_conv = self.param_details["transposed_conv"]
        self.output_padding = (
            self.param_details["output_padding"] if self.transposed_conv else None
        )
        self.out_shape = CONV.get_output_shape(
            self.x_shape,
            self.w_shape,
            self.stride,
            self.padding,
            self.dilation,
            self.transposed_conv,
            self.output_padding,
        )

    @staticmethod
    def get_output_shape(
        input_shape,
        filter_shape,
        stride,
        padding,
        dilation,
        transposed_conv,
        output_padding,
    ):
        x_spatial_shape, w_spatial_shape = input_shape[2:], filter_shape[2:]
        conv_ndims = len(x_spatial_shape)
        spatial_out_fn = (
            CONV.get_conv_out_dim
            if not transposed_conv
            else CONV.get_transposed_conv_out_dim
        )
        out_filters = filter_shape[0] if not transposed_conv else filter_shape[1]

        if not transposed_conv:
            output_padding = (None,) * conv_ndims
        out_spatial_shape = tuple(
            spatial_out_fn(
                x_spatial_shape[i],
                w_spatial_shape[i],
                stride[i],
                padding[i],
                dilation[i],
                output_padding[i],
            )
            for i in range(conv_ndims)
        )
        return (input_shape[0], out_filters) + tuple(out_spatial_shape)

    @staticmethod
    def t(shape):
        return (shape[1], shape[0]) + shape[2:]

    @staticmethod
    def get_conv_out_dim(
        input_dim, kernel_size, stride, padding, dilation, output_padding=None
    ):
        return int(
            ((input_dim + 2 * padding - dilation * (kernel_size - 1) - 1) / stride) + 1
        )

    @staticmethod
    def get_transposed_conv_out_dim(
        input_dim, kernel_size, stride, padding, dilation, output_padding
    ):
        return (
            (input_dim - 1) * stride
            - 2 * padding
            + dilation * (kernel_size - 1)
            + output_padding
            + 1
        )

    @staticmethod
    def flops_func(x_shape, w_shape, out_shape, bias, transposed_conv=False):
        # c_in =filter[1] already accounts for grouped convolutions
        flops_per_element = 2 * prod(w_shape[1:])
        if transposed_conv:
            flops_conv = prod(x_shape) * flops_per_element
        else:
            flops_conv = prod(out_shape) * flops_per_element
        flops_bias = prod(out_shape) if bias else 0
        return flops_conv + flops_bias

    def flops(self):
        return self.flops_func(
            self.x_shape, self.w_shape, self.out_shape, self.bias, self.transposed_conv
        )

    def get_compute_precision(self):
        """Return the compute precision for this operation."""
        # Try dtype_input_weight first (used by aten_conv), then dtype
        dtype = self.param_details.get("dtype_input_weight", [None])[0]
        if dtype is None:
            dtype = self.param_details.get("dtype", None)
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        """Return the MAF type for this operation (matrix for CONV)."""
        return "matrix"

    @staticmethod
    # we assume same bytes per element for all tensors
    # TODO: make it more general later
    def bytes_func(x_shape, w_shape, out_shape, bias, bytes_per_element):
        if bytes_per_element is None:
            return None
        elems_input_read = prod(x_shape)
        elems_weight_read = prod(w_shape)
        elems_bias_read = out_shape[1] if bias else 0
        elems_output_write = prod(out_shape)
        total_elems_moved = (
            elems_input_read + elems_weight_read + elems_bias_read + elems_output_write
        )
        return total_elems_moved * bytes_per_element

    def bytes(self, bytes_per_element=None):
        return self.bytes_func(
            self.x_shape, self.w_shape, self.out_shape, self.bias, bytes_per_element
        )

    @staticmethod
    def flops_bwd_func(out_shape, x_shape, w_shape, bias, transposed_conv=False):
        flops_input_grad = CONV.flops_func(
            out_shape, w_shape, x_shape, False, not transposed_conv
        )
        if not transposed_conv:
            flops_weight_grad = CONV.flops_func(
                CONV.t(x_shape), CONV.t(out_shape), CONV.t(w_shape), False, False
            )
        else:
            flops_weight_grad = CONV.flops_func(
                CONV.t(out_shape), CONV.t(x_shape), CONV.t(w_shape), False, False
            )

        flops_bias_grad = prod(out_shape) if bias else 0
        return flops_input_grad + flops_weight_grad + flops_bias_grad

    def flops_bwd(self):
        return self.flops_bwd_func(
            self.out_shape, self.x_shape, self.w_shape, self.bias, self.transposed_conv
        )

    @staticmethod
    def bytes_bwd_func(x_shape, w_shape, out_shape, bias, bytes_per_element):
        if bytes_per_element is None:
            return None
        bytes_input_grad = CONV.bytes_func(
            out_shape, w_shape, x_shape, False, bytes_per_element
        )
        bytes_weight_grad = CONV.bytes_func(
            out_shape, x_shape, w_shape, False, bytes_per_element
        )
        # for bias we read the output gradient and write the bias gradient
        elems_bias_grad = prod(out_shape) + out_shape[1] if bias else 0
        bytes_bias_grad = elems_bias_grad * bytes_per_element
        return bytes_input_grad + bytes_weight_grad + bytes_bias_grad

    def bytes_bwd(self, bytes_per_element):
        return self.bytes_bwd_func(
            self.x_shape, self.w_shape, self.out_shape, self.bias, bytes_per_element
        )

    @staticmethod
    def get_param_details(event):
        # to be implemented in the child class
        raise NotImplementedError


class aten_conv(CONV):

    @staticmethod
    def str_to_tuple(s):
        return tuple(int(x) for x in s[1:-1].split(","))

    @staticmethod
    def get_param_details(event):
        # 0 input tensor
        # 1 weight tensor
        # 2 bias tensor (optional)
        # 3 stride
        # 4 padding
        # 5 dilation
        # 6 transposed (boolean)
        # 7 output_padding
        # 8 groups
        input_dims = event["args"]["Input Dims"]
        concrete_inputs = event["args"]["Concrete Inputs"]

        input_shape = tuple(input_dims[0])
        ndims = len(input_shape) - 2  # first two dimensions are batch and channel
        filter_shape = tuple(input_dims[1])
        bias = len(input_dims) == 3

        stride_arg = concrete_inputs[3]
        stride = (
            aten_conv.str_to_tuple(stride_arg) if stride_arg != "" else (1,) * ndims
        )
        padding_arg = concrete_inputs[4]
        padding = (
            aten_conv.str_to_tuple(padding_arg) if padding_arg != "" else (0,) * ndims
        )
        dilation_arg = concrete_inputs[5]
        dilation = (
            aten_conv.str_to_tuple(dilation_arg) if dilation_arg != "" else (1,) * ndims
        )
        transposed_conv = eval(concrete_inputs[6])
        output_padding_arg = concrete_inputs[7]
        output_padding = (
            aten_conv.str_to_tuple(output_padding_arg)
            if output_padding_arg != ""
            else (0,) * ndims
        )
        groups = int(concrete_inputs[8])

        # if its a length 1 tuple then we broadcast it to the number of spatial dimensions
        stride, padding, dilation, output_padding = [
            param * ndims if len(param) == 1 else param
            for param in [stride, padding, dilation, output_padding]
        ]

        dtype_input_weight = tuple(event["args"]["Input type"][:2])
        # check no mixed precision
        if dtype_input_weight[0] != dtype_input_weight[1]:
            raise ValueError(
                f"Data types of input and weight are different: {dtype_input_weight}"
            )
        try:
            input_stride = tuple(event["args"]["Input Strides"][0])
            weight_stride = tuple(event["args"]["Input Strides"][1])
        except KeyError:
            input_stride = weight_stride = None

        if len(input_shape) == 3:
            convNd = "conv1d"
        elif len(input_shape) == 4:
            convNd = "conv2d"
        elif len(input_shape) == 5:
            convNd = "conv3d"
        else:
            raise ValueError(f"Unknown convolution dimension: {len(input_shape)}")

        return {
            "convNd": convNd,
            "input_shape": input_shape,
            "filter_shape": filter_shape,
            "dtype_input_weight": dtype_input_weight,
            "input_stride": input_stride,
            "weight_stride": weight_stride,
            "bias": bias,
            "stride": stride,
            "padding": padding,
            "dilation": dilation,
            "transposed_conv": transposed_conv,
            "output_padding": output_padding,
            "groups": groups,
        }

    def bytes(self, bytes_per_element=None):
        dtype_input_weight = self.param_details["dtype_input_weight"]
        if dtype_input_weight[0] != dtype_input_weight[1]:
            raise ValueError(
                f"Data types of input and weight are different: {dtype_input_weight}"
            )
        self.bpe = name2bpe(dtype_input_weight[0])
        return super().bytes(self.bpe)

    def bytes_bwd(self, bytes_per_element=None):
        dtype_input_weight = self.param_details["dtype_input_weight"]
        if dtype_input_weight[0] != dtype_input_weight[1]:
            raise ValueError(
                f"Data types of input and weight are different: {dtype_input_weight}"
            )
        self.bpe = name2bpe(dtype_input_weight[0])
        return super().bytes_bwd(self.bpe)


class aten_conv_bwd(CONV):
    category = "CONV_bwd"

    @staticmethod
    def get_param_details(event):
        # convolution_backward signature:
        # 0: grad_output tensor
        # 1: input tensor
        # 2: weight tensor
        # 3: bias_sizes (optional)
        # 4: stride
        # 5: padding
        # 6: dilation
        # 7: transposed (boolean)
        # 8: output_padding
        # 9: groups
        # 10: output_mask (which gradients to compute)
        input_dims = event["args"]["Input Dims"]
        concrete_inputs = event["args"]["Concrete Inputs"]

        # For backward, input shape is at index 1, weight at index 2
        input_shape = tuple(input_dims[1])
        ndims = len(input_shape) - 2
        filter_shape = tuple(input_dims[2])

        # Check if bias gradient is computed (from output_mask).
        # bias_sizes and output_mask are int/bool lists, so the profiler
        # records them in Concrete Inputs and leaves Input Dims empty.
        output_mask_arg = concrete_inputs[10] if len(concrete_inputs) > 10 else ""
        output_mask = [x.strip() for x in output_mask_arg.strip("[]").split(",")]
        bias = len(output_mask) == 3 and output_mask[2] == "True"

        stride_arg = concrete_inputs[4]
        stride = (
            aten_conv.str_to_tuple(stride_arg) if stride_arg != "" else (1,) * ndims
        )
        padding_arg = concrete_inputs[5]
        padding = (
            aten_conv.str_to_tuple(padding_arg) if padding_arg != "" else (0,) * ndims
        )
        dilation_arg = concrete_inputs[6]
        dilation = (
            aten_conv.str_to_tuple(dilation_arg) if dilation_arg != "" else (1,) * ndims
        )
        transposed_conv = eval(concrete_inputs[7])
        output_padding_arg = concrete_inputs[8]
        output_padding = (
            aten_conv.str_to_tuple(output_padding_arg)
            if output_padding_arg != ""
            else (0,) * ndims
        )
        groups = int(concrete_inputs[9])

        # broadcast if length 1 tuple
        stride, padding, dilation, output_padding = [
            param * ndims if len(param) == 1 else param
            for param in [stride, padding, dilation, output_padding]
        ]

        dtype_input_weight = tuple(event["args"]["Input type"][1:3])
        if dtype_input_weight[0] != dtype_input_weight[1]:
            raise ValueError(
                f"Data types of input and weight are different: {dtype_input_weight}"
            )
        try:
            input_stride = tuple(event["args"]["Input Strides"][1])
            weight_stride = tuple(event["args"]["Input Strides"][2])
        except KeyError:
            input_stride = weight_stride = None

        if len(input_shape) == 3:
            convNd = "conv1d"
        elif len(input_shape) == 4:
            convNd = "conv2d"
        elif len(input_shape) == 5:
            convNd = "conv3d"
        else:
            raise ValueError(f"Unknown convolution dimension: {len(input_shape)}")

        return {
            "convNd": convNd,
            "input_shape": input_shape,
            "filter_shape": filter_shape,
            "dtype_input_weight": dtype_input_weight,
            "input_stride": input_stride,
            "weight_stride": weight_stride,
            "bias": bias,
            "stride": stride,
            "padding": padding,
            "dilation": dilation,
            "transposed_conv": transposed_conv,
            "output_padding": output_padding,
            "groups": groups,
        }

    def flops(self):
        return super().flops_bwd()

    def bytes(self, bytes_per_element=None):
        dtype_input_weight = self.param_details["dtype_input_weight"]
        if dtype_input_weight[0] != dtype_input_weight[1]:
            raise ValueError(
                f"Data types of input and weight are different: {dtype_input_weight}"
            )
        bpe = name2bpe(dtype_input_weight[0])
        return super().bytes_bwd(bpe)

    def bytes_bwd(self, bytes_per_element=None):
        dtype_input_weight = self.param_details["dtype_input_weight"]
        if dtype_input_weight[0] != dtype_input_weight[1]:
            raise ValueError(
                f"Data types of input and weight are different: {dtype_input_weight}"
            )
        bpe = name2bpe(dtype_input_weight[0])
        return super().bytes_bwd(bpe)


class ConvBias_(CONV):
    """
    Fused Convolution + Bias operation
    This is a vendor-specific fused operation (e.g., from MIOpen or cuDNN)
    """

    # Cache to store forward pass parameters for backward pass lookup
    fwd_pass_cache = {}

    def __init__(self, event, arch=None, **kwargs):
        # Call parent init first
        super().__init__(event, arch, **kwargs)

        # Cache forward pass parameters for backward pass using sequence number
        seq_num = event["args"].get("Sequence number")
        if seq_num is not None:
            ConvBias_.fwd_pass_cache[seq_num] = self.param_details

    @staticmethod
    def get_param_details(event):
        # ConvBias_ signature (based on trace analysis):
        # 0: input tensor
        # 1: weight tensor
        # 2: bias tensor
        # 3: stride (scalar in concrete inputs)
        # 4: padding (scalar in concrete inputs)
        input_dims = event["args"]["Input Dims"]
        concrete_inputs = event["args"]["Concrete Inputs"]

        # Get input and weight shapes
        input_shape = tuple(input_dims[0])
        ndims = len(input_shape) - 2  # first two dimensions are batch and channel
        filter_shape = tuple(input_dims[1])

        # Bias is present (it's a ConvBias operation)
        bias = True

        # Parse stride and padding from concrete inputs
        # Concrete inputs appear to be ["", "", "", "stride_val", "padding_val"]
        stride_arg = concrete_inputs[3] if len(concrete_inputs) > 3 else ""
        stride = (int(stride_arg),) * ndims if stride_arg != "" else (1,) * ndims

        padding_arg = concrete_inputs[4] if len(concrete_inputs) > 4 else ""
        padding = (int(padding_arg),) * ndims if padding_arg != "" else (0,) * ndims

        # Default dilation and output_padding
        dilation = (1,) * ndims
        output_padding = (0,) * ndims
        transposed_conv = False
        groups = 1  # Assume groups=1 unless specified

        dtype_input_weight = tuple(event["args"]["Input type"][:2])
        # Check no mixed precision
        if dtype_input_weight[0] != dtype_input_weight[1]:
            raise ValueError(
                f"Data types of input and weight are different: {dtype_input_weight}"
            )

        try:
            input_stride = tuple(event["args"]["Input Strides"][0])
            weight_stride = tuple(event["args"]["Input Strides"][1])
        except (KeyError, IndexError):
            input_stride = weight_stride = None

        if len(input_shape) == 3:
            convNd = "conv1d"
        elif len(input_shape) == 4:
            convNd = "conv2d"
        elif len(input_shape) == 5:
            convNd = "conv3d"
        else:
            raise ValueError(f"Unknown convolution dimension: {len(input_shape)}")

        return {
            "convNd": convNd,
            "input_shape": input_shape,
            "filter_shape": filter_shape,
            "dtype_input_weight": dtype_input_weight,
            "input_stride": input_stride,
            "weight_stride": weight_stride,
            "bias": bias,
            "stride": stride,
            "padding": padding,
            "dilation": dilation,
            "transposed_conv": transposed_conv,
            "output_padding": output_padding,
            "groups": groups,
        }

    def bytes(self, bytes_per_element=None):
        dtype_input_weight = self.param_details["dtype_input_weight"]
        if dtype_input_weight[0] != dtype_input_weight[1]:
            raise ValueError(
                f"Data types of input and weight are different: {dtype_input_weight}"
            )
        self.bpe = name2bpe(dtype_input_weight[0])
        return super().bytes(self.bpe)

    def bytes_bwd(self, bytes_per_element=None):
        dtype_input_weight = self.param_details["dtype_input_weight"]
        if dtype_input_weight[0] != dtype_input_weight[1]:
            raise ValueError(
                f"Data types of input and weight are different: {dtype_input_weight}"
            )
        self.bpe = name2bpe(dtype_input_weight[0])
        return super().bytes_bwd(self.bpe)


class ConvBias_Backward(CONV):
    """
    Backward pass for fused Convolution + Bias operation
    Uses cached forward pass parameters via sequence number linkage.
    """

    category = "CONV_bwd"

    @staticmethod
    def get_param_details(event):
        # Try to get forward pass parameters using sequence number
        seq_num = event["args"].get("Sequence number")

        if seq_num is not None and seq_num in ConvBias_.fwd_pass_cache:
            # Found forward pass! Use its parameters
            fwd_params = ConvBias_.fwd_pass_cache[seq_num]

            # For backward pass, we need to swap input/output shapes
            # Forward: input -> output
            # Backward: grad_output -> grad_input (and compute grad_weight, grad_bias)
            return {
                "convNd": fwd_params["convNd"],
                "input_shape": fwd_params["input_shape"],
                "filter_shape": fwd_params["filter_shape"],
                "dtype_input_weight": fwd_params["dtype_input_weight"],
                "input_stride": fwd_params["input_stride"],
                "weight_stride": fwd_params["weight_stride"],
                "bias": fwd_params["bias"],
                "stride": fwd_params["stride"],
                "padding": fwd_params["padding"],
                "dilation": fwd_params["dilation"],
                "transposed_conv": fwd_params["transposed_conv"],
                "output_padding": fwd_params["output_padding"],
                "groups": fwd_params["groups"],
            }
        else:
            # Fallback: forward pass not found in cache
            # This can happen if events are processed out of order
            input_dims = event["args"]["Input Dims"]

            if len(input_dims) < 1:
                warnings.warn(
                    f"ConvBias_Backward: No forward pass found (seq_num={seq_num}) and "
                    f"insufficient trace data. FLOPS will be None."
                )
            else:
                warnings.warn(
                    f"ConvBias_Backward: Forward pass not found in cache for sequence number {seq_num}. "
                    f"FLOPS calculation requires forward pass parameters. Ensure ConvBias_ forward "
                    f"operations are processed before their backward counterparts."
                )

            # Return minimal info that will cause FLOPS to be None
            return {
                "convNd": None,
                "input_shape": None,
                "filter_shape": None,
                "dtype_input_weight": tuple(event["args"].get("Input type", [None])[:1])
                + (None,),
                "input_stride": None,
                "weight_stride": None,
                "bias": True,
                "stride": None,
                "padding": None,
                "dilation": None,
                "transposed_conv": False,
                "output_padding": None,
                "groups": 1,
            }

    def flops(self):
        # Use backward FLOPS calculation from CONV base class
        if self.param_details["input_shape"] is None:
            return None
        return super().flops_bwd()

    def bytes(self, bytes_per_element=None):
        # Use backward bytes calculation from CONV base class
        if self.param_details["input_shape"] is None:
            return None
        dtype_input_weight = self.param_details["dtype_input_weight"]
        if dtype_input_weight[0] is None or dtype_input_weight[1] is None:
            return None
        if dtype_input_weight[0] != dtype_input_weight[1]:
            warnings.warn(
                f"Data types of input and weight are different: {dtype_input_weight}"
            )
        bpe = name2bpe(dtype_input_weight[0])
        return super().bytes_bwd(bpe)

    def bytes_bwd(self, bytes_per_element=None):
        if self.param_details["input_shape"] is None:
            return None
        dtype_input_weight = self.param_details["dtype_input_weight"]
        if dtype_input_weight[0] is None or dtype_input_weight[1] is None:
            return None
        if dtype_input_weight[0] != dtype_input_weight[1]:
            warnings.warn(
                f"Data types of input and weight are different: {dtype_input_weight}"
            )
        bpe = name2bpe(dtype_input_weight[0])
        return super().bytes_bwd(bpe)


class ConvBiasReLU_(CONV):
    """
    Fused Convolution + Bias + ReLU operation
    This is a vendor-specific fused operation (e.g., from MIOpen or cuDNN)
    """

    # Cache to store forward pass parameters for backward pass lookup
    fwd_pass_cache = {}

    def __init__(self, event, arch=None, **kwargs):
        # Call parent init first
        super().__init__(event, arch, **kwargs)

        # Cache forward pass parameters for backward pass using sequence number
        seq_num = event["args"].get("Sequence number")
        if seq_num is not None:
            ConvBiasReLU_.fwd_pass_cache[seq_num] = self.param_details

    @staticmethod
    def get_param_details(event):
        # ConvBiasReLU_ has the same signature as ConvBias_
        # 0: input tensor
        # 1: weight tensor
        # 2: bias tensor
        # 3: stride (scalar in concrete inputs)
        # 4: padding (scalar in concrete inputs)
        input_dims = event["args"]["Input Dims"]
        concrete_inputs = event["args"]["Concrete Inputs"]

        # Get input and weight shapes
        input_shape = tuple(input_dims[0])
        ndims = len(input_shape) - 2
        filter_shape = tuple(input_dims[1])

        # Bias is present
        bias = True

        # Parse stride and padding from concrete inputs
        stride_arg = concrete_inputs[3] if len(concrete_inputs) > 3 else ""
        stride = (int(stride_arg),) * ndims if stride_arg != "" else (1,) * ndims

        padding_arg = concrete_inputs[4] if len(concrete_inputs) > 4 else ""
        padding = (int(padding_arg),) * ndims if padding_arg != "" else (0,) * ndims

        # Default dilation and output_padding
        dilation = (1,) * ndims
        output_padding = (0,) * ndims
        transposed_conv = False
        groups = 1

        dtype_input_weight = tuple(event["args"]["Input type"][:2])
        if dtype_input_weight[0] != dtype_input_weight[1]:
            raise ValueError(
                f"Data types of input and weight are different: {dtype_input_weight}"
            )

        try:
            input_stride = tuple(event["args"]["Input Strides"][0])
            weight_stride = tuple(event["args"]["Input Strides"][1])
        except (KeyError, IndexError):
            input_stride = weight_stride = None

        if len(input_shape) == 3:
            convNd = "conv1d"
        elif len(input_shape) == 4:
            convNd = "conv2d"
        elif len(input_shape) == 5:
            convNd = "conv3d"
        else:
            raise ValueError(f"Unknown convolution dimension: {len(input_shape)}")

        return {
            "convNd": convNd,
            "input_shape": input_shape,
            "filter_shape": filter_shape,
            "dtype_input_weight": dtype_input_weight,
            "input_stride": input_stride,
            "weight_stride": weight_stride,
            "bias": bias,
            "stride": stride,
            "padding": padding,
            "dilation": dilation,
            "transposed_conv": transposed_conv,
            "output_padding": output_padding,
            "groups": groups,
        }

    def bytes(self, bytes_per_element=None):
        dtype_input_weight = self.param_details["dtype_input_weight"]
        if dtype_input_weight[0] != dtype_input_weight[1]:
            raise ValueError(
                f"Data types of input and weight are different: {dtype_input_weight}"
            )
        self.bpe = name2bpe(dtype_input_weight[0])
        return super().bytes(self.bpe)

    def bytes_bwd(self, bytes_per_element=None):
        dtype_input_weight = self.param_details["dtype_input_weight"]
        if dtype_input_weight[0] != dtype_input_weight[1]:
            raise ValueError(
                f"Data types of input and weight are different: {dtype_input_weight}"
            )
        self.bpe = name2bpe(dtype_input_weight[0])
        return super().bytes_bwd(self.bpe)


class ConvBiasReLU_Backward(CONV):
    """
    Backward pass for fused Convolution + Bias + ReLU operation
    Uses cached forward pass parameters via sequence number linkage.
    ReLU backward: gradient is masked where forward output was negative.
    """

    category = "CONV_bwd"

    @staticmethod
    def get_param_details(event):
        # Try to get forward pass parameters using sequence number
        seq_num = event["args"].get("Sequence number")

        if seq_num is not None and seq_num in ConvBiasReLU_.fwd_pass_cache:
            # Found forward pass! Use its parameters
            fwd_params = ConvBiasReLU_.fwd_pass_cache[seq_num]

            return {
                "convNd": fwd_params["convNd"],
                "input_shape": fwd_params["input_shape"],
                "filter_shape": fwd_params["filter_shape"],
                "dtype_input_weight": fwd_params["dtype_input_weight"],
                "input_stride": fwd_params["input_stride"],
                "weight_stride": fwd_params["weight_stride"],
                "bias": fwd_params["bias"],
                "stride": fwd_params["stride"],
                "padding": fwd_params["padding"],
                "dilation": fwd_params["dilation"],
                "transposed_conv": fwd_params["transposed_conv"],
                "output_padding": fwd_params["output_padding"],
                "groups": fwd_params["groups"],
            }
        else:
            # Fallback: forward pass not found in cache
            input_dims = event["args"]["Input Dims"]

            if len(input_dims) < 1:
                warnings.warn(
                    f"ConvBiasReLU_Backward: No forward pass found (seq_num={seq_num}) and "
                    f"insufficient trace data. FLOPS will be None."
                )
            else:
                warnings.warn(
                    f"ConvBiasReLU_Backward: Forward pass not found in cache for sequence number {seq_num}. "
                    f"FLOPS calculation requires forward pass parameters. Ensure ConvBiasReLU_ forward "
                    f"operations are processed before their backward counterparts."
                )

            return {
                "convNd": None,
                "input_shape": None,
                "filter_shape": None,
                "dtype_input_weight": tuple(event["args"].get("Input type", [None])[:1])
                + (None,),
                "input_stride": None,
                "weight_stride": None,
                "bias": True,
                "stride": None,
                "padding": None,
                "dilation": None,
                "transposed_conv": False,
                "output_padding": None,
                "groups": 1,
            }

    def flops(self):
        # Use backward FLOPS calculation from CONV base class
        # ReLU backward is essentially element-wise masking (negligible FLOPS compared to conv)
        if self.param_details["input_shape"] is None:
            return None
        return super().flops_bwd()

    def bytes(self, bytes_per_element=None):
        # Use backward bytes calculation from CONV base class
        # ReLU backward requires reading the forward output mask
        if self.param_details["input_shape"] is None:
            return None
        dtype_input_weight = self.param_details["dtype_input_weight"]
        if dtype_input_weight[0] is None or dtype_input_weight[1] is None:
            return None
        if dtype_input_weight[0] != dtype_input_weight[1]:
            warnings.warn(
                f"Data types of input and weight are different: {dtype_input_weight}"
            )
        bpe = name2bpe(dtype_input_weight[0])
        return super().bytes_bwd(bpe)

    def bytes_bwd(self, bytes_per_element=None):
        if self.param_details["input_shape"] is None:
            return None
        dtype_input_weight = self.param_details["dtype_input_weight"]
        if dtype_input_weight[0] is None or dtype_input_weight[1] is None:
            return None
        if dtype_input_weight[0] != dtype_input_weight[1]:
            warnings.warn(
                f"Data types of input and weight are different: {dtype_input_weight}"
            )
        bpe = name2bpe(dtype_input_weight[0])
        return super().bytes_bwd(bpe)


# 3. Softmax
class Softmax:
    """
    Softmax operation
    """

    @staticmethod
    def flops_func(M, N, B=1):
        return B * M * N * OP_FLOPS_PER_ELEM["softmax"]

    @staticmethod
    def bytes_func(M, N, bytes_per_element, B=1):
        # Input and output sizes are same
        return 2 * B * M * N * bytes_per_element

    @staticmethod
    def flops(M, N, B=1):
        return Softmax.flops_func(M, N, B)

    @staticmethod
    def bytes(M, N, bytes_per_element, B=1):
        return Softmax.bytes_func(M, N, bytes_per_element, B)

    @staticmethod
    def flops_bwd(M, N, B=1):
        # Forward pass of softmax is recomputed for backward
        return 2 * Softmax.flops_func(M, N, B)

    @staticmethod
    def bytes_bwd(M, N, bytes_per_element, B=1):
        # Forward pass of softmax is recomputed for backward
        return 2 * Softmax.bytes_func(M, N, bytes_per_element, B)

    @staticmethod
    def get_time(
        arch, M, N, bytes_per_element, B=1, force_to_l1=False, bwd=False, num_cus=None
    ):
        flops = Softmax.flops(M, N, B) if not bwd else Softmax.flops_bwd(M, N, B)
        bytes_moved = (
            Softmax.bytes(M, N, bytes_per_element, B)
            if not bwd
            else Softmax.bytes_bwd(M, N, bytes_per_element, B)
        )
        ew_ops_per_cycle_simd = 256

        if not arch:
            raise ValueError("Architecture information is required.")

        if not num_cus:
            num_cus = arch["num_cus"]

        compute_time = (
            flops
            / (num_cus * arch["gemm_units_per_cu"] * ew_ops_per_cycle_simd)
            / arch["freq_mhz"]
        )
        # This is in case of flash attention
        if force_to_l1:
            memory_time = bytes_moved / (arch["l1_bw_gbps"] * 1000)
        else:
            memory_time = bytes_moved / (arch["mem_bw_gbps"] * 1000)
        return max(compute_time, memory_time)


# 4. Scaled Dot Product Attention
class SDPA:
    category = "SDPA_fwd"
    bwd_category = "SDPA_bwd"

    def __init__(self, event, arch=None):
        # S = QK^T
        # P = softmax(S)
        # O = PV
        self.event = event
        self.param_details = self.get_param_details(event)
        self.arch = arch
        self.B, self.N_Q, self.H_Q, self.N_KV, self.H_KV, self.d_h_qk, self.d_h_v = (
            self.param_details[key]
            for key in ["B", "N_Q", "H_Q", "N_KV", "H_KV", "d_h_qk", "d_h_v"]
        )
        # Head dimension alias for roofline and the SDPA tile model (sdpa_tile.py).
        self.d_h = self.d_h_qk

    @staticmethod
    def get_param_details(event):
        # to be implemented in the child class
        raise NotImplementedError

    @staticmethod
    def flops_func(B, N_Q, H_Q, N_KV, H_KV, d_h_qk, d_h_v, causal):
        # ref: https://github.com/Dao-AILab/flash-attention/blob/main/benchmarks/benchmark_flash_attention.py#L29
        flops_qk = B * H_Q * (2 * N_Q * N_KV * d_h_qk)
        # not including softmax for now as flops are order of d_k smaller
        flops_pv = B * H_Q * (2 * N_Q * d_h_v * N_KV)
        total_flops = flops_qk + flops_pv
        if causal:
            if N_Q == N_KV:
                total_flops /= 2
            else:
                raise ValueError(f"causal=True but N_Q != N_K: {N_Q} != {N_KV}")
        return total_flops

    def flops(self):
        return self.flops_func(
            self.B,
            self.N_Q,
            self.H_Q,
            self.N_KV,
            self.H_KV,
            self.d_h_qk,
            self.d_h_v,
            self.param_details["causal"],
        )

    def get_compute_precision(self):
        """Return the compute precision for this operation."""
        dtype = self.param_details.get("dtype_A_B", [None])[0]
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        """Return the MAF type for this operation (matrix for SDPA)."""
        return "matrix"

    @staticmethod
    def bytes_func(
        B,
        N_Q,
        H_Q,
        N_KV,
        H_KV,
        d_h_qk,
        d_h_v,
        causal,
        bytes_per_element,
        kv_bytes_per_element=None,
    ):
        # One attention moves
        #   (Q + Out) * bytes_per_element + (K + V) * kv_bpe
        # where
        #   Q   = B * N_Q * H_Q * d_h_qk
        #   Out = B * N_Q * H_Q * d_h_v
        #   K   = B * N_KV * H_KV * d_h_qk
        #   V   = B * N_KV * H_KV * d_h_v
        # Q and the output use the activation width. K and V are the cache, so
        # they use kv_bytes_per_element when it is set: an fp8 cache is 1 byte
        # while a bfloat16 Q stays 2. Unset, K and V use bytes_per_element too.
        kv_bpe = (
            bytes_per_element if kv_bytes_per_element is None else kv_bytes_per_element
        )
        elems_q_read = B * N_Q * H_Q * d_h_qk
        elems_k_read = B * N_KV * H_KV * d_h_qk
        elems_v_read = B * N_KV * H_KV * d_h_v
        elems_out_write = B * N_Q * H_Q * d_h_v
        return (elems_q_read + elems_out_write) * bytes_per_element + (
            elems_k_read + elems_v_read
        ) * kv_bpe

    # Where Q, K and V sit in the traced "Input type" list. A subclass whose op
    # takes other tensors first (dout, out, a KV cache) overrides this.
    qkv_input_idx = (0, 1, 2)
    _DEFAULT_BYTES_PER_ELEMENT = 2

    def traced_bytes_per_element(self):
        """Element widths the trace records: ``(q_bpe, kv_bpe)``.

        ``q_bpe`` is the width of Q. The output and, in backward, dout and dQ
        share it. ``kv_bpe`` is the width of K and V, and of dK and dV. K and V
        share one width in the byte formulas, so the wider of the two is used
        if the trace gives them different dtypes. Either is ``None`` when the
        trace does not say. A missing KV width is the Q width.
        """
        args = (self.event or {}).get("args") or {}
        types = args.get("Input type") or []

        def width(idx):
            return name2bpe(types[idx]) if idx < len(types) else None

        q_idx, k_idx, v_idx = self.qkv_input_idx
        q_bpe = width(q_idx)
        kv_widths = [w for w in (width(k_idx), width(v_idx)) if w is not None]
        kv_bpe = max(kv_widths) if kv_widths else None
        if q_bpe is None:
            # Ops that record one dtype for the whole call.
            dtypes = self.param_details.get("dtype_A_B") or [None]
            q_bpe = name2bpe(dtypes[0])
        if kv_bpe is None:
            kv_bpe = q_bpe
        return q_bpe, kv_bpe

    def _resolve_bytes_per_element(self, bytes_per_element, kv_bytes_per_element):
        """Fill in ``(bytes_per_element, kv_bytes_per_element)`` from the trace.

        A caller who passes ``bytes_per_element`` and no KV width gets one
        width for every tensor, as before. A caller who passes neither gets
        the widths the trace records, or 2 bytes where it records none.
        """
        if bytes_per_element is not None:
            return bytes_per_element, kv_bytes_per_element
        q_bpe, kv_bpe = self.traced_bytes_per_element()
        if q_bpe is None:
            q_bpe = kv_bpe if kv_bpe is not None else self._DEFAULT_BYTES_PER_ELEMENT
        if kv_bytes_per_element is not None:
            kv_bpe = kv_bytes_per_element
        return q_bpe, kv_bpe

    def bytes(self, bytes_per_element=None, kv_bytes_per_element=None):
        bytes_per_element, kv_bytes_per_element = self._resolve_bytes_per_element(
            bytes_per_element, kv_bytes_per_element
        )
        return self.bytes_func(
            self.B,
            self.N_Q,
            self.H_Q,
            self.N_KV,
            self.H_KV,
            self.d_h_qk,
            self.d_h_v,
            self.param_details["causal"],
            bytes_per_element,
            kv_bytes_per_element,
        )

    @staticmethod
    def flops_bwd_func(B, N_Q, H_Q, N_KV, H_KV, d_h_qk, d_h_v, causal, flash_impl):
        total_flops = 0
        if flash_impl:
            # 0. recompute qk
            flops_recompute_qk = B * H_Q * (2 * N_Q * N_KV * d_h_qk)
            total_flops += flops_recompute_qk
            # 0.1 recompute softmax P - ignored as it is small

        # not including softmax for now
        # 1. V_grad = P_grad^T.matmul(O)
        flops_vgrad = B * H_Q * (2 * N_KV * N_Q * d_h_v)
        flops_vgrad += (
            B * N_KV * d_h_v * (H_Q // H_KV - 1)
        )  # reduce from H_Q to H_KV for GQA
        total_flops += flops_vgrad
        # 2. P_grad = O_grad.matmul(V^T)
        flops_pgrad = B * H_Q * (2 * N_Q * N_KV * d_h_v)
        total_flops += flops_pgrad
        # 3. S_grad = f(P_grad, P) -  ignored as it is small
        # 4. Q_grad = S_grad.matmul(K)
        flops_q_grad = B * H_Q * (2 * N_Q * N_KV * d_h_qk)
        total_flops += flops_q_grad
        # 5. K_grad = S_grad^T.matmul(Q)
        flops_k_grad = B * H_Q * (2 * N_KV * N_Q * d_h_qk)
        flops_k_grad += (
            B * N_KV * d_h_qk * (H_Q // H_KV - 1)
        )  # reduce from H_Q to H_KV for GQA
        total_flops += flops_k_grad

        if causal:
            if N_Q == N_KV:
                total_flops /= 2
            else:
                raise ValueError(f"causal=True but N_Q != N_K: {N_Q} != {N_KV}")
        return total_flops

    @staticmethod
    def bytes_bwd_func(
        B,
        N_Q,
        H_Q,
        N_KV,
        H_KV,
        d_h_qk,
        d_h_v,
        causal,
        bytes_per_element,
        kv_bytes_per_element=None,
    ):
        # One attention backward moves
        #   (Q + dOut + dQ) * bytes_per_element + (K + V + dK + dV) * kv_bpe
        # where
        #   Q  = dQ = B * N_Q * H_Q * d_h_qk
        #   dOut    = B * N_Q * H_Q * d_h_v
        #   K  = dK = B * N_KV * H_KV * d_h_qk
        #   V  = dV = B * N_KV * H_KV * d_h_v
        # Q, dOut and dQ use the activation width. K, V and their gradients use
        # kv_bytes_per_element when it is set. Unset, they use bytes_per_element.
        # This is the recompute-in-flash-attention traffic: Q, K and V are read
        # again and the probabilities are not stored.
        kv_bpe = (
            bytes_per_element if kv_bytes_per_element is None else kv_bytes_per_element
        )
        elems_q_read = B * N_Q * H_Q * d_h_qk
        elems_k_read = B * N_KV * H_KV * d_h_qk
        elems_v_read = B * N_KV * H_KV * d_h_v

        elems_o_grad_read = B * N_Q * H_Q * d_h_v
        # grad for q, k and v
        elems_q_grad_write = B * N_Q * H_Q * d_h_qk
        elems_k_grad_write = B * N_KV * H_KV * d_h_qk
        elems_v_grad_write = B * N_KV * H_KV * d_h_v

        q_side_elems = elems_q_read + elems_o_grad_read + elems_q_grad_write
        kv_side_elems = (
            elems_k_read + elems_v_read + elems_k_grad_write + elems_v_grad_write
        )
        return q_side_elems * bytes_per_element + kv_side_elems * kv_bpe

    def flops_bwd(self):
        return self.flops_bwd_func(
            self.B,
            self.N_Q,
            self.H_Q,
            self.N_KV,
            self.H_KV,
            self.d_h_qk,
            self.d_h_v,
            self.param_details["causal"],
            self.param_details["flash_impl"],
        )

    # @staticmethod
    # def bytes_bwd_func(B, N_Q, H, d_k, N_K, dropout, causal, flash_impl, bytes_per_element):
    def bytes_bwd(self, bytes_per_element=None, kv_bytes_per_element=None):
        bytes_per_element, kv_bytes_per_element = self._resolve_bytes_per_element(
            bytes_per_element, kv_bytes_per_element
        )
        return self.bytes_bwd_func(
            self.B,
            self.N_Q,
            self.H_Q,
            self.N_KV,
            self.H_KV,
            self.d_h_qk,
            self.d_h_v,
            self.param_details["causal"],
            bytes_per_element,
            kv_bytes_per_element,
        )


def extract_sdpa_cfg(q_shape, k_shape, v_shape, bhnd_idx):
    B_q, H_Q, N_Q, d_h_Q = tuple(q_shape[i] for i in bhnd_idx)
    B_k, H_K, N_K, d_h_K = tuple(k_shape[i] for i in bhnd_idx)
    B_v, H_V, N_V, d_h_V = tuple(v_shape[i] for i in bhnd_idx)
    if B_q != B_k or B_q != B_v:
        raise ValueError(f"Batch sizes do not match: {B_q} != {B_k} != {B_v}")
    if H_K != H_V:
        raise ValueError(f"Head sizes do not match for K and V: {H_K} != {H_V}")
    if N_K != N_V:
        raise ValueError(f"Length sizes do not match for K and V: {N_K} != {N_V}")
    if d_h_Q != d_h_K:
        raise ValueError(
            f"Head dimensions do not match for Q and K: {d_h_Q} != {d_h_K}"
        )
    return {
        "B": B_q,
        "N_Q": N_Q,
        "H_Q": H_Q,
        "N_KV": N_K,
        "H_KV": H_K,
        "d_h_qk": d_h_Q,
        "d_h_v": d_h_V,
    }


def extract_sdpa_varlen_cfg(q_shape, k_shape, v_shape, hnd_idx):
    H_Q, N_Q, d_h_Q = tuple(q_shape[i] for i in hnd_idx)
    H_K, N_K, d_h_K = tuple(k_shape[i] for i in hnd_idx)
    H_V, N_V, d_h_V = tuple(v_shape[i] for i in hnd_idx)
    B_q = 1
    if H_K != H_V:
        raise ValueError(f"Head sizes do not match for K and V: {H_K} != {H_V}")
    if N_K != N_V:
        raise ValueError(f"Length sizes do not match for K and V: {N_K} != {N_V}")
    if d_h_Q != d_h_K:
        raise ValueError(
            f"Head dimensions do not match for Q and K: {d_h_Q} != {d_h_K}"
        )
    return {
        "B": B_q,
        "N_Q": N_Q,
        "H_Q": H_Q,
        "N_KV": N_K,
        "H_KV": H_K,
        "d_h_qk": d_h_Q,
        "d_h_v": d_h_V,
    }


class flash_attention(SDPA):

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        q_idx, k_idx, v_idx = 0, 1, 2
        q_shape, k_shape, v_shape = (
            input_dims[q_idx],
            input_dims[k_idx],
            input_dims[v_idx],
        )
        bhnd_idx = 0, 2, 1, 3
        sdpa_cfg = extract_sdpa_cfg(q_shape, k_shape, v_shape, bhnd_idx)
        B, N_Q, H_Q, N_KV, H_KV, d_h_qk, d_h_v = (
            sdpa_cfg[key]
            for key in ["B", "N_Q", "H_Q", "N_KV", "H_KV", "d_h_qk", "d_h_v"]
        )

        dtype_A_B = tuple(event["args"]["Input type"][:2])
        strides = event["args"]["Input Strides"]
        q_stride, k_stride, v_stride = (
            tuple(strides[q_idx]),
            tuple(strides[k_idx]),
            tuple(strides[v_idx]),
        )
        dropout = float(event["args"]["Concrete Inputs"][3])
        causal = eval(event["args"]["Concrete Inputs"][5])
        return {
            "B": B,
            "N_Q": N_Q,
            "H_Q": H_Q,
            "N_KV": N_KV,
            "H_KV": H_KV,
            "d_h_qk": d_h_qk,
            "d_h_v": d_h_v,
            "q_stride": q_stride,
            "k_stride": k_stride,
            "v_stride": v_stride,
            "dropout": dropout,
            "causal": causal,
            "flash_impl": True,
            "dtype_A_B": dtype_A_B,
        }


class flash_attention_backward(SDPA):
    """Backward pass for flash_attn::_flash_attn_backward. Argument order: dout, q, k, v, ..."""

    category = "SDPA_bwd"
    qkv_input_idx = (1, 2, 3)

    @staticmethod
    def get_param_details(event):
        # Argument order: dout (0), q (1), k (2), v (3), out, softmax_lse, ...
        input_dims = event["args"]["Input Dims"]
        q_idx, k_idx, v_idx = 1, 2, 3
        q_shape, k_shape, v_shape = (
            input_dims[q_idx],
            input_dims[k_idx],
            input_dims[v_idx],
        )
        bhnd_idx = 0, 2, 1, 3
        sdpa_cfg = extract_sdpa_cfg(q_shape, k_shape, v_shape, bhnd_idx)
        B, N_Q, H_Q, N_KV, H_KV, d_h_qk, d_h_v = (
            sdpa_cfg[key]
            for key in ["B", "N_Q", "H_Q", "N_KV", "H_KV", "d_h_qk", "d_h_v"]
        )

        concrete = event["args"].get("Concrete Inputs", [])
        dtype_A_B = tuple(event["args"]["Input type"][:2])
        strides = event["args"]["Input Strides"]
        q_stride, k_stride, v_stride = (
            tuple(strides[q_idx]),
            tuple(strides[k_idx]),
            tuple(strides[v_idx]),
        )
        dropout = float(concrete[8]) if len(concrete) > 8 and concrete[8] else 0.0
        causal = eval(concrete[10]) if len(concrete) > 10 and concrete[10] else True
        return {
            "B": B,
            "N_Q": N_Q,
            "H_Q": H_Q,
            "N_KV": N_KV,
            "H_KV": H_KV,
            "d_h_qk": d_h_qk,
            "d_h_v": d_h_v,
            "q_stride": q_stride,
            "k_stride": k_stride,
            "v_stride": v_stride,
            "dropout": dropout,
            "causal": causal,
            "flash_impl": True,
            "dtype_A_B": dtype_A_B,
        }

    def flops(self):
        return self.flops_bwd()

    def bytes(self, bytes_per_element=None, kv_bytes_per_element=None):
        return self.bytes_bwd(bytes_per_element, kv_bytes_per_element)


class flash_attention_varlen_forward(SDPA):
    def __init__(self, event, arch=None):
        super().__init__(event, arch)
        self.num_seqs_q, self.num_seqs_kv, self.max_seqlen_q, self.max_seqlen_kv = (
            self.param_details[key]
            for key in ["num_seqs_q", "num_seqs_kv", "max_seqlen_q", "max_seqlen_kv"]
        )

    @staticmethod
    def get_param_details(event):
        # The order of arguments for flash_attn::_flash_attn_varlen_forward is:
        # q: torch.Tensor
        # k: torch.Tensor
        # v: torch.Tensor
        # cu_seqlens_q: torch.Tensor
        # cu_seqlens_k: torch.Tensor
        # max_seqlen_q: int
        # max_seqlen_k: int
        # dropout_p: float
        # softmax_scale: float
        # causal: bool
        # ...
        # ref: https://github.com/Dao-AILab/flash-attention/blob/dfb664994c1e5056961c90d5e4f70bf7acc8af10/flash_attn/flash_attn_interface.py#L143-L163
        input_dims = event["args"]["Input Dims"]
        q_idx, k_idx, v_idx = 0, 1, 2
        q_shape, k_shape, v_shape = (
            input_dims[q_idx],
            input_dims[k_idx],
            input_dims[v_idx],
        )
        hnd_idx = 1, 0, 2
        sdpa_cfg = extract_sdpa_varlen_cfg(q_shape, k_shape, v_shape, hnd_idx)
        B, N_Q, H_Q, N_KV, H_KV, d_h_qk, d_h_v = (
            sdpa_cfg[key]
            for key in ["B", "N_Q", "H_Q", "N_KV", "H_KV", "d_h_qk", "d_h_v"]
        )

        dtype_A_B = tuple(event["args"]["Input type"][:2])
        strides = event["args"]["Input Strides"]
        q_stride, k_stride, v_stride = (
            tuple(strides[q_idx]),
            tuple(strides[k_idx]),
            tuple(strides[v_idx]),
        )
        num_seqs_q = event["args"]["Input Dims"][3][0] - 1
        num_seqs_kv = event["args"]["Input Dims"][4][0] - 1
        max_seqlen_q = float(event["args"]["Concrete Inputs"][5])
        max_seqlen_kv = float(event["args"]["Concrete Inputs"][6])
        dropout = float(event["args"]["Concrete Inputs"][7])
        causal = eval(event["args"]["Concrete Inputs"][9])
        return {
            "B": B,
            "N_Q": N_Q,
            "H_Q": H_Q,
            "N_KV": N_KV,
            "H_KV": H_KV,
            "d_h_qk": d_h_qk,
            "d_h_v": d_h_v,
            "q_stride": q_stride,
            "k_stride": k_stride,
            "v_stride": v_stride,
            "dropout": dropout,
            "causal": causal,
            "flash_impl": True,
            "dtype_A_B": dtype_A_B,
            "num_seqs_q": num_seqs_q,
            "num_seqs_kv": num_seqs_kv,
            "max_seqlen_q": max_seqlen_q,
            "max_seqlen_kv": max_seqlen_kv,
        }

    def flops(self):
        # The calculation of flops for varlen is different as B and S dimensions
        # are collapsed into a single T dimension. In T dimension, there are
        # multiple sequences with variable sequence lengths. We don't know the
        # exact sequence lengths from the trace. We only know the number of
        # sequences and a max_seqlen (which is usually passed in based on the data).
        # So we can only estimate the flops with a lower bound (assuming that all
        # other sequences are of the same length except the longest sequence).
        accum_flops = self.flops_func(
            self.B,
            self.max_seqlen_q,
            self.H_Q,
            self.max_seqlen_kv,
            self.H_KV,
            self.d_h_qk,
            self.d_h_v,
            self.param_details["causal"],
        )
        if self.num_seqs_q > 1:
            accum_flops += (self.num_seqs_q - 1) * self.flops_func(
                self.B,
                (self.N_Q - self.max_seqlen_q) // (self.num_seqs_q - 1),
                self.H_Q,
                (self.N_KV - self.max_seqlen_kv) // (self.num_seqs_kv - 1),
                self.H_KV,
                self.d_h_qk,
                self.d_h_v,
                self.param_details["causal"],
            )
        return accum_flops


class flash_attention_varlen_backward(SDPA):
    category = "SDPA_bwd"
    qkv_input_idx = (1, 2, 3)

    def __init__(self, event, arch=None):
        super().__init__(event, arch)
        self.num_seqs_q, self.num_seqs_kv, self.max_seqlen_q, self.max_seqlen_kv = (
            self.param_details[key]
            for key in ["num_seqs_q", "num_seqs_kv", "max_seqlen_q", "max_seqlen_kv"]
        )

    @staticmethod
    def get_param_details(event):
        # The order of arguments for flash_attn::_flash_attn_varlen_forward is:
        # dout: torch.Tensor
        # q: torch.Tensor
        # k: torch.Tensor
        # v: torch.Tensor
        # out: torch.Tensor
        # softmax_lse: torch.Tensor
        # dq: Optional[torch.Tensor]
        # dk: Optional[torch.Tensor]
        # dv: Optional[torch.Tensor]
        # cu_seqlens_q: torch.Tensor
        # cu_seqlens_k: torch.Tensor
        # max_seqlen_q: int
        # max_seqlen_k: int
        # dropout_p: float
        # softmax_scale: float
        # causal: bool
        # ...
        # ref: https://github.com/Dao-AILab/flash-attention/blob/dfb664994c1e5056961c90d5e4f70bf7acc8af10/flash_attn/flash_attn_interface.py#L330-L354
        input_dims = event["args"]["Input Dims"]
        q_idx, k_idx, v_idx = 1, 2, 3
        q_shape, k_shape, v_shape = (
            input_dims[q_idx],
            input_dims[k_idx],
            input_dims[v_idx],
        )
        hnd_idx = 1, 0, 2
        sdpa_cfg = extract_sdpa_varlen_cfg(q_shape, k_shape, v_shape, hnd_idx)
        B, N_Q, H_Q, N_KV, H_KV, d_h_qk, d_h_v = (
            sdpa_cfg[key]
            for key in ["B", "N_Q", "H_Q", "N_KV", "H_KV", "d_h_qk", "d_h_v"]
        )

        dtype_A_B = tuple(event["args"]["Input type"][:2])
        strides = event["args"]["Input Strides"]
        q_stride, k_stride, v_stride = (
            tuple(strides[q_idx]),
            tuple(strides[k_idx]),
            tuple(strides[v_idx]),
        )
        num_seqs_q = event["args"]["Input Dims"][9][0] - 1
        num_seqs_kv = event["args"]["Input Dims"][10][0] - 1
        max_seqlen_q = float(event["args"]["Concrete Inputs"][11])
        max_seqlen_kv = float(event["args"]["Concrete Inputs"][12])
        dropout = float(event["args"]["Concrete Inputs"][13])
        causal = eval(event["args"]["Concrete Inputs"][15])
        return {
            "B": B,
            "N_Q": N_Q,
            "H_Q": H_Q,
            "N_KV": N_KV,
            "H_KV": H_KV,
            "d_h_qk": d_h_qk,
            "d_h_v": d_h_v,
            "q_stride": q_stride,
            "k_stride": k_stride,
            "v_stride": v_stride,
            "dropout": dropout,
            "causal": causal,
            "flash_impl": True,
            "dtype_A_B": dtype_A_B,
            "num_seqs_q": num_seqs_q,
            "num_seqs_kv": num_seqs_kv,
            "max_seqlen_q": max_seqlen_q,
            "max_seqlen_kv": max_seqlen_kv,
        }

    def flops(self):
        accum_flops = self.flops_bwd_func(
            self.B,
            self.max_seqlen_q,
            self.H_Q,
            self.max_seqlen_kv,
            self.H_KV,
            self.d_h_qk,
            self.d_h_v,
            self.param_details["causal"],
            self.param_details["flash_impl"],
        )
        if self.num_seqs_q > 1:
            accum_flops += (self.num_seqs_q - 1) * self.flops_bwd_func(
                self.B,
                (self.N_Q - self.max_seqlen_q) // (self.num_seqs_q - 1),
                self.H_Q,
                (self.N_KV - self.max_seqlen_kv) // (self.num_seqs_kv - 1),
                self.H_KV,
                self.d_h_qk,
                self.d_h_v,
                self.param_details["causal"],
                self.param_details["flash_impl"],
            )
        return accum_flops

    def bytes(self, bytes_per_element=None, kv_bytes_per_element=None):
        return self.bytes_bwd(bytes_per_element, kv_bytes_per_element)


class aten__scaled_dot_product_cudnn_attention(SDPA):

    @staticmethod
    def get_param_details(event):
        # the order of arguments for aten::_scaled_dot_product_cudnn_attention is:

        # query: Tensor
        # key: Tensor
        # value: Tensor
        # attn_bias: Optional[Tensor]
        # compute_log_sumexp: bool
        # dropout_p: float
        # is_causal: bool
        # return_debug_mask: bool
        # scale: Optional[float]
        input_dims = event["args"]["Input Dims"]
        concrete_inputs = event["args"]["Concrete Inputs"]
        q_shape, k_shape, v_shape = input_dims[0], input_dims[1], input_dims[2]
        bhnd_idx = 0, 1, 2, 3
        sdpa_cfg = extract_sdpa_cfg(q_shape, k_shape, v_shape, bhnd_idx)
        B, N_Q, H_Q, N_KV, H_KV, d_h_qk, d_h_v = (
            sdpa_cfg[key]
            for key in ["B", "N_Q", "H_Q", "N_KV", "H_KV", "d_h_qk", "d_h_v"]
        )

        dropout_p = optional_float(concrete_inputs[5])

        is_causal = (
            concrete_inputs[6].lower() == "true"
            if concrete_inputs[6] not in ("", "None")
            else False
        )

        dtype_A_B = tuple(event["args"]["Input type"][:2])

        return {
            "B": B,
            "N_Q": N_Q,
            "H_Q": H_Q,
            "N_KV": N_KV,
            "H_KV": H_KV,
            "d_h_qk": d_h_qk,
            "d_h_v": d_h_v,
            "dropout": dropout_p,
            "causal": is_causal,
            "flash_impl": False,
            "dtype_A_B": dtype_A_B,
        }


class aten__scaled_dot_product_efficient_attention(SDPA):
    # Seems to have the exact same signature as aten::_scaled_dot_product_cudnn_attention
    # Tensor query,
    # Tensor key,
    # Tensor value,
    # Tensor? attn_bias,
    # bool compute_log_sumexp,
    # float dropout_p=0.,
    # bool is_causal=False,
    # *,
    # float? scale=None

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        concrete_inputs = event["args"]["Concrete Inputs"]
        q_shape, k_shape, v_shape = input_dims[0], input_dims[1], input_dims[2]
        bhnd_idx = 0, 1, 2, 3
        sdpa_cfg = extract_sdpa_cfg(q_shape, k_shape, v_shape, bhnd_idx)
        B, N_Q, H_Q, N_KV, H_KV, d_h_qk, d_h_v = (
            sdpa_cfg[key]
            for key in ["B", "N_Q", "H_Q", "N_KV", "H_KV", "d_h_qk", "d_h_v"]
        )

        dropout_p = optional_float(concrete_inputs[5])

        is_causal = (
            concrete_inputs[6].lower() == "true"
            if concrete_inputs[6] not in ("", "None")
            else False
        )
        # scale = float(concrete_inputs[7]) if concrete_inputs[7] not in ('', 'None') else None

        dtype_A_B = tuple(event["args"]["Input type"][:2])

        return {
            "B": B,
            "N_Q": N_Q,
            "H_Q": H_Q,
            "N_KV": N_KV,
            "H_KV": H_KV,
            "d_h_qk": d_h_qk,
            "d_h_v": d_h_v,
            "dropout": dropout_p,
            "causal": is_causal,
            "flash_impl": False,
            "dtype_A_B": dtype_A_B,
        }


class aten__scaled_dot_product_flash_attention(SDPA):

    @staticmethod
    def get_param_details(event):
        # the order of arguments for aten::_scaled_dot_product_flash_attention is:
        # query: Tensor
        # key: Tensor
        # value: Tensor
        # dropout_p: float
        # is_causal: bool
        # return_debug_mask: bool
        # *
        # scale: Optional[float]
        input_dims = event["args"]["Input Dims"]
        concrete_inputs = event["args"]["Concrete Inputs"]
        q_shape, k_shape, v_shape = input_dims[0], input_dims[1], input_dims[2]
        bhnd_idx = 0, 1, 2, 3
        sdpa_cfg = extract_sdpa_cfg(q_shape, k_shape, v_shape, bhnd_idx)
        B, N_Q, H_Q, N_KV, H_KV, d_h_qk, d_h_v = (
            sdpa_cfg[key]
            for key in ["B", "N_Q", "H_Q", "N_KV", "H_KV", "d_h_qk", "d_h_v"]
        )
        dropout_p = optional_float(concrete_inputs[3])
        is_causal = (
            concrete_inputs[4].lower() == "true"
            if concrete_inputs[4] not in ("", "None")
            else False
        )
        # scale = float(concrete_inputs[5]) if concrete_inputs[5] not in ('', 'None') else None

        dtype_A_B = tuple(event["args"]["Input type"][:2])

        return {
            "B": B,
            "N_Q": N_Q,
            "H_Q": H_Q,
            "N_KV": N_KV,
            "H_KV": H_KV,
            "d_h_qk": d_h_qk,
            "d_h_v": d_h_v,
            "dropout": dropout_p,
            "causal": is_causal,
            "flash_impl": True,
            "dtype_A_B": dtype_A_B,
        }


class aiter__flash_attn_forward(SDPA):

    @staticmethod
    def get_param_details(event):
        # the order of arguments for aiter::_flash_attn_forward is:
        # q: torch.Tensor
        # k: torch.Tensor
        # v: torch.Tensor
        # dropout_p: float
        # softmax_scale: float
        # causal: bool
        # window_size_left: int
        # window_size_right: int
        # bias: Optional[torch.Tensor]
        # alibi_slopes: Optional[torch.Tensor]
        # return_lse: bool
        # return_softmax: bool
        input_dims = event["args"]["Input Dims"]
        concrete_inputs = event["args"]["Concrete Inputs"]
        q_shape, k_shape, v_shape = input_dims[0], input_dims[1], input_dims[2]
        bhnd_idx = 0, 2, 1, 3
        sdpa_cfg = extract_sdpa_cfg(q_shape, k_shape, v_shape, bhnd_idx)
        B, N_Q, H_Q, N_KV, H_KV, d_h_qk, d_h_v = (
            sdpa_cfg[key]
            for key in ["B", "N_Q", "H_Q", "N_KV", "H_KV", "d_h_qk", "d_h_v"]
        )
        dropout_p = optional_float(concrete_inputs[3])
        is_causal = (
            concrete_inputs[5].lower() == "true"
            if concrete_inputs[5] not in ("", "None")
            else False
        )

        return {
            "B": B,
            "N_Q": N_Q,
            "H_Q": H_Q,
            "N_KV": N_KV,
            "H_KV": H_KV,
            "d_h_qk": d_h_qk,
            "d_h_v": d_h_v,
            "dropout": dropout_p,
            "causal": is_causal,
            "flash_impl": True,
        }


class aiter__flash_attn_backward(SDPA):
    category = "SDPA_bwd"

    @staticmethod
    def get_param_details(event):
        # the order of arguments for aiter::_flash_attn_backward is:
        # q: torch.Tensor
        # k: torch.Tensor
        # v: torch.Tensor
        # dropout_p: float
        # softmax_scale: float
        # causal: bool
        # window_size_left: int
        # window_size_right: int
        # bias: Optional[torch.Tensor]
        # alibi_slopes: Optional[torch.Tensor]
        # return_lse: bool
        # return_softmax: bool
        input_dims = event["args"]["Input Dims"]
        concrete_inputs = event["args"]["Concrete Inputs"]
        q_shape, k_shape, v_shape = input_dims[0], input_dims[1], input_dims[2]
        bhnd_idx = 0, 2, 1, 3
        sdpa_cfg = extract_sdpa_cfg(q_shape, k_shape, v_shape, bhnd_idx)
        B, N_Q, H_Q, N_KV, H_KV, d_h_qk, d_h_v = (
            sdpa_cfg[key]
            for key in ["B", "N_Q", "H_Q", "N_KV", "H_KV", "d_h_qk", "d_h_v"]
        )
        dropout_p = optional_float(concrete_inputs[10])
        is_causal = (
            concrete_inputs[12].lower() == "true"
            if concrete_inputs[12] not in ("", "None")
            else False
        )

        return {
            "B": B,
            "N_Q": N_Q,
            "H_Q": H_Q,
            "N_KV": N_KV,
            "H_KV": H_KV,
            "d_h_qk": d_h_qk,
            "d_h_v": d_h_v,
            "dropout": dropout_p,
            "causal": is_causal,
            "flash_impl": True,
        }

    def flops(self):
        return self.flops_bwd()

    def bytes(self, bytes_per_element=None, kv_bytes_per_element=None):
        return self.bytes_bwd(bytes_per_element, kv_bytes_per_element)


class flash_attn_v3_forward(SDPA):

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        concrete_inputs = event["args"]["Concrete Inputs"]
        q_shape, k_shape, v_shape = input_dims[0], input_dims[1], input_dims[2]
        bhnd_idx = 0, 2, 1, 3
        sdpa_cfg = extract_sdpa_cfg(q_shape, k_shape, v_shape, bhnd_idx)
        B, N_Q, H_Q, N_KV, H_KV, d_h_qk, d_h_v = (
            sdpa_cfg[key]
            for key in ["B", "N_Q", "H_Q", "N_KV", "H_KV", "d_h_qk", "d_h_v"]
        )
        dropout_p = 0.0  # dropout currently not implemented
        is_causal = (
            concrete_inputs[24].lower() == "true"
            if concrete_inputs[24] not in ("", "None")
            else False
        )

        return {
            "B": B,
            "N_Q": N_Q,
            "H_Q": H_Q,
            "N_KV": N_KV,
            "H_KV": H_KV,
            "d_h_qk": d_h_qk,
            "d_h_v": d_h_v,
            "dropout": dropout_p,
            "causal": is_causal,
            "flash_impl": True,
        }


class aiter__fmha_v3_forward(SDPA):
    qkv_input_idx = (1, 2, 3)

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        concrete_inputs = event["args"]["Concrete Inputs"]
        q_shape, k_shape, v_shape = input_dims[1], input_dims[2], input_dims[3]
        bhnd_idx = 0, 2, 1, 3
        sdpa_cfg = extract_sdpa_cfg(q_shape, k_shape, v_shape, bhnd_idx)
        B, N_Q, H_Q, N_KV, H_KV, d_h_qk, d_h_v = (
            sdpa_cfg[key]
            for key in ["B", "N_Q", "H_Q", "N_KV", "H_KV", "d_h_qk", "d_h_v"]
        )
        dropout_p = optional_float(concrete_inputs[4])
        is_causal = (
            concrete_inputs[6].lower() == "true"
            if concrete_inputs[6] not in ("", "None")
            else False
        )

        return {
            "B": B,
            "N_Q": N_Q,
            "H_Q": H_Q,
            "N_KV": N_KV,
            "H_KV": H_KV,
            "d_h_qk": d_h_qk,
            "d_h_v": d_h_v,
            "dropout": dropout_p,
            "causal": is_causal,
            "flash_impl": True,
        }


class aiter__fmha_v3_backward(SDPA):
    category = "SDPA_bwd"
    qkv_input_idx = (1, 2, 3)

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        concrete_inputs = event["args"]["Concrete Inputs"]
        q_shape, k_shape, v_shape = input_dims[1], input_dims[2], input_dims[3]
        bhnd_idx = 0, 2, 1, 3
        sdpa_cfg = extract_sdpa_cfg(q_shape, k_shape, v_shape, bhnd_idx)
        B, N_Q, H_Q, N_KV, H_KV, d_h_qk, d_h_v = (
            sdpa_cfg[key]
            for key in ["B", "N_Q", "H_Q", "N_KV", "H_KV", "d_h_qk", "d_h_v"]
        )
        dropout_p = optional_float(concrete_inputs[7])
        is_causal = (
            concrete_inputs[9].lower() == "true"
            if concrete_inputs[9] not in ("", "None")
            else False
        )

        return {
            "B": B,
            "N_Q": N_Q,
            "H_Q": H_Q,
            "N_KV": N_KV,
            "H_KV": H_KV,
            "d_h_qk": d_h_qk,
            "d_h_v": d_h_v,
            "dropout": dropout_p,
            "causal": is_causal,
            "flash_impl": True,
        }

    def flops(self):
        return self.flops_bwd()

    def bytes(self, bytes_per_element=None, kv_bytes_per_element=None):
        return self.bytes_bwd(bytes_per_element, kv_bytes_per_element)


def _parse_aiter_mha_fwd_args(event):
    """Shared parser for aiter::mha_fwd and aiter::fmha_v3_fwd.

    Both ops share the same argument layout:
      q[0], k[1], v[2] — raw shape (B, N, H, d_h) in bnhd order;
      bhnd_idx=(0,2,1,3) extracts B, H, N, d_h from the bnhd tuple.
      dropout_p[3], softmax_scale[4], is_causal[5].
    """
    input_dims = event["args"]["Input Dims"]
    concrete_inputs = event["args"]["Concrete Inputs"]
    q_shape, k_shape, v_shape = input_dims[0], input_dims[1], input_dims[2]
    bhnd_idx = 0, 2, 1, 3
    sdpa_cfg = extract_sdpa_cfg(q_shape, k_shape, v_shape, bhnd_idx)
    B, N_Q, H_Q, N_KV, H_KV, d_h_qk, d_h_v = (
        sdpa_cfg[key] for key in ["B", "N_Q", "H_Q", "N_KV", "H_KV", "d_h_qk", "d_h_v"]
    )
    dropout_p = optional_float(concrete_inputs[3])
    is_causal = (
        concrete_inputs[5].lower() == "true"
        if concrete_inputs[5] not in ("", "None")
        else False
    )
    return {
        "B": B,
        "N_Q": N_Q,
        "H_Q": H_Q,
        "N_KV": N_KV,
        "H_KV": H_KV,
        "d_h_qk": d_h_qk,
        "d_h_v": d_h_v,
        "dropout": dropout_p,
        "causal": is_causal,
        "flash_impl": True,
    }


class aiter__mha_fwd(SDPA):
    # aiter::mha_fwd(q, k, v, dropout_p, softmax_scale, is_causal, ...)
    # Raw tensor shape (B, N, H, d_h) in bnhd order; bhnd_idx=(0,2,1,3) extracts B,H,N,d_h.

    @staticmethod
    def get_param_details(event):
        return _parse_aiter_mha_fwd_args(event)


class aiter__fmha_v3_fwd(SDPA):
    # aiter::fmha_v3_fwd(q, k, v, dropout_p, softmax_scale, is_causal, ...)
    # Same argument layout as aiter::mha_fwd — raw shape (B, N, H, d_h) in bnhd order.

    @staticmethod
    def get_param_details(event):
        return _parse_aiter_mha_fwd_args(event)


# aiter MHA v4 operand formats (aiter.ops.mha_v4.AttentionFormat IDs): the
# precision each runs at and the bytes of one logical element.
_AITER_MHA_V4_FORMATS = {
    0: ("fp32", 4),
    1: ("fp16", 2),
    2: ("bf16", 2),
    3: ("fp8", 1),
    4: ("fp8", 1),
    5: ("fp8", 1),
    6: ("fp8", 1),
    7: ("fp6", 0.75),
    8: ("fp6", 0.75),
    9: ("fp4", 0.5),
    10: ("int8", 1),
    11: ("int8", 1),
    12: ("int4", 0.5),
    13: ("int4", 0.5),
}


class aiter__fmha_v4_fwd(SDPA):
    """
    aiter::_fmha_v4_fwd(q, k, v, q_descale, k_descale, v_descale, out,
    q_format, k_format, v_format, v_pack, q_scale_mode, k_scale_mode,
    v_scale_mode, softmax_scale[, seqlens_k, lse, causal_block, kv_splits])

    Tensors are (B, N, H, d_h). Packed formats (fp4, fp6, int4) shorten the
    last dimension of q, k and v, so the head dim comes from ``out``; MHA v4
    uses one head dim for Q/K and V. The format IDs, not the traced dtypes,
    give the precision and the bytes per element of q, k and v. A descale
    counts as traced when its scale mode is set (aiter passes q, k or v in an
    unused slot), and so do out and lse: with KV splits, out holds batch x
    splits partial rows, merged by a separate op. Releases whose op ends at
    softmax_scale have no causal mask. The padding behind seqlens_k is not
    modelled: a trace records its shape, not the lengths.
    """

    @staticmethod
    def get_param_details(event):
        args = event["args"]
        input_dims, concrete_inputs = args["Input Dims"], args["Concrete Inputs"]
        d_h = input_dims[6][3]
        q_shape = list(input_dims[0][:3]) + [d_h]
        kv_shape = list(input_dims[1][:3]) + [d_h]
        sdpa_cfg = extract_sdpa_cfg(q_shape, kv_shape, kv_shape, (0, 2, 1, 3))
        q_fmt, k_fmt, v_fmt = (
            _AITER_MHA_V4_FORMATS[int(concrete_inputs[i])] for i in (7, 8, 9)
        )
        causal_block = (
            int(concrete_inputs[17])
            if len(concrete_inputs) > 17 and concrete_inputs[17]
            else 0
        )
        return {
            **sdpa_cfg,
            "dropout": 0.0,
            "causal": causal_block > 0,
            "flash_impl": True,
            "formats": (q_fmt[0], k_fmt[0], v_fmt[0]),
            "bytes_per_element": (
                q_fmt[1],
                k_fmt[1],
                v_fmt[1],
                name2bpe(args["Input type"][6]),
            ),
        }

    def get_compute_precision(self):
        # QK^T runs at K's precision and PV at V's: the narrower one's peak
        # keeps the roofline time a lower bound.
        _, k_bpe, v_bpe, _ = self.param_details["bytes_per_element"]
        _, k_fmt, v_fmt = self.param_details["formats"]
        return k_fmt if k_bpe <= v_bpe else v_fmt

    def bytes(self, bytes_per_element=None, kv_bytes_per_element=None):
        if bytes_per_element is not None:
            return super().bytes(bytes_per_element, kv_bytes_per_element)
        q_bpe, k_bpe, v_bpe, _ = self.param_details["bytes_per_element"]
        q_elems = self.B * self.N_Q * self.H_Q * self.d_h_qk
        kv_elems = self.B * self.N_KV * self.H_KV * self.d_h_qk
        args = self.event["args"]
        dims, types = args["Input Dims"], args["Input type"]
        modes = args["Concrete Inputs"][11:14]
        scaled = [i for i, mode in zip((3, 4, 5), modes) if int(mode or 0)]
        traced = sum(
            prod(dims[i]) * name2bpe(types[i])
            for i in (*scaled, 6, 16)
            if i < len(types) and name2bpe(types[i])
        )
        return q_elems * q_bpe + kv_elems * (k_bpe + v_bpe) + traced


class aiter__mha_bwd(SDPA):
    # aiter::mha_bwd(dout, q, k, v, out, softmax_lse, dropout_p, softmax_scale, is_causal, ...)
    # q[1], k[2], v[3] — raw shape (B, N, H, d_h) in bnhd order; bhnd_idx=(0,2,1,3) extracts B,H,N,d_h.

    category = "SDPA_bwd"
    qkv_input_idx = (1, 2, 3)

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        concrete_inputs = event["args"]["Concrete Inputs"]
        q_shape, k_shape, v_shape = input_dims[1], input_dims[2], input_dims[3]
        bhnd_idx = 0, 2, 1, 3
        sdpa_cfg = extract_sdpa_cfg(q_shape, k_shape, v_shape, bhnd_idx)
        B, N_Q, H_Q, N_KV, H_KV, d_h_qk, d_h_v = (
            sdpa_cfg[key]
            for key in ["B", "N_Q", "H_Q", "N_KV", "H_KV", "d_h_qk", "d_h_v"]
        )
        dropout_p = optional_float(concrete_inputs[6])
        is_causal = (
            concrete_inputs[8].lower() == "true"
            if concrete_inputs[8] not in ("", "None")
            else False
        )
        return {
            "B": B,
            "N_Q": N_Q,
            "H_Q": H_Q,
            "N_KV": N_KV,
            "H_KV": H_KV,
            "d_h_qk": d_h_qk,
            "d_h_v": d_h_v,
            "dropout": dropout_p,
            "causal": is_causal,
            "flash_impl": True,
        }

    def flops(self):
        return self.flops_bwd()

    def bytes(self, bytes_per_element=None, kv_bytes_per_element=None):
        return self.bytes_bwd(bytes_per_element, kv_bytes_per_element)


class aiter__fmha_v3_bwd(SDPA):
    """Perf model for ``aiter::fmha_v3_bwd`` (non-varlen). Issue #590.

    Same argument layout as ``aiter::mha_bwd``:
        dout[0], q[1], k[2], v[3], out[4], softmax_lse[5],
        dropout_p[6], softmax_scale[7], is_causal[8], ...
    Tensors are in raw (B, N, H, d_h) layout (bnhd); bhnd_idx=(0,2,1,3) extracts
    B, H, N, d_h. Mirrors :class:`aiter__mha_bwd`.
    """

    category = "SDPA_bwd"
    qkv_input_idx = (1, 2, 3)

    @staticmethod
    def get_param_details(event):
        return aiter__mha_bwd.get_param_details(event)

    def flops(self):
        return self.flops_bwd()

    def bytes(self, bytes_per_element=None, kv_bytes_per_element=None):
        return self.bytes_bwd(bytes_per_element, kv_bytes_per_element)


def _parse_aiter_fmha_v3_varlen_fwd_args(event, tensor_offset=0):
    """Shared parser for ``aiter::(wrapper_)fmha_v3_varlen_fwd``. Issue #650 / #290.

    Direct variant (``aiter::fmha_v3_varlen_fwd``, ``tensor_offset=0``):
        Input Dims: q[0], k[1], v[2], cu_seqlens_q[3], cu_seqlens_k[4], scalars...
        Concrete Inputs: ..., max_seqlen_q[5], max_seqlen_k[6], min_seqlen_q[7],
                         dropout_p[8], softmax_scale[9], logits_soft_cap[10],
                         is_causal[11], ...

    Wrapper variant (``aiter::wrapper_fmha_v3_varlen_fwd``, ``tensor_offset=1``):
        Extra leading ``out`` tensor — all indices shift by +1. Mirrors the
        precedent set by ``aiter__fmha_v3_forward`` vs ``aiter__fmha_v3_fwd``.

    Q/K/V are packed varlen tensors in (T, H, d_h) layout. Cross-attention is
    supported: K/V may have different T than Q.
    """
    input_dims = event["args"]["Input Dims"]
    input_types = event["args"].get("Input type", [])
    concrete_inputs = event["args"]["Concrete Inputs"]

    q_idx = tensor_offset + 0
    k_idx = tensor_offset + 1
    v_idx = tensor_offset + 2
    cu_q_idx = tensor_offset + 3
    cu_k_idx = tensor_offset + 4
    scalar_base = tensor_offset + 5
    max_q_idx = scalar_base + 0
    max_kv_idx = scalar_base + 1
    dropout_idx = scalar_base + 3
    causal_idx = scalar_base + 6

    q_shape, k_shape, v_shape = (
        input_dims[q_idx],
        input_dims[k_idx],
        input_dims[v_idx],
    )
    dtype_A_B = (
        input_types[q_idx] if q_idx < len(input_types) else None,
        input_types[k_idx] if k_idx < len(input_types) else None,
    )
    hnd_idx = 1, 0, 2  # (T, H, d_h) layout
    sdpa_cfg = extract_sdpa_varlen_cfg(q_shape, k_shape, v_shape, hnd_idx)
    B, N_Q, H_Q, N_KV, H_KV, d_h_qk, d_h_v = (
        sdpa_cfg[key] for key in ["B", "N_Q", "H_Q", "N_KV", "H_KV", "d_h_qk", "d_h_v"]
    )

    cu_q_dim = input_dims[cu_q_idx] if cu_q_idx < len(input_dims) else []
    cu_k_dim = input_dims[cu_k_idx] if cu_k_idx < len(input_dims) else []
    num_seqs_q = cu_q_dim[0] - 1 if cu_q_dim else 1
    num_seqs_kv = cu_k_dim[0] - 1 if cu_k_dim else 1

    def _f(idx, default):
        v = concrete_inputs[idx] if idx < len(concrete_inputs) else ""
        if v in ("", "None"):
            return default
        try:
            return float(v)
        except (ValueError, TypeError):
            return default

    max_seqlen_q = _f(max_q_idx, float(N_Q))
    max_seqlen_kv = _f(max_kv_idx, float(N_KV))
    dropout = _f(dropout_idx, 0.0)
    causal = False
    if causal_idx < len(concrete_inputs):
        cv = concrete_inputs[causal_idx]
        if cv not in ("", "None"):
            causal = cv.lower() == "true"

    return {
        "B": B,
        "N_Q": N_Q,
        "H_Q": H_Q,
        "N_KV": N_KV,
        "H_KV": H_KV,
        "d_h_qk": d_h_qk,
        "d_h_v": d_h_v,
        "dropout": dropout,
        "causal": causal,
        "flash_impl": True,
        "num_seqs_q": num_seqs_q,
        "num_seqs_kv": num_seqs_kv,
        "max_seqlen_q": max_seqlen_q,
        "max_seqlen_kv": max_seqlen_kv,
        "dtype_A_B": dtype_A_B,
    }


def _parse_aiter_fmha_v3_varlen_bwd_args(event, tensor_offset=0):
    """Shared parser for ``aiter::(wrapper_)fmha_v3_varlen_bwd``. Issue #650.

    Direct variant (``aiter::fmha_v3_varlen_bwd``, ``tensor_offset=0``):
        Input Dims: dout[0], q[1], k[2], v[3], out[4], softmax_lse[5],
                    cu_seqlens_q[6], cu_seqlens_k[7], scalars...
        Concrete Inputs: ..., max_seqlen_q[8], max_seqlen_k[9],
                         dropout_p[10], softmax_scale[11], is_causal[12], ...

    Wrapper variant (``aiter::wrapper_fmha_v3_varlen_bwd``, ``tensor_offset=1``):
        Extra leading tensor — all indices shift by +1.

    Q/K/V are packed varlen tensors in (T, H, d_h) layout; cross-attention with
    differing N_Q vs N_KV is supported.
    """
    input_dims = event["args"]["Input Dims"]
    input_types = event["args"].get("Input type", [])
    concrete_inputs = event["args"]["Concrete Inputs"]

    q_idx = tensor_offset + 1
    k_idx = tensor_offset + 2
    v_idx = tensor_offset + 3
    cu_q_idx = tensor_offset + 6
    cu_k_idx = tensor_offset + 7
    scalar_base = tensor_offset + 8
    max_q_idx = scalar_base + 0
    max_kv_idx = scalar_base + 1
    dropout_idx = scalar_base + 2
    causal_idx = scalar_base + 4

    q_shape, k_shape, v_shape = (
        input_dims[q_idx],
        input_dims[k_idx],
        input_dims[v_idx],
    )
    dtype_A_B = (
        input_types[q_idx] if q_idx < len(input_types) else None,
        input_types[k_idx] if k_idx < len(input_types) else None,
    )
    hnd_idx = 1, 0, 2  # (T, H, d_h) layout
    sdpa_cfg = extract_sdpa_varlen_cfg(q_shape, k_shape, v_shape, hnd_idx)
    B, N_Q, H_Q, N_KV, H_KV, d_h_qk, d_h_v = (
        sdpa_cfg[key] for key in ["B", "N_Q", "H_Q", "N_KV", "H_KV", "d_h_qk", "d_h_v"]
    )

    cu_q_dim = input_dims[cu_q_idx] if cu_q_idx < len(input_dims) else []
    cu_k_dim = input_dims[cu_k_idx] if cu_k_idx < len(input_dims) else []
    num_seqs_q = cu_q_dim[0] - 1 if cu_q_dim else 1
    num_seqs_kv = cu_k_dim[0] - 1 if cu_k_dim else 1

    def _f(idx, default):
        v = concrete_inputs[idx] if idx < len(concrete_inputs) else ""
        if v in ("", "None"):
            return default
        try:
            return float(v)
        except (ValueError, TypeError):
            return default

    max_seqlen_q = _f(max_q_idx, float(N_Q))
    max_seqlen_kv = _f(max_kv_idx, float(N_KV))
    dropout = _f(dropout_idx, 0.0)
    causal = False
    if causal_idx < len(concrete_inputs):
        cv = concrete_inputs[causal_idx]
        if cv not in ("", "None"):
            causal = cv.lower() == "true"

    return {
        "B": B,
        "N_Q": N_Q,
        "H_Q": H_Q,
        "N_KV": N_KV,
        "H_KV": H_KV,
        "d_h_qk": d_h_qk,
        "d_h_v": d_h_v,
        "dropout": dropout,
        "causal": causal,
        "flash_impl": True,
        "num_seqs_q": num_seqs_q,
        "num_seqs_kv": num_seqs_kv,
        "max_seqlen_q": max_seqlen_q,
        "max_seqlen_kv": max_seqlen_kv,
        "dtype_A_B": dtype_A_B,
    }


class aiter__fmha_v3_varlen_fwd(SDPA):
    """Perf model for ``aiter::fmha_v3_varlen_fwd``. Issue #650.

    Varlen forward attention used in diffusion training (Wan 2.x) and inference
    (sglang / vLLM). Q/K/V in (T, H, d_h) packed layout, sequence boundaries
    in cu_seqlens. Shape-based FLOPs use ``SDPA.flops_func`` with
    ``N_Q = max_seqlen_q``, ``N_KV = max_seqlen_kv`` (lower-bound estimate when
    multiple varlen sequences are present).

    Replaces the annotation-only path in
    ``extensions.attention_perf_model_extensions.aiter_fmha_v3_varlen_fwd`` for
    training traces; that extension class continues to exist for sglang/vLLM
    inference flows that inject chunk annotations.
    """

    def __init__(self, event, arch=None):
        super().__init__(event, arch)
        self.num_seqs_q = self.param_details["num_seqs_q"]
        self.num_seqs_kv = self.param_details["num_seqs_kv"]
        self.max_seqlen_q = self.param_details["max_seqlen_q"]
        self.max_seqlen_kv = self.param_details["max_seqlen_kv"]

    @staticmethod
    def get_param_details(event):
        return _parse_aiter_fmha_v3_varlen_fwd_args(event, tensor_offset=0)

    def flops(self):
        # Varlen FLOPs accumulator (mirrors ``flash_attention_varlen_forward``):
        # the B and S dimensions are collapsed into a single packed T axis with
        # ``num_seqs_q`` variable-length sequences whose exact per-sequence
        # lengths are not in the trace. We estimate as one ``max_seqlen``
        # sequence plus ``num_seqs - 1`` equal-length sequences whose lengths
        # average to ``(N - max_seqlen) / (num_seqs - 1)`` (lower bound: the
        # max-length sequence dominates the N^2 term).
        accum_flops = self.flops_func(
            self.B,
            self.max_seqlen_q,
            self.H_Q,
            self.max_seqlen_kv,
            self.H_KV,
            self.d_h_qk,
            self.d_h_v,
            self.param_details["causal"],
        )
        if self.num_seqs_q > 1:
            accum_flops += (self.num_seqs_q - 1) * self.flops_func(
                self.B,
                (self.N_Q - self.max_seqlen_q) // (self.num_seqs_q - 1),
                self.H_Q,
                (self.N_KV - self.max_seqlen_kv) // (self.num_seqs_kv - 1),
                self.H_KV,
                self.d_h_qk,
                self.d_h_v,
                self.param_details["causal"],
            )
        return accum_flops


class aiter__fmha_v3_varlen_forward(SDPA):
    """Perf model for ``aiter::wrapper_fmha_v3_varlen_fwd``. Issue #290.

    Same kernel as :class:`aiter__fmha_v3_varlen_fwd` accessed via the Python
    wrapper layer; the wrapper traces an extra leading ``out`` tensor, so all
    arg indices shift by +1.
    """

    qkv_input_idx = (1, 2, 3)

    def __init__(self, event, arch=None):
        super().__init__(event, arch)
        self.num_seqs_q = self.param_details["num_seqs_q"]
        self.num_seqs_kv = self.param_details["num_seqs_kv"]
        self.max_seqlen_q = self.param_details["max_seqlen_q"]
        self.max_seqlen_kv = self.param_details["max_seqlen_kv"]

    @staticmethod
    def get_param_details(event):
        return _parse_aiter_fmha_v3_varlen_fwd_args(event, tensor_offset=1)

    def flops(self):
        # See note on ``aiter__fmha_v3_varlen_fwd.flops()``.
        accum_flops = self.flops_func(
            self.B,
            self.max_seqlen_q,
            self.H_Q,
            self.max_seqlen_kv,
            self.H_KV,
            self.d_h_qk,
            self.d_h_v,
            self.param_details["causal"],
        )
        if self.num_seqs_q > 1:
            accum_flops += (self.num_seqs_q - 1) * self.flops_func(
                self.B,
                (self.N_Q - self.max_seqlen_q) // (self.num_seqs_q - 1),
                self.H_Q,
                (self.N_KV - self.max_seqlen_kv) // (self.num_seqs_kv - 1),
                self.H_KV,
                self.d_h_qk,
                self.d_h_v,
                self.param_details["causal"],
            )
        return accum_flops


class aiter__fmha_v3_varlen_bwd(SDPA):
    """Perf model for ``aiter::fmha_v3_varlen_bwd``. Issue #650.

    Varlen backward attention. Q/K/V in (T, H, d_h) packed layout, dout at
    Input Dims[0], cu_seqlens at [6]/[7]. FLOPs use ``SDPA.flops_bwd_func`` with
    ``flash_impl=True`` (recompute QK + 4 GEMMs ⇒ 5/2 × forward FLOPs for the
    square N_Q=N_KV case). Cross-attention (N_Q ≠ N_KV) supported.
    """

    category = "SDPA_bwd"
    qkv_input_idx = (1, 2, 3)

    def __init__(self, event, arch=None):
        super().__init__(event, arch)
        self.num_seqs_q = self.param_details["num_seqs_q"]
        self.num_seqs_kv = self.param_details["num_seqs_kv"]
        self.max_seqlen_q = self.param_details["max_seqlen_q"]
        self.max_seqlen_kv = self.param_details["max_seqlen_kv"]

    @staticmethod
    def get_param_details(event):
        return _parse_aiter_fmha_v3_varlen_bwd_args(event, tensor_offset=0)

    def flops(self):
        # See note on ``aiter__fmha_v3_varlen_fwd.flops()``; the bwd FLOPs
        # identity ``bwd = 5/2 * fwd`` (square self-attn, flash_impl=True) is
        # baked into ``flops_bwd_func`` so the multi-seq accumulator stays
        # consistent with the fwd one.
        accum_flops = self.flops_bwd_func(
            self.B,
            self.max_seqlen_q,
            self.H_Q,
            self.max_seqlen_kv,
            self.H_KV,
            self.d_h_qk,
            self.d_h_v,
            self.param_details["causal"],
            self.param_details["flash_impl"],
        )
        if self.num_seqs_q > 1:
            accum_flops += (self.num_seqs_q - 1) * self.flops_bwd_func(
                self.B,
                (self.N_Q - self.max_seqlen_q) // (self.num_seqs_q - 1),
                self.H_Q,
                (self.N_KV - self.max_seqlen_kv) // (self.num_seqs_kv - 1),
                self.H_KV,
                self.d_h_qk,
                self.d_h_v,
                self.param_details["causal"],
                self.param_details["flash_impl"],
            )
        return accum_flops

    def bytes(self, bytes_per_element=None, kv_bytes_per_element=None):
        return self.bytes_bwd(bytes_per_element, kv_bytes_per_element)


class aiter__fmha_v3_varlen_backward(SDPA):
    """Perf model for ``aiter::wrapper_fmha_v3_varlen_bwd``. Issue #650.

    Same kernel as :class:`aiter__fmha_v3_varlen_bwd` accessed via the Python
    wrapper layer; tensor indices shift by +1 for the extra leading tensor.
    """

    category = "SDPA_bwd"
    qkv_input_idx = (2, 3, 4)

    def __init__(self, event, arch=None):
        super().__init__(event, arch)
        self.num_seqs_q = self.param_details["num_seqs_q"]
        self.num_seqs_kv = self.param_details["num_seqs_kv"]
        self.max_seqlen_q = self.param_details["max_seqlen_q"]
        self.max_seqlen_kv = self.param_details["max_seqlen_kv"]

    @staticmethod
    def get_param_details(event):
        return _parse_aiter_fmha_v3_varlen_bwd_args(event, tensor_offset=1)

    def flops(self):
        # See note on ``aiter__fmha_v3_varlen_bwd.flops()``.
        accum_flops = self.flops_bwd_func(
            self.B,
            self.max_seqlen_q,
            self.H_Q,
            self.max_seqlen_kv,
            self.H_KV,
            self.d_h_qk,
            self.d_h_v,
            self.param_details["causal"],
            self.param_details["flash_impl"],
        )
        if self.num_seqs_q > 1:
            accum_flops += (self.num_seqs_q - 1) * self.flops_bwd_func(
                self.B,
                (self.N_Q - self.max_seqlen_q) // (self.num_seqs_q - 1),
                self.H_Q,
                (self.N_KV - self.max_seqlen_kv) // (self.num_seqs_kv - 1),
                self.H_KV,
                self.d_h_qk,
                self.d_h_v,
                self.param_details["causal"],
                self.param_details["flash_impl"],
            )
        return accum_flops

    def bytes(self, bytes_per_element=None, kv_bytes_per_element=None):
        return self.bytes_bwd(bytes_per_element, kv_bytes_per_element)


class aten___flash_attention_forward(SDPA):
    """Perf model for ``aten::_flash_attention_forward``. Issue #650.

    PyTorch's dispatcher-level Flash-Attention forward (called by
    ``torch.nn.functional.scaled_dot_product_attention`` when the flash backend
    is selected). Mirrors :class:`aten__scaled_dot_product_flash_attention`.

    Signature (Input Dims / Concrete Inputs are parallel arrays):
        q[0], k[1], v[2], cum_seq_q[3], cum_seq_k[4],
        max_q[5], max_k[6], dropout_p[7], is_causal[8],
        return_debug_mask[9], scale[10], ...
    Q/K/V layout: (B, S, H, d_h); bhnd_idx=(0, 2, 1, 3) extracts B, H, N, d_h.
    """

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        input_types = event["args"].get("Input type", [])
        concrete_inputs = event["args"]["Concrete Inputs"]
        q_idx, k_idx, v_idx = 0, 1, 2
        q_shape, k_shape, v_shape = (
            input_dims[q_idx],
            input_dims[k_idx],
            input_dims[v_idx],
        )
        dtype_A_B = (
            input_types[q_idx] if q_idx < len(input_types) else None,
            input_types[k_idx] if k_idx < len(input_types) else None,
        )
        bhnd_idx = 0, 2, 1, 3
        sdpa_cfg = extract_sdpa_cfg(q_shape, k_shape, v_shape, bhnd_idx)
        B, N_Q, H_Q, N_KV, H_KV, d_h_qk, d_h_v = (
            sdpa_cfg[key]
            for key in ["B", "N_Q", "H_Q", "N_KV", "H_KV", "d_h_qk", "d_h_v"]
        )
        dropout_p = 0.0
        if len(concrete_inputs) > 7 and concrete_inputs[7] not in ("", "None"):
            try:
                dropout_p = float(concrete_inputs[7])
            except (ValueError, TypeError):
                pass
        is_causal = False
        if len(concrete_inputs) > 8 and concrete_inputs[8] not in ("", "None"):
            is_causal = concrete_inputs[8].lower() == "true"
        return {
            "B": B,
            "N_Q": N_Q,
            "H_Q": H_Q,
            "N_KV": N_KV,
            "H_KV": H_KV,
            "d_h_qk": d_h_qk,
            "d_h_v": d_h_v,
            "dropout": dropout_p,
            "causal": is_causal,
            "flash_impl": True,
            "dtype_A_B": dtype_A_B,
        }


class vllm_unified_attention_with_output(SDPA):

    @staticmethod
    def get_param_details(event):
        annotation = str(event.get("annotation"))
        if annotation == "NA":
            raise NotImplementedError(
                "VLLM attention without annotation is not supported"
            )
        requests = annotation.replace("(", "_").replace(")", "_").split("_")
        if len(requests) < 8:
            raise NotImplementedError(
                "VLLM attention without annotation is not supported"
            )
        input_dims = event["args"]["Input Dims"]

        q_shape, k_shape, _v_shape = input_dims[0], input_dims[1], input_dims[3]
        B = 1
        N_Q, H_Q, d_h_qk = q_shape
        N_KV, H_KV, d_h_v = k_shape
        dropout_p = 0.0
        is_causal = False

        return {
            "B": B,
            "N_Q": N_Q,
            "H_Q": H_Q,
            "N_KV": N_KV,
            "H_KV": H_KV,
            "d_h_qk": d_h_qk,
            "d_h_v": d_h_v,
            "dropout": dropout_p,
            "causal": is_causal,
            "flash_impl": True,
            "sum_ctx_tokens": int(requests[3]),
            "sum_ctx_squared_tokens": int(requests[4]),
            "sum_gen_tokens": int(requests[8]),
        }

    def flops(self):
        # prefill part
        if self.param_details["sum_ctx_tokens"] == 0:
            raise NotImplementedError(
                "Roofline for pure generation phase is not defined"
            )
        ctx_flops_qk = self.H_Q * (
            2 * self.param_details["sum_ctx_squared_tokens"] * self.d_h_qk
        )
        ctx_flops_pv = self.H_Q * (
            2 * self.param_details["sum_ctx_squared_tokens"] * self.d_h_v
        )
        # Generation tokens
        ## ToDo: Add seqlen for KV
        gen_flops_qk = self.H_Q * (
            2 * self.param_details["sum_gen_tokens"] * self.d_h_qk
        )
        gen_flops_pv = self.H_Q * (
            2 * self.param_details["sum_gen_tokens"] * self.d_h_v
        )

        return ctx_flops_qk + ctx_flops_pv + gen_flops_qk + gen_flops_pv

    def bytes_func_vllm(
        self,
        B,
        N_Q,
        H_Q,
        N_KV,
        H_KV,
        d_h_qk,
        d_h_v,
        causal,
        bytes_per_element,
        kv_bytes_per_element=None,
    ):
        # Prefill moves (Q + Out) * bytes_per_element + (K + V) * kv_bpe, with
        # Q, Out, K and V counted over the context tokens. See SDPA.bytes_func.
        kv_bpe = (
            bytes_per_element if kv_bytes_per_element is None else kv_bytes_per_element
        )
        ## Prefill
        elems_q_read = B * self.param_details["sum_ctx_tokens"] * H_Q * d_h_qk
        elems_k_read = B * self.param_details["sum_ctx_tokens"] * H_KV * d_h_qk
        elems_v_read = B * self.param_details["sum_ctx_tokens"] * H_KV * d_h_v
        elems_out_write = B * self.param_details["sum_ctx_tokens"] * H_Q * d_h_v
        total_bytes_moved = (elems_q_read + elems_out_write) * bytes_per_element + (
            elems_k_read + elems_v_read
        ) * kv_bpe
        # Decode - this will not be used as needs additional information from vLLM engine

        # elems_q_read = B * 1 * self.param_details["sum_gen_tokens"] * H_Q * d_h_qk
        # elems_k_read = B * 1024 * self.param_details["sum_gen_tokens"] * H_KV * d_h_qk
        # elems_v_read = B * 1024 * self.param_details["sum_gen_tokens"] * H_KV * d_h_v
        # elems_out_write = B * 1 * self.param_details["sum_gen_tokens"]*  H_Q * d_h_v
        # total_elems_moved += elems_q_read + elems_k_read + elems_v_read + elems_out_write
        return total_bytes_moved

    def bytes(self, bytes_per_element=None, kv_bytes_per_element=None):
        bytes_per_element, kv_bytes_per_element = self._resolve_bytes_per_element(
            bytes_per_element, kv_bytes_per_element
        )
        return self.bytes_func_vllm(
            self.B,
            self.N_Q,
            self.H_Q,
            self.N_KV,
            self.H_KV,
            self.d_h_qk,
            self.d_h_v,
            self.param_details["causal"],
            bytes_per_element,
            kv_bytes_per_element,
        )


class evoformer_attention(SDPA):
    # EvoformerAttention(Q, K, V, res_mask, pair_bias)
    # Q, K, V: [Batch, N_seq, N_res, Head, Dim] — N_seq is an MSA/template depth
    # dimension that is folded into the effective batch.  Attention is computed
    # over N_res for every (Batch, N_seq) slice; always non-causal.
    # res_mask  [Batch, N_seq, 1, 1, N_res] and
    # pair_bias [Batch, 1,     Head, N_res, N_res] are extra reads not counted
    # in the standard SDPA bytes formula.

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        input_types = event["args"].get("Input type", [])
        # Q is input 0: [Batch, N_seq, N_res, Head, Dim]
        q_shape = input_dims[0]
        B, N_seq, N_res, Head, Dim = q_shape
        dtype = input_types[0] if input_types else None
        return {
            "B": B * N_seq,
            "N_Q": N_res,
            "H_Q": Head,
            "N_KV": N_res,
            "H_KV": Head,
            "d_h_qk": Dim,
            "d_h_v": Dim,
            "causal": False,
            "flash_impl": False,
            "dtype_A_B": [dtype],
        }


class IndexedCopy:
    """Copy the rows an index selects. An embedding lookup is one producer of this.

    There are no multiply-adds. Bytes are the gathered rows read from the
    table, those same rows written out, and the index vector that selects
    them. Duplicate indices are not coalesced: each copy pays for its row again.

    ``kind`` selects how a trace event maps onto ``(tokens, hidden)``:

    * ``rows`` — ``aten::embedding`` and embedding-bag. The value tensor's
      last dimension is the row width and the index tensor counts rows.
    * ``index_select`` — one axis of the input is replaced by the index.
    * ``index`` — ``aten::index`` / ``aten::index_put``. Integer indices
      replace that many leading axes; the tail is the row that is copied.
      A trace that records the index list as an empty placeholder charges a
      read and a write of the indexed tensor.
    * ``gather`` — one gathered element per index element.
    * ``gathered`` — the value tensor is already the gathered result
      (embedding and index-select backward).
    """

    category = "IndexedCopy"
    bwd_category = None
    kind = "rows"
    # Forward reads the row and writes it. Dense backward also reads the
    # row it scatter-adds into.
    value_copies = 2
    count_all_index_tensors = False

    _INDEX_DTYPES = frozenset({"long int", "long", "int", "int32", "int64"})

    def __init__(self, event, arch=None, **kwargs):
        del kwargs
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)
        self.tokens = self.param_details["tokens"]
        self.hidden = self.param_details["hidden"]
        self.bpe_row = name2bpe(self.param_details["dtype_row"])
        self.bpe_index = name2bpe(self.param_details["dtype_index"])
        self.bpe_out = name2bpe(self.param_details["dtype_out"])
        if self.bpe_out is None:
            self.bpe_out = self.bpe_row

    @classmethod
    def get_param_details(cls, event):
        if cls.kind in {"index", "index_put"}:
            return cls._index_param_details(event)
        values, indices = cls._split_tensors(event)
        if not values or not indices:
            raise ValueError(f"{cls.__name__} needs a value tensor and an index tensor")
        value_shape, row_dtype = values[0]
        index_shape, index_dtype = indices[0]
        tokens = prod(index_shape)
        if cls.kind == "gather":
            hidden = 1
            out_dtype = row_dtype
            if len(values) > 1 and prod(values[1][0]) == tokens:
                out_dtype = values[1][1]
        elif cls.kind == "index_select":
            dim = cls._concrete_dim(event, len(value_shape))
            if value_shape[dim] == 0:
                hidden = 0
            else:
                gathered = prod(value_shape) // value_shape[dim] * tokens
                hidden = gathered // tokens if tokens else 0
            out_dtype = values[1][1] if len(values) > 1 else row_dtype
        elif cls.kind == "gathered":
            gathered = prod(value_shape)
            hidden = gathered // tokens if tokens else 0
            out_dtype = row_dtype
        else:
            hidden = value_shape[-1]
            out_dtype = row_dtype
        if cls.count_all_index_tensors:
            index_elems = sum(prod(shape) for shape, _dtype in indices)
        else:
            index_elems = tokens
        return {
            "tokens": tokens,
            "hidden": hidden,
            "index_elems": index_elems,
            "dtype_row": row_dtype,
            "dtype_index": index_dtype,
            "dtype_out": out_dtype,
        }

    @classmethod
    def _split_tensors(cls, event):
        args = event.get("args") or {}
        dims = args.get("Input Dims") or []
        types = args.get("Input type") or []
        values = []
        indices = []
        for i, shape in enumerate(dims):
            if not shape or not isinstance(shape, (list, tuple)):
                continue
            try:
                parsed = tuple(int(dim) for dim in shape)
            except (TypeError, ValueError):
                continue
            dtype = types[i] if i < len(types) else None
            if isinstance(dtype, str) and dtype.lower() in cls._INDEX_DTYPES:
                indices.append((parsed, dtype))
            else:
                values.append((parsed, dtype))
        return values, indices

    @staticmethod
    def _concrete_dim(event, rank):
        concrete = (event.get("args") or {}).get("Concrete Inputs") or []
        for item in concrete:
            if isinstance(item, int):
                dim = item
            elif isinstance(item, str) and item.strip().lstrip("-").isdigit():
                dim = int(item.strip())
            else:
                continue
            if dim < 0:
                dim += rank
            if 0 <= dim < rank:
                return dim
        return 0

    @classmethod
    def _index_param_details(cls, event):
        """``self[indices]`` or ``index_put(self, indices, values)``.

        A TensorList of indices is stored nested (``[[2, 128], []]``). Kineto
        often records that list as an empty placeholder, in which case the
        only known traffic is the indexed tensor itself.
        """
        args = event.get("args") or {}
        dims = args.get("Input Dims") or []
        types = args.get("Input type") or []
        tensors = []
        index_shapes = []
        index_dtype = None
        for i, shape in enumerate(dims):
            dtype = types[i] if i < len(types) else None
            nested = cls._tensor_list_shapes(shape)
            if nested is not None:
                index_shapes.extend(nested)
                if nested and index_dtype is None:
                    index_dtype = dtype if cls._is_index_dtype(dtype) else "long int"
                continue
            parsed = cls._flat_shape(shape)
            if parsed is None:
                continue
            tensors.append((parsed, dtype))
        if not tensors:
            raise ValueError(f"{cls.__name__} needs the tensor being indexed")
        # The first tensor is the table, even when it stores integers. Later
        # integer tensors are indices. ``index_put`` writes a values tensor
        # after the index list, and that tensor is an integer as often as not.
        value_shape, row_dtype = tensors[0]
        rest = tensors[1:]
        values_tensor = None
        if cls.kind == "index_put" and rest:
            values_tensor = rest[-1]
            rest = rest[:-1]
        for shape, dtype in rest:
            if cls._is_index_dtype(dtype) or not dtype:
                index_shapes.append(shape)
                if cls._is_index_dtype(dtype):
                    index_dtype = dtype
                elif index_dtype is None:
                    index_dtype = "long int"
        out_dtype = row_dtype
        if index_shapes:
            tokens = cls._broadcast_numel(index_shapes)
            index_elems = sum(prod(shape) for shape in index_shapes)
            if values_tensor is not None:
                out_dtype = values_tensor[1]
                gathered = prod(values_tensor[0])
            else:
                n_index = len(index_shapes)
                tail = value_shape[n_index:] if n_index < len(value_shape) else ()
                gathered = tokens * (prod(tail) if tail else 1)
            hidden = gathered // tokens if tokens else 0
        elif values_tensor is not None:
            # Indices were not recorded. The values tensor is the payload.
            tokens = prod(values_tensor[0])
            hidden = 1
            index_elems = 0
            index_dtype = "long int"
            out_dtype = values_tensor[1]
        else:
            # The index list was not recorded. Charge the indexed tensor.
            tokens = prod(value_shape)
            hidden = 1
            index_elems = 0
            index_dtype = "long int"
        copies = cls.value_copies
        if cls.kind == "index_put" and cls._accumulate(event):
            copies = 3
        return {
            "tokens": tokens,
            "hidden": hidden,
            "index_elems": index_elems,
            "dtype_row": row_dtype,
            "dtype_index": index_dtype,
            "dtype_out": out_dtype,
            "value_copies": copies,
        }

    @classmethod
    def _is_index_dtype(cls, dtype):
        return isinstance(dtype, str) and dtype.lower() in cls._INDEX_DTYPES

    @staticmethod
    def _flat_shape(shape):
        if not isinstance(shape, (list, tuple)) or not shape:
            return None
        if not all(
            isinstance(dim, (int, float)) and not isinstance(dim, bool) for dim in shape
        ):
            return None
        return tuple(int(dim) for dim in shape)

    @staticmethod
    def _tensor_list_shapes(shape):
        """Shapes inside a TensorList, or None when ``shape`` is not one.

        Empty entries are ``None`` indices (a slice) and are skipped.
        """
        if not isinstance(shape, (list, tuple)) or not shape:
            return None
        if all(
            isinstance(dim, (int, float)) and not isinstance(dim, bool) for dim in shape
        ):
            return None
        shapes = []
        for item in shape:
            if item in (None, [], (), ""):
                continue
            if not isinstance(item, (list, tuple)) or not item:
                return None
            if not all(
                isinstance(dim, (int, float)) and not isinstance(dim, bool)
                for dim in item
            ):
                return None
            shapes.append(tuple(int(dim) for dim in item))
        return shapes

    @staticmethod
    def _broadcast_numel(shapes):
        rank = max(len(shape) for shape in shapes)
        aligned = [(1,) * (rank - len(shape)) + tuple(shape) for shape in shapes]
        dims = []
        for axis in range(rank):
            sizes = [shape[axis] for shape in aligned]
            dims.append(max(sizes))
        return prod(dims)

    @staticmethod
    def _accumulate(event):
        concrete = (event.get("args") or {}).get("Concrete Inputs") or []
        if not concrete:
            return False
        last = concrete[-1]
        if isinstance(last, bool):
            return last
        return isinstance(last, str) and last.strip().lower() == "true"

    @staticmethod
    def flops_func(tokens, hidden):
        del tokens, hidden
        return 0

    def flops(self):
        return self.flops_func(self.tokens, self.hidden)

    def flops_bwd(self):
        return 0

    @staticmethod
    def bytes_func(
        tokens,
        hidden,
        row_bpe,
        index_bpe,
        out_bpe=None,
        index_elems=None,
        value_copies=2,
    ):
        if None in {row_bpe, index_bpe}:
            return None
        if out_bpe is None:
            out_bpe = row_bpe
        if index_elems is None:
            index_elems = tokens
        gathered = tokens * hidden
        if value_copies <= 2:
            payload = gathered * row_bpe + gathered * out_bpe
        else:
            payload = gathered * row_bpe + gathered * out_bpe * (value_copies - 1)
        return payload + index_elems * index_bpe

    def bytes(self):
        return self.bytes_func(
            self.tokens,
            self.hidden,
            self.bpe_row,
            self.bpe_index,
            out_bpe=self.bpe_out,
            index_elems=self.param_details["index_elems"],
            value_copies=self.param_details.get("value_copies", self.value_copies),
        )

    def bytes_bwd(self, bytes_per_element=None):
        row_bpe = bytes_per_element if bytes_per_element is not None else self.bpe_row
        out_bpe = bytes_per_element if bytes_per_element is not None else self.bpe_out
        return self.bytes_func(
            self.tokens,
            self.hidden,
            row_bpe,
            self.bpe_index,
            out_bpe=out_bpe,
            index_elems=self.param_details["index_elems"],
            value_copies=max(self.value_copies, 3),
        )

    def get_compute_precision(self):
        dtype = self.param_details.get("dtype_row")
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        return "vector"


class aten_embedding(IndexedCopy):
    """``aten::embedding(weight[V, H], indices[*]) -> [*, H]``."""


class aten_embedding_dense_backward(IndexedCopy):
    """Scatter-add of ``grad[* , H]`` into the table. Reads the grad row and
    reads plus writes the table row it updates."""

    kind = "rows"
    value_copies = 3


class aten_embedding_bag(IndexedCopy):
    """``embedding_bag(weight[V, H], indices[N], offsets[B])``. Offsets are
    extra index traffic; per-sample weights are not counted."""

    count_all_index_tensors = True


class aten_embedding_bag_dense_backward(aten_embedding_bag):
    value_copies = 3


class aten_index_select(IndexedCopy):
    """``index_select(input, dim, index)``. The selected slice is copied."""

    kind = "index_select"


class aten_index_select_backward(IndexedCopy):
    """Scatter of ``grad`` back to the selected input rows."""

    kind = "gathered"
    value_copies = 3


class aten_gather(IndexedCopy):
    """``gather``: one element read and written per index element.

    ``aten::embedding`` lowers to this in some builds. The index tensor then
    has the output shape, so the index traffic is one index per element
    rather than one index per row.
    """

    kind = "gather"


class aten_index(IndexedCopy):
    """``aten::index``: ``self[indices]``, including a TensorList of indices."""

    kind = "index"


class aten_index_put(IndexedCopy):
    """``index_put`` writes ``values`` at ``indices``. ``accumulate=True``
    re-reads the updated elements."""

    kind = "index_put"


class UnaryElementwise:
    category = "elementwise"
    bwd_category = None
    sheet_category = "UnaryElementwise"

    def __init__(self, event, arch=None, **kwargs):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)
        self.nelems = prod(self.param_details["op_shape"])
        self.dtype_in_out = self.param_details["dtype_in_out"]
        self.stride_input = self.param_details["stride_input"]
        self.stride_output = self.param_details["stride_output"]

        self.bpe_in = name2bpe(self.dtype_in_out[0])
        if self.dtype_in_out[1] is not None:
            self.bpe_out = name2bpe(self.dtype_in_out[1])
        else:
            # same as input
            self.bpe_out = self.bpe_in

    @staticmethod
    def flops_func(nelems, flops_per_elem=1):
        return flops_per_elem * nelems

    def flops(self):
        return self.flops_func(self.nelems)

    def get_compute_precision(self):
        """Return the compute precision for this operation."""
        dtype = self.dtype_in_out[0] if self.dtype_in_out else None
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        """Return the MAF type for this operation (vector for elementwise)."""
        return "vector"

    @staticmethod
    def bytes_func(nelems, bpe_in, bpe_out):
        if None in {bpe_in, bpe_out}:
            return None
        return nelems * bpe_in + nelems * bpe_out

    def bytes(self):
        return self.bytes_func(self.nelems, self.bpe_in, self.bpe_out)


class aten_unary_elementwise(UnaryElementwise):
    """A traced unary ATen op, priced per element from ``OP_FLOPS_PER_ELEM``."""

    def flops(self):
        return self.flops_func(self.nelems, op_flops_per_elem(self.event["name"]))

    @staticmethod
    def get_param_details(event):
        args_input_dims = event["args"]["Input Dims"]
        op_shape = tuple(args_input_dims[0])
        dtype_in = event["args"]["Input type"][0]
        stride_input = tuple(event["args"]["Input Strides"][0])
        if len(args_input_dims) > 1 and args_input_dims[1]:
            dtype_out = event["args"]["Input type"][1]
            stride_output = tuple(event["args"]["Input Strides"][1])
        else:
            dtype_out = None
            stride_output = None
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, dtype_out),
            "stride_input": stride_input,
            "stride_output": stride_output,
        }


class aten_pow(aten_unary_elementwise):
    """``aten::pow`` and ``aten::pow_``.

    ``Concrete Inputs[1]`` holds a scalar exponent. Tensor exponents leave it
    empty and pay the general ``exp(y * log(x))`` cost.
    """

    def flops(self):
        concrete = self.event["args"].get("Concrete Inputs") or ()
        try:
            exponent = float(concrete[1])
        except (IndexError, TypeError, ValueError):
            exponent = None
        return self.flops_func(self.nelems, pow_flops_per_elem(exponent))


class aten_gelu(aten_unary_elementwise):
    """``aten::gelu`` and ``aten::gelu_``; ``Concrete Inputs[1]`` is ``approximate``."""

    def flops(self):
        concrete = self.event["args"].get("Concrete Inputs") or ()
        approximate = concrete[1] if len(concrete) > 1 else ""
        op = "gelu_tanh" if "tanh" in str(approximate) else "gelu"
        return self.flops_func(self.nelems, op_flops_per_elem(op))


class aten_to(aten_unary_elementwise):
    """``aten::to`` and ``aten::_to_copy``: a dtype or device copy.

    No arithmetic. Bytes are the source width plus the destination width.
    ``Concrete Inputs[1]`` is the ``ScalarType`` ordinal of a dtype cast. A
    value that is not an ordinal keeps the source width, which is a same-dtype
    copy onto another device.
    """

    def __init__(self, event, arch=None, **kwargs):
        super().__init__(event, arch, **kwargs)
        concrete = (event.get("args") or {}).get("Concrete Inputs") or ()
        dest = scalar_type_bpe(concrete[1] if len(concrete) > 1 else None)
        if dest is not None:
            self.bpe_out = dest


class aten_fill(aten_unary_elementwise):
    """``aten::fill`` and ``aten::fill_``: write a constant.

    The constant is a kernel argument, so the store is all these ops do. The
    inherited read plus write would double the traffic. ``aten::zero_`` is left
    unmapped: it calls ``aten::fill_``, so mapping both lists one kernel twice.
    """

    def bytes(self):
        if self.bpe_out is None:
            return None
        return self.nelems * self.bpe_out


class aten_replication_pad(UnaryElementwise):
    category = "elementwise"
    sheet_category = "UnaryElementwise"

    @staticmethod
    def get_param_details(event):
        input_shape = tuple(event["args"]["Input Dims"][0])
        dtype = event["args"]["Input type"][0]
        stride_input = tuple(event["args"]["Input Strides"][0])

        # Parse padding from Concrete Inputs: '[left, right, ...]'
        pad_str = event["args"]["Concrete Inputs"][1]
        padding = [int(x) for x in pad_str.strip("[]").replace(" ", "").split(",")]

        # Compute output shape: padding is ordered innermost-first
        # e.g. 3d input (N,C,D,H,W) with padding [l,r,t,b,f,bk]:
        #   W -> W+l+r, H -> H+t+b, D -> D+f+bk
        output_shape = list(input_shape)
        num_spatial = len(padding) // 2
        for i in range(num_spatial):
            # padding pairs are innermost-first: pair 0 -> last dim (W),
            # pair 1 -> second-to-last (H), pair 2 -> third-to-last (D)
            dim_idx = len(input_shape) - 1 - i
            output_shape[dim_idx] += padding[2 * i] + padding[2 * i + 1]
        output_shape = tuple(output_shape)

        return {
            "input_shape": input_shape,
            "output_shape": output_shape,
            "padding": padding,
            "op_shape": output_shape,
            "dtype_in_out": (dtype, dtype),
            "stride_input": stride_input,
            "stride_output": None,
        }

    def bytes(self):
        """Input read + output write."""
        nelems_in = prod(self.param_details["input_shape"])
        nelems_out = self.nelems  # prod(output_shape) from base class
        return nelems_in * self.bpe_in + nelems_out * self.bpe_out


class aten_pad(aten_replication_pad):
    """``aten::pad`` copies the input into a padded buffer.

    No arithmetic. ``Concrete Inputs[1]`` holds the pad widths, innermost
    dimension first, the same order ``aten_replication_pad`` reads. Bytes read
    the input and write the padded output.
    """

    @staticmethod
    def flops_func(nelems):
        return 0


class aten_upsample_nearest(UnaryElementwise):
    # Nearest-neighbor upsampling (F.interpolate mode='nearest'), 1d/2d/3d.
    # Each output element copies the nearest input element — pure bandwidth-bound.
    # Output shape from Concrete Inputs[1], e.g. '[16, 240, 240]'.
    # bytes = nelems_in * bpe (read) + nelems_out * bpe (write).

    category = "elementwise"
    sheet_category = "UnaryElementwise"

    @staticmethod
    def get_param_details(event):
        input_shape = tuple(event["args"]["Input Dims"][0])
        dtype = event["args"]["Input type"][0]
        stride_input = tuple(event["args"]["Input Strides"][0])

        # Parse output spatial size from Concrete Inputs[1]: '[16, 240, 240]'
        out_spatial = ast.literal_eval(event["args"]["Concrete Inputs"][1])

        # Output shape: (N, C, *out_spatial)
        output_shape = input_shape[:2] + tuple(out_spatial)

        return {
            "input_shape": input_shape,
            "output_shape": output_shape,
            "op_shape": output_shape,
            "dtype_in_out": (dtype, dtype),
            "stride_input": stride_input,
            "stride_output": None,
        }

    def bytes(self):
        """Input read + output write."""
        nelems_in = prod(self.param_details["input_shape"])
        nelems_out = self.nelems  # prod(output_shape) from base class
        return nelems_in * self.bpe_in + nelems_out * self.bpe_out


class aten_upsample_bilinear(aten_upsample_nearest):
    # Bilinear 2d upsample. Same trace layout / bandwidth roofline as nearest
    # (inherited); only differs in per-output arithmetic: ~11 FLOPs/elem for the
    # 4-tap blend. Bandwidth-bound in practice.
    FLOP_PER_ELEM = 11

    def flops(self):
        return self.FLOP_PER_ELEM * self.nelems


class BinaryElementwise:
    category = "elementwise"
    bwd_category = None
    sheet_category = "BinaryElementwise"

    def __init__(self, event, arch=None, **kwargs):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)
        broadcast_shape = self.get_broadcast_shape(
            self.param_details["shape_in1"], self.param_details["shape_in2"]
        )
        self.nelems_in1 = prod(self.param_details["shape_in1"])
        self.nelems_in2 = prod(self.param_details["shape_in2"])
        self.nelems_out = prod(broadcast_shape)
        self.dtype_in1_in2_out = self.param_details["dtype_in1_in2_out"]
        self.stride_input1 = self.param_details["stride_input1"]
        self.stride_input2 = self.param_details["stride_input2"]
        self.stride_output = self.param_details["stride_output"]

        dtype_in1, dtype_in2, dtype_out = self.dtype_in1_in2_out
        self.bpe_in1 = name2bpe(dtype_in1)
        self.bpe_in2 = name2bpe(dtype_in2)
        self.bpe_out = self.output_bpe(
            self.param_details["shape_in1"],
            self.param_details["shape_in2"],
            self.bpe_in1,
            self.bpe_in2,
            dtype_out,
        )

    @staticmethod
    def output_bpe(shape_in1, shape_in2, bpe_in1, bpe_in2, dtype_out):
        """Bytes per element of the output: its own dtype when given, else the
        wider input when both inputs are tensors, else input 1's."""
        if dtype_out is not None:
            return name2bpe(dtype_out)
        if not (bpe_in1 and bpe_in2):
            return None
        if shape_in1 != () and shape_in2 != ():
            # cast to higher precision if both are tensors
            return max(bpe_in1, bpe_in2)
        return bpe_in1

    @staticmethod
    def flops_func(nelems_out, flops_per_elem=1):
        return flops_per_elem * nelems_out

    def flops(self):
        return self.flops_func(self.nelems_out)

    def get_compute_precision(self):
        """Return the compute precision for this operation."""
        # Use first input dtype as the compute precision
        dtype = self.dtype_in1_in2_out[0] if self.dtype_in1_in2_out else None
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        """Return the MAF type for this operation (vector for elementwise)."""
        return "vector"

    @staticmethod
    def bytes_func(nelems_in1, nelems_in2, nelems_out, bpe_in1, bpe_in2, bpe_out):
        if None in {bpe_in1, bpe_in2, bpe_out}:
            return None
        return nelems_in1 * bpe_in1 + nelems_in2 * bpe_in2 + nelems_out * bpe_out

    def bytes(self):
        return self.bytes_func(
            self.nelems_in1,
            self.nelems_in2,
            self.nelems_out,
            self.bpe_in1,
            self.bpe_in2,
            self.bpe_out,
        )

    @staticmethod
    def get_broadcast_shape(shape1, shape2):
        # Align shapes to the right by pre-pending 1's
        ndim = max(len(shape1), len(shape2))
        shape1 = (1,) * (ndim - len(shape1)) + shape1
        shape2 = (1,) * (ndim - len(shape2)) + shape2
        result = []
        for d1, d2 in zip(shape1, shape2):
            if d1 != d2 and d1 != 1 and d2 != 1:
                raise ValueError(
                    "Shapes not broadcastable: {} and {}".format(shape1, shape2)
                )
            result.append(max(d1, d2))
        return tuple(result)


class aten_binary_elementwise(BinaryElementwise):
    """A traced binary ATen op, priced per output from ``OP_FLOPS_PER_ELEM``."""

    def flops(self):
        return self.flops_func(self.nelems_out, op_flops_per_elem(self.event["name"]))

    @staticmethod
    def get_param_details(event):
        args_input_dims = event["args"]["Input Dims"]
        shape_in1 = tuple(args_input_dims[0])
        shape_in2 = tuple(args_input_dims[1])
        dtype_in1 = event["args"]["Input type"][0]
        dtype_in2 = event["args"]["Input type"][1]
        stride_input1 = tuple(event["args"]["Input Strides"][0])
        stride_input2 = tuple(event["args"]["Input Strides"][1])

        if len(args_input_dims) > 2 and args_input_dims[2]:
            dtype_out = event["args"]["Input type"][2]
            stride_output = tuple(event["args"]["Input Strides"][2])
        else:
            dtype_out = None
            stride_output = None
        return {
            "shape_in1": shape_in1,
            "shape_in2": shape_in2,
            "dtype_in1_in2_out": (dtype_in1, dtype_in2, dtype_out),
            "stride_input1": stride_input1,
            "stride_input2": stride_input2,
            "stride_output": stride_output,
        }


class aten_comparison(aten_binary_elementwise):
    """``aten::eq``, ``ne``, ``lt``, and ``gt``: the output is a bool tensor."""

    def __init__(self, event, arch=None, **kwargs):
        super().__init__(event, arch, **kwargs)
        self.bpe_out = name2bpe("bool")


class liger_silu_mul_function(BinaryElementwise):
    # LigerSiLUMulFunction(a, b)  — from linkedin/Liger-Kernel (swiglu.py)
    # Fused Triton kernel: output = SiLU(a) * b
    # a, b: same shape; output has the same shape and dtype.

    def flops(self):
        per_elem = op_flops_per_elem("silu") + op_flops_per_elem("mul")
        return self.flops_func(self.nelems_out, per_elem)

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        input_types = event["args"]["Input type"]
        input_strides = event["args"]["Input Strides"]
        a_shape = tuple(input_dims[0])
        b_shape = tuple(input_dims[1])
        dtype_a = input_types[0]
        dtype_b = input_types[1]
        stride_a = tuple(input_strides[0])
        stride_b = tuple(input_strides[1])
        return {
            "shape_in1": a_shape,
            "shape_in2": b_shape,
            "dtype_in1_in2_out": (dtype_a, dtype_b, None),
            "stride_input1": stride_a,
            "stride_input2": stride_b,
            "stride_output": None,
        }


class Reduce:
    """
    Base class for single-GPU reduce operations (sum, mean, max, min, norm, etc.).
    Models reduction over one or more dimensions of a tensor.
    """

    category = "reduce"
    bwd_category = None
    sheet_category = "Reduce"

    def __init__(self, event, arch=None, **kwargs):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)
        self.num_input_elems = self.param_details["num_input_elems"]
        self.num_output_elems = self.param_details["num_output_elems"]
        self.dtype_in_out = self.param_details["dtype_in_out"]

        # Safely convert dtypes to bytes-per-element, allowing unknown/missing dtypes.
        dtype_in = self.dtype_in_out[0] if self.dtype_in_out else None
        if isinstance(dtype_in, str) and dtype_in:
            self.bpe_in = name2bpe(dtype_in)
        else:
            self.bpe_in = None

        dtype_out = self.dtype_in_out[1] if self.dtype_in_out else None
        if dtype_out is not None:
            if isinstance(dtype_out, str) and dtype_out:
                self.bpe_out = name2bpe(dtype_out)
            else:
                self.bpe_out = None
        else:
            # If output dtype is unknown, default to input BPE (may be None).
            self.bpe_out = self.bpe_in

    @staticmethod
    def flops_func(num_input_elems, flops_per_elem=1):
        # Per-output finishing work (the mean's divide, the norm's sqrt) is one
        # op per reduced row and is left out.
        return flops_per_elem * num_input_elems

    def flops(self):
        return self.flops_func(
            self.num_input_elems, op_flops_per_elem(self.event.get("name", ""))
        )

    def get_compute_precision(self):
        """Return the compute precision for this operation."""
        dtype = self.dtype_in_out[0] if self.dtype_in_out else None
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        """Return the MAF type for this operation (vector for reduce)."""
        return "vector"

    @staticmethod
    def bytes_func(num_input_elems, num_output_elems, bpe_in, bpe_out):
        if None in {bpe_in, bpe_out}:
            return None
        return num_input_elems * bpe_in + num_output_elems * bpe_out

    def bytes(self):
        return self.bytes_func(
            self.num_input_elems,
            self.num_output_elems,
            self.bpe_in,
            self.bpe_out,
        )

    @staticmethod
    def flops_bwd_func(num_input_elems, num_output_elems, reduce_type="sum"):
        # Backward: grad_output is broadcast/copied to grad_input (sum/mean),
        # or scattered for max/min. Dominant work is writing grad_input.
        return num_input_elems

    def flops_bwd(self):
        return self.flops_bwd_func(
            self.num_input_elems,
            self.num_output_elems,
            self.param_details.get("reduce_type", "sum"),
        )

    @staticmethod
    def bytes_bwd_func(num_input_elems, num_output_elems, bpe_in, bpe_out):
        # Read grad_output, write grad_input (broadcast or scatter).
        if None in {bpe_in, bpe_out}:
            return None
        return num_output_elems * bpe_out + num_input_elems * bpe_in

    def bytes_bwd(self, bytes_per_element=None):
        bpe_in = bytes_per_element if bytes_per_element is not None else self.bpe_in
        bpe_out = bytes_per_element if bytes_per_element is not None else self.bpe_out
        return self.bytes_bwd_func(
            self.num_input_elems,
            self.num_output_elems,
            bpe_in,
            bpe_out,
        )


class aten_reduce(Reduce):
    """
    Single-GPU reduce ops: sum, mean, max, min, norm, etc.
    Parses PyTorch trace event args (Input Dims, Concrete Inputs for dim/keepdim).
    """

    @staticmethod
    def get_param_details(event):
        args = event.get("args", {})
        args_input_dims = args.get("Input Dims", [])
        if not args_input_dims or args_input_dims[0] is None:
            return {
                "num_input_elems": 0,
                "num_output_elems": 0,
                "dtype_in_out": (None, None),
            }
        input_shape = tuple(args_input_dims[0])
        num_input_elems = prod(input_shape)
        name = event.get("name", "")

        input_types = args.get("Input type", [])
        dtype_in = input_types[0] if input_types else None
        dtype_out = args.get("Output type", [None])
        if isinstance(dtype_out, list) and dtype_out:
            dtype_out = dtype_out[0]
        else:
            dtype_out = None

        concrete = args.get("Concrete Inputs", [])
        dim = None
        keepdim = False
        if len(concrete) >= 2:
            scalar_args = concrete[1:]

            keepdim_idx = None
            for idx in range(len(scalar_args) - 1, -1, -1):
                val = scalar_args[idx]
                if isinstance(val, bool):
                    keepdim = val
                    keepdim_idx = idx
                    break

            for idx in range(len(scalar_args) - 1, -1, -1):
                if keepdim_idx is not None and idx == keepdim_idx:
                    continue
                val = scalar_args[idx]
                if val is None or isinstance(val, str):
                    continue
                try:
                    if isinstance(val, (list, tuple)):
                        dim_list = [int(d) for d in val]
                        dim = dim_list
                        break
                    elif isinstance(val, int) and not isinstance(val, bool):
                        dim = [int(val)]
                        break
                    print(f"failed to parse dimension specification for reduce: {name}")
                except (TypeError, ValueError):
                    print(f"failed to parse dimension specification for reduce: {name}")
                    continue

        if "cumsum" in name or "cumprod" in name:
            num_output_elems = num_input_elems
        elif dim is not None and len(dim) > 0:
            ndim = len(input_shape)
            dim = [d if d >= 0 else ndim + d for d in dim]
            out_shape = list(input_shape)
            for d in sorted(dim, reverse=True):
                if 0 <= d < len(out_shape):
                    if keepdim:
                        out_shape[d] = 1
                    else:
                        out_shape.pop(d)
            num_output_elems = prod(out_shape) if out_shape else 1
        else:
            num_output_elems = 1

        reduce_type = "sum"
        if "mean" in name:
            reduce_type = "mean"
        elif "max" in name:
            reduce_type = "max"
        elif "min" in name:
            reduce_type = "min"
        elif "norm" in name:
            reduce_type = "norm"

        return {
            "num_input_elems": num_input_elems,
            "num_output_elems": num_output_elems,
            "dtype_in_out": (dtype_in, dtype_out),
            "reduce_type": reduce_type,
        }


class aten_argreduce(aten_reduce):
    """``aten::argmax`` and ``aten::argmin``: reduce to the index of the extremum.

    The same compare-per-element traversal as ``aten::max``, but the output is
    int64 indices. ``Concrete Inputs[1]`` is the reduced dim and ``[2]`` is
    keepdim; the trace records both as strings, which the inherited parser
    skips, so this class reads them itself rather than collapsing every
    reduction to a single output element.
    """

    INDEX_DTYPE = "long int"

    @classmethod
    def get_param_details(cls, event):
        params = aten_reduce.get_param_details(event)
        params["dtype_in_out"] = (params["dtype_in_out"][0], cls.INDEX_DTYPE)
        args = event.get("args") or {}
        dims = args.get("Input Dims") or []
        input_shape = tuple(dims[0]) if dims and dims[0] else ()
        params["num_output_elems"] = cls._output_elems(
            input_shape, args.get("Concrete Inputs") or []
        )
        return params

    @staticmethod
    def _output_elems(input_shape, concrete):
        """Rows left after reducing the dim named in ``Concrete Inputs[1]``."""
        if not input_shape:
            return 1
        try:
            dim = int(str(concrete[1]).strip())
        except (IndexError, TypeError, ValueError):
            return 1
        ndim = len(input_shape)
        dim = dim if dim >= 0 else ndim + dim
        if not 0 <= dim < ndim:
            return 1
        keepdim = (
            str(concrete[2]).strip().lower() == "true" if len(concrete) > 2 else False
        )
        out_shape = list(input_shape)
        if keepdim:
            out_shape[dim] = 1
        else:
            out_shape.pop(dim)
        return prod(tuple(out_shape)) if out_shape else 1


class aten_boolreduce(aten_reduce):
    """``aten::any`` and ``aten::all``: reduce to a bool.

    Same traversal as the other reductions, but the result is a bool whatever
    the input dtype. The inherited default keeps the input width, which is only
    right for a bool input.

    A bool input has no floating-point compute precision (``torch_dtype_map``
    returns None for it, as for any integer type), so the roofline is not
    computed for those rows; FLOPs and bytes are still reported.
    """

    def __init__(self, event, arch=None, **kwargs):
        super().__init__(event, arch, **kwargs)
        self.bpe_out = name2bpe("bool")


class GroupedGemm:
    """
    Grouped General Matrix Multiplication (GEMM).

    This operation applies group-specific weight matrices to partitions of the
    input tensor `X`. The rows of `X` are already arranged in group order along
    the first dimension; the tensor `b_g` encodes how many rows belong to each
    group so that group boundaries can be identified.

    Inputs:
        X : tensor, shape (M, K)
            Input tensor, arranged in group order along the first dimension.
        W : tensor, shape (G, K, N)
            Weight tensors, one (K, N) tensor per group.
        b_g : tensor, shape (G,)
            Integer tensor specifying the number of rows from `X` assigned
            to each group. Must satisfy sum(b_g) = M.
    Outputs:
        Y : tensor, shape (M, N)
            The concatenated result of the groupwise multiplications.

    Computation is functionally equivalent to  (implementation detail will ofcourse be efficient):
        start = 0
        Y_parts = []
        for i in range(G):
            rows = b_g[i]
            X_g = X[start:start+rows]     # (rows, K)
            Y_g = X_g @ W[i]              # (rows, N)
            Y_parts.append(Y_g)
            start += rows
        Y = concat(Y_parts, dim=0)        # (M, N)

    Performance Model:
        Forward FLOPs:
            - Per group: 2 * b_g[i] * K * N
            - Total:     2 * M * K * N

        Backward FLOPs:
            - Per group: dX = dY @ W^T  (2 * b_g[i] * N * K)
                         dW = X^T @ dY  (2 * K * b_g[i] * N)
            - Total:     4 * M * K * N

        Forward bytes (assuming weights use same dtype as inputs):
            - Reads:  X (M*K), W (G*K*N)
            - Writes: Y (M*N)
            - Total bytes: (M*K + G*K*N) * bpe_in + (M*N) * bpe_out

        Backward bytes (streaming estimate, dY read twice):
            - Reads:  dY twice (2*M*N) * bpe_out
                      W once   (G*K*N) * bpe_in
                      X once   (M*K)   * bpe_in
            - Writes: dX       (M*K)   * bpe_in
                      dW       (G*K*N) * bpe_in
            - Total bytes: (2*M*N) * bpe_out + (2*M*K) * bpe_in + (2*G*K*N) * bpe_in
    """

    category = "GroupedGEMM_fwd"
    bwd_category = "GroupedGEMM_bwd"

    def __init__(self, event, arch=None, **kwargs):
        self.event = event
        self.param_details = self.get_param_details(event)
        self.arch = arch
        self.M, self.K, self.G, self.N = (
            self.param_details[key] for key in ["M", "K", "G", "N"]
        )
        self.bpe_in = self.param_details["bpe_in"]
        self.bpe_out = self.param_details["bpe_out"]

    @staticmethod
    def flops_func(M, K, N):
        return 2 * M * K * N

    def flops(self):
        return self.flops_func(self.M, self.K, self.N)

    @staticmethod
    def bytes_func(M, K, N, G, bpe_in, bpe_out):
        return (M * K + G * K * N) * bpe_in + M * N * bpe_out

    def bytes(self):
        return self.bytes_func(
            self.M, self.K, self.N, self.G, self.bpe_in, self.bpe_out
        )

    @staticmethod
    def flops_bwd_func(M, K, N):
        return 4 * M * K * N

    def flops_bwd(self):
        return self.flops_bwd_func(self.M, self.K, self.N)

    @staticmethod
    def bytes_bwd_func(M, K, N, G, bpe_in, bpe_out):
        return (2 * M * N) * bpe_out + (2 * M * K) * bpe_in + (2 * G * K * N) * bpe_in

    def bytes_bwd(self):
        return self.bytes_bwd_func(
            self.M, self.K, self.N, self.G, self.bpe_in, self.bpe_out
        )

    def get_compute_precision(self):
        """Return the compute precision for this operation."""
        dtype = self.event.get("args", {}).get("Input type", [None])[0]
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        """Return the MAF type for this operation (matrix for grouped GEMM)."""
        return "matrix"


def _collect_2d_shapes(obj):
    """Recursively extract all (rows, cols) int pairs from nested lists/tuples."""
    shapes = []
    if isinstance(obj, (list, tuple)):
        if len(obj) == 2 and all(isinstance(v, int) and v > 0 for v in obj):
            shapes.append((obj[0], obj[1]))
        else:
            for item in obj:
                shapes.extend(_collect_2d_shapes(item))
    return shapes


class primus_turbo_grouped_gemm(GroupedGemm):
    """
    Primus Turbo fixed-K grouped GEMM: X(M,K) @ W(G,K,N) -> Y(M,N).

    All groups share the same K and N, matching GroupedGemm's canonical layout.
    Supports two trace formats:
      - Compact _impl:  [[M,K], [G,K,N]] or [[M,K], [G,N,K]]
      - Zipped:         [[(M_1,K),(M_2,K),...], [(K,N),(K,N),...]]

    Inherits flops(), bytes(), flops_bwd(), bytes_bwd() from GroupedGemm.

    Mapped op names:
      primus_turbo::grouped_gemm
      primus_turbo::grouped_gemm_impl
      primus_turbo_cpp_extension::grouped_gemm
    """

    @staticmethod
    def _extract_impl_dims(input_dims):
        """
        Parse compact _impl trace format: [[M,K], [G,K,N]] or [[M,K], [G,N,K]].
        Returns (M, K, N, G), or None if the format does not match.
        """
        if not isinstance(input_dims, (list, tuple)) or len(input_dims) < 2:
            return None
        a_shape, b_shape = input_dims[0], input_dims[1]
        if not (
            isinstance(a_shape, (list, tuple))
            and isinstance(b_shape, (list, tuple))
            and len(a_shape) >= 2
            and len(b_shape) == 3
            and all(isinstance(v, int) and v > 0 for v in a_shape[:2])
            and all(isinstance(v, int) and v > 0 for v in b_shape)
        ):
            return None
        M, K = int(a_shape[0]), int(a_shape[1])
        G = int(b_shape[0])
        # Some traces store grouped W as [G,K,N]; others use [G,N,K].
        if b_shape[1] == K:
            N = int(b_shape[2])
        elif b_shape[2] == K:
            N = int(b_shape[1])
        else:
            return None
        return M, K, N, G

    @staticmethod
    def _extract_zipped_dims(input_dims):
        """
        Parse zipped trace format: [[(M_1,K),(M_2,K),...], [(K,N),(K,N),...]].
        Requires uniform K and N across all groups.
        Returns (M_total, K, N, G), or None if the format does not match.
        """
        if not (
            isinstance(input_dims, (list, tuple))
            and len(input_dims) >= 2
            and isinstance(input_dims[0], (list, tuple))
            and isinstance(input_dims[1], (list, tuple))
        ):
            return None
        lhs = _collect_2d_shapes(input_dims[0])
        rhs = _collect_2d_shapes(input_dims[1])
        if not (lhs and rhs and len(lhs) == len(rhs)):
            return None
        K = lhs[0][1]
        N = rhs[0][1]
        if not all(a[1] == K and b[0] == K and b[1] == N for a, b in zip(lhs, rhs)):
            return None
        M_total = sum(a[0] for a in lhs)
        G = len(lhs)
        return M_total, K, N, G

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"].get("Input Dims", [])
        dims = primus_turbo_grouped_gemm._extract_impl_dims(input_dims)
        if dims is None:
            dims = primus_turbo_grouped_gemm._extract_zipped_dims(input_dims)
        if dims is None:
            raise ValueError(
                f"primus_turbo::grouped_gemm could not parse Input Dims: {input_dims}"
            )
        M, K, N, G = dims
        dtype_list = event["args"].get("Input type", [])
        dtype_in = dtype_list[0] if dtype_list else None
        dtype_out = dtype_list[1] if len(dtype_list) > 1 else dtype_in
        bpe_in = name2bpe(dtype_in) if dtype_in is not None else None
        bpe_out = name2bpe(dtype_out) if dtype_out is not None else bpe_in
        return {"M": M, "K": K, "N": N, "G": G, "bpe_in": bpe_in, "bpe_out": bpe_out}

    def flops_bwd(self):
        raise NotImplementedError(
            "Backward pass for primus_turbo::grouped_gemm is not defined."
        )

    def bytes_bwd(self):
        raise NotImplementedError(
            "Backward pass for primus_turbo::grouped_gemm is not defined."
        )


class primus_turbo_grouped_gemm_variable_k(GroupedGemm):
    """
    Primus Turbo variable-K grouped GEMM: each group i computes X_i(M_i,K_i) @ W_i(K_i,N_i).

    Because K (and potentially N) differs per group, GroupedGemm's single-tensor bytes
    formula (M*K + G*K*N) does not apply. flops() and bytes() are overridden to sum
    per-group contributions using GroupedGemm.flops_func / GroupedGemm.bytes_func(G=1).

    Supports two trace formats:
      - Compact _impl:  [[M,K], [M,N]]  (aggregate view; treated as one group)
      - Zipped:         [[(M_1,K_1),(M_2,K_2),...], [(K_1,N_1),(K_2,N_2),...]]

    Mapped op names:
      primus_turbo::grouped_gemm_variable_k
      primus_turbo::grouped_gemm_variable_k_impl
      primus_turbo_cpp_extension::grouped_gemm_variable_k
    """

    @staticmethod
    def _extract_impl_pairs(input_dims):
        """
        Parse compact variable-K _impl trace format: [[M,K], [M,N]].
        The trace gives aggregate totals; treated as a single effective group.
        Returns a list with one ((M,K),(K,N)) pair, or None if format does not match.
        """
        if not isinstance(input_dims, (list, tuple)) or len(input_dims) < 2:
            return None
        a_shape, b_shape = input_dims[0], input_dims[1]
        if not (
            isinstance(a_shape, (list, tuple))
            and isinstance(b_shape, (list, tuple))
            and len(a_shape) == 2
            and len(b_shape) == 2
            and all(isinstance(v, int) and v > 0 for v in a_shape)
            and all(isinstance(v, int) and v > 0 for v in b_shape)
        ):
            return None
        M, K = int(a_shape[0]), int(a_shape[1])
        N = int(b_shape[1])
        return [((M, K), (K, N))]

    @staticmethod
    def _extract_zipped_pairs(input_dims):
        """
        Parse zipped trace format with variable K: [[(M_1,K_1),(M_2,K_2),...], [(K_1,N_1),(K_2,N_2),...]].
        Returns list of ((M_i,K_i),(K_i,N_i)) pairs, or None if format does not match.
        """
        if not (
            isinstance(input_dims, (list, tuple))
            and len(input_dims) >= 2
            and isinstance(input_dims[0], (list, tuple))
            and isinstance(input_dims[1], (list, tuple))
        ):
            return None
        lhs = _collect_2d_shapes(input_dims[0])
        rhs = _collect_2d_shapes(input_dims[1])
        if not (lhs and rhs and len(lhs) == len(rhs)):
            return None
        if not all(a[1] == b[0] for a, b in zip(lhs, rhs)):
            return None
        return list(zip(lhs, rhs))

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"].get("Input Dims", [])
        group_pairs = primus_turbo_grouped_gemm_variable_k._extract_impl_pairs(
            input_dims
        )
        if group_pairs is None:
            group_pairs = primus_turbo_grouped_gemm_variable_k._extract_zipped_pairs(
                input_dims
            )
        if not group_pairs:
            raise ValueError(
                "primus_turbo::grouped_gemm_variable_k could not parse"
                f" Input Dims: {input_dims}"
            )
        dtype_list = event["args"].get("Input type", [])
        dtype_in = dtype_list[0] if dtype_list else None
        dtype_out = dtype_list[1] if len(dtype_list) > 1 else dtype_in
        bpe_in = name2bpe(dtype_in) if dtype_in is not None else None
        bpe_out = name2bpe(dtype_out) if dtype_out is not None else bpe_in
        first_a, first_b = group_pairs[0]
        return {
            # M/K/N/G are approximate aggregates; overridden flops/bytes use group_pairs.
            "M": sum(a[0] for a, _ in group_pairs),
            "K": first_a[1],
            "N": first_b[1],
            "G": len(group_pairs),
            "bpe_in": bpe_in,
            "bpe_out": bpe_out,
            "group_pairs": group_pairs,
        }

    def flops(self):
        total = 0
        for a_shape, b_shape in self.param_details["group_pairs"]:
            total += GroupedGemm.flops_func(M=a_shape[0], K=a_shape[1], N=b_shape[1])
        return total

    def bytes(self):
        bpe_in, bpe_out = self.bpe_in, self.bpe_out
        if bpe_in is None or bpe_out is None:
            return None
        total = 0
        for a_shape, b_shape in self.param_details["group_pairs"]:
            # Each group has its own weight matrix (G_i=1), so reads X_i + W_i, writes Y_i.
            total += GroupedGemm.bytes_func(
                M=a_shape[0],
                K=a_shape[1],
                N=b_shape[1],
                G=1,
                bpe_in=bpe_in,
                bpe_out=bpe_out,
            )
        return total

    def flops_bwd(self):
        raise NotImplementedError(
            "Backward pass for primus_turbo::grouped_gemm_variable_k is not defined."
        )

    def bytes_bwd(self):
        raise NotImplementedError(
            "Backward pass for primus_turbo::grouped_gemm_variable_k is not defined."
        )


def _mxfp4_act_buffer_bytes(M, I):
    """Bytes written for the row-wise and col-wise MXFP4 copies (+ E8M0 scales)
    of an [M, I] activation, as emitted by the fused GLU / dGLU quantisation
    epilogues (primus_turbo ``_alloc_act_buffers``):

        2 copies x ( M*I/2   fp4 data,  two values per byte
                   + M*I/32  e8m0 scales, one per 32-element block )

    Kernel tile-alignment padding of the buffers is not modelled.
    """
    return 2 * (M * I // 2 + M * I // MXFP4_GROUP_SIZE)


class primus_turbo_grouped_gemm_fp4(primus_turbo_grouped_gemm):
    """
    Performance model for primus_turbo::grouped_gemm_fp4_impl.

    Reference implementation:
        primus_turbo/pytorch/kernels/grouped_gemm/grouped_gemm_fp4_impl.py

    Fixed-K grouped MXFP4 GEMM, NT: C[g] = A[g] @ B[g]^T. Used for the MoE-MLP
    fc2 forward (down) and the fc1 dgrad.

    Signature: grouped_gemm_fp4_impl(a, b, a_scales, b_scales, group_lens,
                                     group_offs, trans_a, trans_b, out_dtype, ...)
        a         -- [M, K/2]     Float4_e2m1fn_x2 (two FP4 values per byte)
        b         -- [G, N, K/2]  Float4_e2m1fn_x2
        a_scales  -- [M, K/32]    Float8_e8m0fnu
        b_scales  -- [G, N, K/32] Float8_e8m0fnu
        group_lens [G], group_offs [G+1] -- long

    Expected Input Dims from trace:
        [(M, K/2), (G, N, K/2), (M, K/32), (G, N, K/32), (G,), (G+1,), ...]
        e.g. [(131072, 1472), (32, 2880, 1472), (131072, 92), (32, 2880, 92), (32,), (33,)]

    Roofline -- FLOPs:
        2 * M * K * N, with K = 2 * dims[0][1] (unpacked). K is the padded K the
        kernel runs on (hidden 2880 is stored padded to 2944).

    Roofline -- bytes moved:
        GroupedGemm.bytes_func with bpe_in = 0.5 (FP4, per unpacked element):
            (M*K + G*N*K) * 0.5          read A, B
          + M * N * 2                    write out[M, N] BF16
        + (M + G*N) * K/32               read A, B E8M0 scales

    Notes:
        Parsing reuses primus_turbo_grouped_gemm._extract_impl_dims, which matches
        [[M, K/2], [G, N, K/2]] since both operands store K packed. out_dtype is a
        scalar arg (not in Input Dims); the kernel only supports BF16/FP16, so BF16
        is assumed. The group tables (a few hundred bytes) are ignored, as in the
        BF16 parent.
    """

    @staticmethod
    def get_param_details(event):
        pd = primus_turbo_grouped_gemm.get_param_details(event)
        pd["K"] *= 2  # Float4_e2m1fn_x2 packs two FP4 values per byte
        # bytes per unpacked element = bytes per packed element / 2
        pd["bpe_in"] = name2bpe(event["args"]["Input type"][0]) / 2
        pd["bpe_out"] = name2bpe("c10::BFloat16")
        return pd

    def _scale_bytes(self):
        return (self.M + self.G * self.N) * (self.K // MXFP4_GROUP_SIZE)

    def bytes(self):
        # GroupedGemm.bytes(): (M*K + G*N*K) * bpe_in + M*N * bpe_out
        return super().bytes() + self._scale_bytes()


class primus_turbo_grouped_gemm_fp4_glu(primus_turbo_grouped_gemm_fp4):
    """
    Performance model for primus_turbo::grouped_gemm_fp4_glu_impl.

    Reference implementation:
        primus_turbo/pytorch/kernels/grouped_gemm/grouped_gemm_fp4_impl.py

    MoE-MLP fc1 forward: grouped MXFP4 GEMM X @ W1^T (W1 = gate||up, N = 2*I)
    with the GLU activation and its MXFP4 quantisation fused into the epilogue.
    The GEMM output is written as the BF16 ``intermediate`` [M, N] (kept for the
    backward), so the parent output term M*N*2 covers it.

    Expected Input Dims from trace:
        [(M, K/2), (G, N, K/2), (M, K/32), (G, N, K/32), (G,), (G+1,), ..., (M,) probs, ...]
        e.g. [(131072, 1472), (32, 5760, 1472), (131072, 92), (32, 5760, 92), (32,), (33,)]

    Roofline -- FLOPs:
        2 * M * K * N  (GLU elementwise is not MFMA work)

    Roofline -- bytes moved:
        primus_turbo_grouped_gemm_fp4 bytes (operands, scales, intermediate write)
        + M * 4                            read probs[M] fp32
        + _mxfp4_act_buffer_bytes(M, N/2)        write activation, row + col MXFP4
    """

    def bytes(self):
        return (
            super().bytes()
            + self.M * 4  # read probs[M] fp32
            + _mxfp4_act_buffer_bytes(self.M, self.N // 2)  # write activation
        )


class primus_turbo_grouped_gemm_fp4_dglu(primus_turbo_grouped_gemm_fp4):
    """
    Performance model for primus_turbo::grouped_gemm_fp4_dglu_impl.

    Reference implementation:
        primus_turbo/pytorch/kernels/grouped_gemm/grouped_gemm_fp4_impl.py

    MoE-MLP fc2 dgrad: grouped MXFP4 GEMM dY @ W2 giving the gradient wrt the
    activation [M, I] (here N = I), fused with the GLU backward (against the saved
    intermediate [M, 2I]) and the MXFP4 quantisation of grad_l1 [M, 2I]. The GEMM
    output never leaves registers, so bpe_out = 0 and the real outputs are
    added in bytes().

    Expected Input Dims from trace:
        [(M, K/2), (G, I, K/2), (M, K/32), (G, I, K/32), (G,), (G+1,), ...,
         (M,) probs, (M, 2I) intermediate, ...]
        e.g. [(131072, 1472), (32, 2880, 1472), ..., (131072,), (131072, 5760)]

    Roofline -- FLOPs:
        2 * M * K * I  (GLU backward elementwise is not MFMA work)

    Roofline -- bytes moved:
        primus_turbo_grouped_gemm_fp4 bytes with bpe_out = 0 (operands, scales)
        + M * 4                            read probs[M] fp32
        + M * 2I * 2                       read intermediate[M, 2I] BF16
        + M * 4                            write grad_probs[M] fp32
        + _mxfp4_act_buffer_bytes(M, 2I)         write grad_l1, row + col MXFP4
    """

    @staticmethod
    def get_param_details(event):
        pd = primus_turbo_grouped_gemm_fp4.get_param_details(event)
        pd["bpe_out"] = 0  # d_act is consumed in registers by the fused epilogue
        return pd

    def bytes(self):
        # here N = I (the activation width); grad_l1 / intermediate are [M, 2N]
        return (
            super().bytes()
            + self.M * 4  # read probs[M] fp32
            + self.M * 2 * self.N * 2  # read intermediate[M, 2N] BF16
            + self.M * 4  # write grad_probs[M] fp32
            + _mxfp4_act_buffer_bytes(self.M, 2 * self.N)  # write grad_l1
        )


class primus_turbo_grouped_gemm_variable_k_fp4(primus_turbo_grouped_gemm_variable_k):
    """
    Performance model for primus_turbo::grouped_gemm_fp4_variable_k_impl.

    Reference implementation:
        primus_turbo/pytorch/kernels/grouped_gemm/grouped_gemm_fp4_impl.py

    MoE-MLP weight gradient: C[g][out, in] = lhs[:, g] @ rhs[:, g]^T, contracting
    over the tokens routed to expert g (the variable K). Returns grad_W[G, out, in].

    Signature: grouped_gemm_fp4_variable_k_impl(a, b, a_scales, b_scales,
               group_lens, group_offs, trans_a, trans_b, trans_c, out_dtype, ...)
        a  -- [out, T/2]  Float4_e2m1fn_x2 (feature-major, tokens packed)
        b  -- [in,  T/2]  Float4_e2m1fn_x2
        a_scales [out, T/32], b_scales [in, T/32] -- Float8_e8m0fnu

    Expected Input Dims from trace:
        [(out, T/2), (in, T/2), (out, T/32), (in, T/32), (G,), (G+1,), ...]
        e.g. [(2880, 69632), (2880, 69632), (2880, 4352), (2880, 4352), (32,), (33,), ...]

    Roofline -- FLOPs:
        2 * M * K * N with M = out = dims[0][0], N = in = dims[1][0],
        K = T = 2 * dims[0][1] (tokens, including the per-expert 256-row padding
        of the col-wise layout).

    Roofline -- bytes moved:
            (M + N) * K * 0.5            read lhs, rhs (FP4)
          + (M + N) * K/32               read lhs, rhs E8M0 scales
          + G * M * N * 2                write grad_W[G, M, N] BF16

    Notes:
        GroupedGemm.bytes_func does not fit: it assumes one shared activation, G
        per-expert weights and an [M, N] output, whereas the wgrad reads two
        token-major operands and writes G per-expert outputs.
    """

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"]["Input type"]
        return {
            "M": dims[0][0],  # out-features
            "N": dims[1][0],  # in-features
            "K": dims[0][1] * 2,  # tokens (contract), FP4-packed
            "G": dims[4][0],  # group_lens
            "bpe_in": name2bpe(types[0]) / 2,  # per unpacked FP4 element
            "bpe_out": name2bpe("c10::BFloat16"),
        }

    def flops(self):
        return 2 * self.M * self.K * self.N

    def bytes(self):
        M, N, K, G = self.M, self.N, self.K, self.G
        return (
            (M + N) * K * self.bpe_in
            + (M + N) * (K // MXFP4_GROUP_SIZE)
            + G * M * N * self.bpe_out
        )


class primus_turbo_grouped_gemm_variable_k_accum_fp4(
    primus_turbo_grouped_gemm_variable_k_fp4
):
    """
    Performance model for primus_turbo::grouped_gemm_fp4_variable_k_accum_impl.

    Reference implementation:
        primus_turbo/pytorch/kernels/grouped_gemm/grouped_gemm_fp4_impl.py

    Same wgrad as grouped_gemm_fp4_variable_k_impl, but accumulates into an
    existing grad_W buffer (``out += ...``, beta = 1, mutates_args={"out"}), so
    grad_W is read as well as written.

    Expected Input Dims from trace:
        as grouped_gemm_fp4_variable_k_impl, plus (G, out, in) BF16 ``out``
        e.g. [..., (32, 2880, 2880), ...]

    Roofline -- bytes moved:
        primus_turbo_grouped_gemm_variable_k_fp4 bytes
        + G * M * N * 2                  read grad_W[G, M, N] BF16 (accumulate)
    """

    def bytes(self):
        # accumulate: grad_W is read as well as written
        return super().bytes() + self.G * self.M * self.N * self.bpe_out


# Jax Perf Models
def jax_dtype2bpe(name):
    """
    This function maps a data type name to the number of bytes per element.
    Args:
        name (str): The name of the data type.
    Returns:
        int: The number of bytes per element.
    """
    dict_jax_dtype2bpe = {
        "f32": 4,
        "f16": 2,
        "bf16": 2,
        "f8": 1,
        "fp8": 1,
    }
    return dict_jax_dtype2bpe.get(name.lower(), None)


def jax_dtype_map(dtype):
    """
    This function maps a Jax data type to the TraceLens precision name.
    Args:
        dtype (str): The name of the Jax data type.
    Returns:
        str: The precision name, such as "fp16".
    """
    dict_jax_dtype2precision = {
        "f32": "fp32",
        "f16": "fp16",
        "bf16": "bf16",
        "f8": "fp8",
        "fp8": "fp8",
    }
    return dict_jax_dtype2precision.get(dtype.lower(), None)


def dtype_jax2torch(dtype):
    """
    This function maps a Jax data type to a PyTorch data type.
    Args:
        dtype (str): The name of the Jax data type.
    Returns:
        str: The name of the pytorch data type.
    """
    dict_dtype_jax2torch = {
        "f32": "float",
        "f64": "double",
        "f16": "c10::half",
        "bf16": "c10::bfloat16",
        "f8": "c10::float8_e4m3fnuz",
        "fp8": "fp8",
    }
    return dict_dtype_jax2torch.get(dtype.lower(), None)


class jax_gemm(GEMM):
    """
    Jax GEMM — batch matrix multiplication with bias
    (B, M, K) × (B, K, N) + (B, M, N) → (B, M, N)
    Inherits FLOP/byte analytics from GEMM and scales them by the batch size.
    """

    @staticmethod
    def get_param_details(event):
        """
        gemm_dict = JaxTreePerfAnalyzer.parse_JaxGemm_metadata(event)

        gemm_dict = { "Batch": int(batch),
                    "M": int(m),
                    "N": int(n),
                    "K": int(k),
                    "Beta": int(beta),
                    "Type": op["type"],
                    "Computation": "gemm",
                    }
        """
        return {
            "B": event["args"]["Batch"],
            "M": event["args"]["M"],
            "N": event["args"]["N"],
            "K": event["args"]["K"],
            "bias": event["args"]["Beta"] != 0,
            "dtype_A_B": (event["args"]["Type"], event["args"]["Type"]),
            "simulation_dtype": jax_dtype_map(event["args"]["Type"]),
        }

    # ---------------------- FLOPs / Bytes ----------------------
    def flops(self):
        """Total FLOPs for the entire batch."""
        return self.param_details["B"] * super().flops()

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        """Total DRAM traffic for the entire batch (read+write)."""
        dtype_A_B = self.param_details["dtype_A_B"]
        if dtype_A_B[0] != dtype_A_B[1]:
            warnings.warn(
                f"Data types of A and B are different: {dtype_A_B} for aten_baddbmm. "
            )
        bpe = jax_dtype2bpe(dtype_A_B[0])  # == name2bpe(dtype_jax2torch(dtype_A_B[0]))
        per_batch = super().bytes(
            bpe_mat1=bpe,
            bpe_mat2=bpe,
            bpe_bias=bpe,  # not used, but keeps call signature
            bpe_output=bpe,
        )
        return None if per_batch is None else self.param_details["B"] * per_batch

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for JaxGemm is not defined.")

    def bytes_bwd(self, bytes_per_element=None):
        raise NotImplementedError("Backward pass for JaxGemm is not defined.")


class jax_te_fused_attn(SDPA):
    """
    Jax TE fused attention.

    The causal flag is derived from the op's ``mask_type`` attribute (parsed from
    the HLO backend config); sliding-window attention is not modeled.

    Work is computed from the compile-time shapes, i.e. every sequence is assumed
    to have the full ``q_max_seqlen`` / ``kv_max_seqlen`` length. With a padding
    mask the real sequence lengths are runtime data (the cu_seqlens operands, which
    are computed on the device and are not in the trace), so the estimate is only an
    upper bound; this is reported as ``work_is_upper_bound``. A measured time far
    below the modeled work (Pct Roofline above 100) means the sequences were
    shorter than the maximum.

    TODO: Verify "flash_impl": True
    """

    # NVTE_Mask_Type values that apply a causal mask:
    # CAUSAL (2), PADDING_CAUSAL (3), CAUSAL_BOTTOM_RIGHT (4),
    # PADDING_CAUSAL_BOTTOM_RIGHT (5).
    CAUSAL_MASK_TYPES = frozenset({2, 3, 4, 5})
    # NVTE_Mask_Type values that mask padding using runtime sequence lengths:
    # PADDING (1), PADDING_CAUSAL (3), PADDING_CAUSAL_BOTTOM_RIGHT (5).
    PADDING_MASK_TYPES = frozenset({1, 3, 5})

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        q_idx, k_idx, v_idx = 0, 1, 2
        q_shape, k_shape, v_shape = (
            input_dims[q_idx],
            input_dims[k_idx],
            input_dims[v_idx],
        )
        bhnd_idx = 0, 2, 1, 3  # BSHD
        sdpa_cfg = extract_sdpa_cfg(q_shape, k_shape, v_shape, bhnd_idx)
        B, N_Q, H_Q, N_KV, H_KV, d_h_qk, d_h_v = (
            sdpa_cfg[key]
            for key in ["B", "N_Q", "H_Q", "N_KV", "H_KV", "d_h_qk", "d_h_v"]
        )

        bytes_per_element = jax_dtype2bpe(event["args"]["Input type"][0])
        dtype_A_B = tuple(
            dtype_jax2torch(_type) for _type in event["args"]["Input type"][0:2]
        )
        bias = tuple(event["args"]["Concrete Inputs"][0:1])
        # The SDPA flop model only supports causal masking for square (N_Q == N_KV)
        # attention; for other shapes keep the (upper bound) unmasked estimate.
        mask_type = event["args"].get("mask_type")
        causal = mask_type in jax_te_fused_attn.CAUSAL_MASK_TYPES and N_Q == N_KV

        return {
            "B": B,
            "N_Q": N_Q,
            "H_Q": H_Q,
            "N_KV": N_KV,
            "H_KV": H_KV,
            "d_h_qk": d_h_qk,
            "d_h_v": d_h_v,
            "bias": bias,
            "dtype_A_B": dtype_A_B,
            "mask_type": mask_type,
            "causal": causal,
            "work_is_upper_bound": mask_type in jax_te_fused_attn.PADDING_MASK_TYPES,
            "flash_impl": True,
            "fused": True,
            "bytes_per_element": bytes_per_element,
        }

    # ---------------------- FLOPs / Bytes ----------------------
    def flops(self):
        """Total FLOPs for the entire batch."""
        return super().flops()

    def bytes(self, bytes_per_element=2):
        return super().bytes(bytes_per_element=self.param_details["bytes_per_element"])

    def bytes_bwd(self, bytes_per_element=2):
        return super().bytes_bwd(
            bytes_per_element=self.param_details["bytes_per_element"]
        )


class jax_conv:
    """
    Convolutions - FLOPs = 2x Number of Kernel x Kernel Shape x Output Shape

    https://github.com/pytorch/pytorch/blob/main/torch/utils/flop_counter.py

    conv_flops_count
    Args:
        x_shape (list(int)): The input shape before convolution.
        w_shape (list(int)): The filter shape.
        out_shape (list(int)): The output shape after convolution.
        transposed (bool): is the convolution transposed
    Returns:
        int: the number of flops
    """

    def __init__(self, event, arch=None, **kwargs):
        self.event = event
        self.param_details = self.get_param_details(event)
        self.x_shape = self.param_details["input_shape"]
        self.filter_shape = self.param_details["filter_shape"]
        self.out_shape = self.param_details["output_shape"]
        self.bias = self.param_details["bias"]
        self.bytes_per_element = self.param_details["bytes_per_element"]
        self.transposed_conv = False  # TODO

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        output_dims = event["args"]["Output Dims"]
        filter_shape = event["args"]["Filter Shape"]

        input_shape = tuple(input_dims[0])  # first two dimensions are batch and channel
        filter_shape = tuple(
            filter_shape
        )  # first two dimensions are output and input channel
        bias = len(input_dims) == 3
        output_shape = tuple(output_dims[0])
        bytes_per_element = jax_dtype2bpe(event["args"]["Input type"][0])
        transposed_conv = False  # TODO

        if len(input_shape) == 3:
            convNd = "conv1d"
        elif len(input_shape) == 4:
            convNd = "conv2d"
        elif len(input_shape) == 5:
            convNd = "conv3d"
        else:
            raise ValueError(f"Unknown convolution dimension: {len(input_shape)}")

        return {
            "convNd": convNd,
            "input_shape": input_shape,
            "filter_shape": filter_shape,
            "output_shape": output_shape,
            "bias": bias,
            "bytes_per_element": bytes_per_element,
            "transposed_conv": transposed_conv,
        }

    def flops(self):
        return CONV.flops_func(
            self.x_shape,
            self.filter_shape,
            self.out_shape,
            self.bias,
            self.transposed_conv,
        )

    def bytes(self):
        return CONV.bytes_func(
            self.x_shape,
            self.filter_shape,
            self.out_shape,
            self.bias,
            bytes_per_element=self.bytes_per_element,
        )

    def flops_bwd(self):
        return CONV.flops_bwd_func(
            self.out_shape,
            self.x_shape,
            self.filter_shape,
            self.bias,
            self.transposed_conv,
        )

    def bytes_bwd(self):
        return CONV.bytes_bwd_func(
            self.x_shape,
            self.filter_shape,
            self.out_shape,
            self.bias,
            bytes_per_element=self.bytes_per_element,
        )


# parser helper
def parse_list(input: str, dtype):
    return [dtype(x) for x in ast.literal_eval(input)]


class Normalization:
    category = "NORM_fwd"
    bwd_category = "NORM_bwd"
    sheet_category = "Normalization"

    def __init__(self, event, arch=None, **kwargs):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)
        self.num_elems = prod(self.param_details["op_shape"])
        self.dtype_in_out = self.param_details["dtype_in_out"]
        self.stride_input = self.param_details["stride_input"]
        self.stride_output = self.param_details["stride_output"]
        self.num_channels = self.param_details["num_channels"]
        # only layernorm can disable this but leaving it out totally breaks the NORM tab
        self.has_bias = self.param_details["has_bias"]
        self.is_training = self.param_details["is_training"]
        self.is_affine = self.param_details["is_affine"]
        self.output_mask = self.param_details.get("output_mask", "[False]")

        self.bpe_in = name2bpe(self.dtype_in_out[0])
        if self.dtype_in_out[1] is not None:
            self.bpe_out = name2bpe(self.dtype_in_out[1])
        else:
            # same as input
            self.bpe_out = self.bpe_in

    # Many of the norm implementations need the same flops and bytes calculations
    # and really only use different dimensions for channels
    #            training=True                       training=False
    #          (use batch stats)                  (use running stats)
    #
    #            affine=False                          affine=False
    #             (no γ, β)                             (no γ, β)
    # ────────────────────────────────────────────────────────────────────────────
    #  FORWARD:                              FORWARD:
    #  ✓ Compute mean/var                    ✗ No mean/var compute
    #  ✓ Update running stats                  (use frozen running)
    #  ✗ No γ/β transform                    ✗ No γ/β transform
    #
    #  BACKWARD:                             BACKWARD:
    #  ✓ grad_input                          N/A
    #  ✗ No grad_weight/grad_bias
    # ────────────────────────────────────────────────────────────────────────────
    #               affine=True                           affine=True
    #               (has γ, β)                            (has γ, β)
    #
    #  FORWARD:                              FORWARD:
    #  ✓ Compute mean/var                    ✗ No mean/var compute
    #  ✓ Update running stats                  (use frozen running)
    #  ✓ Apply γ/β transform                 ✓ Apply γ/β transform
    #
    #  BACKWARD:                             BACKWARD:
    #  ✓ grad_input                          N/A
    #  ✓ grad_weight (for γ)
    #  ✓ grad_bias (for β)
    # ────────────────────────────────────────────────────────────────────────────
    # example implementations:
    # FWD:   https://github.com/pytorch/pytorch/blob/520b3b55002e0cee5f0097593d4c156febb037dd/aten/src/ATen/native/cpu/batch_norm_kernel.cpp#L75
    # BWD:   https://github.com/pytorch/pytorch/blob/520b3b55002e0cee5f0097593d4c156febb037dd/aten/src/ATen/native/cpu/batch_norm_kernel.cpp#L405
    # STATS: https://github.com/pytorch/pytorch/blob/520b3b55002e0cee5f0097593d4c156febb037dd/aten/src/ATen/native/cpu/batch_norm_kernel.cpp#L177
    @staticmethod
    def flops_func(
        has_bias: bool,
        is_affine: bool,
        is_training: bool,
        num_elems: int,
        num_channels: int,
    ):
        # at inference time we generate alpha and beta from the averages and gamma and bias if applicable
        # then multiply alpha and add beta to each element.

        # processing with bias/weight is done even if is_affine is false and has_bias is false using 0/1
        # https://github.com/pytorch/pytorch/blob/520b3b55002e0cee5f0097593d4c156febb037dd/aten/src/ATen/native/cpu/batch_norm_kernel.cpp#L32
        param_compute = (
            num_channels * 3
        )  # (1/std * mean, multiply by alpha, subtract from bias)
        if is_training:
            # compute mean / std
            # sum to get mean, subtract mean from each elem and add them,
            # could potentially be log_n for sum-reduce but is not
            param_compute += num_elems * 3

        # 1/std = rsqrt(running_var + eps), once per channel.
        param_compute += num_channels * (
            op_flops_per_elem("add") + op_flops_per_elem("rsqrt")
        )

        actual_compute = 2 * num_elems
        return param_compute + actual_compute

    def flops(self):
        return self.flops_func(
            self.has_bias,
            self.is_affine,
            self.is_training,
            self.num_elems,
            self.num_channels,
        )

    def get_compute_precision(self):
        """Return the compute precision for this operation."""
        dtype = self.dtype_in_out[0] if self.dtype_in_out else None
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        """Return the MAF type for this operation (vector for elementwise)."""
        return "vector"

    @staticmethod
    def bytes_func(
        has_bias: bool,
        is_affine: bool,
        is_training: bool,
        num_elems: int,
        num_channels: int,
        bpe_in: int,
        bpe_out: int,
    ):
        # assume that activations only read and written once for the forward pass and cached for stats
        # assume weights, bias, mean, variance also only read once
        num_weight_tensors = 2  # mean and variance are always needed
        if is_affine:
            num_weight_tensors += 1
            if has_bias:
                num_weight_tensors += 1

        if is_training:
            # updating the running stats
            # assuming all activations cached
            # but mean and variance needs to be written
            num_weight_tensors += 2

        activation_bytes = num_elems * bpe_in + num_elems * bpe_out
        weight_bytes = num_weight_tensors * num_channels * bpe_in
        return activation_bytes + weight_bytes

    def bytes(self):
        return self.bytes_func(
            self.has_bias,
            self.is_affine,
            self.is_training,
            self.num_elems,
            self.num_channels,
            self.bpe_in,
            self.bpe_out,
        )

    # BWD call
    # for each channel
    # read invstd if train else compute it
    # sum = reduce-sum on all inputs and grad output
    # dotp = subtract mean from x, multiply by dy
    # if train:
    # k = dotp * invstd^2 / N # scalar
    # mean = sum / N # scalar
    # dx =  ((x - mean) * k)
    # grad_in = (grad_out - grad_mean - variance) * invstd * w
    # if affine save w and sum
    @staticmethod
    def flops_func_bwd(
        has_bias: bool,
        is_affine: bool,
        is_training: bool,
        num_elems: int,
        num_channels: int,
        output_mask,
    ):
        elems_per_channel = num_elems / num_channels
        flops_per_channel = 3 if not is_training else 0  # invstd
        flops_per_channel += 4 * elems_per_channel  # calc dotp
        if output_mask[0]:
            if is_training:
                flops_per_channel += 5 * elems_per_channel
        else:
            #  dx_ptr[j] = dy_ptr[j] * invstd * w;
            flops_per_channel += 2 * elems_per_channel
        return num_channels * flops_per_channel

    def flops_bwd(self):
        return self.flops_func_bwd(
            self.has_bias,
            self.is_affine,
            self.is_training,
            self.num_elems,
            self.num_channels,
            self.output_mask,
        )

    @staticmethod
    def bytes_func_bwd(
        has_bias: bool,
        is_affine: bool,
        is_training: bool,
        num_elems: int,
        num_channels: int,
        bpe_in: int,
        bpe_out: int,
        output_mask,
    ):
        # assumes everything read once and cached
        # assumes grad_out is bpe_out, everything else is bpe_in
        # read grad_out and the input once, invstd if it is saved

        # read grad_out and input (if mask is true and is_training), write grad_in
        bytes = num_elems * bpe_out + num_elems * bpe_in * (
            2 if output_mask[0] and is_training else 1
        )
        if is_training:
            bytes += num_channels * bpe_in  # invstd
        # read weight if affine
        if is_affine:
            # bias is never read
            bytes += num_channels * bpe_in
            # write grad_weight and grad_bias if affine and training
            if is_training:
                bytes += num_channels * bpe_in * (2 if has_bias else 1)
        return bytes

    def bytes_bwd(self):
        return self.bytes_func_bwd(
            self.has_bias,
            self.is_affine,
            self.is_training,
            self.num_elems,
            self.num_channels,
            self.bpe_in,
            self.bpe_out,
            self.output_mask,
        )


# There are separate calls for fwd and bwd calls, so we need separate classes
class BatchNorm(Normalization):
    """
    Batch Normalization
    Forward pass is almost identical to a unary op
    but flops is a multiply-add and bytes also loads scale and bias
    https://arxiv.org/abs/1502.03167
    """

    @staticmethod
    def get_param_details(event):
        args_input_dims = event["args"]["Input Dims"]
        op_shape = tuple(args_input_dims[0])
        dtype_in = event["args"]["Input type"][0]
        stride_input = tuple(event["args"]["Input Strides"][0])
        is_affine = optional_tensor_passed(args_input_dims[2])
        is_training = parse_bool(event["args"]["Concrete Inputs"][5])
        dtype_out = None
        stride_output = None
        # batch norm is defined to have exactly 1 batch dimension and the num_channels is dimension 1
        # https://github.com/pytorch/pytorch/blob/ff649d49c213c46b3883d8778717157406126743/aten/src/ATen/native/miopen/BatchNorm_miopen.cpp#L92C8-L92C21
        num_channels = args_input_dims[0][1]
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, dtype_out),
            "stride_input": stride_input,
            "stride_output": stride_output,
            "num_channels": num_channels,
            "has_bias": True,
            "is_affine": is_affine,
            "is_training": is_training,
        }

    def flops_bwd(self):
        raise NotImplementedError(
            f"Backward pass for {self.__class__.__name__} is not defined."
        )

    def bytes_bwd(self):
        raise NotImplementedError(
            f"Backward pass for {self.__class__.__name__} is not defined."
        )


class BatchNormBwd(Normalization):
    category = "NORM_bwd"

    @staticmethod
    def get_param_details(event):
        # miopen_batch_norm_backward and cudnn_batch_norm_backward have different paramters
        # https://github.com/pytorch/pytorch/blob/313f45cc476a53a4440fdec3faa63992942992f2/aten/src/ATen/functorch/BatchRulesNorm.cpp#L834
        args_input_dims = event["args"]["Input Dims"]
        # than native_batch_norm_backward!
        input_index = 1
        is_affine_index = 2
        has_output = args_input_dims[0] is not None
        if (
            event["name"] == "aten::cudnn_batch_norm_backward"
            or event["name"] == "aten::miopen_batch_norm_backward"
        ):
            input_index = 0
            has_output = True
            is_training = False  # by assertion
        else:
            is_training = parse_bool(event["args"]["Concrete Inputs"][7])
        op_shape = tuple(args_input_dims[input_index])
        # batch norm is defined to have exactly 1 batch dimension and the num_channels is dimension 1
        num_channels = op_shape[1]
        dtype_in = event["args"]["Input type"][input_index]
        stride_input = tuple(event["args"]["Input Strides"][input_index])
        output_mask = [has_output]
        is_affine = optional_tensor_passed(args_input_dims[is_affine_index])
        dtype_out = None
        stride_output = None
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, dtype_out),
            "stride_input": stride_input,
            "stride_output": stride_output,
            "num_channels": num_channels,
            "has_bias": True,
            "is_affine": is_affine,
            "is_training": is_training,
            "output_mask": output_mask,
        }

    def flops(self):
        return self.flops_func_bwd(
            self.has_bias,
            self.is_affine,
            self.is_training,
            self.num_elems,
            self.num_channels,
            self.output_mask,
        )

    def bytes(self):
        return self.bytes_func_bwd(
            self.has_bias,
            self.is_affine,
            self.is_training,
            self.num_elems,
            self.num_channels,
            self.bpe_in,
            self.bpe_out,
            self.output_mask,
        )


class LayerNorm(Normalization):
    """
    Layer Normalization
    Forward pass is almost identical to a unary op
    but flops is a multiply-add and bytes also loads scale and bias
    https://arxiv.org/abs/1607.06450
    """

    @staticmethod
    def get_param_details(event):
        args_input_dims = event["args"]["Input Dims"]
        op_shape = tuple(args_input_dims[0])
        concrete_inputs = event["args"]["Concrete Inputs"]
        # concrete_inputs[2] is a string containg [a, b, c, d]... where a,b,c,d are ints
        # could use ast or json.reads but this is simpler
        num_channels = prod(parse_list(concrete_inputs[1], int))
        has_bias = optional_tensor_passed(args_input_dims[3])
        dtype_in = event["args"]["Input type"][0]
        stride_input = tuple(event["args"]["Input Strides"][0])
        is_affine = optional_tensor_passed(args_input_dims[2])
        is_training = True
        dtype_out = None
        stride_output = None
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, dtype_out),
            "stride_input": stride_input,
            "stride_output": stride_output,
            "num_channels": num_channels,
            "has_bias": has_bias,
            "is_affine": is_affine,
            "is_training": is_training,
        }

    def flops_bwd(self):
        raise NotImplementedError(
            f"Backward pass for {self.__class__.__name__} is not defined."
        )

    def bytes_bwd(self):
        raise NotImplementedError(
            f"Backward pass for {self.__class__.__name__} is not defined."
        )


class LayerNormBwd(Normalization):
    category = "NORM_bwd"

    @staticmethod
    def get_param_details(event):
        args_input_dims = event["args"]["Input Dims"]
        op_shape = tuple(args_input_dims[1])
        concrete_inputs = event["args"]["Concrete Inputs"]
        # concrete_inputs[1] is a string containg [a, b, c, d]... where a,b,c,d are ints
        # could use ast or json.reads but this is simpler
        num_channels = prod(parse_list(concrete_inputs[2], int))
        dtype_in = event["args"]["Input type"][1]
        stride_input = tuple(event["args"]["Input Strides"][1])
        output_mask = parse_list(event["args"]["Concrete Inputs"][7], bool)
        is_affine = output_mask[1]
        has_bias = output_mask[2]
        is_training = True
        dtype_out = None
        stride_output = None
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, dtype_out),
            "stride_input": stride_input,
            "stride_output": stride_output,
            "num_channels": num_channels,
            "has_bias": has_bias,
            "is_affine": is_affine,
            "is_training": is_training,
            "output_mask": output_mask,
        }

    def flops(self):
        return self.flops_func_bwd(
            self.has_bias,
            self.is_affine,
            self.is_training,
            self.num_elems,
            self.num_channels,
            self.output_mask,
        )

    def bytes(self):
        return self.bytes_func_bwd(
            self.has_bias,
            self.is_affine,
            self.is_training,
            self.num_elems,
            self.num_channels,
            self.bpe_in,
            self.bpe_out,
            self.output_mask,
        )


class GroupNorm(Normalization):
    # Group Normalization
    # https://arxiv.org/pdf/1803.08494
    # Group normalization divides the channels into groups and computes
    # within each group the mean and variance for normalization.
    # Very similar to LayerNorm and InstanceNorm except there is pooling between elements in a group
    # Group norm with 1 group is the same as Layer Norm
    # Group norm with groups = num_channels is the same as Instance Norm

    # flops calculation for group norm is the same as for the others
    # bytes calculation is the same just reducing the effictive number of channels by num_groups

    @staticmethod
    def get_param_details(event):
        args_input_dims = event["args"]["Input Dims"]
        # concrete_inputs[1] = num_groups
        op_shape = tuple(args_input_dims[0])
        dtype_in = event["args"]["Input type"][0]
        stride_input = tuple(event["args"]["Input Strides"][0])
        is_affine = optional_tensor_passed(args_input_dims[2])
        is_training = True
        dtype_out = None
        stride_output = None
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, dtype_out),
            "stride_input": stride_input,
            "stride_output": stride_output,
            "num_channels": op_shape[1],
            "has_bias": True,
            "is_affine": is_affine,
            "is_training": is_training,
        }

    def flops_bwd(self):
        raise NotImplementedError(
            f"Backward pass for {self.__class__.__name__} is not defined."
        )

    def bytes_bwd(self):
        raise NotImplementedError(
            f"Backward pass for {self.__class__.__name__} is not defined."
        )


class GroupNormBwd(Normalization):
    category = "NORM_bwd"

    @staticmethod
    def get_param_details(event):
        args_input_dims = event["args"]["Input Dims"]
        # concrete_inputs[1] = num_groups
        concrete_inputs = event["args"]["Concrete Inputs"]
        op_shape = tuple(args_input_dims[1])
        dtype_in = event["args"]["Input type"][1]
        stride_input = tuple(event["args"]["Input Strides"][1])
        is_affine = optional_tensor_passed(args_input_dims[4])
        is_training = True
        dtype_out = None
        stride_output = None
        output_mask = parse_list(event["args"]["Concrete Inputs"][9], bool)
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, dtype_out),
            "stride_input": stride_input,
            "stride_output": stride_output,
            "num_channels": op_shape[1] / int(concrete_inputs[8]),
            "has_bias": True,
            "is_affine": is_affine,
            "is_training": is_training,
            "output_mask": output_mask,
        }

    def flops(self):
        return self.flops_func_bwd(
            self.has_bias,
            self.is_affine,
            self.is_training,
            self.num_elems,
            self.num_channels,
            self.output_mask,
        )

    def bytes(self):
        return self.bytes_func_bwd(
            self.has_bias,
            self.is_affine,
            self.is_training,
            self.num_elems,
            self.num_channels,
            self.bpe_in,
            self.bpe_out,
            self.output_mask,
        )


class InstanceNorm(Normalization):
    # Instance Normalization
    # https://arxiv.org/pdf/1607.08022
    # Instance norm actually calls batch norm after a reshape in many cases
    # https://github.com/pytorch/pytorch/blob/1457786f7445fb0e72794aa98c0ebaa3bc24ced5/aten/src/ATen/native/Normalization.cpp#L758
    # but directly using the batch norm implementation will show the wrong input shape
    @staticmethod
    def get_param_details(event):
        args_input_dims = event["args"]["Input Dims"]
        concrete_inputs = event["args"]["Concrete Inputs"]
        op_shape = tuple(args_input_dims[0])
        dtype_in = event["args"]["Input type"][0]
        stride_input = tuple(event["args"]["Input Strides"][0])
        is_affine = optional_tensor_passed(args_input_dims[2])
        # The "use_input_stats" argument means that we need to calculate stats from the batch,
        # effectively the same as how we use training in other cases
        # layernorm actually calls batchnorm and sets is_training to use_input_stats
        is_training = parse_bool(concrete_inputs[5])
        dtype_out = None
        stride_output = None
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, dtype_out),
            "stride_input": stride_input,
            "stride_output": stride_output,
            "num_channels": op_shape[1],  # exactly 1 batch dim in source
            "has_bias": True,
            "is_affine": is_affine,
            "is_training": is_training,
        }

    def flops_bwd(self):
        raise NotImplementedError(
            f"Backward pass for {self.__class__.__name__} is not defined."
        )

    def bytes_bwd(self):
        raise NotImplementedError(
            f"Backward pass for {self.__class__.__name__} is not defined."
        )


class InstanceNormBwd(Normalization):
    # instance_norm_backward does not appear in the traces and does not even exist in
    # https://github.com/pytorch/pytorch/blob/1457786f7445fb0e72794aa98c0ebaa3bc24ced5/aten/src/ATen/native/Normalization.cpp
    category = "NORM_bwd"

    @staticmethod
    def get_param_details(event):
        raise NotImplementedError(f"Backward pass for InstanceNorm is not defined.")

    def flops(self):
        raise NotImplementedError(f"Backward pass for InstanceNorm is not defined.")

    def bytes(self):
        raise NotImplementedError(f"Backward pass for InstanceNorm is not defined.")


class RMSNorm(Normalization):
    # RMS Normalization
    # https://arxiv.org/abs/1910.07467
    # implementation is very different from the others
    # https://github.com/pytorch/pytorch/blob/9f1d4f078298856a78e2ef4692061fada6cf567b/torch/_decomp/decompositions.py#L1808
    @staticmethod
    def get_param_details(event):
        args_input_dims = event["args"]["Input Dims"]
        concrete_inputs = event["args"]["Concrete Inputs"]
        op_shape = tuple(args_input_dims[0])
        dtype_in = event["args"]["Input type"][0]
        stride_input = tuple(event["args"]["Input Strides"][0])
        is_affine = optional_tensor_passed(args_input_dims[2])
        dtype_out = None
        stride_output = None
        num_channels = prod(parse_list(concrete_inputs[1], int))
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, dtype_out),
            "stride_input": stride_input,
            "stride_output": stride_output,
            "num_channels": num_channels,
            "has_bias": False,
            "is_affine": is_affine,
            "is_training": False,
        }

    # x^2, mean, rsqrt(variance + eps), scale, and the weight multiply when affine.
    # https://github.com/pytorch/pytorch/blob/9f1d4f078298856a78e2ef4692061fada6cf567b/torch/_decomp/decompositions.py#L1808
    @staticmethod
    def flops_func(num_elems, num_channels, is_affine):
        rows = num_elems / num_channels
        per_row = num_channels * (
            op_flops_per_elem("pow")
            + op_flops_per_elem("mean")
            + op_flops_per_elem("mul")
        )
        per_row += op_flops_per_elem("add") + op_flops_per_elem("rsqrt")
        if is_affine:
            per_row += num_channels * op_flops_per_elem("mul")
        return rows * per_row

    def flops(self):
        return self.flops_func(self.num_elems, self.num_channels, self.is_affine)

    def bytes(self):
        # assume caching works, read input, write output, read weight if affine
        return (
            self.num_elems * self.bpe_in
            + self.num_elems * self.bpe_out
            + (self.num_channels * self.bpe_in if self.is_affine else 0)
        )

    def flops_bwd(self):
        raise NotImplementedError(
            f"Backward pass for {self.__class__.__name__} is not defined."
        )

    def bytes_bwd(self):
        raise NotImplementedError(
            f"Backward pass for {self.__class__.__name__} is not defined."
        )


class RMSNormBwd(Normalization):
    category = "NORM_bwd"

    @staticmethod
    def get_param_details(event):
        args_input_dims = event["args"]["Input Dims"]
        concrete_inputs = event["args"]["Concrete Inputs"]
        op_shape = tuple(args_input_dims[1])
        dtype_in = event["args"]["Input type"][1]
        stride_input = tuple(event["args"]["Input Strides"][1])
        is_affine = optional_tensor_passed(args_input_dims[4])
        dtype_out = None
        stride_output = None
        num_channels = prod(parse_list(concrete_inputs[2], int))
        output_mask = parse_list(event["args"]["Concrete Inputs"][5], bool)
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, dtype_out),
            "stride_input": stride_input,
            "stride_output": stride_output,
            "num_channels": num_channels,
            "has_bias": False,
            "is_affine": is_affine,
            "is_training": False,
            "output_mask": output_mask,
        }

    def flops(self):
        return self.flops_bwd()

    def bytes(self):
        return self.bytes_bwd()

    def flops_bwd(self):
        non_normalized_elems = self.num_elems / self.num_channels
        # if weights not null, multiply by grad_out
        flops = 0 if not self.is_affine else self.num_elems
        # compute x_hat = input * rstd
        flops += self.num_elems

        if self.output_mask[0]:
            # compute grad in
            # compute dot product along normalized shape, then use it to compute grad_in
            flops += 2 * self.num_elems  # compute dot product
            flops += 4 * self.num_elems  # compute grad_in using dot product
        if self.output_mask[1] and self.is_affine:
            # compute weights grad
            flops += (
                self.num_elems
            )  # compute grad_weight by multiplying grad_out and x_hat
            if non_normalized_elems > 1:
                flops += (
                    self.num_elems
                )  # accumulates num_channels elements from all inputs
        return flops

    def bytes_bwd(self):
        # read grad_out, input, weight if not null, write grad_in, grad_weight if not null
        bytes = (
            self.num_elems * self.bpe_out + self.num_elems * self.bpe_in * 2
        )  # grad_out and input
        if self.is_affine:
            bytes += self.num_channels * self.bpe_in * 2  # weight and grad_weight
        return bytes


# ==============================================================================
# MoE Communication – MoEDispatch / MoECombine (token routing)
# ==============================================================================


class MoEComm:
    """
    MoE all-to-all token dispatch/combine: pure communication, no FLOPS.

    In the trace:
      MoEDispatch:  Input Dims[0] = (num_tokens_local, hidden_dim)
      MoECombine:   Input Dims[0] = (num_tokens_dispatched, hidden_dim)

    bytes() = num_tokens × hidden_dim × bpe (data volume moved).
    """

    category = "MoE_comm_fwd"
    bwd_category = "MoE_comm_bwd"

    def __init__(self, event, arch=None, **kwargs):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)
        self.num_tokens = self.param_details["num_tokens"]
        self.hidden_dim = self.param_details["hidden_dim"]
        self.bpe = self.param_details["bpe"]

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"].get("Input Dims", [])
        input_types = event["args"].get("Input type", [])
        tok_shape = input_dims[0] if input_dims else []
        num_tokens = tok_shape[0] if len(tok_shape) >= 1 else None
        hidden_dim = tok_shape[1] if len(tok_shape) >= 2 else None
        dtype = input_types[0] if input_types else ""
        bpe = name2bpe(dtype) if dtype else None
        return {"num_tokens": num_tokens, "hidden_dim": hidden_dim, "bpe": bpe}

    def flops(self):
        return 0

    def flops_bwd(self):
        return 0

    def bytes(self):
        if self.num_tokens is None or self.hidden_dim is None or self.bpe is None:
            return None
        return self.num_tokens * self.hidden_dim * self.bpe

    def bytes_bwd(self, bytes_per_element=None):
        return self.bytes()

    def get_maf_type(self):
        return None

    def get_compute_precision(self):
        return None


class moe_dispatch(MoEComm):
    """MoEDispatch (forward): routes local tokens to remote expert ranks."""

    pass


class moe_combine(MoEComm):
    """MoECombine (forward): collects expert outputs back to local tokens."""

    pass


# ==============================================================================
# Causal Conv1D – DaoAILab depthwise 1D convolution
# ==============================================================================


class CausalConv1d:
    """
    DaoAILab causal_conv1d: depthwise 1D convolution used in Mamba/SSM.

    In the trace:
      Input Dims[0] = (batch, channels, seq_len)  — input tensor
      Input Dims[1] = (channels, kernel_size)      — conv weight
      Input Dims[2] = (channels,)                  — bias (optional)

    FLOPS = 2 × batch × channels × seq_len × kernel_size (depthwise conv).
    """

    category = "SSM_fwd"
    bwd_category = None

    def __init__(self, event, arch=None, **kwargs):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)
        input_types = event["args"].get("Input type", [])
        dtype = input_types[0] if input_types else "c10::BFloat16"
        bpe = name2bpe(dtype) if dtype else None
        self.bpe = bpe if bpe is not None else 2

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]

        x_shape = input_dims[0]
        w_shape = input_dims[1]

        batch = x_shape[0]
        channels = x_shape[1]
        seq_len = x_shape[2]
        kernel_size = w_shape[1]

        has_bias = (
            len(input_dims) > 2
            and isinstance(input_dims[2], (list, tuple))
            and len(input_dims[2]) > 0
        )

        return {
            "batch": batch,
            "channels": channels,
            "seq_len": seq_len,
            "kernel_size": kernel_size,
            "has_bias": has_bias,
        }

    def flops(self):
        p = self.param_details
        return 2 * p["batch"] * p["channels"] * p["seq_len"] * p["kernel_size"]

    def bytes(self):
        if self.bpe is None:
            return None
        p = self.param_details
        input_bytes = p["batch"] * p["channels"] * p["seq_len"] * self.bpe
        weight_bytes = p["channels"] * p["kernel_size"] * self.bpe
        output_bytes = p["batch"] * p["channels"] * p["seq_len"] * self.bpe
        bias_bytes = p["channels"] * self.bpe if p["has_bias"] else 0
        return input_bytes + weight_bytes + output_bytes + bias_bytes

    def get_maf_type(self):
        return "matrix"

    def get_compute_precision(self):
        dtype = self.event["args"].get("Input type", [None])[0]
        return torch_dtype_map(dtype) if dtype else None


class causal_conv1d_fwd(CausalConv1d):
    """DaoAILab::_causal_conv1d_fwd_cpp forward pass."""

    pass


# ==============================================================================
# RoPE – Fused Rotary Position Embedding
# ==============================================================================


class FusedRoPE:
    """
    TransformerEngine FusedRoPEFunc: elementwise rotary position embedding.

    In the trace:
      Input Dims[0] = (seq_len, batch, heads, head_dim)  — input tensor
      Input Dims[1] = (seq_len, 1, 1, head_dim)          — cos/sin table

    FLOPS: each pair of elements in head_dim requires 4 muls + 2 adds = 6 ops.
    Total = 3 × num_elements (since 6 ops per 2 elements).
    """

    category = "RoPE_fwd"
    bwd_category = None

    def __init__(self, event, arch=None, **kwargs):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)
        input_types = event["args"].get("Input type", [])
        dtype = input_types[0] if input_types else "c10::BFloat16"
        bpe = name2bpe(dtype) if dtype else None
        self.bpe = bpe if bpe is not None else 2

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        t_shape = input_dims[0]
        return {
            "seq_len": t_shape[0],
            "batch": t_shape[1],
            "heads": t_shape[2],
            "head_dim": t_shape[3],
            "num_elements": prod(t_shape),
        }

    def flops(self):
        return 3 * self.param_details["num_elements"]

    def bytes(self):
        if self.bpe is None:
            return None
        n = self.param_details["num_elements"]
        return 2 * n * self.bpe

    def get_maf_type(self):
        return "vector"

    def get_compute_precision(self):
        input_types = self.event["args"].get("Input type", [])
        dtype = input_types[0] if input_types else None
        return torch_dtype_map(dtype) if dtype else None


class fused_rope_fwd(FusedRoPE):
    """FusedRoPEFunc forward pass."""

    pass


# ==============================================================================
# CrossEntropy – Fused softmax + negative log-likelihood
# ==============================================================================


class CrossEntropy:
    """
    Fused CrossEntropyFunction: online softmax + cross-entropy loss.

    In the trace:
      Input Dims[0] = (batch, 1, vocab_size)  — logits
      Input Dims[1] = (batch, 1)              — targets

    FLOPS: exp, sum, log, and subtract per logit, from ``OP_FLOPS_PER_ELEM``.
    The target lookup moves no arithmetic.
    """

    category = "CrossEntropy_fwd"
    bwd_category = None

    def __init__(self, event, arch=None, **kwargs):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)
        input_types = event["args"].get("Input type", [])
        dtype = input_types[0] if input_types else "c10::BFloat16"
        bpe = name2bpe(dtype) if dtype else None
        self.bpe = bpe if bpe is not None else 2

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        logits_shape = input_dims[0]
        batch = logits_shape[0]
        vocab_size = logits_shape[-1]
        return {
            "batch": batch,
            "vocab_size": vocab_size,
            "logits_shape": logits_shape,
        }

    def flops(self):
        p = self.param_details
        per_logit = (
            op_flops_per_elem("exp")
            + op_flops_per_elem("sum")
            + op_flops_per_elem("log")
            + op_flops_per_elem("sub")
        )
        return per_logit * p["batch"] * p["vocab_size"]

    def bytes(self):
        if self.bpe is None:
            return None
        p = self.param_details
        logits_bytes = prod(p["logits_shape"]) * self.bpe
        target_bpe = 8  # long int
        target_bytes = p["batch"] * target_bpe
        output_bytes = p["batch"] * 4  # loss is float32
        return logits_bytes + target_bytes + output_bytes

    def get_maf_type(self):
        return "vector"

    def get_compute_precision(self):
        input_types = self.event["args"].get("Input type", [])
        dtype = input_types[0] if input_types else None
        return torch_dtype_map(dtype) if dtype else None


class cross_entropy_fwd(CrossEntropy):
    """CrossEntropyFunction forward pass."""

    pass


# ==============================================================================
# MambaSSD – MambaSplitConv1dScanCombinedFn (fused SSM kernel)
# ==============================================================================


class MambaSSD:
    """
    Perf model for MambaSplitConv1dScanCombinedFn (Mamba-2 SSD algorithm).

    This fused autograd function combines conv1d + selective scan using the
    State Space Duality (SSD) chunked algorithm from Tri Dao et al.
    (https://arxiv.org/abs/2405.21060).

    Trace layout (18 input slots):
      [0] zxbcdt         (B, T, combined_dim)  — fused projection
      [1] conv1d_weight  (conv_channels, d_conv)
      [2] conv1d_bias    (conv_channels,)
      [3] dt_bias        (H,)                  — nheads
      [4] A              (H,)
      [5] D              (H,)
      [6] chunk_size     Scalar = C
      [15] headdim       Scalar = P
      [16] ngroups       Scalar = G

    Derived:
      d_inner = H × P
      d_state = (combined_dim − 2·d_inner − H) / (2·G)
      conv_channels = d_inner + 2·G·d_state  (should match Input[1][0])

    FLOPS (matmul terms from the 4-step SSD algorithm):
      conv1d:         2 · B · conv_channels · T · d_conv
      CB^T (step 1):  2 · B · G · T · C · N
      M@X  (step 1):  2 · B · H · T · C · P
      B^T@X (step 2): 2 · B · H · T · N · P
      C@h   (step 4): 2 · B · H · T · N · P
    """

    category = "SSM_fwd"
    bwd_category = "SSM_bwd"

    def __init__(self, event, arch=None, **kwargs):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)
        input_types = event["args"].get("Input type", [])
        dtype = input_types[0] if input_types else "c10::BFloat16"
        bpe = name2bpe(dtype) if dtype else None
        self.bpe = bpe if bpe is not None else 2

        self.bpe_dt_bias = self._param_bpe(input_types, 3, 4)
        self.bpe_A = self._param_bpe(input_types, 4, 4)
        self.bpe_D = self._param_bpe(input_types, 5, self.bpe)

    @staticmethod
    def _param_bpe(input_types, slot, default):
        """Derive bytes-per-element for a parameter slot, falling back to default."""
        if len(input_types) > slot and input_types[slot]:
            bpe = name2bpe(input_types[slot])
            return bpe if bpe is not None else default
        return default

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        concrete = event["args"].get("Concrete Inputs", [])

        zxbcdt_shape = input_dims[0]  # (B, T, combined_dim)
        conv_w_shape = input_dims[1]  # (conv_channels, d_conv)
        dt_bias_shape = input_dims[3]  # (H,)

        B = zxbcdt_shape[0]
        T = zxbcdt_shape[1]
        combined_dim = zxbcdt_shape[2]
        conv_channels = conv_w_shape[0]
        d_conv = conv_w_shape[1]
        H = dt_bias_shape[0]

        C = int(concrete[6]) if len(concrete) > 6 and concrete[6] else 128
        P = int(concrete[15]) if len(concrete) > 15 and concrete[15] else 64
        G = int(concrete[16]) if len(concrete) > 16 and concrete[16] else 1

        d_inner = H * P
        numerator = combined_dim - 2 * d_inner - H
        denom = 2 * G
        if numerator <= 0 or numerator % denom != 0:
            raise ValueError(
                f"Cannot derive d_state: combined_dim={combined_dim}, "
                f"H={H}, P={P}, G={G}, d_inner={d_inner}, "
                f"numerator={numerator}, denom={denom}"
            )
        N = numerator // denom

        return {
            "B": B,
            "T": T,
            "H": H,
            "P": P,
            "G": G,
            "N": N,
            "C": C,
            "d_inner": d_inner,
            "d_conv": d_conv,
            "conv_channels": conv_channels,
            "combined_dim": combined_dim,
        }

    def flops(self):
        p = self.param_details
        B, T, H, P, G, N, C = (
            p["B"],
            p["T"],
            p["H"],
            p["P"],
            p["G"],
            p["N"],
            p["C"],
        )
        conv_channels, d_conv = p["conv_channels"], p["d_conv"]

        flops_conv1d = 2 * B * conv_channels * T * d_conv
        flops_cbt = 2 * B * G * T * C * N  # Step 1a: C @ B^T
        flops_mx = 2 * B * H * T * C * P  # Step 1b: M @ X
        flops_chunk_state = 2 * B * H * T * N * P  # Step 2: B^T @ X
        flops_state_out = 2 * B * H * T * N * P  # Step 4: C @ h

        return flops_conv1d + flops_cbt + flops_mx + flops_chunk_state + flops_state_out

    def bytes(self):
        p = self.param_details
        B, T = p["B"], p["T"]
        combined_dim = p["combined_dim"]
        d_inner = p["d_inner"]
        conv_channels, d_conv = p["conv_channels"], p["d_conv"]
        H = p["H"]

        read_input = B * T * combined_dim * self.bpe
        read_conv_w = conv_channels * d_conv * self.bpe
        read_conv_b = conv_channels * self.bpe
        read_params = H * self.bpe_dt_bias + H * self.bpe_A + H * self.bpe_D
        write_output = B * T * d_inner * self.bpe

        return read_input + read_conv_w + read_conv_b + read_params + write_output

    def flops_bwd(self):
        return self.flops()

    def bytes_bwd(self, bytes_per_element=None):
        return self.bytes()

    def get_maf_type(self):
        return "matrix"

    def get_compute_precision(self):
        dtype = self.event["args"].get("Input type", [None])[0]
        return torch_dtype_map(dtype) if dtype else None


class mamba_ssd_fwd(MambaSSD):
    """MambaSplitConv1dScanCombinedFn forward pass."""

    pass


# ---------------------------------------------------------------------------
# primus_turbo FP8 ops (#626)
# ---------------------------------------------------------------------------


class hipblaslt_gemm_fp8(GEMM):
    """
    primus_turbo_cpp_extension::hipblaslt_gemm_fp8 — FP8 GEMM via hipBLASLt.

    9-slot input layout (from Primus-Turbo C++ binding):
      hipblaslt_gemm_fp8(A, scaleA_inv, B, scaleB_inv,
                         out_dtype, transA, transB, transC, granularity)

    Trace event layout:
      Input Dims:  ((A0, A1), (), (B0, B1), (), (), (), (), (), ())
      Input type:  (fp8, float, fp8, float, Scalar, ...)
      Concrete Inputs: ('', '', '', '', '<dtype_enum>', '<transA>', '<transB>', '<transC>', '')
    """

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        # Concrete Inputs may be missing (older traces) or present-but-None
        # (some kineto exporters); normalize to [] for both cases.
        concrete = event["args"].get("Concrete Inputs") or []

        A_shape = list(input_dims[0])
        B_shape = list(input_dims[2])

        trans_a = parse_bool(concrete[5]) if len(concrete) > 5 else False
        trans_b = parse_bool(concrete[6]) if len(concrete) > 6 else False
        trans_c = parse_bool(concrete[7]) if len(concrete) > 7 else False

        # Replicate C++ transC swap (hipblaslt_gemm.cpp)
        if trans_c:
            A_shape, B_shape = B_shape, A_shape
            trans_a, trans_b = not trans_b, not trans_a

        M = A_shape[1] if trans_a else A_shape[0]
        K = A_shape[0] if trans_a else A_shape[1]
        N = B_shape[0] if trans_b else B_shape[1]

        dtype_A_B = (event["args"]["Input type"][0], event["args"]["Input type"][2])
        input_types = event["args"]["Input type"]
        dtype_scaleA = input_types[1] if len(input_types) > 1 else None
        dtype_scaleB = input_types[3] if len(input_types) > 3 else None

        try:
            stride_A = tuple(event["args"]["Input Strides"][0])
            stride_B = tuple(event["args"]["Input Strides"][2])
        except (KeyError, IndexError):
            stride_A = stride_B = None

        return {
            "M": M,
            "N": N,
            "K": K,
            "bias": False,
            "stride_A": stride_A,
            "stride_B": stride_B,
            "dtype_A_B": dtype_A_B,
            "dtype_scaleA": dtype_scaleA,
            "dtype_scaleB": dtype_scaleB,
        }

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        dtype_A_B = self.param_details["dtype_A_B"]
        bpeA = name2bpe(dtype_A_B[0])
        bpeB = name2bpe(dtype_A_B[1])
        assert (
            bpeA is not None and bpeB is not None
        ), f"Data types of A and B are not supported: {dtype_A_B}"
        self.bpe = bpeA
        # FP8 inputs (1 byte), BF16/FP16 output (2 bytes)
        out_bpe = 2 if self.bpe == 1 else self.bpe
        return super().bytes(
            bpe_mat1=self.bpe,
            bpe_mat2=bpeB,
            bpe_bias=self.bpe,
            bpe_output=out_bpe,
        )

    def flops_bwd(self):
        raise NotImplementedError(
            "Backward pass for hipblaslt_gemm_fp8 is not defined."
        )

    def bytes_bwd(self, bytes_per_element=None):
        raise NotImplementedError(
            "Backward pass for hipblaslt_gemm_fp8 is not defined."
        )


class primus_turbo_quantize_fp8(UnaryElementwise):
    """
    primus_turbo_cpp_extension::quantize_fp8_tensorwise

    BF16 → FP8 per-tensor quantize for delayed-scaling tensorwise recipe.
    Trace arg layout: (tensor, scale_inv, amax) where tensor is BF16 2-D,
    scale_inv and amax are scalars.

    Memory-bandwidth bound: reads 2·M·N bytes (BF16), writes M·N bytes (FP8).
    """

    @staticmethod
    def get_param_details(event):
        args_input_dims = event["args"]["Input Dims"]
        op_shape = tuple(args_input_dims[0])
        dtype_in = event["args"]["Input type"][0]
        try:
            stride_input = tuple(event["args"]["Input Strides"][0])
        except (KeyError, IndexError):
            stride_input = None
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, "c10::Float8_e4m3fnuz"),
            "stride_input": stride_input,
            "stride_output": None,
        }


# ---------------------------------------------------------------------------
# primus fused_ln_modulate (#627)
# ---------------------------------------------------------------------------


class FusedLnModulate(Normalization):
    """
    primus::fused_ln_modulate — forward

    Fused LayerNorm + scale/shift modulation for MM-DiT / DiT blocks.
    Input: x:(T,B,H), scale:(B,H), shift:(B,H), eps (scalar).

    Memory-bandwidth bound:
      fwd bytes = 2·T·B·H·bpe (read x, write y) + 2·B·H·bpe (read scale, shift)
                  + 2·T·B·4 (write mean, rstd as float32, one per row)
      flops ≈ T·B·H·12 (LN: subtract mean, square, sum, rsqrt, normalize ≈ 8;
              modulate: scale + shift ≈ 2; residual: 2)
    """

    @staticmethod
    def get_param_details(event):
        args_input_dims = event["args"]["Input Dims"]
        x_shape = tuple(args_input_dims[0])
        dtype_in = event["args"]["Input type"][0]
        try:
            stride_input = tuple(event["args"]["Input Strides"][0])
        except (KeyError, IndexError):
            stride_input = None

        _T, _B, H = x_shape[0], x_shape[1], x_shape[2]
        return {
            "op_shape": x_shape,
            "dtype_in_out": (dtype_in, None),
            "stride_input": stride_input,
            "stride_output": None,
            "num_channels": H,
            "has_bias": True,
            "is_affine": True,
            "is_training": True,
        }

    def flops(self):
        return self.num_elems * 12

    def bytes(self):
        bpe = self.bpe_in
        T = self.param_details["op_shape"][0]
        B = self.param_details["op_shape"][1]
        H = self.num_channels
        T_B_H = self.num_elems
        read_x = T_B_H * bpe
        write_y = T_B_H * bpe
        read_scale_shift = 2 * B * H * bpe
        write_mean_rstd = 2 * T * B * 4
        return read_x + write_y + read_scale_shift + write_mean_rstd

    def flops_bwd(self):
        raise NotImplementedError("Use FusedLnModulateBackward for the backward pass.")

    def bytes_bwd(self):
        raise NotImplementedError("Use FusedLnModulateBackward for the backward pass.")


class FusedLnModulateBackward(Normalization):
    """
    primus::fused_ln_modulate_backward

    Backward pass of the fused LN+modulate kernel.
    Input: grad_out:(T,B,H), x_norm:(T,B,H), mean:(B*T,), rstd:(B*T,), mod_grad:(B,H)

    Memory-bandwidth bound:
      bwd bytes = 2·T·B·H·bpe (read grad_out, x_norm) + 2·T·B·4 (read mean, rstd)
                  + T·B·H·bpe (write x_grad) + 2·B·H·bpe (write scale_grad, shift_grad)
                  + B·H·bpe (read modulation_grad)
    """

    category = "NORM_bwd"

    @staticmethod
    def get_param_details(event):
        args_input_dims = event["args"]["Input Dims"]
        grad_shape = tuple(args_input_dims[0])
        dtype_in = event["args"]["Input type"][0]
        try:
            stride_input = tuple(event["args"]["Input Strides"][0])
        except (KeyError, IndexError):
            stride_input = None

        _T, _B, H = grad_shape[0], grad_shape[1], grad_shape[2]
        return {
            "op_shape": grad_shape,
            "dtype_in_out": (dtype_in, None),
            "stride_input": stride_input,
            "stride_output": None,
            "num_channels": H,
            "has_bias": True,
            "is_affine": True,
            "is_training": True,
            "output_mask": [True, True, True],
        }

    def flops(self):
        return self.num_elems * 15

    def bytes(self):
        bpe = self.bpe_in
        T_B_H = self.num_elems
        B = self.param_details["op_shape"][1]
        T = self.param_details["op_shape"][0]
        H = self.num_channels
        read_grad_x_norm = 2 * T_B_H * bpe
        read_mean_rstd = 2 * B * T * 4
        write_x_grad = T_B_H * bpe
        write_scale_shift_grad = 2 * B * H * bpe
        read_mod_grad = B * H * bpe
        return (
            read_grad_x_norm
            + read_mean_rstd
            + write_x_grad
            + write_scale_shift_grad
            + read_mod_grad
        )

    def flops_bwd(self):
        raise NotImplementedError

    def bytes_bwd(self):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# primus_turbo MXFP4 ops (#637)
# ---------------------------------------------------------------------------


class hipblaslt_gemm_fp4(GEMM):
    """
    primus_turbo_cpp_extension::hipblaslt_gemm_fp4 — MXFP4 GEMM via hipBLASLt.

    9-slot input layout (from Primus-Turbo C++ binding `hipblaslt_gemm_fp4`):
      hipblaslt_gemm_fp4(A, scaleA_inv, B, scaleB_inv,
                         out_dtype, transA, transB, transC, granularity)

    Trace event layout:
      Input Dims:  ((A0, A1), (scA0, scA1), (B0, B1), (scB0, scB1),
                    (), (), (), (), ())
      Input type:  (Float4_e2m1fn_x2, Float8_e8m0fnu,
                    Float4_e2m1fn_x2, Float8_e8m0fnu, Scalar, ...)
      Concrete Inputs: ('', '', '', '', '<dtype_enum>',
                        '<transA>', '<transB>', '<transC>', '<granularity>')

    Key differences from `hipblaslt_gemm_fp8`:
      1. K is packed: `Float4_e2m1fn_x2` packs two FP4 values per byte. The
         traced tensor shape uses K_packed = K/2. The perf model multiplies
         K by 2 to recover the logical K, mirroring the C++ binding.
      2. Scale slots 1 and 3 are 2-D E8M0 tensors of shape (M, K/32) and
         (N, K/32) (MXFP4 block-wise, 32-element blocks). Their bytes are
         folded into the model.
      3. The transC swap is identical to FP8 (A↔B with transA/transB inversion).
      4. hipBLASLt only supports the NT layout for MXFP4. The model still
         accepts other flags so it tolerates future relaxations and avoids
         silently failing on legacy traces.
    """

    MXFP4_BLOCK_SIZE = 32

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        concrete = event["args"].get("Concrete Inputs") or []

        A_shape = list(input_dims[0])
        B_shape = list(input_dims[2])

        trans_a = parse_bool(concrete[5]) if len(concrete) > 5 else False
        trans_b = parse_bool(concrete[6]) if len(concrete) > 6 else False
        trans_c = parse_bool(concrete[7]) if len(concrete) > 7 else False

        if trans_c:
            A_shape, B_shape = B_shape, A_shape
            trans_a, trans_b = not trans_b, not trans_a

        M = A_shape[1] if trans_a else A_shape[0]
        K_packed = A_shape[0] if trans_a else A_shape[1]
        K = K_packed * 2
        N = B_shape[0] if trans_b else B_shape[1]

        input_types = event["args"]["Input type"]
        dtype_A_B = (input_types[0], input_types[2])
        dtype_scaleA = input_types[1] if len(input_types) > 1 else None
        dtype_scaleB = input_types[3] if len(input_types) > 3 else None

        try:
            stride_A = tuple(event["args"]["Input Strides"][0])
            stride_B = tuple(event["args"]["Input Strides"][2])
        except (KeyError, IndexError):
            stride_A = stride_B = None

        return {
            "M": M,
            "N": N,
            "K": K,
            "bias": False,
            "stride_A": stride_A,
            "stride_B": stride_B,
            "dtype_A_B": dtype_A_B,
            "dtype_scaleA": dtype_scaleA,
            "dtype_scaleB": dtype_scaleB,
        }

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        dtype_A_B = self.param_details["dtype_A_B"]
        bpeA = name2bpe(dtype_A_B[0])
        bpeB = name2bpe(dtype_A_B[1])
        assert (
            bpeA is not None and bpeB is not None
        ), f"Data types of A and B are not supported: {dtype_A_B}"
        # K is the unpacked element count. A traced Float4 element is one
        # byte, so operand bytes use the packed shape (K_packed = K/2).
        # GEMM.bytes_func cannot fold in the E8M0 block scales, which add
        # about 3% to the operand bandwidth.
        M, N, K = self.M, self.N, self.K
        block = self.MXFP4_BLOCK_SIZE
        scales_per_row = (K + block - 1) // block
        bytes_A = M * (K // 2) * bpeA
        bytes_B = N * (K // 2) * bpeB
        bpe_scaleA = name2bpe(self.param_details.get("dtype_scaleA")) or 1
        bpe_scaleB = name2bpe(self.param_details.get("dtype_scaleB")) or 1
        bytes_scaleA = M * scales_per_row * bpe_scaleA
        bytes_scaleB = N * scales_per_row * bpe_scaleB
        # MXFP4 output is BF16/FP16 (2 bytes). The binding asserts a 16-bit
        # floating-point output dtype so we hard-code 2 here.
        bytes_out = M * N * 2
        return bytes_A + bytes_B + bytes_scaleA + bytes_scaleB + bytes_out

    def flops_bwd(self):
        raise NotImplementedError(
            "Backward pass for hipblaslt_gemm_fp4 is not defined."
        )

    def bytes_bwd(self, bytes_per_element=None):
        raise NotImplementedError(
            "Backward pass for hipblaslt_gemm_fp4 is not defined."
        )


class primus_turbo_quantize_mxfp4_dual(UnaryElementwise):
    """
    primus_turbo_cpp_extension::quantize_mxfp4_dual

    Dual rowwise+colwise BF16 → MXFP4 quantize for the NT GEMM layout
    (row-packed A for the forward pass, col-packed copy for the weight-grad
    backward pass). Produces both packed outputs and their E8M0 block-wise
    scales in a single kernel.

    12-slot input layout (from `quantize_mxfp4_dual` C++ binding):
      (input, dest_dtype, rowwise_use_2d_block, rowwise_use_sr, rowwise_use_rht,
       colwise_use_2d_block, colwise_use_sr, colwise_use_rht,
       shuffle_rowwise_scale, shuffle_rowwise,
       shuffle_colwise_scale, shuffle_colwise)

    Trace arg layout: tensor at slot 0 (BF16/FP16 2-D); all other slots are
    scalars and contribute no extra memory traffic.

    Memory-bandwidth bound (approx 3.06·M·N for the typical BF16-in case):
      read  = M*N * bpe_in                         (BF16 input)
      write = 2 * M*N / 2                          (rowwise + colwise FP4)
            + M * ceil(N/32) + N * ceil(M/32)      (rowwise + colwise scales)
    """

    MXFP4_BLOCK_SIZE = 32

    @staticmethod
    def get_param_details(event):
        args_input_dims = event["args"]["Input Dims"]
        op_shape = tuple(args_input_dims[0])
        dtype_in = event["args"]["Input type"][0]
        try:
            stride_input = tuple(event["args"]["Input Strides"][0])
        except (KeyError, IndexError):
            stride_input = None
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, "c10::Float4_e2m1fn_x2"),
            "stride_input": stride_input,
            "stride_output": None,
        }

    def bytes(self):
        M, N = self.param_details["op_shape"]
        bpe_in = self.bpe_in
        if bpe_in is None:
            return None
        block = self.MXFP4_BLOCK_SIZE
        read_in = M * N * bpe_in
        write_rowwise_fp4 = (
            M * N + 1
        ) // 2  # packed FP4, ceil-div for odd element counts
        write_colwise_fp4 = (N * M + 1) // 2
        write_rowwise_scale = M * ((N + block - 1) // block)
        write_colwise_scale = N * ((M + block - 1) // block)
        return (
            read_in
            + write_rowwise_fp4
            + write_colwise_fp4
            + write_rowwise_scale
            + write_colwise_scale
        )


# ---------------------------------------------------------------------------
# aiter MXFP4 GEMM ops (#644)
# ---------------------------------------------------------------------------


class aiter_gemm_a4w4(GEMM):
    """
    aiter::gemm_a4w4 — MXFP4 GEMM via the AITER native FP4 ASM backend.

    9-positional-arg layout (from aiter/ops/gemm_op_a4w4.py):
      aiter::gemm_a4w4(A, B, scaleA, scaleB, out, dtype, alpha, beta, bpreshuffle)

    Trace event layout:
      Input Dims:  ((A0, A1), (B0, B1), (scA0, scA1), (scB0, scB1),
                    (), (), (), (), ())
      Input type:  (Float4_e2m1fn_x2, Float4_e2m1fn_x2,
                    Float8_e8m0fnu,   Float8_e8m0fnu,
                    '', 'Scalar', 'Scalar', 'Scalar', 'Scalar')
      Concrete Inputs: ('', '', '', '', '', '<dtype_enum>',
                        '<alpha>', '<beta>', '<bpreshuffle>')

    Differences vs `hipblaslt_gemm_fp4`:
      - Slot ordering: (A, B, scaleA, scaleB) at slots (0, 1, 2, 3) instead of
        the hipBLASLt layout (A, scaleA, B, scaleB) at slots (0, 1, 2, 3).
      - Trailing scalars are (dtype, alpha, beta, bpreshuffle) instead of
        (transA, transB, transC, granularity); transA/transB/transC are not
        in the trace because the aiter binding only supports the NT layout
        (transA=False, transB=True) and BF16 output.
      - `bpreshuffle=True` changes the in-memory layout of A/B/scales (and
        their padding to [16, 16] tiles) but does not change the byte count
        touched at roofline granularity, so bytes() is reused unchanged.

    The internal `aiter::_gemm_a4w4_asm` cpu_op (the leaf launching the GPU
    kernel) uses the same first 4 slots plus an output tensor at slot 4;
    both events share this class. See `op_to_perf_model_class_map`.
    """

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        input_types = event["args"]["Input type"]

        A_shape = list(input_dims[0])
        B_shape = list(input_dims[1])

        # The aiter binding only supports the NT layout; transA/transB/transC
        # are not in the trace. Hard-code NT and skip the transC swap that
        # hipblaslt_gemm_fp4 inherits.
        trans_a = False
        trans_b = True

        M = A_shape[1] if trans_a else A_shape[0]
        K_packed = A_shape[0] if trans_a else A_shape[1]
        K = K_packed * 2  # FP4 packing: 2 logical elements per byte
        N = B_shape[0] if trans_b else B_shape[1]

        dtype_A_B = (input_types[0], input_types[1])
        dtype_scaleA = input_types[2] if len(input_types) > 2 else None
        dtype_scaleB = input_types[3] if len(input_types) > 3 else None

        try:
            stride_A = tuple(event["args"]["Input Strides"][0])
            stride_B = tuple(event["args"]["Input Strides"][1])
        except (KeyError, IndexError):
            stride_A = stride_B = None

        return {
            "M": M,
            "N": N,
            "K": K,
            "bias": False,
            "stride_A": stride_A,
            "stride_B": stride_B,
            "dtype_A_B": dtype_A_B,
            "dtype_scaleA": dtype_scaleA,
            "dtype_scaleB": dtype_scaleB,
        }

    # MXFP4 block size (32-element granularity) is intrinsic to the FP4 GEMM
    # bytes formula and is reused from hipblaslt_gemm_fp4.
    MXFP4_BLOCK_SIZE = hipblaslt_gemm_fp4.MXFP4_BLOCK_SIZE

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        # Same workload, same byte count — aiter's bpreshuffle layout changes
        # the in-memory arrangement of A/B/scales but not the bytes touched.
        # Delegate to hipblaslt_gemm_fp4.bytes which only reads M/N/K and
        # param_details (dtype_A_B, dtype_scaleA, dtype_scaleB), all of which
        # this class populates identically.
        return hipblaslt_gemm_fp4.bytes(self)


class gemm_fp4_impl(GEMM):
    """
    primus_turbo::gemm_fp4_impl — MXFP4 GEMM dispatcher.

    When this op appears as the leaf cpu_op (no inner ``hipblaslt_gemm_fp4``
    or ``aiter_gemm_a4w4`` children), it dispatches directly to the
    MFMA_F32_32x32x64_F4 matrix instruction on gfx950.

    Dual MXFP4 GEMM: Y[M, N] = dequant(A[M, K]) @ dequant(B[N, K]).T
    where A and B are FP4 E2M1 packed as Float4_e2m1fn_x2 (two values per byte)
    with per-32-element E8M0 block scales.

    Roofline calculation -- FLOPs:
        FLOPs = 2 * M * N * K   (standard GEMM)

    Roofline calculation -- Bytes:
        bytes_A      = M * K * 0.5                # FP4 packed
        bytes_B      = N * K * 0.5                # FP4 packed
        bytes_output = M * N * bpe(output)         # BF16 -> 2 bytes
        bytes_bias   = N * bpe(bias) if bias
        bytes_A_scale = dims[1] elems * bpe(types[1])   # E8M0 per-group scales
        bytes_B_scale = dims[4] elems * bpe(types[4])   # E8M0 per-group scales

    Expected Input Dims from trace:
        [[M, K//2], [M, K//32], [], [N, K//2], [N, K//32],
         [], [], [], [], [], [], [N]_or_[], []_or_[M,K//32], []_or_[N,K//32]]

    Expected Input type from trace:
        [Float4_e2m1fn_x2, Float8_e8m0fnu, Scalar, Float4_e2m1fn_x2,
         Float8_e8m0fnu, Scalar, ...]
    """

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"].get("Input type", []) or []
        concrete = event["args"].get("Concrete Inputs", []) or []
        M = dims[0][0]
        K_packed = dims[0][1]
        K = K_packed * 2  # Float4_e2m1fn_x2 packs two FP4 values per byte
        N = dims[3][0]
        has_bias = len(dims) > 11 and len(dims[11]) > 0
        return {
            "B": 1,
            "M": M,
            "N": N,
            "K": K,
            "bias": has_bias,
            "dtype_A_B": (
                types[0],
                types[3],
                concrete[6] if len(concrete) > 6 else None,
            ),
            "bias_dtype": types[11] if has_bias else None,
            "a_scale_shape": tuple(dims[1]),
            "b_scale_shape": tuple(dims[4]),
            "scale_dtype": types[1],
            "has_out_scales": (len(dims) > 12 and dims[12] and len(dims[12]) > 0),
        }

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        dtype_A_B = self.param_details["dtype_A_B"]
        M, N, K = self.M, self.N, self.K
        bpe_A = name2bpe(dtype_A_B[0])
        bpe_B = name2bpe(dtype_A_B[1])
        bpe_output = scalar_type_bpe(dtype_A_B[2])
        bytes_A = M * (K // 2) * bpe_A
        bytes_B = N * (K // 2) * bpe_B
        bytes_output = M * N * bpe_output
        bytes_bias = (
            N * name2bpe(self.param_details["bias_dtype"])
            if self.param_details["bias"]
            else 0
        )
        bpe_scale = name2bpe(self.param_details["scale_dtype"])
        bytes_a_scale = prod(self.param_details["a_scale_shape"]) * bpe_scale
        bytes_b_scale = prod(self.param_details["b_scale_shape"]) * bpe_scale
        return (
            bytes_A
            + bytes_B
            + bytes_output
            + bytes_bias
            + bytes_a_scale
            + bytes_b_scale
        )

    def get_compute_precision(self):
        return torch_dtype_map(
            "mxfp4"
        )  # Compute precision not in trace; determined by GPU MFMA instruction selection.


__all__ = [name for name in globals() if not name.startswith("_")]
