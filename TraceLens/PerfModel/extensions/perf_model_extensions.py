###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Performance models for pseudo-op extensions.
"""

import re
from math import prod

from TraceLens.PerfModel.perf_model import (
    GEMM,
    BinaryElementwise,
    FusedRoPE,
    UnaryElementwise,
)
from TraceLens.PerfModel.op_flops import op_flops_per_elem
from TraceLens.PerfModel.utils import (
    dense_counted_tensor,
    name2bpe,
    optional_int,
    torch_dtype_map,
)
from TraceLens.TraceUtils.utils.annotation_utils import add_logical_batch_size


class gemm_a8w8_blockscale(GEMM):
    """
    Performance model for AITER's gemm_a8w8_blockscale kernel.

    Computes: Y[M, N] = dequant(X[M, K]) @ dequant(W[N, K]).T
    where X and W are INT8 tensors with per-block FP32 scale factors.

    Reference implementation:
        aiter/aiter/ops/triton/gemm/basic/gemm_a8w8_blockscale.py

    Kernel mechanics:
        The kernel tiles the K dimension into blocks of size BLOCK_SIZE_K.
        Within each block, INT8 values from X and W are multiplied to produce
        INT32 partial products, then rescaled by (x_scale * w_scale) for that
        block before accumulating into FP32.

    Roofline calculation -- FLOPs:
        FLOPs = 2 * M * N * K  (inherited from GEMM base class)

        We count only the matrix-multiply FLOPs (multiply-accumulate). The
        per-block scale multiplications (x_scale[m, k_block] * w_scale[k_block, n_block])
        are O(M * N * K / block_size) -- orders of magnitude fewer than the
        matmul FLOPs -- and are ignored for roofline purposes.

    Roofline calculation -- Bytes:
        bytes_A      = M * K * bpe(X)          # X is INT8  -> 1 byte
        bytes_B      = N * K * bpe(W)          # W is INT8  -> 1 byte
        bytes_output = M * N * bpe(output)     # output is BF16 -> 2 bytes
        Total        = bytes_A + bytes_B + bytes_output

        Scale tensors (x_scale, w_scale) are omitted from the byte count.
        Their sizes -- x_scale: (M, ceil(K/block_k)) and w_scale:
        (ceil(N/block_n), ceil(K/block_k)) -- are negligible relative to the
        main operands since block sizes are typically 128-256.

    Compute precision:
        INT8 inputs -> FP8 peak TFLOPS/s used for the roofline ceiling
        (maps through the first element of dtype_A_B via torch_dtype_map).

    Expected Input Dims from trace:
        [[M, K], [N, K], [x_scale_shape], [w_scale_shape], ...]

    Expected Input type from trace:
        [dtype_x, dtype_w, dtype_x_scale, dtype_w_scale, ...]
    """

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"].get("Input type", []) or []
        M, K = dims[0][0], dims[0][1]
        N = dims[1][0]
        details = {
            "B": 1,
            "M": M,
            "N": N,
            "K": K,
            "bias": False,
            "dtype_A_B": (
                types[0] if len(types) > 0 else "",
                types[1] if len(types) > 1 else "",
                "c10::bfloat16",
            ),
        }
        # FP8/INT8 block-scale quant config; block sizes derived from scale-tensor shapes.
        if len(dims) > 3:
            x_scale, w_scale = dims[2], dims[3]
            block_k = (
                (-(-K // x_scale[-1])) if x_scale and x_scale[-1] else None
            )  # ceil(K/scale_cols)
            block_n = (-(-N // w_scale[0])) if w_scale and w_scale[0] else None
            details.update(
                {
                    "quant_scheme": "a8w8_blockscale",
                    "quant_granularity": "per_block",
                    "block_k": block_k,
                    "block_n": block_n,
                    "scale_dtype": types[2] if len(types) > 2 else "float32",
                }
            )
        # Output spec is inferred (torch traces record input dims only): Y[M, N] in bf16.
        details["output_shape"] = (M, N)
        details["output_dtype"] = "c10::bfloat16"
        return details

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        dtype_A_B = self.param_details["dtype_A_B"]
        self.bpe_mat1 = name2bpe(dtype_A_B[0])
        self.bpe_mat2 = name2bpe(dtype_A_B[1])
        self.bpe_output = name2bpe(dtype_A_B[2])
        self.bpe_bias = name2bpe(dtype_A_B[2])  # dummy since bias is not used

        return super().bytes(
            bpe_mat1=self.bpe_mat1,
            bpe_mat2=self.bpe_mat2,
            bpe_bias=self.bpe_bias,
            bpe_output=self.bpe_output,
        )


# FP8 MFMA runs 16-row tiles, so M rounds up to this when the launched tile is unknown.
_MFMA_M_TILE = 16

# Expert counts topkGatingSoftmaxKernelLauncher handles in one fused kernel:
# powers of two up to 512.
_TOPK_SOFTMAX_FUSED_EXPERTS = frozenset(1 << i for i in range(10))


def _pad_mfma_m(M):
    return -(-M // _MFMA_M_TILE) * _MFMA_M_TILE


def _splitk_partial_bytes(tile, M, N):
    """fp32 split-K partials, written by the GEMM and read back by the reduce."""
    if not tile or tile["num_ksplit"] <= 1:
        return 0
    return 2 * tile["num_ksplit"] * M * N * 4


_PRESHUFFLE_KERNEL_RE = re.compile(
    r"GROUP_K_(\d+)_GROUP_N_(\d+)_BLOCK_SIZE_M_(\d+)_BLOCK_SIZE_N_(\d+)"
    r"_BLOCK_SIZE_K_(\d+)_.*?NUM_KSPLIT_(\d+)_SPLITK_BLOCK_SIZE_(\d+)"
)  ## Full the Tile Size for the GEMM
_PRESHUFFLE_REDUCE_RE = re.compile(
    r"reduce_kernel_BLOCK_SIZE_M_(\d+)_BLOCK_SIZE_N_(\d+)"
    r"_ACTUAL_KSPLIT_(\d+)_MAX_KSPLIT_(\d+)"
)  ## Add partial results and reduce the result


def _event_kernel_names(event):
    names = list(event.get("kernel_names") or [])
    for kernel in event.get("kernel_details") or []:
        if isinstance(kernel, dict) and kernel.get("name"):
            names.append(kernel["name"])
    return names


_OPUS_TILE_RE = re.compile(
    r"flatmm_splitk_traits_gfx950ILi\d+E.*?seqIJLi(\d+)ELi(\d+)ELi(\d+)E"
)  ## B_M, B_N, B_K of the launched Opus tile


def _parse_opus_tile(event):
    """Tile sizes baked into the launched Opus traits symbol."""
    for name in _event_kernel_names(event):
        match = _OPUS_TILE_RE.search(name)
        if match:
            bm, bn, bk = (int(v) for v in match.groups())
            return {"bm": bm, "bn": bn, "bk": bk}
    return None


def _parse_preshuffle_launch(event):
    """Tile and split-K settings baked into the launched Triton kernel names."""
    tile = None
    reduce = None
    for name in _event_kernel_names(event):
        match = _PRESHUFFLE_KERNEL_RE.search(name)
        if match:
            group_k, group_n, bm, bn, bk, ksplit, splitk = (
                int(v) for v in match.groups()
            )
            tile = {
                "group_k": group_k,
                "group_n": group_n,
                "bm": bm,
                "bn": bn,
                "bk": bk,
                "num_ksplit": ksplit,
                "splitk_block": splitk,
            }
        reduce_match = _PRESHUFFLE_REDUCE_RE.search(name)
        if reduce_match:
            rbm, rbn, actual, maximum = (int(v) for v in reduce_match.groups())
            reduce = {
                "bm": rbm,
                "bn": rbn,
                "actual_ksplit": actual,
                "max_ksplit": maximum,
            }
    return tile, reduce


class gemm_a8w8_blockscale_preshuffle(gemm_a8w8_blockscale):
    """HBM bytes of the FP8 GEMM, its scales, the BF16 output, and the fp32 split-K partials; masked tile rows are not stored."""

    @staticmethod
    def get_param_details(event):
        args = event["args"]
        dims = args["Input Dims"]
        types = args.get("Input type", []) or []
        M, K = dims[0]
        N = dims[4][-1]
        details = {
            "B": 1,
            "M": M,
            "N": N,
            "K": K,
            "bias": False,
            "dtype_A_B": (
                types[0] if len(types) > 0 else "",
                types[1] if len(types) > 1 else "",
                types[4] if len(types) > 4 else "c10::bfloat16",
            ),
            "quant_scheme": "a8w8_blockscale_preshuffle",
            "quant_granularity": "per_block",
            "output_shape": tuple(dims[4]),
            "output_dtype": (types[4] if len(types) > 4 else "c10::bfloat16"),
            "x_scale_shape": tuple(dims[2]) if len(dims) > 2 else (),
            "w_scale_shape": tuple(dims[3]) if len(dims) > 3 else (),
            "scale_dtype": types[2] if len(types) > 2 else "float32",
        }
        if len(dims) > 3 and dims[2] and dims[3]:
            x_scale, w_scale = dims[2], dims[3]
            details["block_k"] = -(-K // x_scale[-1]) if x_scale[-1] else None
            details["block_n"] = -(-N // w_scale[0]) if w_scale[0] else None
        tile, reduce = _parse_preshuffle_launch(event)
        details["tile"] = tile
        details["reduce"] = reduce
        return add_logical_batch_size(details, event)

    def flops(self):
        M, N, K = self.M, self.N, self.K
        tile = self.param_details.get("tile")
        if not tile:
            # No launched tile in the trace; pad M to the MFMA tile the hardware runs.
            m = _pad_mfma_m(M)
            block_k = self.param_details.get("block_k") or 0
            scale = m * N * (K // block_k) if block_k else 0
            return 2 * m * N * K + scale

        bm, bn, bk = tile["bm"], tile["bn"], tile["bk"]
        programs = tile["num_ksplit"] * -(-M // bm) * -(-N // bn)
        k_iters = -(-tile["splitk_block"] // bk)
        dot = programs * k_iters * (2 * bm * bn * bk)
        # Scale the accumulator once per K tile.
        if tile["group_n"] >= bn and tile["group_k"] >= bk:
            scale = programs * k_iters * (bm + bm * bn)
        else:
            scale = programs * k_iters * (2 * bm * bn)
        reduce_flops = 0
        reduce = self.param_details.get("reduce")
        if reduce and reduce["actual_ksplit"] > 1:
            tiles = -(-M // reduce["bm"]) * -(-N // reduce["bn"])
            reduce_flops = (
                tiles * reduce["bm"] * reduce["bn"] * (reduce["actual_ksplit"] - 1)
            )
        return dot + scale + reduce_flops

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        if not dense_counted_tensor(self.event, (0, 1, 2, 3, 4)):
            return None
        dtype_A_B = self.param_details["dtype_A_B"]
        bpe_x = name2bpe(dtype_A_B[0])
        bpe_w = name2bpe(dtype_A_B[1])
        bpe_y = name2bpe(dtype_A_B[2])
        bpe_scale = name2bpe(self.param_details.get("scale_dtype"))
        if None in {bpe_x, bpe_w, bpe_y, bpe_scale}:
            return None
        M, N, K = self.M, self.N, self.K
        total = M * K * bpe_x + N * K * bpe_w + M * N * bpe_y
        total += prod(self.param_details.get("x_scale_shape") or ()) * bpe_scale
        total += prod(self.param_details.get("w_scale_shape") or ()) * bpe_scale
        return total + _splitk_partial_bytes(self.param_details.get("tile"), M, N)


class gemm_a8w8_blockscale_bpreshuffle(gemm_a8w8_blockscale_preshuffle):
    """HBM bytes of the FP8 GEMM, its scales, the implied BF16 output, and the fp32 split-K partials; masked tile rows are not stored."""

    _OUT_DTYPE = {"15": "c10::BFloat16"}

    @staticmethod
    def get_param_details(event):
        args = event["args"]
        dims = args["Input Dims"]
        types = args.get("Input type", []) or []
        concrete = args.get("Concrete Inputs") or []
        if (
            len(dims) < 2
            or not dims[0]
            or len(dims[0]) < 2
            or not dims[1]
            or not dims[1][0]
        ):
            return {
                "B": 1,
                "M": 0,
                "N": 0,
                "K": 0,
                "bias": False,
                "dtype_A_B": ("", "", ""),
                "_no_perf": True,
            }
        M, K = dims[0]
        if len(dims) > 4 and dims[4]:
            N = dims[4][-1]
            out_dtype = types[4] if len(types) > 4 else "c10::BFloat16"
        else:
            N = dims[1][0]
            code = str(concrete[4]) if len(concrete) > 4 else "15"
            out_dtype = gemm_a8w8_blockscale_bpreshuffle._OUT_DTYPE.get(
                code, "c10::BFloat16"
            )
        details = {
            "B": 1,
            "M": M,
            "N": N,
            "K": K,
            "bias": False,
            "dtype_A_B": (
                types[0] if len(types) > 0 else "",
                types[1] if len(types) > 1 else "",
                out_dtype,
            ),
            "quant_scheme": "a8w8_blockscale_preshuffle",
            "quant_granularity": "per_block",
            "output_shape": (M, N),
            "output_dtype": out_dtype,
            "x_scale_shape": tuple(dims[2]) if len(dims) > 2 else (),
            "w_scale_shape": tuple(dims[3]) if len(dims) > 3 else (),
            "scale_dtype": types[2] if len(types) > 2 else "float32",
        }
        if len(dims) > 3 and dims[2] and dims[3]:
            x_scale, w_scale = dims[2], dims[3]
            details["block_k"] = -(-K // x_scale[-1]) if x_scale[-1] else None
            details["block_n"] = -(-N // w_scale[0]) if w_scale[0] else None
        tile, reduce = _parse_preshuffle_launch(event)
        details["tile"] = tile
        details["reduce"] = reduce
        return add_logical_batch_size(details, event)

    def flops(self):
        if self.param_details.get("_no_perf"):
            return None
        return super().flops()

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        if self.param_details.get("_no_perf"):
            return None
        dims = self.event["args"]["Input Dims"]
        indexes = (0, 1, 2, 3, 4) if len(dims) > 4 and dims[4] else (0, 1, 2, 3)
        if not dense_counted_tensor(self.event, indexes):
            return None
        dtype_A_B = self.param_details["dtype_A_B"]
        bpe_x = name2bpe(dtype_A_B[0])
        bpe_w = name2bpe(dtype_A_B[1])
        bpe_y = name2bpe(dtype_A_B[2])
        bpe_scale = name2bpe(self.param_details.get("scale_dtype"))
        if None in {bpe_x, bpe_w, bpe_y, bpe_scale}:
            return None
        M, N, K = self.M, self.N, self.K
        total = M * K * bpe_x + N * K * bpe_w + M * N * bpe_y
        total += prod(self.param_details.get("x_scale_shape") or ()) * bpe_scale
        total += prod(self.param_details.get("w_scale_shape") or ()) * bpe_scale
        return total + _splitk_partial_bytes(self.param_details.get("tile"), M, N)


class vllm_rocm_unquantized_gemm(GEMM):
    """
    Performance model for vllm::rocm_unquantized_gemm.
    Dispatches to aiter triton gemm (gemm_a16w16) or skinny GEMM (wvSplitK/LLMM1)
    depending on shape heuristics; falls back to torch.nn.functional.linear.

    Computes: output[M, N] = x[M, K] @ weight[N, K].T + bias[N]

    Expected Input Dims format (from vllm::rocm_unquantized_gemm):
    [[M, K], [N, K], [N]]  (x, weight, bias)

    Expected Input type format:
    [dtype_x, dtype_weight, dtype_bias]
    """

    @staticmethod
    def get_param_details(event):
        is_bias = (
            len(event["args"]["Input Dims"]) > 2
            and len(event["args"]["Input Dims"][2]) > 0
        )
        return {
            "M": event["args"]["Input Dims"][0][0],
            "N": event["args"]["Input Dims"][1][0],
            "K": event["args"]["Input Dims"][0][1],
            "bias": is_bias,
            "dtype_A_B": (
                event["args"]["Input type"][0],
                event["args"]["Input type"][1],
                (
                    event["args"]["Input type"][2]
                    if len(event["args"]["Input type"]) > 2
                    else ""
                ),
            ),
        }

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        dtype_A_B = self.param_details["dtype_A_B"]
        bias = self.param_details["bias"]
        self.bpe_mat1 = name2bpe(dtype_A_B[0])
        self.bpe_mat2 = name2bpe(dtype_A_B[1])
        self.bpe_output = name2bpe(dtype_A_B[2]) if bias else name2bpe(dtype_A_B[1])
        self.bpe_bias = name2bpe(dtype_A_B[2]) if bias else name2bpe(dtype_A_B[1])
        return super().bytes(
            bpe_mat1=self.bpe_mat1,
            bpe_mat2=self.bpe_mat2,
            bpe_bias=self.bpe_bias,
            bpe_output=self.bpe_output,
        )


class batched_gemm_a16wfp4(GEMM):
    """
    Performance model for AITER's batched_gemm_a16wfp4_ kernel.

    Computes: Y[b] = X[b] @ W[b].T  for each batch b
    where X is BF16/FP16 with shape (B, M, K), and W is FP4 E2M1 packed
    as uint8 with shape (B, N, K//2), two FP4 values per byte.

    Reference implementation:
        aiter/aiter/ops/triton/gemm/batched/batched_gemm_a16wfp4.py

    Kernel mechanics:
        The kernel pre-quantizes BF16 activations to MXFP4 on-the-fly and
        performs batched matrix multiplication using FP4 tensor cores.
        Weights are stored in FP4 E2M1 format with E8M0 per-group scales
        (one scale per 32 K-dimension elements).  Optional split-K with a
        separate reduction kernel is used for small-M shapes.

    Roofline calculation -- FLOPs:
        FLOPs = B * 2 * M * N * K  (batched GEMM, per-batch inherited from
        GEMM base class and scaled by B)

        Only matrix-multiply FLOPs are counted.  Per-block scaling
        (w_scales) and split-K reduction FLOPs are ignored as they are
        orders of magnitude smaller than the matmul.

    Roofline calculation -- Bytes:
        bytes_X      = B * M * K   * bpe(X)      # X is BF16  -> 2 bytes
        bytes_W      = B * N * K/2 * 1            # W is FP4 packed (0.5 B/elem)
        bytes_output = B * M * N   * bpe(output)  # output is BF16 -> 2 bytes

    Compute precision:
        Mapped from the first input dtype (activation dtype, typically
        BF16) via torch_dtype_map.

    Expected Input Dims from trace:
        [[B, M, K], [B, N, K//2], [B, N, K//32], ...]

    Expected Input type from trace:
        [dtype_x, dtype_w_packed, dtype_w_scales, ...]
    """

    @staticmethod
    def get_param_details(event):
        return {
            "B": event["args"]["Input Dims"][0][0],
            "M": event["args"]["Input Dims"][0][1],
            "N": event["args"]["Input Dims"][1][1],
            "K": event["args"]["Input Dims"][0][2],
            "bias": False,
            "dtype_A_B": (
                event["args"]["Input type"][0],
                event["args"]["Input type"][1],
                "c10::bfloat16",
            ),
        }

    def flops(self):
        return self.B * super().flops()

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        dtype_A_B = self.param_details["dtype_A_B"]
        self.bpe_mat1 = name2bpe(dtype_A_B[0])
        self.bpe_mat2 = 0.5  # FP4: 4 bits = 0.5 bytes per element
        self.bpe_output = name2bpe(dtype_A_B[2])
        self.bpe_bias = name2bpe(dtype_A_B[2])

        per_batch = super().bytes(
            bpe_mat1=self.bpe_mat1,
            bpe_mat2=self.bpe_mat2,
            bpe_bias=self.bpe_bias,
            bpe_output=self.bpe_output,
        )
        return None if per_batch is None else self.B * per_batch

    def get_compute_precision(self):
        """Return the compute precision for this operation."""
        return torch_dtype_map("mxfp4")


class batched_gemm_a8w8(GEMM):
    """
    Performance model for AITER's batched_gemm_a8w8 kernel.

    Computes: Y[b] = X[b] @ W[b].T  for each batch b
    where X is BF16/FP16 with shape (B, M, K), quantized to INT8 on-the-fly
    using per-token grouped quantization, and WQ is pre-quantized INT8 with
    shape (B, N, K) and per-batch-element scaling.

    Reference implementation:
        aiter/aiter/ops/triton/gemm/batched/
            batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant.py

    Kernel mechanics:
        The kernel tiles M, N, K with configurable block sizes.  X is
        dynamically quantized to INT8 per group (group_size elements along K)
        inside the kernel.  WQ is read as pre-quantized INT8 and rescaled by
        a per-batch w_scale factor.  Accumulation is in FP32, output cast to
        BF16/FP16.

    Roofline calculation -- FLOPs:
        FLOPs = B * 2 * M * N * K

    Roofline calculation -- Bytes:
        bytes_X      = B * M * K * bpe(X)       # X is BF16/FP16 -> 2 bytes
        bytes_W      = B * N * K * bpe(WQ)      # WQ is INT8     -> 1 byte
        bytes_output = B * M * N * bpe(output)  # output is BF16 -> 2 bytes

        Scale tensors (w_scale) are negligible and omitted.

    Compute precision:
        INT8 matmul -> mapped via torch_dtype_map on WQ's dtype.

    Expected Input Dims from trace:
        [[B, M, K] or [M, B, K], [B, N, K], [w_scale_shape], ...]

    Expected Input type from trace:
        [dtype_x, dtype_wq, dtype_w_scale, ...]
    """

    @staticmethod
    def get_param_details(event):
        x_shape = event["args"]["Input Dims"][0]
        wq_shape = event["args"]["Input Dims"][1]
        B = wq_shape[0]
        N = wq_shape[1]
        K = x_shape[2]
        M = x_shape[1] if x_shape[0] == B else x_shape[0]
        return {
            "B": B,
            "M": M,
            "N": N,
            "K": K,
            "bias": False,
            "dtype_A_B": (
                event["args"]["Input type"][0],
                event["args"]["Input type"][1],
                "c10::bfloat16",
            ),
        }

    def flops(self):
        return self.B * super().flops()

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        dtype_A_B = self.param_details["dtype_A_B"]
        self.bpe_mat1 = name2bpe(dtype_A_B[0])
        self.bpe_mat2 = name2bpe(dtype_A_B[1])
        self.bpe_output = name2bpe(dtype_A_B[2])
        self.bpe_bias = name2bpe(dtype_A_B[2])

        per_batch = super().bytes(
            bpe_mat1=self.bpe_mat1,
            bpe_mat2=self.bpe_mat2,
            bpe_bias=self.bpe_bias,
            bpe_output=self.bpe_output,
        )
        return None if per_batch is None else self.B * per_batch

    def get_compute_precision(self):
        return torch_dtype_map(self.param_details["dtype_A_B"][1])


class opus_bmm_a8w8_mxscale_raw(GEMM):
    """HBM bytes of the five FP8 tensors; splitK=1 stores Y directly, so no fp32 workspace is allocated."""

    @staticmethod
    def get_param_details(event):
        args = event["args"]
        dims = args["Input Dims"]
        types = args.get("Input type", []) or []
        outer_batch, groups, K = dims[0]
        weight_groups, N, weight_k = dims[1]
        if groups != weight_groups or K != weight_k:
            raise ValueError("Opus BMM activation and weight shapes do not agree")
        details = {
            "B": outer_batch,
            "M": groups,
            "N": N,
            "K": K,
            "bias": False,
            "outer_batch": outer_batch,
            "groups": groups,
            "dtype_A_B": (
                types[0] if len(types) > 0 else "",
                types[1] if len(types) > 1 else "",
                types[2] if len(types) > 2 else "c10::bfloat16",
            ),
            "a_scale_shape": tuple(dims[3]),
            "b_scale_shape": tuple(dims[4]),
            "scale_dtype": types[3] if len(types) > 3 else "unsigned char",
            "output_shape": tuple(dims[2]),
            "output_dtype": (types[2] if len(types) > 2 else "c10::bfloat16"),
        }
        concrete = args.get("Concrete Inputs") or []
        if len(concrete) > 5 and concrete[5] not in ("", None):
            details["split_k"] = int(concrete[5])
        if len(concrete) > 6 and concrete[6] not in ("", None):
            details["kernel_id"] = int(concrete[6])
        details["tile"] = _parse_opus_tile(event)
        return add_logical_batch_size(details, event)

    def flops(self):
        tokens = self.param_details["outer_batch"]
        groups = self.param_details["groups"]
        tile = self.param_details.get("tile")
        if tile:
            # A 16-row tile still runs in full for the 8 real decode rows.
            m = -(-tokens // tile["bm"]) * tile["bm"]
            n = -(-self.N // tile["bn"]) * tile["bn"]
            k = -(-self.K // tile["bk"]) * tile["bk"]
        else:
            # No launched tile in the trace; pad M to the MFMA tile the hardware runs.
            m, n, k = _pad_mfma_m(tokens), self.N, self.K
        gemm = groups * 2 * m * n * k
        scale_groups = self.param_details.get("a_scale_shape") or ()
        if len(scale_groups) < 3 or not scale_groups[-1]:
            return gemm
        # One acc * (a_scale * b_scale) per output element per K-block.
        return gemm + groups * m * n * scale_groups[-1]

    def bytes(self, **_kwargs):
        if not dense_counted_tensor(self.event, (0, 1, 2, 3, 4)):
            return None
        dims = self.event["args"]["Input Dims"]
        types = self.event["args"].get("Input type", []) or []
        total = 0
        for index in range(5):
            bpe = name2bpe(types[index]) if index < len(types) else None
            if bpe is None:
                return None
            total += prod(dims[index]) * bpe
        return total

    def get_compute_precision(self):
        return torch_dtype_map(self.param_details["dtype_A_B"][0])


class batched_gemm_a8w8_mxscale_bpreshuffle(GEMM):
    """
    Performance model for AITER's batched_gemm_a8w8_mxscale_bpreshuffle.

    Computes, for each group g: Y[m, g, n] = X[m, g, :] @ W[g, n, :].T
    X is FP8 with shape (M, G, K) and W is preshuffled FP8 with shape (G, N, K).
    Both carry e8m0 block scales with block size 128 along K. The op allocates
    the BF16 output (M, G, N).

        batched_gemm_a8w8_mxscale_bpreshuffle(x, w, x_scale, w_scale, dtype)

    Roofline calculation -- FLOPs:
        FLOPs = G * 2 * M * N * K

    Roofline calculation -- Bytes:
        bytes_X      = G * M * K * bpe(X)
        bytes_W      = G * N * K * bpe(W)
        bytes_output = G * M * N * bpe(output)
        bytes_scale  = (numel(x_scale) + numel(w_scale)) * bpe(scale)
        Total        = bytes_X + bytes_W + bytes_output + bytes_scale
    """

    @staticmethod
    def get_param_details(event):
        args = event["args"]
        dims = args["Input Dims"]
        types = args.get("Input type", []) or []
        concrete = args.get("Concrete Inputs") or []
        M, groups, K = dims[0]
        weight_groups, N, weight_k = dims[1]
        if groups != weight_groups or K != weight_k:
            raise ValueError("MX BMM activation and weight shapes do not agree")
        code = str(concrete[4]) if len(concrete) > 4 else "15"
        out_dtype = gemm_a8w8_blockscale_bpreshuffle._OUT_DTYPE.get(
            code, "c10::BFloat16"
        )
        details = {
            "B": groups,
            "M": M,
            "N": N,
            "K": K,
            "bias": False,
            "dtype_A_B": (
                types[0] if len(types) > 0 else "",
                types[1] if len(types) > 1 else "",
                out_dtype,
            ),
            "output_shape": (M, groups, N),
            "output_dtype": out_dtype,
            "x_scale_shape": tuple(dims[2]) if len(dims) > 2 else (),
            "w_scale_shape": tuple(dims[3]) if len(dims) > 3 else (),
            "scale_dtype": types[2] if len(types) > 2 else "unsigned char",
        }
        return add_logical_batch_size(details, event)

    def flops(self):
        return self.B * super().flops()

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        if not dense_counted_tensor(self.event, (0, 1, 2, 3)):
            return None
        dtype_A_B = self.param_details["dtype_A_B"]
        bpe_x = name2bpe(dtype_A_B[0])
        bpe_w = name2bpe(dtype_A_B[1])
        bpe_y = name2bpe(dtype_A_B[2])
        bpe_scale = name2bpe(self.param_details["scale_dtype"])
        if None in {bpe_x, bpe_w, bpe_y, bpe_scale}:
            return None
        G, M, N, K = self.B, self.M, self.N, self.K
        total = G * (M * K * bpe_x + N * K * bpe_w + M * N * bpe_y)
        total += prod(self.param_details["x_scale_shape"]) * bpe_scale
        total += prod(self.param_details["w_scale_shape"]) * bpe_scale
        return total

    def get_compute_precision(self):
        return torch_dtype_map(self.param_details["dtype_A_B"][0])


class mxfp8_mxfp8_gemm_asm(GEMM):
    """
    Performance model for AITER's _mxfp8_mxfp8_gemm_asm.

    Computes: Y = X[M, K] @ W[N, K].T
    X and W are FP8 with e8m0 block scales of block size 32 along K.
    The traced output is BF16 of shape (M, N), or (split_k, M, N) when the
    op writes split-K partials.

        _mxfp8_mxfp8_gemm_asm(x, w, x_scale, w_scale, out, ..., split_k)

    Roofline calculation -- FLOPs:
        FLOPs = 2 * M * N * K

    Roofline calculation -- Bytes:
        bytes_X      = M * K * bpe(X)
        bytes_W      = N * K * bpe(W)
        bytes_output = split_k * M * N * bpe(output)
        bytes_scale  = (numel(x_scale) + numel(w_scale)) * bpe(scale)
        Total        = bytes_X + bytes_W + bytes_output + bytes_scale
    """

    @staticmethod
    def get_param_details(event):
        args = event["args"]
        dims = args["Input Dims"]
        types = args.get("Input type", []) or []
        concrete = args.get("Concrete Inputs") or []
        M, K = dims[0]
        N, weight_k = dims[1]
        if K != weight_k:
            raise ValueError("MXFP8 GEMM activation and weight shapes do not agree")
        details = {
            "B": 1,
            "M": M,
            "N": N,
            "K": K,
            "bias": False,
            "dtype_A_B": (
                types[0] if len(types) > 0 else "",
                types[1] if len(types) > 1 else "",
                types[4] if len(types) > 4 else "c10::BFloat16",
            ),
            "output_shape": tuple(dims[4]),
            "output_dtype": types[4] if len(types) > 4 else "c10::BFloat16",
            "x_scale_shape": tuple(dims[2]),
            "w_scale_shape": tuple(dims[3]),
            "scale_dtype": types[2] if len(types) > 2 else "c10::Float8_e8m0fnu",
            "split_k": int(concrete[7]) if len(concrete) > 7 and concrete[7] else 1,
        }
        return add_logical_batch_size(details, event)

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        if not dense_counted_tensor(self.event, (0, 1, 2, 3, 4)):
            return None
        dtype_A_B = self.param_details["dtype_A_B"]
        bpe_x = name2bpe(dtype_A_B[0])
        bpe_w = name2bpe(dtype_A_B[1])
        bpe_y = name2bpe(dtype_A_B[2])
        bpe_scale = name2bpe(self.param_details["scale_dtype"])
        if None in {bpe_x, bpe_w, bpe_y, bpe_scale}:
            return None
        M, N, K = self.M, self.N, self.K
        total = M * K * bpe_x + N * K * bpe_w
        total += self.param_details["split_k"] * M * N * bpe_y
        total += prod(self.param_details["x_scale_shape"]) * bpe_scale
        total += prod(self.param_details["w_scale_shape"]) * bpe_scale
        return total

    def get_compute_precision(self):
        return torch_dtype_map(self.param_details["dtype_A_B"][0])


class gemm_a16w16_atomic_(GEMM):
    """
    Performance model for AITER's gemm_a16w16_atomic_ kernel.

    Computes: Y[M, N] = X[M, K] @ W[N, K].T using atomic split-K reduction.
    Both X and W are BF16/FP16 tensors.

    Reference implementation:
        aiter/aiter/ops/triton/gemm/basic/gemm_a16w16_atomic.py

    Kernel mechanics:
        The kernel tiles M, N, K with configurable block sizes and uses an
        optional split-K strategy (NUM_KSPLIT > 1) where partial results
        are accumulated via atomic additions on the output tensor.

    Roofline calculation -- FLOPs:
        FLOPs = 2 * M * N * K  (inherited from GEMM base class)

    Roofline calculation -- Bytes:
        bytes_A      = M * K * bpe(X)       # X is BF16/FP16 -> 2 bytes
        bytes_B      = N * K * bpe(W)       # W is BF16/FP16 -> 2 bytes
        bytes_output = M * N * bpe(output)  # output is BF16/FP16 -> 2 bytes
        Total        = bytes_A + bytes_B + bytes_output

    Expected Input Dims from trace:
        [[M, K], [N, K], ...]

    Expected Input type from trace:
        [dtype_x, dtype_w, ...]
    """

    @staticmethod
    def get_param_details(event):
        return {
            "B": 1,
            "M": event["args"]["Input Dims"][0][0],
            "N": event["args"]["Input Dims"][1][0],
            "K": event["args"]["Input Dims"][0][1],
            "bias": False,
            "dtype_A_B": (
                event["args"]["Input type"][0],
                event["args"]["Input type"][1],
                (
                    event["args"]["Input type"][3]
                    if len(event["args"]["Input type"]) > 3
                    else "c10::bfloat16"
                ),
            ),
        }

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        dtype_A_B = self.param_details["dtype_A_B"]
        self.bpe_mat1 = name2bpe(dtype_A_B[0])
        self.bpe_mat2 = name2bpe(dtype_A_B[1])
        self.bpe_output = name2bpe(dtype_A_B[2])
        self.bpe_bias = name2bpe(dtype_A_B[2])

        return super().bytes(
            bpe_mat1=self.bpe_mat1,
            bpe_mat2=self.bpe_mat2,
            bpe_bias=self.bpe_bias,
            bpe_output=self.bpe_output,
        )


class gemm_a16w16(gemm_a16w16_atomic_):
    """
    Performance model for AITER's gemm_a16w16 kernel.

    Computes: Y[M, N] = X[M, K] @ W[N, K].T. Both X and W are BF16/FP16.

    Reference implementation:
        aiter/aiter/ops/triton/gemm/basic/gemm_a16w16.py

    Identical roofline to gemm_a16w16_atomic_; only the output dtype handling
    differs. The traced arg layout is (x, w, bias, dtype, ...), so Input type[3]
    is the output ``dtype`` scalar (recorded as ``Scalar``) rather than a tensor.
    The output dtype therefore follows the input (BF16, per the aiter default),
    not Input type[3] as in the atomic_ variant (where index 3 is the output
    tensor ``y``). flops/bytes/compute-precision are inherited.
    """

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"]["Input type"]
        bias = len(dims) > 2 and len(dims[2]) > 0
        return {
            "B": 1,
            "M": dims[0][0],
            "N": dims[1][0],
            "K": dims[0][1],
            "bias": bias,
            "dtype_A_B": (types[0], types[1], types[0]),
        }


class gemm_a16w16_asm(gemm_a16w16_atomic_):
    """
    Performance model for AITER's _gemm_a16w16_asm kernel (the ASM variant of
    gemm_a16w16_atomic_).  Computes Y[M, N] = X[M, K] @ W[N, K].T with X, W and
    output Y all BF16/FP16.

    The ASM kernel has a distinct argument layout from the Triton atomic variant: the output tensor
    appears at Input index 2, while Input index 3 is a non-tensor split-K workspace with
    dtype "unsigned int." Using the parent's logic to infer the output dtype from index 3 results in
    incorrect data movement accounting (Data Moved = NaN); this model takes the output dtype from
    Input type[2], falling back to the input dtype when it is absent. The output shape is not read:
    M and N come from the inputs.

    Expected Input Dims from trace:
        case 1: [[M, K], [N, K], [M, N], [split-K workspace], ...]
        case 2: [[B, M, K], [B, N, K], [B, M, N], [split-K workspace], ...]
    B scales flops and bytes; case 1 is B = 1. Case 2 is selected when Input Dims[0] has three entries.
    aiter::_opus_gemm_a16w16_launch_raw: index 3 empty, split-K buffer (float [S, M, N]) at index 4.

    Expected Input type from trace:
        [dtype_x, dtype_w, dtype_output, ...]
    """

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        itype = event["args"]["Input type"]
        a_shape = dims[0]
        b_shape = dims[1]
        if len(a_shape) == 3:
            batch, m, k = a_shape
            n = b_shape[1]
        else:
            batch, m, k = 1, a_shape[0], a_shape[1]
            n = b_shape[0]
        out_dtype = (
            itype[2] if len(itype) > 2 and name2bpe(itype[2]) is not None else itype[0]
        )
        return {
            "B": batch,
            "M": m,
            "N": n,
            "K": k,
            "bias": False,
            "dtype_A_B": (itype[0], itype[1], out_dtype),
        }

    def flops(self):
        total = super().flops()
        return None if total is None else self.B * total

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        total = super().bytes(
            bpe_mat1=bpe_mat1,
            bpe_mat2=bpe_mat2,
            bpe_bias=bpe_bias,
            bpe_output=bpe_output,
        )
        return None if total is None else self.B * total


class GroupQuant(BinaryElementwise):
    """
    Performance model for group quantization.
    """

    category = "GroupQuant"
    bwd_category = None

    def __init__(self, event, arch=None, **kwargs):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)
        # GroupQuant ops write to shape_out; the scales tensor (shape_in2) need
        # not be broadcastable to the activation tensor (shape_in1), so skip
        # the BinaryElementwise broadcast check and derive nelems_out directly.
        self.nelems_in1 = prod(self.param_details["shape_in1"])
        self.nelems_in2 = prod(self.param_details["shape_in2"])
        self.nelems_out = prod(self.param_details["shape_out"])
        self.dtype_in1_in2_out = self.param_details["dtype_in1_in2_out"]
        self.stride_input1 = self.param_details["stride_input1"]
        self.stride_input2 = self.param_details["stride_input2"]
        self.stride_output = self.param_details["stride_output"]

        dtype_in1, dtype_in2, dtype_out = self.dtype_in1_in2_out
        self.bpe_in1 = name2bpe(dtype_in1)
        self.bpe_in2 = name2bpe(dtype_in2)
        self.bpe_out = name2bpe(dtype_out) if dtype_out is not None else None


class per_group_quant(GroupQuant):
    """
    Performance model for aiter::dynamic_per_token_scaled_quant.
    Performs dynamic per-token quantization: each row of the input is
    quantized independently with its own scale factor.

    AITER signature: dynamic_per_token_scaled_quant(out, input, scales,
        scale_ub=None, shuffle_scale=False, num_rows=None, num_rows_factor=1)

    Expected Input Dims format (from aiter::dynamic_per_token_scaled_quant):
    [[out_shape], [input_shape], [scales_shape], ...]

    Expected Input type format:
    [dtype_out, dtype_input, dtype_scales, ...]
    """

    @staticmethod
    def get_param_details(event):
        args_input_dims = event["args"]["Input Dims"]
        shape_in1 = tuple(args_input_dims[1])
        shape_in2 = tuple(args_input_dims[2])
        shape_out = tuple(args_input_dims[0])
        dtype_in1 = event["args"]["Input type"][1]
        dtype_in2 = event["args"]["Input type"][2]
        dtype_out = event["args"]["Input type"][0]
        stride_output = tuple(event["args"]["Input Strides"][0])
        stride_input1 = tuple(event["args"]["Input Strides"][1])
        stride_input2 = tuple(event["args"]["Input Strides"][2])
        return {
            "shape_in1": shape_in1,
            "shape_in2": shape_in2,
            "shape_out": shape_out,
            "dtype_in1_in2_out": (dtype_in1, dtype_in2, dtype_out),
            "stride_input1": stride_input1,
            "stride_input2": stride_input2,
            "stride_output": stride_output,
        }

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        bytes = prod(self.param_details["shape_out"]) * name2bpe(
            self.param_details["dtype_in1_in2_out"][2]
        )
        bytes += prod(self.param_details["shape_in1"]) * name2bpe(
            self.param_details["dtype_in1_in2_out"][0]
        )
        bytes += prod(self.param_details["shape_in2"]) * name2bpe(
            self.param_details["dtype_in1_in2_out"][1]
        )
        return bytes

    def flops(self):
        return self.nelems_out * 2.59375  # Based on the rocprof counter values

    def get_compute_precision(self):
        """Return the compute precision for this operation."""
        # Use the input activation dtype (index 0) as the compute precision;
        dtype = self.dtype_in1_in2_out[0] if self.dtype_in1_in2_out else None
        return torch_dtype_map(dtype) if dtype else None


class vllm_triton_per_token_group_quant_fp8(GroupQuant):
    """
    Performance model for vllm::triton_per_token_group_quant_fp8.

    Wraps `per_token_group_quant_fp8` (vllm fp8_utils.py), which launches the
    Triton kernel `_per_token_group_quant_fp8` when the CUDA native quant path
    is unavailable: for each row, each contiguous group of `group_size`
    elements along the last dimension is scaled by a per-group FP32 factor and
    written as FP8.

    Roofline -- bytes moved (approximate):
        Read  x [M, N] in the trace input dtype (typically BF16)
        Write x_q [M, N] as FP8 (1 byte/elem)
        Write scales [M, ceil(N / group_size)] as FP32

    Roofline -- FLOPs:
        Treated as ~6 FLOPs per input element (abs/max reduction amortized over
        groups, scale, divide, clamp, store) for order-of-magnitude roofline use.

    Expected trace:
        Input Dims: ((M, N), ()) for tensor x and scalar group_size
        Input type: (dtype_x, 'Scalar')
        Concrete Inputs: often ('', '<group_size>') e.g. ('', '128')
    """

    @staticmethod
    def get_param_details(event):
        args = event["args"]
        dims = args.get("Input Dims") or []
        shape_x = tuple(dims[0]) if len(dims) > 0 else ()
        if len(shape_x) >= 2:
            M, N = shape_x[0], shape_x[1]
        elif len(shape_x) == 1:
            M, N = 1, shape_x[0]
        else:
            M, N = 1, 1

        concrete = args.get("Concrete Inputs") or []
        group_size = 128
        if len(concrete) > 1:
            raw = str(concrete[1]).strip()
            if raw and raw.lower() not in ("none",):
                parsed_group_size = optional_int(raw)
                if parsed_group_size is not None:
                    group_size = parsed_group_size

        num_groups = max(1, (N + group_size - 1) // group_size)
        dtype_x = args.get("Input type", ("",))[0] if args.get("Input type") else ""
        dtype_fp8 = "c10::float8_e4m3fn"

        return {
            "M": M,
            "N": N,
            "group_size": group_size,
            "num_groups": num_groups,
            "shape_x": shape_x,
            "dtype_x": dtype_x,
            "shape_in1": shape_x,
            "shape_in2": (),
            "shape_out": shape_x,
            "dtype_in1_in2_out": (dtype_x, None, dtype_fp8),
            "stride_input1": None,
            "stride_input2": None,
            "stride_output": None,
        }

    def flops(self):
        M = self.param_details["M"]
        N = self.param_details["N"]
        return 6 * M * N

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        M = self.param_details["M"]
        N = self.param_details["N"]
        ng = self.param_details["num_groups"]
        bpe_in = name2bpe(self.param_details["dtype_x"])
        if bpe_in is None:
            return None
        bpe_fp8 = name2bpe("c10::float8_e4m3fn")
        if bpe_fp8 is None:
            bpe_fp8 = 1
        return M * N * bpe_in + M * N * bpe_fp8 + M * ng * 4

    def get_compute_precision(self):
        dtype = self.param_details.get("dtype_x")
        return torch_dtype_map(dtype) if dtype else None


class aiter_silu_and_mul(UnaryElementwise):
    """
    Performance model for aiter::silu_and_mul.

    Computes the gated SiLU activation used after MoE stage-1 GEMM (split-K path):
        out[..., :inter_dim] = silu(input[..., :inter_dim]) * input[..., inter_dim:]

    AITER signature: silu_and_mul(out: Tensor, input: Tensor) -> None
        out   — shape [..., inter_dim],     dtype BFloat16
        input — shape [..., 2 * inter_dim], dtype FP32 (split-K accumulation) or BFloat16

    Expected Input Dims from trace:
        [out_shape, input_shape]
        e.g. [(4, 9, 256), (4, 9, 512)]  →  op_shape=(4,9,256), 2*inter_dim=512

    Expected Input type from trace:
        [dtype_out, dtype_input]  (note: reversed — out is arg 0, input is arg 1)

    FLOPs: the activation's ``OP_FLOPS_PER_ELEM`` cost plus the gate multiply,
    per output element.
    """

    activation = "silu"

    @staticmethod
    def get_param_details(event):
        # Input Dims[0] = out (shape [..., inter_dim])
        # Input Dims[1] = input (shape [..., 2 * inter_dim], gate+up concatenated)
        op_shape = tuple(event["args"]["Input Dims"][0])
        dtype_in = event["args"]["Input type"][1]  # input (gate+up) dtype
        dtype_out = event["args"]["Input type"][0]  # output dtype
        stride_input = tuple(event["args"]["Input Strides"][1])
        stride_output = tuple(event["args"]["Input Strides"][0])
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, dtype_out),
            "stride_input": stride_input,
            "stride_output": stride_output,
        }

    def flops(self):
        per_elem = op_flops_per_elem(self.activation) + op_flops_per_elem("mul")
        return per_elem * prod(self.param_details["op_shape"])

    def bytes(self):
        return 2 * self.nelems * self.bpe_in + self.nelems * self.bpe_out


class sgl_kernel_silu_and_mul(aiter_silu_and_mul):
    """
    Performance model for sgl_kernel::silu_and_mul.

    Gated SiLU (same math as aiter::silu_and_mul):
        out[..., :inter_dim] = silu(input[..., :inter_dim]) * input[..., inter_dim:]

    SGLang registers this op from sgl_kernel (e.g. sgl_kernel/elementwise.py silu_and_mul,
    used by srt/layers/activation.py SiluAndMul).

    Signature: silu_and_mul(out, input) -> None
        out   — shape [M, inter_dim],     dtype BFloat16
        input — shape [M, 2 * inter_dim], dtype BFloat16

    Expected Input Dims from trace:
        [out_shape, input_shape]
        e.g. [(65536, 2304), (65536, 4608)]

    Expected Input type from trace:
        [dtype_out, dtype_input]

    FLOPs and bytes are inherited from aiter_silu_and_mul.
    """

    pass


class aiter_gelu_and_mul(aiter_silu_and_mul):
    """
    Performance model for aiter::gelu_and_mul.

    Computes the gated GELU activation (erf path):
        out[..., :inter_dim] = gelu(input[..., :inter_dim]) * input[..., inter_dim:]

    AITER signature: gelu_and_mul(out: Tensor, input: Tensor) -> None
        out   — shape [..., inter_dim],     dtype BFloat16
        input — shape [..., 2 * inter_dim], dtype BFloat16

    Expected Input Dims from trace:
        [out_shape, input_shape]

    FLOPs and bytes: as aiter_silu_and_mul, with the erf GELU.
    """

    activation = "gelu"


class aiter_gelu_tanh_and_mul(aiter_silu_and_mul):
    """
    Performance model for aiter::gelu_tanh_and_mul.

    Computes the gated GELU activation (tanh/fast approximation path):
        out[..., :inter_dim] = gelu_tanh(input[..., :inter_dim]) * input[..., inter_dim:]

    AITER signature: gelu_tanh_and_mul(out: Tensor, input: Tensor) -> None
        out   — shape [..., inter_dim],     dtype BFloat16
        input — shape [..., 2 * inter_dim], dtype BFloat16

    Expected Input Dims from trace:
        [out_shape, input_shape]

    FLOPs and bytes: as aiter_silu_and_mul, with the tanh GELU.
    """

    activation = "gelu_tanh"


class gemm_afp4wfp4(GEMM):
    """
    Performance model for AITER's gemm_afp4wfp4_ kernel.

    Computes: Y[M, N] = (X * x_scales) @ (W * w_scales)^T  with MXFP4 inputs.
        X is FP4 E2M1 packed as uint8 with shape (M, K // 2) (two FP4 values per byte).
        W is FP4 E2M1 packed as uint8 with shape (N, K // 2).
        x_scales / w_scales are E8M0 per-group scales with one scale per 32 K-elements
        (shapes (M, K // 32) and (N, K // 32) respectively).
        Y is BF16/FP16 with shape (M, N).

    Reference implementation:
        aiter/aiter/ops/triton/gemm/basic/gemm_afp4wfp4.py

    Kernel mechanics:
        Tiles M, N, K with optional split-K. Both X and W are read as FP4 (uint8
        packed), dequantized with their per-group E8M0 scales inside the MFMA
        pipeline, accumulated in FP32, and cast to BF16/FP16 on store. Split-K
        partials are reduced by a separate kernel.

    Roofline calculation -- FLOPs:
        FLOPs = 2 * M * N * K   (inherited from GEMM base class)

        Per-block scale multiplications are not counted: the scaled MFMA applies
        the E8M0 scales inside the instruction, and MXFP4 peak is quoted on
        2 * M * N * K.

    Roofline calculation -- Bytes:
        bytes_X        = M * K * 0.5             # FP4 packed
        bytes_W        = N * K * 0.5             # FP4 packed
        bytes_x_scales = M * K / 32 * bpe(scale) # E8M0 -> 1 byte
        bytes_w_scales = N * K / 32 * bpe(scale) # E8M0 -> 1 byte
        bytes_output   = M * N * bpe(output)     # BF16/FP16 -> 2 bytes

    Compute precision:
        MXFP4 -> mapped via torch_dtype_map("mxfp4"). We override get_compute_precision
        defensively because traces may report the FP4 storage dtype as "unsigned char"
        which would otherwise map to fp8.

    Expected Input Dims from trace:
        [[M, K // 2], [N, K // 2], [M, K // 32], [N, K // 32], (), [M, N], (), ()]

    Expected Input type from trace:
        [dtype_x, dtype_w, dtype_x_scale, dtype_w_scale, ..., dtype_y, ...]
    """

    @staticmethod
    def get_param_details(event):
        return {
            "B": 1,
            "M": event["args"]["Input Dims"][0][0],
            "N": event["args"]["Input Dims"][1][0],
            "K": event["args"]["Input Dims"][0][1] * 2,
            "bias": False,
            "dtype_A_B": (
                event["args"]["Input type"][0],
                event["args"]["Input type"][1],
                "c10::bfloat16",
            ),
            "x_scales_shape": event["args"]["Input Dims"][2],
            "w_scales_shape": event["args"]["Input Dims"][3],
            "dtype_x_scales": event["args"]["Input type"][2],
            "dtype_w_scales": event["args"]["Input type"][3],
        }

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        dtype_A_B = self.param_details["dtype_A_B"]
        # K is the unpacked count. name2bpe("fp4") is one logical value.
        self.bpe_mat1 = name2bpe("fp4")
        self.bpe_mat2 = name2bpe("fp4")
        self.bpe_output = name2bpe(dtype_A_B[2])
        self.bpe_bias = name2bpe(dtype_A_B[2])  # unused (bias=False)

        operand_bytes = super().bytes(
            bpe_mat1=self.bpe_mat1,
            bpe_mat2=self.bpe_mat2,
            bpe_bias=self.bpe_bias,
            bpe_output=self.bpe_output,
        )
        bytes_x_scales = prod(self.param_details["x_scales_shape"]) * name2bpe(
            self.param_details["dtype_x_scales"]
        )
        bytes_w_scales = prod(self.param_details["w_scales_shape"]) * name2bpe(
            self.param_details["dtype_w_scales"]
        )
        return operand_bytes + bytes_x_scales + bytes_w_scales

    def get_compute_precision(self):
        return torch_dtype_map("mxfp4")


class fused_flatten_mxfp4_quant(UnaryElementwise):
    """
    Performance model for aiter.ops.triton.quant.fused_mxfp4_quant.fused_flatten_mxfp4_quant
    (surfaced in traces as sglang_profiler::fused_mxfp4_quant_fused_flatten_mxfp4_quant).

    Flattens the last two dims of a (M, N1, N2) BF16/FP16 tensor and MXFP4-quantizes
    each row to packed FP4 + E8M0 per-32-elem block scales.

    Reference implementation:
        aiter/aiter/ops/triton/quant/fused_mxfp4_quant.py:149

    Signature:
        fused_flatten_mxfp4_quant(x: Tensor)  # x shape (M, N1, N2), bf16/fp16
        -> out: (M, (N1*N2)//2) uint8, out_block_scales: (M, ceil(N1*N2/32)) uint8

    Roofline calculation -- FLOPs:
        ~2 FLOPs per input element (max-abs reduction per 32-elem group + scale).

    Roofline calculation -- Bytes:
        read x:              nelems * bpe_in              # BF16/FP16 -> 2 bytes
        write packed FP4:    nelems * 0.5
        write E8M0 scales:   nelems // 32 * 1

    Expected Input Dims from trace:
        [[M, N1, N2]]

    Category: bucketed as GroupQuant (it computes per-32-elem block E8M0 scales
    and quantizes to MXFP4, same family as per_group_quant /
    vllm_triton_per_token_group_quant_fp8). The UnaryElementwise base is kept
    only for the single-input FLOPs/bytes roofline machinery.
    """

    category = "GroupQuant"
    sheet_category = "GroupQuant"

    @staticmethod
    def get_param_details(event):
        op_shape = tuple(event["args"]["Input Dims"][0])
        dtype_in = event["args"]["Input type"][0]
        stride_input = tuple(event["args"]["Input Strides"][0])
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, dtype_in),
            "stride_input": stride_input,
            "stride_output": None,
        }

    def flops(self):
        return 2 * self.nelems

    def bytes(self):
        if self.bpe_in is None:
            return None
        bytes_read = self.nelems * self.bpe_in
        bytes_write_fp4 = self.nelems * 0.5
        bytes_write_scales = (self.nelems // 32) * 1
        return bytes_read + bytes_write_fp4 + bytes_write_scales


class fused_dynamic_mx_quant_moe_sort_hip(fused_flatten_mxfp4_quant):
    """
    Performance model for aiter::fused_dynamic_mx_quant_moe_sort_hip
    (kernel aiter::fused_mx_quant_moe_sort_kernel<bf16, fp4, ...>).

    Fuses dynamic MXFP4 quantization of the BF16 activation with MoE token sort.
    Trace arg layout differs from fused_flatten_mxfp4_quant only in input
    position: [0] is the packed FP4 output (M, N/2), [1] the E8M0 block scales,
    [2] the BF16 activation input (M, N), and [3]/[4] the int sort arrays.

    Approximation: models the quant traffic over the activation input. The MoE
    sort index permutation (small int arrays) and the padded sorted-layout rows
    are runtime-dependent and excluded.
    """

    @staticmethod
    def get_param_details(event):
        op_shape = tuple(event["args"]["Input Dims"][2])
        dtype_in = event["args"]["Input type"][2]
        stride_input = tuple(event["args"]["Input Strides"][2])
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, dtype_in),
            "stride_input": stride_input,
            "stride_output": None,
        }


def _bounded_mx_quant_config(event):
    """Recover the routed-row bound from the five scalar arguments."""
    args = event.get("args", {})
    dims = args.get("Input Dims") or []
    if len(dims) < 4 or not dims[3]:
        return None
    ints = []
    for item in args.get("Concrete Inputs") or []:
        if item in ("", None):
            continue
        try:
            ints.append(int(item))
        except (TypeError, ValueError):
            continue
    if len(ints) < 5:
        return None
    token_num, block_m, row_bound, num_experts, group_size = ints[:5]
    if token_num <= 0 or row_bound % token_num != 0 or group_size <= 0:
        return None
    routing_topk = row_bound // token_num
    sorted_len = dims[3][0]
    if sorted_len != row_bound + num_experts * block_m - routing_topk:
        return None
    return {
        "token_num": token_num,
        "block_m": block_m,
        "row_bound": row_bound,
        "num_experts": num_experts,
        "group_size": group_size,
        "routing_topk": routing_topk,
    }


class fused_dynamic_mx_quant_moe_sort_hip_bounded(fused_dynamic_mx_quant_moe_sort_hip):
    """HBM bytes of the routed rows only; the padded scale allocation and the sorted-id tail are not touched."""

    @staticmethod
    def get_param_details(event):
        details = fused_dynamic_mx_quant_moe_sort_hip.get_param_details(event)
        config = _bounded_mx_quant_config(event)
        details["bounded"] = config is not None
        if config:
            details.update(config)
        args = event["args"]
        types = args.get("Input type", []) or []
        dims = args.get("Input Dims") or []
        details["dtype_out"] = types[0] if types else ""
        details["dtype_scale"] = types[1] if len(types) > 1 else ""
        activation = dims[2] if len(dims) > 2 and dims[2] else []
        # The quant reads/writes the captured activation rows, not row_bound.
        details["data_rows"] = activation[0] if len(activation) >= 2 else 0
        details["cols"] = activation[-1] if activation else 0
        return add_logical_batch_size(details, event)

    def flops(self):
        if not self.param_details.get("bounded"):
            return None
        rows = self.param_details.get("data_rows")
        cols = self.param_details.get("cols") or 0
        if not rows or not cols:
            return None
        return 3 * rows * cols

    def bytes(self):
        if not self.param_details.get("bounded"):
            return None
        if not dense_counted_tensor(self.event, (0, 1, 2)):
            return None
        rows = self.param_details.get("data_rows")
        cols = self.param_details.get("cols") or 0
        if not rows or not cols:
            return None
        bpe_in = name2bpe(self.param_details["dtype_in_out"][0])
        bpe_out = name2bpe(self.param_details.get("dtype_out"))
        if None in {bpe_in, bpe_out}:
            return None
        # Scales and the sorted-id/weight reads follow the sort's device-side
        # num_valid (padded sorted rows), which the event does not carry; omit.
        return rows * cols * bpe_in + rows * cols * bpe_out

    def get_compute_precision(self):
        return "fp32"

    def get_maf_type(self):
        return "vector"


class aiter_rope_cached_positions_2c_fwd_impl(FusedRoPE):
    """
    Performance model for aiter::rope_cached_positions_2c_fwd_impl.

    Two-channel (Q + K) forward RoPE with cached cos / sin and per-token positions.
    Rotates the rotate-dim slice of each channel using NEOX or GPT-J rotate style;
    the no-position part is copied through.

    Reference implementation:
        aiter/aiter/ops/rope.py:207

    Signature:
        rope_cached_positions_2c_fwd_impl(
            output_x,   # (B, S, H_q,  d)
            output_y,   # (B, S, H_kv, d)
            input_x,    # (B, S, H_q,  d)
            input_y,    # (B, S, H_kv, d)
            cos,        # (max_pos, 1, 1, d_cs)
            sin,        # (max_pos, 1, 1, d_cs)
            positions,  # (B, S), int64
            rotate_style, reuse_freqs_front_part, nope_first,
        ) -> None

    Roofline calculation -- FLOPs:
        Each rotated element pair takes 4 muls + 2 adds = 6 ops over 2 elements,
        i.e. ~3 FLOPs per element. Applied to both x and y channels.

        FLOPs = 3 * (numel(input_x) + numel(input_y))

    Roofline calculation -- Bytes:
        read + write both x and y channels:
            2 * (numel(input_x) + numel(input_y)) * bpe_in

        cos/sin/positions are typically cache-resident and small; omitted from
        the dominant memory traffic.

    Expected Input Dims from trace:
        [[B, S, H_q, d], [B, S, H_kv, d], [B, S, H_q, d], [B, S, H_kv, d],
         [max_pos, 1, 1, d_cs], [max_pos, 1, 1, d_cs], [B, S]]
    """

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        # input_x at Input Dims[2], input_y at Input Dims[3]
        x_shape = tuple(input_dims[2])
        y_shape = tuple(input_dims[3])
        return {
            "x_shape": x_shape,
            "y_shape": y_shape,
            "num_elements": prod(x_shape) + prod(y_shape),
        }

    def flops(self):
        return 3 * self.param_details["num_elements"]

    def bytes(self):
        if self.bpe is None:
            return None
        n = self.param_details["num_elements"]
        return 2 * n * self.bpe


class sgl_kernel_rotary_embedding(FusedRoPE):
    """
    Performance model for sgl_kernel::rotary_embedding.
    In-place RoPE on query and key (vLLM-style rotate-half).

    Reference implementation:
        sglang/sgl-kernel/python/sgl_kernel/elementwise.py:406 (rotary_embedding)

    Expected Input Dims format:
        [positions, query, key, (), cos_sin_cache, ()]
    Concrete Inputs[3] = head_size; cos_sin_cache last dim = rot_dim.

    Only the rot_dim slice of each head is rotated:
        flops = 3 * rotated_elems ; bytes = 2 * rotated_elems * bpe (read+write q, k).
    """

    def __init__(self, event, arch=None, **kwargs):
        super().__init__(event, arch, **kwargs)
        qdtype = event["args"]["Input type"][1]
        self.q_bpe = name2bpe(qdtype) if name2bpe(qdtype) is not None else 2
        self._qdtype = qdtype

    def bytes(self):
        if self.q_bpe is None:
            return None
        n = self.param_details["num_elements"]
        return 2 * n * self.q_bpe

    def get_compute_precision(self):
        return torch_dtype_map(self._qdtype) if self._qdtype else None

    @staticmethod
    def get_param_details(event):
        input_dims = event["args"]["Input Dims"]
        concrete = event["args"].get("Concrete Inputs", [])
        q_shape = tuple(input_dims[1])
        k_shape = tuple(input_dims[2])
        head_size = q_shape[-1]
        if len(concrete) > 3 and str(concrete[3]).strip():
            head_size = int(concrete[3])
        rot_dim = head_size
        if len(input_dims) > 4 and len(input_dims[4]) > 1:
            rot_dim = input_dims[4][1]
        num_tokens = q_shape[0]
        num_q_heads = q_shape[1] // head_size
        num_k_heads = k_shape[1] // head_size
        return {
            "num_elements": num_tokens * (num_q_heads + num_k_heads) * rot_dim,
        }


class sglang_store_cache:
    """
    Performance model for sglang::store_cache.
    Scatter-copy of K/V rows into the paged KV cache (pure memory move, no math).

    Reference implementation:
        sglang/python/sglang/srt/mem_cache/memory_pool.py (store_cache)

    Expected Input Dims format: [k, v, k_cache, v_cache, indices, (), ()]
        e.g. [(64, 5120), (64, 5120), (168724, 5120), (168724, 5120), (64,), (), ()]
    Expected Input type format: [dtype_k, dtype_v, dtype_k_cache, dtype_v_cache, ...]

    Reads k + v and writes T touched rows of k_cache + v_cache:
        flops = 0 ; bytes = 4 * T * D * bpe (2 reads + 2 writes).
    """

    category = "InferenceAttention"
    bwd_category = None

    def __init__(self, event, arch=None, **kwargs):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)
        self.nelems = self.param_details["nelems"]
        dtype = self.param_details["dtype"]
        bpe = name2bpe(dtype) if dtype else None
        self.bpe = bpe if bpe is not None else 2

    @staticmethod
    def get_param_details(event):
        k_shape = tuple(event["args"]["Input Dims"][0])
        dtype = event["args"]["Input type"][0]
        return {
            "op_shape": k_shape,
            "nelems": prod(k_shape),
            "dtype": dtype,
        }

    def flops(self):
        return 0

    def bytes(self):
        return 4 * self.nelems * self.bpe

    def get_maf_type(self):
        return "vector"

    def get_compute_precision(self):
        dtype = self.param_details.get("dtype")
        return torch_dtype_map(dtype) if dtype else None


class mixed_sample_outer_exponential:
    """
    Performance model for ``aiter::mixed_sample_outer_exponential`` (ATOM
    ``model_ops/sampler.py``, ``mix_sample_outer_exponential_kernel``).

    Exponential-noise sampling: ``token_id[t] = argmax_v(logits[t,v] /
    exp_noise[t,v])`` over the vocab dim. Memory-bound elementwise reduction.
    Reads logits ``Input Dims[1]`` [T, V] and exp_noise ``Input Dims[2]``;
    FLOPs = 2*T*V, bytes = read logits + read exp_noise + write T int32 ids.
    """

    category = "elementwise"
    bwd_category = None

    def __init__(self, event, arch=None):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)
        self.T = self.param_details["T"]
        self.V = self.param_details["V"]
        self.dtype_logits = self.param_details["dtype_logits"]
        self.dtype_noise = self.param_details["dtype_noise"]

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"]["Input type"]
        logits_shape = tuple(dims[1])
        T = logits_shape[0] if len(logits_shape) >= 1 else 1
        V = logits_shape[1] if len(logits_shape) >= 2 else 1
        dtype_logits = types[1] if len(types) > 1 else "c10::bfloat16"
        dtype_noise = types[2] if len(types) > 2 else "float"
        return {
            "T": T,
            "V": V,
            "dtype_logits": dtype_logits,
            "dtype_noise": dtype_noise,
        }

    def flops(self):
        return 2 * self.T * self.V

    def bytes(self):
        bpe_logits = name2bpe(self.dtype_logits)
        bpe_noise = name2bpe(self.dtype_noise)
        if bpe_logits is None or bpe_noise is None:
            return None
        read_logits = self.T * self.V * bpe_logits
        read_noise = self.T * self.V * bpe_noise
        write_ids = self.T * 4  # int32 token id per row
        return read_logits + read_noise + write_ids

    def get_maf_type(self):
        return "vector"

    def get_compute_precision(self):
        return torch_dtype_map(self.dtype_logits) if self.dtype_logits else None


class aiter_fused_qk_rope_cat_and_cache_mla(FusedRoPE):
    """
    Performance model for aiter::fused_qk_rope_cat_and_cache_mla
    (RoPE on q_pe/k_pe + KV-cache write).

    Reference implementation:
        aiter/aiter/ops/triton/fusions/fused_kv_cache.py:88
        (kernel _fused_qk_rope_cat_and_cache_mla_kernel)

    Applies rotary position embedding to the rope (pe) slices of Q and K,
    concatenates the nope + pe parts into a single head dim, returns the rotated
    Q, and writes the concatenated K (nope || pe) into kv_cache in place at the
    slots given by slot_mapping.

    Expected Input Dims from trace:
        [0] q_nope   = (T, QH, D_lora)
        [1] q_pe     = (T, QH, D_pe)
        [2] k_nope   = (T, KH, D_lora)
        [3] k_pe     = (T, KH, D_pe)
        [4] kv_cache = (B_cache, KH, D_lora + D_pe)
        ...

    Expected Input type from trace:
        [bf16, bf16, bf16, bf16, <kv_cache dtype, e.g. fp8>, ...]

    Roofline -- FLOPs:
        RoPE rotates only the pe slices of Q and K. ~3 FLOPs/element.
        flops = 3 * (T*QH*D_pe + T*KH*D_pe)

    Roofline -- bytes moved:
        read  q_nope + q_pe + k_nope + k_pe : nelems * bpe_in
        write q_out  (T, QH, D_lora+D_pe)   : T*QH*(D_lora+D_pe) * bpe_out
        write kv rows (T tokens written)    : T*KH*(D_lora+D_pe) * bpe_kv
        cos/sin/pos are small + cache-resident; omitted.

    """

    sheet_category = "FusedRoPE"

    def __init__(self, event, arch=None, **kwargs):
        super().__init__(event, arch, **kwargs)
        self.bpe_in = name2bpe(self.param_details["dtype_in"])
        self.bpe_kv = name2bpe(self.param_details["dtype_kv"])

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"]["Input type"]
        q_nope = tuple(dims[0])
        q_pe = tuple(dims[1])
        k_nope = tuple(dims[2])
        T, QH, D_lora = q_nope
        D_pe = q_pe[2]
        KH = k_nope[1]
        dtype_in = types[0]
        dtype_kv = types[4] if len(types) > 4 and types[4] else dtype_in
        return {
            "T": T,
            "QH": QH,
            "KH": KH,
            "D_lora": D_lora,
            "D_pe": D_pe,
            "dtype_in": dtype_in,
            "dtype_kv": dtype_kv,
        }

    def flops(self):
        p = self.param_details
        return 3 * (p["T"] * p["QH"] * p["D_pe"] + p["T"] * p["KH"] * p["D_pe"])

    def bytes(self):
        p = self.param_details
        T, QH, KH, D_lora, D_pe = (p["T"], p["QH"], p["KH"], p["D_lora"], p["D_pe"])
        bpe_in = self.bpe_in
        if bpe_in is None:
            return None
        bpe_out = bpe_in  # q_out keeps the Q input dtype
        bpe_kv = self.bpe_kv if self.bpe_kv is not None else bpe_in
        read_q = (T * QH * D_lora + T * QH * D_pe) * bpe_in
        read_k = (T * KH * D_lora + T * KH * D_pe) * bpe_in
        write_q = T * QH * (D_lora + D_pe) * bpe_out
        write_kv = T * KH * (D_lora + D_pe) * bpe_kv
        return read_q + read_k + write_q + write_kv

    def get_compute_precision(self):
        return torch_dtype_map(self.param_details["dtype_in"])


class fused_qk_rope_concat_and_cache_mla(aiter_fused_qk_rope_cat_and_cache_mla):
    """
    Performance model for aiter::fused_qk_rope_concat_and_cache_mla
    (kernel fuse_qk_rope_concat_and_cache_mla_per_head_kernel; DeepSeek-V3.1 MLA).

    RoPE on the pe slices of Q/K + static FP8 quant + paged KV-cache write.
    Trace arg layout: [0] q_nope (T, QH, D_lora), [1] q_pe (T, QH, D_pe),
    [2] kv_c (T, D_lora), [3] k_pe (T, D_pe), [4] kv_cache (FP8 paged),
    [5] q_out (T, QH, D_lora + D_pe), FP8.

    the KV is the single MLA latent (kv_c / k_pe are 2D, so KH = 1),
    and both q_out and the KV cache are FP8
    (the base assumes q_out keeps the BF16 input dtype).

    Approximation: only the T written KV slots are counted, not the full paged
    cache tensor at Input Dims[4]; cos/sin/positions are small / cache-resident;
    the per-tensor FP8 quant flops are omitted.
    """

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"]["Input type"]
        T, QH, D_lora = tuple(dims[0])
        D_pe = dims[1][2]
        KH = 1  # MLA single latent KV head (kv_c / k_pe are 2D [T, D])
        dtype_in = types[0]
        dtype_kv = types[4] if len(types) > 4 and types[4] else dtype_in
        dtype_out = types[5] if len(types) > 5 and types[5] else dtype_in
        return {
            "T": T,
            "QH": QH,
            "KH": KH,
            "D_lora": D_lora,
            "D_pe": D_pe,
            "dtype_in": dtype_in,
            "dtype_kv": dtype_kv,
            "dtype_out": dtype_out,
        }

    def bytes(self):
        p = self.param_details
        if self.bpe_in is None:
            return None
        bpe_out = name2bpe(p["dtype_out"]) or self.bpe_in
        bpe_kv = self.bpe_kv if self.bpe_kv is not None else self.bpe_in
        T, QH, KH, D_lora, D_pe = (p["T"], p["QH"], p["KH"], p["D_lora"], p["D_pe"])
        read_q = (T * QH * D_lora + T * QH * D_pe) * self.bpe_in
        read_k = (T * KH * D_lora + T * KH * D_pe) * self.bpe_in
        write_q = T * QH * (D_lora + D_pe) * bpe_out
        write_kv = T * KH * (D_lora + D_pe) * bpe_kv
        return read_q + read_k + write_q + write_kv


class fused_fp8_bmm_rope_cat_and_cache_mla(aiter_fused_qk_rope_cat_and_cache_mla):
    """
    Reference implementation:
        aiter/aiter/ops/triton/fusions/fused_bmm_rope_kv_cache.py
        (fused_fp8_bmm_rope_cat_and_cache_mla)

    Fuses two independent pieces in one launch:
      1. FP8 BMM (per-token-group prequant of q_nope): ql_nope = q_nope @ w_k^T,
         written to q_out[:, :, :N]
      2. RoPE on q_pe / k_rope, q_pe written to q_out[:, :, N:], and
         (k_nope || rotated k_rope) written into kv_cache at slot_mapping.
    The two q_out slices are one buffer, written once.

    Expected Input Dims from trace:
        [0]  q_nope       = (QH, B, K)
        [1]  w_k          = (QH, N, K)          N = kv_lora_rank
        [2]  w_k_scale    = ()
        [3]  q_pe         = (B, QH, D_pe)
        [4]  k_nope       = (B_slot, KH, N)
        [5]  k_rope       = (B_slot, KH, D_pe)
        [6]  kv_cache     = (B_cache, KH, N + D_pe)
        [7]  slot_mapping = (B_slot,)
        [8]  positions    = (B_slot,)
        [9]  cos, [10] sin, [11] k_scale

    Roofline -- FLOPs:
        BMM  : 2 * QH * B * N * K
        RoPE : 3 * (B * QH * D_pe + B_slot * KH * D_pe)

    Roofline -- bytes moved:
        read  q_nope + q_pe + k_nope + k_rope : nelems * bpe_in
        read  w_k                             : QH * N * K * bpe_w
        write q_out  (B, QH, N + D_pe)        : * bpe_kv (KV-cache dtype, Input type[6])
        write kv rows (B_slot tokens written) : B_slot * KH * (N + D_pe) * bpe_kv
    """

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"]["Input type"]
        QH, B, K = tuple(dims[0])
        _, N, _ = tuple(dims[1])
        D_pe = dims[3][2]
        B_slot, KH, D_lora = tuple(dims[4])
        dtype_in = types[0]
        dtype_w = types[1]
        dtype_kv = types[6] if len(types) > 6 and types[6] else dtype_in
        return {
            "T": B,
            "B": B,
            "B_slot": B_slot,
            "QH": QH,
            "KH": KH,
            "N": N,
            "K": K,
            "D_lora": D_lora,
            "D_pe": D_pe,
            "dtype_in": dtype_in,
            "dtype_w": dtype_w,
            "dtype_kv": dtype_kv,
        }

    def flops(self):
        p = self.param_details
        bmm = 2 * p["QH"] * p["B"] * p["N"] * p["K"]
        rope = 3 * (p["B"] * p["QH"] * p["D_pe"] + p["B_slot"] * p["KH"] * p["D_pe"])
        return bmm + rope

    def bytes(self):
        p = self.param_details
        bpe_in = self.bpe_in
        bpe_w = name2bpe(p["dtype_w"])
        if bpe_in is None or bpe_w is None:
            return None
        bpe_kv = self.bpe_kv if self.bpe_kv is not None else bpe_in
        QH, B, B_slot, KH = p["QH"], p["B"], p["B_slot"], p["KH"]
        N, K, D_lora, D_pe = p["N"], p["K"], p["D_lora"], p["D_pe"]
        read_q = (QH * B * K + B * QH * D_pe) * bpe_in
        read_w = QH * N * K * bpe_w
        read_k = B_slot * KH * (D_lora + D_pe) * bpe_in
        write_q = B * QH * (N + D_pe) * bpe_kv
        write_kv = B_slot * KH * (D_lora + D_pe) * bpe_kv
        return read_q + read_w + read_k + write_q + write_kv

    def get_maf_type(self):
        return "matrix"

    def get_compute_precision(self):
        return torch_dtype_map(self.param_details["dtype_w"])


class sglang_quant_dynamic_mxfp4_quant(fused_flatten_mxfp4_quant):
    """
    Performance model for sglang_profiler::quant_dynamic_mxfp4_quant.

    Reference implementation:
        aiter/aiter/ops/triton/quant/... dynamic_mxfp4_quant
        (sglang quark w4a4 mxfp4 scheme).

    Dynamic MXFP4 activation quant. Single BF16 input (M, N); output is packed
    FP4 + per-32-element E8M0 scales. Shares the MXFP4 quant roofline of
    fused_flatten_mxfp4_quant (read x + write 0.5 B/elem FP4 + 1/32 B/elem scales).

    Expected Input Dims from trace:
        [0] = (M, N)   (>2D inputs are flattened along the leading dims)
    Expected Input type from trace:
        [bf16]
    """

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"]["Input type"]
        op_shape = tuple(dims[0])
        dtype_in = types[0]
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, dtype_in),
            "stride_input": None,
            "stride_output": None,
        }


class aiter_fused_dynamic_mxfp4_quant_moe_sort_hip(fused_flatten_mxfp4_quant):
    """
    Performance model for aiter::fused_dynamic_mxfp4_quant_moe_sort_hip.

    Reference implementation:
        aiter/aiter/ops/quant.py:1103 (fused_dynamic_mxfp4_quant_moe_sort ->
        fused_dynamic_mx_quant_moe_sort; HIP kernel mxfp4_quant_moe_sort_kernel)

    Fuses dynamic MXFP4 activation quant with MoE token sorting. The sort only
    touches small index tensors (metadata) and is negligible relative to the
    activation quant traffic.

    Expected Input Dims from trace:
        [0] out_fp4   = (M, N // 2)        packed FP4
        [1] out_scale = (pad_rows, N // 32) E8M0 (sorted layout)
        [2] input     = (M, N)             BF16   <- modeled input
        [3] sorted_ids, [4] num_valid_ids  (metadata)
    """

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"]["Input type"]
        op_shape = tuple(dims[2])
        dtype_in = types[2]
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, dtype_in),
            "stride_input": None,
            "stride_output": None,
        }


class aiter_dynamic_per_group_scaled_quant_fp4(fused_flatten_mxfp4_quant):
    """
    Performance model for aiter::dynamic_per_group_scaled_quant_fp4.

    Reference implementation:
        aiter/aiter/ops/quant.py:744 (dynamic_per_group_scaled_quant_fp4 ->
        dynamic_per_group_scaled_quant; HIP kernel
        dynamic_per_group_scaled_quant_kernel<bf16, fp4_t, 32>).

    Dynamic per-group (group_size=32) FP4 quant of a BF16 activation. The OUTPUT
    tensor is Input Dims[0] and the BF16 input is Input Dims[1]

    Expected Input Dims from trace:
        [0] out    = (M, N // 2)   packed FP4
        [1] input  = (M, N)        BF16   <- modeled input
        [2] scales = (M, N // 32)  E8M0
    """

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"]["Input type"]
        op_shape = tuple(dims[1])
        dtype_in = types[1]
        return {
            "op_shape": op_shape,
            "dtype_in_out": (dtype_in, dtype_in),
            "stride_input": None,
            "stride_output": None,
        }


# mHC (manifold-constrained Hyper-Connection) family
# Shared notation
#     M   = tokens (batch * seq)
#     n   = number of streams (hc_mult); residual is (M, n, C)
#     C   = hidden dim per stream (hidden_size)
#     K   = n * C (flattened stream dim, hc_hidden_size)
#     hc3 = fn rows = n^2 + 2n (pre[n] | post[n] | res[n^2] projection outputs)


class _MHCBase:
    """Common base class for mHC perf models."""

    category = "mHC"
    bwd_category = None
    sheet_category = "mHC"

    def __init__(self, event, arch=None, **kwargs):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)
        self.M = self.param_details["M"]
        self.n = self.param_details["n"]
        self.C = self.param_details["C"]
        self.dtype_in = self.param_details.get("dtype_in", "c10::BFloat16")
        self.bpe_in = name2bpe(self.dtype_in)

    def get_compute_precision(self):
        return torch_dtype_map(self.dtype_in) if self.dtype_in else None

    def get_maf_type(self):
        return "vector"


class mhc_post(_MHCBase):
    """
    Performance model for aiter::mhc_post.

    Reference implementation:
      aiter/aiter/ops/mhc.py

    mHC "post" step: recombine the transformer block output back into the
    n-stream residual manifold.

    Signature: mhc_post(out, x, residual, post_layer_mix, comb_res_mix, store_nt)
        out             — (M, n, C),    (next residual)
        x (layer_input) — (M, C),
        residual        — (M, n, C),
        post_layer_mix  — (M, n, 1),
        comb_res_mix    — (M, n, n),

    """

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"].get("Input type", []) or []
        M, C = dims[1][0], dims[1][1]
        n = dims[0][1]
        return {
            "M": M,
            "n": n,
            "C": C,
            "hc3": None,
            "dtype_in": types[1] if len(types) > 1 else "c10::BFloat16",
        }

    def flops(self):
        return 2 * self.M * self.n * self.C * (self.n + 1)

    def bytes(self):
        if self.bpe_in is None:
            return None
        read_x = self.M * self.C * self.bpe_in
        read_residual = self.M * self.n * self.C * self.bpe_in
        read_mixes = self.M * self.n * 4 + self.M * self.n * self.n * 4
        write_out = self.M * self.n * self.C * self.bpe_in
        return read_x + read_residual + read_mixes + write_out


class mhc_pre_gemm_sqrsum(_MHCBase):
    """
    Performance model for aiter::mhc_pre_gemm_sqrsum.

    Reference implementation:
        aiter/aiter/ops/mhc.py

    mHC "pre" projection GEMM + RMS square-sum: for every token it projects the
    flattened residual through the unified projection matrix fn and accumulates
    the per-token squared L2 sum used for the RMS normalization.

    Signature: mhc_pre_gemm_sqrsum(out, sqrsum, x, fn, tile_k, is_fn_pack_bf16)
        out    — (split_k, M, hc3),   (projection logits, split-K partials)
        sqrsum — (split_k, M),        (partial sum of x^2 per token)
        x      — (M, n, C),            (flattened residual, K = n*C)
        fn     — (hc3, K),             (projection matrix, hc3 = n^2 + 2n)

    """

    def get_maf_type(self):
        return "matrix"

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"].get("Input type", []) or []
        M, n, C = dims[2][0], dims[2][1], dims[2][2]
        hc3, K = dims[3][0], dims[3][1]
        split_k = dims[0][0]
        return {
            "M": M,
            "n": n,
            "C": C,
            "hc3": hc3,
            "K": K,
            "split_k": split_k,
            "dtype_in": types[2] if len(types) > 2 else "c10::BFloat16",
        }

    def flops(self):
        return 2 * self.M * self.param_details["hc3"] * self.param_details["K"]

    def bytes(self):
        if self.bpe_in is None:
            return None
        hc3 = self.param_details["hc3"]
        K = self.param_details["K"]
        split_k = self.param_details["split_k"]
        read_x = self.M * self.n * self.C * self.bpe_in
        read_fn = hc3 * K * 4
        write_out = split_k * self.M * hc3 * 4
        write_ss = split_k * self.M * 4
        return read_x + read_fn + write_out + write_ss


class mhc_pre_big_fuse_rmsnorm(_MHCBase):
    """
    Performance model for aiter::mhc_pre_big_fuse_rmsnorm.

    Reference implementation:
        aiter/aiter/ops/mhc.py
    mHC "pre" epilogue: reduce the split-K projection partials, apply RMS scale
    + bias, sigmoid/Sinkhorn to produce the pre/post/res mixes, then fold the
    pre-mix into the residual (apply-pre) with a fused RMSNorm to emit the next
    layer input.

    Signature: mhc_pre_big_fuse_rmsnorm(post_mix, comb_mix, out, gemm_out_mul,
        gemm_out_sqrsum, hc_scale, hc_base, residual, norm_weight, rms_eps,
        hc_pre_eps, hc_sinkhorn_eps, norm_eps, hc_post_mult_value, sinkhorn_repeat)
        post_mix        — (M, n, 1)
        comb_mix        — (M, n, n)
        out(layer_input)— (M, C)
        gemm_out_mul    — (split_k, M, hc3)
        gemm_out_sqrsum — (split_k, M)
        ...
    """

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"].get("Input type", []) or []
        M, C = dims[2][0], dims[2][1]
        n = dims[0][1]
        hc3 = dims[6][0]
        split_k = dims[3][0]
        return {
            "M": M,
            "n": n,
            "C": C,
            "hc3": hc3,
            "split_k": split_k,
            "dtype_in": types[7] if len(types) > 7 else "c10::BFloat16",
        }

    def flops(self):
        return 2 * self.M * self.C * self.n + 5 * self.M * self.C

    def bytes(self):
        if self.bpe_in is None:
            return None
        hc3 = self.param_details["hc3"]
        split_k = self.param_details["split_k"]
        read_residual = self.M * self.n * self.C * self.bpe_in
        read_gemm = split_k * self.M * hc3 * 4
        read_weight = self.C * self.bpe_in
        write_layer = self.M * self.C * self.bpe_in
        write_mixes = self.M * self.n * 4 + self.M * self.n * self.n * 4
        return read_residual + read_gemm + read_weight + write_layer + write_mixes


class mhc_fused_post_pre_gemm_sqrsum(_MHCBase):
    """
    Performance model for aiter::mhc_fused_post_pre_gemm_sqrsum.

    Reference implementation:
        aiter/aiter/ops/mhc.py
    Fused mHC post + next-layer pre projection: compute next_residual (post
    step) then immediately project it through fn and accumulate the RMS
    square-sum (pre step), all in one kernel.

    Signature: mhc_fused_post_pre_gemm_sqrsum(gemm_out_mul, gemm_out_sqrsum,
        next_residual, layer_input, residual_in, post_layer_mix, comb_res_mix,
        fn, tile_m, tile_n, tile_k, is_fn_pack_bf16)
        gemm_out_mul    — (split_k, M, hc3)
        gemm_out_sqrsum — (split_k, M)
        next_residual   — (M, n, C)
        layer_input     — (M, C)
        residual_in     — (M, n, C)
        ...)

    """

    def get_maf_type(self):
        return "matrix"

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"].get("Input type", []) or []
        M, C = dims[3][0], dims[3][1]
        n = dims[2][1]
        hc3, K = dims[7][0], dims[7][1]
        split_k = dims[0][0]
        return {
            "M": M,
            "n": n,
            "C": C,
            "hc3": hc3,
            "K": K,
            "split_k": split_k,
            "dtype_in": types[3] if len(types) > 3 else "c10::BFloat16",
        }

    def flops(self):
        hc3 = self.param_details["hc3"]
        K = self.param_details["K"]
        post = 2 * self.M * self.n * self.C * (self.n + 1)
        gemm = 2 * self.M * hc3 * K
        return post + gemm

    def bytes(self):
        if self.bpe_in is None:
            return None
        hc3 = self.param_details["hc3"]
        K = self.param_details["K"]
        split_k = self.param_details["split_k"]
        mnc = self.M * self.n * self.C * self.bpe_in
        read_layer_input = self.M * self.C * self.bpe_in
        read_residual_in = mnc
        write_next_res = mnc
        read_next_res = mnc
        read_mixes = self.M * self.n * 4 + self.M * self.n * self.n * 4
        read_fn = hc3 * K * 4
        write_gemm = split_k * self.M * hc3 * 4 + split_k * self.M * 4
        return (
            read_layer_input
            + read_residual_in
            + write_next_res
            + read_next_res
            + read_mixes
            + read_fn
            + write_gemm
        )


class sglang_hc_combine_split(_MHCBase):
    """
    Performance model for sglang_profiler::hc_combine_hc_combine_split.

    Reference implementation:
        sglang/python/sglang/kernels/jit/csrc/elementwise/hc_combine.cuh
        (HcCombineSplitKernel: hc_combine_gate_kernel + hc_combine_apply_kernel)
        sglang/python/sglang/kernels/ops/elementwise/hc_combine.py (hc_combine_split)

    Per token, one gate per residual stream scales the block output, which is
    added onto that stream:

        a[c] = 2 * sigmoid(dot(normed, weight[c]) / n)
        out[c] = residual[c] + a[c] * block_output

    FLOPs: 2 * M * n * C * (n + 1). The sigmoid is left out.
    Bytes: each tensor once, plus fp32 partials (M * 8 * n * 4 B) written
    by the gate and read by the apply.

    Expected Input Dims from trace:
        [0] block_output    (M, C)
        [1] residual        (M, n*C)
        [2] normed_residual (M, n*C)
        [3] inject_weight   (n, n*C)
    """

    _PARTIAL_SPLITS = 8

    @staticmethod
    def get_param_details(event):
        dims = (event.get("args") or {}).get("Input Dims") or []
        types = (event.get("args") or {}).get("Input type") or []
        blank = {"M": None, "n": None, "C": None, "dtype_in": None}
        if len(dims) < 4:
            return blank
        block_output, residual, weight = dims[0], dims[1], dims[3]
        if len(block_output) != 2 or len(residual) != 2 or len(weight) != 2:
            return blank
        M, C = block_output
        n = weight[0]
        if (
            not M
            or not n
            or not C
            or residual[0] != M
            or residual[1] != n * C
            or weight[1] != n * C
        ):
            return blank
        return {
            "M": M,
            "n": n,
            "C": C,
            "dtype_in": types[0] if types else "c10::BFloat16",
        }

    def flops(self):
        if not self.M or not self.n or not self.C:
            return None
        return 2 * self.M * self.n * self.C * (self.n + 1)

    def bytes(self):
        if self.bpe_in is None or not self.M:
            return None
        if not dense_counted_tensor(self.event, (0, 1, 2, 3)):
            return None
        row = self.n * self.C * self.bpe_in
        read_block_output = self.M * self.C * self.bpe_in
        read_residual = self.M * row
        read_normed = self.M * row
        read_weight = self.n * row
        write_out = self.M * row
        partial_elems = self.M * self._PARTIAL_SPLITS * self.n
        partials = 2 * partial_elems * 4
        return (
            read_block_output
            + read_residual
            + read_normed
            + read_weight
            + write_out
            + partials
        )


class sglang_hc_combine(sglang_hc_combine_split):
    """
    Performance model for sglang_profiler::hc_combine_hc_combine.

    Reference implementation:
        sglang/python/sglang/kernels/jit/csrc/elementwise/hc_combine.cuh
        (HcCombineKernel: hc_combine_kernel)
        sglang/python/sglang/kernels/ops/elementwise/hc_combine.py (hc_combine)

    Single-kernel (non-split) HyperConnection gated-residual combine. One CTA
    handles one token row: phase 1 reduces the n gate dots over the full n*C
    row in fp32, phase 2 streams the n*C output elements. Unlike the split
    variant the gate dots stay in registers/shared memory, so there is no fp32
    partials buffer.

        a[c] = 2 * sigmoid(dot(normed, weight[c]) / n)
        out[c] = residual[c] + a[c] * block_output

    Signature:
        def hc_combine(
            block_output: torch.Tensor,     # [0] input, bf16/fp16 [M, C]
            residual: torch.Tensor,         # [1] input, bf16/fp16 [M, n*C]
            normed_residual: torch.Tensor,  # [2] input, bf16/fp16 [M, n*C]
            inject_weight: torch.Tensor,    # [3] input, bf16/fp16 [n, n*C]
            hc_count: int,                  # n, = inject_weight shape[0]
            hidden_size: int,               # C, = block_output shape[1]
            out: Optional[torch.Tensor] = None,  # in-place output [M, n*C]
        ) -> torch.Tensor

    Options:
        Dtypes: bf16, fp16 (the kernel asserts a 2-byte element type); this
            model covers both. Shape variant: the split kernel used for small
            batches (block_output rows <= 32) is a separate op
            (sglang_hc_combine_split); this model covers the non-split path.

    Expected Input Dims from trace:
        [0] block_output    (M, C)
        [1] residual        (M, n*C)
        [2] normed_residual (M, n*C)
        [3] inject_weight   (n, n*C)

    Expected Input type from trace:
        [bf16, bf16, bf16, bf16]

    Roofline -- FLOPs:
        2 * M * n * C * (n + 1)
        Counts: the n gate dots over the n*C row (2 flops/elem) and the n*C
        fused multiply-add apply (2 flops/elem). Leaves out: the per
        (row, stream) sigmoid.

    Roofline -- bytes moved:
        read_block_output = M * C * bpe
        read_residual     = M * n * C * bpe
        read_normed       = M * n * C * bpe
        read_weight       = n * n * C * bpe
        write_out         = M * n * C * bpe
        Total = read_block_output + read_residual + read_normed
                + read_weight + write_out

    Notes:
        get_param_details and flops are inherited from
        sglang_hc_combine_split; only the bytes differ (no partials buffer).
        bpe is the bf16/fp16 element width. Math accumulates in fp32, a vector
        (not matrix) op.
    """

    def bytes(self):
        if self.bpe_in is None or not self.M:
            return None
        if not dense_counted_tensor(self.event, (0, 1, 2, 3)):
            return None
        row = self.n * self.C * self.bpe_in
        read_block_output = self.M * self.C * self.bpe_in
        read_residual = self.M * row
        read_normed = self.M * row
        read_weight = self.n * row
        write_out = self.M * row
        return read_block_output + read_residual + read_normed + read_weight + write_out


class topk_softplus(_MHCBase):
    """
    Performance model for aiter::topk_softplus.

    Reference implementation:
        aiter/aiter/ops/topk.py

    Fused MoE router: score the gating logits

    Signature: topk_softplus(topk_weights, topk_indices, gating_output,...)
        topk_weights    — (M, topk), FP32 (output)
        topk_indices    — (M, topk), int  (output)
        gating_output   — (M, E),    BFloat16 (input)
    """

    category = "MoE_aux"
    sheet_category = "MoE_aux"

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"].get("Input type", []) or []
        M, E = dims[2][0], dims[2][1]
        topk = dims[0][1]
        return {
            "M": M,
            "n": 1,
            "C": E,
            "E": E,
            "topk": topk,
            "dtype_in": types[2] if len(types) > 2 else "c10::BFloat16",
        }

    def flops(self):
        return _SQRTSOFTPLUS_FLOPS * self.M * self.param_details["E"]

    def bytes(self):
        if self.bpe_in is None:
            return None
        E = self.param_details["E"]
        topk = self.param_details["topk"]
        read_gating = self.M * E * self.bpe_in
        read_bias = E * 4
        write_w = self.M * topk * 4
        write_idx = self.M * topk * 4
        return read_gating + read_bias + write_w + write_idx


# Fast score formulas, each term priced from OP_FLOPS_PER_ELEM.
# sqrt(softplus): scale, exp2, add, log2, scale, sqrt.
_SQRTSOFTPLUS_FLOPS = (
    op_flops_per_elem("mul")
    + op_flops_per_elem("exp")
    + op_flops_per_elem("add")
    + op_flops_per_elem("log")
    + op_flops_per_elem("mul")
    + op_flops_per_elem("sqrt")
)
_SCORE_FLOPS = {
    "sqrtsoftplus": _SQRTSOFTPLUS_FLOPS,
    "sigmoid": op_flops_per_elem("sigmoid"),
    "softmax": op_flops_per_elem("softmax"),
}
# Comparator counts in topk_gating_kernels.cu sort_network_desc.
_SORT_NETWORK_COMPARATORS = {1: 0, 2: 1, 3: 3, 4: 5, 6: 12, 8: 19}
_TOPK_WAVE_SIZE = 64


def _sort_network_comparators(ept):
    if ept in _SORT_NETWORK_COMPARATORS:
        return _SORT_NETWORK_COMPARATORS[ept]
    return ept * (ept - 1) // 2


class topk_gating_fwd(topk_softplus):
    """HBM bytes of the gating row, the bias, and the top-k outputs; the sort stays in registers."""

    @staticmethod
    def get_param_details(event):
        args = event["args"]
        dims = args["Input Dims"]
        types = args.get("Input type", []) or []
        concrete = args.get("Concrete Inputs") or []
        M, E = dims[2]
        score_func = "sqrtsoftplus"
        if len(concrete) > 6 and concrete[6] not in ("", None):
            score_func = str(concrete[6])
        need_renorm = True
        if len(concrete) > 4 and concrete[4] not in ("", None):
            need_renorm = str(concrete[4]).lower() == "true"
        if score_func == "softmax":
            need_renorm = False
        details = {
            "M": M,
            "n": 1,
            "C": E,
            "E": E,
            "topk": dims[0][1],
            "dtype_in": types[2] if len(types) > 2 else "c10::BFloat16",
            "dtype_bias": (types[3] if len(types) > 3 else "c10::BFloat16"),
            "dtype_weights": types[0] if len(types) > 0 else "float",
            "dtype_indices": types[1] if len(types) > 1 else "int",
            "score_func": score_func,
            "need_renorm": need_renorm,
            "has_bias": len(dims) > 3 and bool(dims[3]),
        }
        return add_logical_batch_size(details, event)

    def flops(self):
        M = self.M
        E = self.param_details["E"]
        topk = self.param_details["topk"]
        score = _SCORE_FLOPS.get(self.param_details["score_func"], _SQRTSOFTPLUS_FLOPS)
        per_token = score * E
        if self.param_details.get("has_bias"):
            per_token += E
        if E % _TOPK_WAVE_SIZE == 0:
            ept = E // _TOPK_WAVE_SIZE
            per_token += _TOPK_WAVE_SIZE * _sort_network_comparators(ept)
            per_token += topk * 6  # warpReduceMax_softplus
        if self.param_details.get("need_renorm"):
            per_token += topk + 1 + topk
        else:
            per_token += topk
        return M * per_token

    def get_compute_precision(self):
        return "fp32"

    def bytes(self):
        if not dense_counted_tensor(self.event, (0, 1, 2, 3)):
            return None
        E = self.param_details["E"]
        topk = self.param_details["topk"]
        bpe_bias = name2bpe(self.param_details["dtype_bias"])
        bpe_weights = name2bpe(self.param_details["dtype_weights"])
        bpe_indices = name2bpe(self.param_details["dtype_indices"])
        if None in {self.bpe_in, bpe_bias, bpe_weights, bpe_indices}:
            return None
        return (
            self.M * E * self.bpe_in
            + E * bpe_bias
            + self.M * topk * bpe_weights
            + self.M * topk * bpe_indices
        )


class topk_softplus_sqrt(topk_gating_fwd):
    """HBM bytes of the gating row, the bias, and the top-k outputs; a hash lookup touches one row, not the whole table."""

    @staticmethod
    def get_param_details(event):
        args = event.get("args") or {}
        dims = args.get("Input Dims") or []
        types = args.get("Input type") or []
        concrete = args.get("Concrete Inputs") or []
        bad = (
            len(dims) < 4
            or not dims[0]
            or len(dims[0]) < 2
            or not dims[3]
            or len(dims[3]) < 2
        )
        if bad:
            return {
                "M": 0,
                "n": 1,
                "C": 0,
                "E": 0,
                "topk": 0,
                "dtype_in": "float",
                "dtype_bias": "float",
                "dtype_weights": "float",
                "dtype_indices": "int",
                "score_func": "sqrtsoftplus",
                "need_renorm": False,
                "has_bias": False,
                "use_hash": False,
                "_no_perf": True,
            }
        need_renorm = True
        if len(concrete) > 4 and concrete[4] not in ("", None):
            need_renorm = str(concrete[4]).lower() == "true"
        details = {
            "M": dims[0][0],
            "n": 1,
            "C": dims[3][1],
            "E": dims[3][1],
            "topk": dims[0][1],
            "dtype_in": types[3] if len(types) > 3 else "float",
            "dtype_bias": types[6] if len(types) > 6 and types[6] else "float",
            "dtype_weights": types[0] if types else "float",
            "dtype_indices": types[1] if len(types) > 1 else "int",
            "score_func": "sqrtsoftplus",
            "need_renorm": need_renorm,
            "has_bias": len(dims) > 6 and bool(dims[6]),
            "use_hash": len(dims) > 8 and bool(dims[8]),
        }
        return add_logical_batch_size(details, event)

    def flops(self):
        if self.param_details.get("_no_perf"):
            return None
        if not self.param_details.get("use_hash"):
            return super().flops()
        E = self.param_details["E"]
        topk = self.param_details["topk"]
        per_token = _SQRTSOFTPLUS_FLOPS * E
        if self.param_details.get("need_renorm"):
            per_token += topk + 1 + topk
        else:
            per_token += topk
        return self.M * per_token

    def bytes(self):
        if self.param_details.get("_no_perf"):
            return None
        if not dense_counted_tensor(self.event, (0, 1, 2, 3)):
            return None
        E = self.param_details["E"]
        topk = self.param_details["topk"]
        bpe_w = name2bpe(self.param_details["dtype_weights"])
        bpe_i = name2bpe(self.param_details["dtype_indices"])
        if None in {self.bpe_in, bpe_w, bpe_i}:
            return None
        total = self.M * E * self.bpe_in
        total += self.M * topk * bpe_w + 2 * self.M * topk * bpe_i
        if self.param_details.get("has_bias"):
            bpe_bias = name2bpe(self.param_details["dtype_bias"])
            if bpe_bias is None:
                return None
            total += E * bpe_bias
        dims = self.event["args"]["Input Dims"]
        if len(dims) > 9 and dims[9]:
            total += self.M  # one bool flag per token
        if self.param_details.get("use_hash"):
            total += self.M * bpe_i + self.M * topk * bpe_i
        return total


class bf16_splitk_gemm_partials(GEMM):
    """Perf model for ``launcher_shapes::bf16_splitk_gemm_partials`` (Muse-Spark
    bf16 split-K GEMM), the shape-profiler cpu_op that launches ``_dense_partial``.

    ``Y[M, N] = A[M, K] @ B[N, K].T`` split across ``split_k`` K-slices, each
    writing its own fp32 partial to ``[split_k, M, N]`` (reduced later). bf16
    inputs, fp32 partials.

    Input Dims / type recorded on the cpu_op:
        [[M, K], [N, K], [split_k, M, N]]   (A, B, partials)   bf16, bf16, float

    FLOPs: ``2 * M * N * K`` (inherited; split-K leaves the MAC count unchanged).
    Bytes: M*K*bpe(A) + N*K*bpe(B) + split_k*M*N*bpe(partials).
    """

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"]["Input type"]
        a_shape, b_shape, out_shape = dims[0], dims[1], dims[2]
        M, K = a_shape[0], a_shape[1]
        N = b_shape[0]  # B is [N, K]
        split_k = out_shape[0]  # partials [split_k, M, N]
        return {
            "B": 1,
            "M": M,
            "N": N,
            "K": K,
            "bias": False,
            "split_k": split_k,
            "dtype_A_B": (types[0], types[1], types[2]),
        }

    def bytes(self, bpe_mat1=None, bpe_mat2=None, bpe_bias=None, bpe_output=None):
        d = self.param_details["dtype_A_B"]
        bpe_a, bpe_b, bpe_out = name2bpe(d[0]), name2bpe(d[1]), name2bpe(d[2])
        if None in (bpe_a, bpe_b, bpe_out):
            return None
        return (
            self.M * self.K * bpe_a  # A read
            + self.N * self.K * bpe_b  # B read
            + self.param_details["split_k"] * self.M * self.N * bpe_out  # partials
        )


class aiter_topk_softmax(_MHCBase):
    """
    Performance model for aiter::_topk_softmax.

    Reference implementation:
        aiter/aiter/ops/moe_op.py (_topk_softmax, topk_softmax)
        aiter/csrc/kernels/topk_softmax_kernels.cu (topkGatingSoftmax)

    MoE router: per token, pick the top-k of the E routed gating logits, and
    write their softmax probabilities, renormalized over the k picks when
    need_renorm is set, else normalized over all E. Optional shared-expert
    logits after the routed ones get a sigmoid score.

    Signature:
        def _topk_softmax(
            topk_weights: torch.Tensor,          # [0] output, fp32 [M, k + S]
            topk_indices: torch.Tensor,          # [1] output, int32 [M, k]
            token_expert_indices: torch.Tensor,  # [2] output, int32 [M, k]
            gating_output: torch.Tensor,         # [3] input, bf16/fp16/fp32 [M, E + S]
            softmax_workspace: torch.Tensor,     # [4] scratch, fp32 [M * E] or [0]
            need_renorm: bool,                   # [5] scalar, renormalize over k
            num_shared_experts: int = 0,         # [6] scalar, S in {0, 1, 2, 4, 8}
            shared_expert_scoring_func: str = "",  # [7] scalar, "" or "sigmoid"
        ) -> None

    Options:
        Shape variants: E a power of two up to 512 runs one fused kernel
            (topkGatingSoftmax); any other E runs moeSoftmax + moeTopK through
            the fp32 workspace. This model covers the fused path; the other
            returns no-perf.
        Allowed values: S > 0 requires shared_expert_scoring_func "sigmoid".
        Dtypes: gating_output bf16, fp16 or fp32; topk_weights fp32;
            topk_indices and token_expert_indices int32.

    Expected Input Dims from trace:
        [(M, k + S), (M, k), (M, k), (M, E + S), (M * E,) or (0,), (), (), ()]

    Expected Input type from trace:
        ["float", "int", "int", <gating dtype>, "float", "Scalar", "Scalar", ""]

    Concrete Inputs[5] = need_renorm ("True" / "False")
    Concrete Inputs[6] = num_shared_experts S

    Roofline -- FLOPs:
        select    = k * E                     (k argmax passes over the row)
        exp_picks = k * (sub + exp + add)     (softmax numerator, running sum)
        norm      = div + k * mul
        full_sum  = E * (sub + exp + add) + add   only when need_renorm is False
        shared    = S * sigmoid
        Total     = M * (select + exp_picks + norm + full_sum + shared)
        Counts: top-k selection, softmax of the picks, normalization, shared
        sigmoid. Leaves out: index arithmetic and the cross-lane argmax
        all-reduce, which every lane of a row repeats.

    Roofline -- bytes moved:
        bytes_read_gating = M * (E + S) * bpe_in
        bytes_write_w     = M * (k + S) * 4
        bytes_write_idx   = M * k * 4
        bytes_write_src   = M * k * 4         (token_expert_indices)
        Total             = sum of the above
        output_bpe (4, fp32 / int32) differs from input_bpe.

    Notes:
        The Python wrapper allocates softmax_workspace whenever E is not a
        power of two or E > 256, but the fused path never touches it, so it is
        not counted. M is gating_output.numel() / (E + S).

    Vendor roofline reference:
        aiter/op_tests/test_moeTopkSoftmax.py (correctness only, no roofline)
    """

    category = "MoE_aux"
    sheet_category = "MoE_aux"

    @staticmethod
    def get_param_details(event):
        args = event.get("args") or {}
        dims = args.get("Input Dims") or []
        types = args.get("Input type") or []
        concrete = args.get("Concrete Inputs") or []
        blank = {
            "M": 0,
            "n": 1,
            "C": 0,
            "E": 0,
            "topk": 0,
            "num_shared": 0,
            "need_renorm": True,
            "dtype_in": "c10::BFloat16",
            "dtype_weights": "float",
            "dtype_indices": "int",
            "_no_perf": True,
        }
        if len(dims) < 4 or len(dims[1]) < 2 or len(dims[3]) < 1:
            return blank
        num_shared = 0
        if len(concrete) > 6 and concrete[6] not in ("", None):
            num_shared = int(concrete[6])
        need_renorm = True
        if len(concrete) > 5 and concrete[5] not in ("", None):
            need_renorm = str(concrete[5]).lower() == "true"
        e_total = dims[3][-1]
        if not e_total:
            return blank
        # Gating is [M, E + S] row-major, so the rows are every dim but the last.
        M = prod(dims[3][:-1])
        E = e_total - num_shared
        details = {
            "M": M,
            # n and C are read by _MHCBase.__init__; this class overrides
            # flops() and bytes(), so they do not enter the math.
            "n": 1,
            "C": E,
            "E": E,
            "topk": dims[1][-1],
            "num_shared": num_shared,
            "need_renorm": need_renorm,
            "dtype_in": types[3] if len(types) > 3 else "c10::BFloat16",
            "dtype_weights": types[0] if types else "float",
            "dtype_indices": types[1] if len(types) > 1 else "int",
            "_no_perf": E not in _TOPK_SOFTMAX_FUSED_EXPERTS,
        }
        return add_logical_batch_size(details, event)

    def flops(self):
        p = self.param_details
        if p["_no_perf"] or not self.M:
            return None
        E, k, S = p["E"], p["topk"], p["num_shared"]
        exp_term = (
            op_flops_per_elem("sub")
            + op_flops_per_elem("exp")
            + op_flops_per_elem("add")
        )
        per_token = k * E * op_flops_per_elem("gt")
        per_token += k * exp_term
        per_token += op_flops_per_elem("div") + k * op_flops_per_elem("mul")
        if not p["need_renorm"]:
            per_token += E * exp_term + op_flops_per_elem("add")
        per_token += S * op_flops_per_elem("sigmoid")
        return self.M * per_token

    def get_compute_precision(self):
        return "fp32"

    def bytes(self):
        p = self.param_details
        if p["_no_perf"] or not self.M:
            return None
        if not dense_counted_tensor(self.event, (0, 1, 2, 3)):
            return None
        bpe_w = name2bpe(p["dtype_weights"])
        bpe_i = name2bpe(p["dtype_indices"])
        if None in {self.bpe_in, bpe_w, bpe_i}:
            return None
        E, k, S = p["E"], p["topk"], p["num_shared"]
        read_gating = self.M * (E + S) * self.bpe_in
        write_w = self.M * (k + S) * bpe_w
        write_idx = self.M * k * bpe_i
        write_src = self.M * k * bpe_i
        return read_gating + write_w + write_idx + write_src


class hc_boundary(_MHCBase):
    """
    Performance model for Flash SGLang mHC boundary kernels
    (`hc_boundary` / `hc_boundary_fused` / `_hc_boundary_partials`).

    Boundary recombines / projects the n-stream residual at layer edges.
    When Input Dims match aiter::mhc_post layout use that; otherwise M, n and C
    must be in the event args. There is no default for any of them: a missing
    value gives no FLOPs or bytes.
    """

    @staticmethod
    def get_param_details(event):
        args = event.get("args") or {}
        dims = args.get("Input Dims") or []
        types = args.get("Input type") or []
        try:
            if dims and len(dims) > 1 and dims[1] and len(dims[1]) >= 2:
                # mhc_post-like: out(M,n,C), x(M,C), residual(M,n,C), ...
                M, C = dims[1][0], dims[1][1]
                n = (
                    dims[0][1]
                    if dims[0] and len(dims[0]) > 1
                    else int(args.get("n") or 0)
                )
                dtype_in = types[1] if len(types) > 1 else "c10::BFloat16"
            else:
                M = int(args.get("M") or args.get("num_tokens") or 0)
                n = int(args.get("n") or 0)
                C = int(args.get("C") or 0)
                dtype_in = args.get("dtype_in") or "c10::BFloat16"
            if min(M, n, C) <= 0:
                raise ValueError("missing hc_boundary geometry")
            return {"M": M, "n": n, "C": C, "hc3": None, "dtype_in": dtype_in}
        except (ValueError, IndexError, KeyError, TypeError):
            return {
                "M": 0,
                "n": 1,
                "C": 0,
                "hc3": None,
                "dtype_in": None,
                "_no_perf": True,
            }

    def flops(self):
        if self.param_details.get("_no_perf") or self.M <= 0:
            return None
        # Same order as mhc_post: mix residual streams + layer contrib.
        return 2 * self.M * self.n * self.C * (self.n + 1)

    def bytes(self):
        if self.param_details.get("_no_perf") or self.bpe_in is None or self.M <= 0:
            return None
        read_x = self.M * self.C * self.bpe_in
        read_residual = self.M * self.n * self.C * self.bpe_in
        read_mixes = self.M * self.n * 4 + self.M * self.n * self.n * 4
        write_out = self.M * self.n * self.C * self.bpe_in
        return read_x + read_residual + read_mixes + write_out


class hc_mix_reduce_sinkhorn(_MHCBase):
    """
    Flash SGLang `_hc_mix_reduce_sinkhorn_vec` — Sinkhorn / mix reduce on the
    n-stream residual manifold (vector path).
    """

    @staticmethod
    def get_param_details(event):
        args = event.get("args") or {}
        dims = args.get("Input Dims") or []
        types = args.get("Input type") or []
        try:
            if dims and dims[0] and len(dims[0]) >= 2:
                M, n = dims[0][0], dims[0][1]
                C = dims[0][2] if len(dims[0]) > 2 else int(args.get("C") or 0)
            else:
                M = int(args.get("M") or args.get("num_tokens") or 0)
                n = int(args.get("n") or 0)
                C = int(args.get("C") or 0)
            if min(M, n) <= 0:
                raise ValueError("missing sinkhorn geometry")
            dtype_in = types[0] if types else args.get("dtype_in") or "float"
            return {"M": M, "n": n, "C": C, "hc3": None, "dtype_in": dtype_in}
        except (ValueError, IndexError, KeyError, TypeError):
            return {
                "M": 0,
                "n": 1,
                "C": 0,
                "hc3": None,
                "dtype_in": None,
                "_no_perf": True,
            }

    def flops(self):
        if self.param_details.get("_no_perf") or self.M <= 0:
            return None
        # Sinkhorn iterations on n x n mixes + residual scale; approximate as
        # a few matvec-equivalent passes over the mix matrix per token.
        return 8 * self.M * self.n * self.n

    def bytes(self):
        if self.param_details.get("_no_perf") or self.bpe_in is None or self.M <= 0:
            return None
        return 2 * self.M * self.n * self.n * self.bpe_in


class mxfp8_gemv:
    """
    Flash SGLang MXFP8 GEMV / shuffled GEMM family
    (`sglang::mxfp8_gemv::mxfp8_gemv_kernel`, `_mxfp8_shuffled_gemm_kernel`).

    Shapes stamped by injector (M, N, K) or parsed from parent linear args.
    """

    category = "GEMM"
    bwd_category = None

    def __init__(self, event, arch=None, python_path=None):
        self.event = event
        self.arch = arch
        self.python_path = python_path
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        args = event.get("args") or {}
        dims = args.get("Input Dims") or []
        try:
            if dims and len(dims) >= 2 and dims[0] and dims[1]:
                # A(M,K) @ B(N,K) style GEMV/GEMM
                M, K = dims[0][0], dims[0][-1]
                N = dims[1][0] if len(dims[1]) == 2 else dims[1][1]
            else:
                M = int(args.get("M") or args.get("num_tokens") or 0)
                N = int(args.get("N") or 0)
                K = int(args.get("K") or 0)
                if min(M, N, K) <= 0:
                    raise ValueError("missing gemv dims")
            return {"M": M, "N": N, "K": K, "dtype": "fp8"}
        except (ValueError, IndexError, KeyError, TypeError):
            return {"_no_perf": True}

    def flops(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        return 2 * p["M"] * p["N"] * p["K"]

    def bytes(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        # MXFP8 activations/weights ~1B, BF16 out ~2B
        return p["M"] * p["K"] + p["N"] * p["K"] + p["M"] * p["N"] * 2

    def get_compute_precision(self):
        if self.param_details.get("_no_perf"):
            return None
        return "fp8"

    def get_maf_type(self):
        return "matrix"


class router_gemv_split_k:
    """
    Flash SGLang router GEMV (`_router_gemv_split_k` / `rocm_router_gemv_split_k`).
    """

    category = "MoE_aux"
    bwd_category = None
    sheet_category = "MoE_aux"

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
            if dims and len(dims) >= 2 and dims[0] and dims[1]:
                M, K = dims[0][0], dims[0][-1]
                E = dims[1][0]
            else:
                M = int(args.get("M") or args.get("num_tokens") or 0)
                E = int(args.get("E") or args.get("num_experts") or 0)
                K = int(args.get("K") or args.get("hidden_dim") or 0)
                if min(M, E, K) <= 0:
                    raise ValueError("missing router dims")
            return {
                "M": M,
                "E": E,
                "K": K,
                "dtype_in": types[0] if types else "c10::BFloat16",
            }
        except (ValueError, IndexError, KeyError, TypeError):
            return {"_no_perf": True}

    def flops(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        return 2 * p["M"] * p["E"] * p["K"]

    def bytes(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        bpe = name2bpe(p["dtype_in"]) or 2
        return p["M"] * p["K"] * bpe + p["E"] * p["K"] * bpe + p["M"] * p["E"] * 4

    def get_compute_precision(self):
        if self.param_details.get("_no_perf"):
            return None
        return torch_dtype_map(self.param_details.get("dtype_in"))

    def get_maf_type(self):
        return "matrix"


class router_gate:
    """Flash SGLang `_router_gate` / `rocm_router_gate` (topk over expert logits)."""

    category = "MoE_aux"
    bwd_category = None
    sheet_category = "MoE_aux"

    def __init__(self, event, arch=None, python_path=None):
        self.event = event
        self.arch = arch
        self.python_path = python_path
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        args = event.get("args") or {}
        dims = args.get("Input Dims") or []
        try:
            if dims and len(dims) >= 3 and dims[2]:
                M, E = dims[2][0], dims[2][1]
                topk = dims[0][1] if dims[0] and len(dims[0]) > 1 else 0
            else:
                M = int(args.get("M") or args.get("num_tokens") or 0)
                E = int(args.get("E") or args.get("num_experts") or 0)
                topk = int(args.get("topk") or 0)
            if min(M, E, topk) <= 0:
                raise ValueError("missing gate dims")
            return {"M": M, "E": E, "topk": topk}
        except (ValueError, IndexError, KeyError, TypeError):
            return {"_no_perf": True}

    def flops(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        return 6 * p["M"] * p["E"]

    def bytes(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        return p["M"] * p["E"] * 2 + p["M"] * p["topk"] * 8

    def get_compute_precision(self):
        if self.param_details.get("_no_perf"):
            return None
        return "bf16"

    def get_maf_type(self):
        return "vector"


class vllm_qwen4_ple_conv:
    """
    Performance model for launcher_shapes::ple_conv.

    Reference implementation:
        vllm/models/qwen4_exp/common/ops/ple.py

    Qwen4 per-layer n-gram embedding (Engram) dilated short convolution.
    Per token t and channel c, with S = (K - 1) * dilation state slots:
        conv     = sum_k w[c, k] * x[t - S + dilation * k, c]  (older taps from state)
        residual = silu(conv)                                   (written in place)
    With outer_residual passed, the kernel fuses the two residual adds:
        residual = outer_residual + (residual + silu(conv)).
    The sliding-window state of each request is rewritten: decode shifts it
    by one token inside _ple_conv_kernel; prefill and spec launch
    _ple_conv_writeback_kernel after it. Both kernels belong to this op.

    Signature:
        def ple_conv(
            inputs: torch.Tensor,          # [0] input, bf16/fp16 [T, C]
            residual: torch.Tensor,        # [1] input and output (in place), [T, C]
            conv_state: torch.Tensor,      # [2] input and output (in place), [slots, C, W], W >= S, may be a strided pool view
            conv_weights: torch.Tensor,    # [3] input, [C, K]
            state_indices: torch.Tensor,   # [4] input, int [R], state slot per request
            outer_residual: Optional[torch.Tensor],  # [5] optional input [T, C]; enables both fused adds
            *,
            mode: Literal["decode", "spec", "prefill"],  # not recorded in the trace
            dilation: int,                 # [6] scalar, tap spacing
            query_start_loc: Optional[torch.Tensor] = None,      # [7] optional int [R + 1]; prefill and spec
            num_accepted_tokens: Optional[torch.Tensor] = None,  # [8] optional int [R]; spec only
            has_initial_states: Optional[torch.Tensor] = None,   # [9] optional bool [R]
            spec_query_len: int = 1,       # [10] scalar, tokens per spec request
            token_indices: Optional[torch.Tensor] = None,        # [11] optional int [T'], token subset of a mixed batch
        ) -> None

    Options:
        Shape variants: decode, prefill and spec; all are covered. The mode is
            read from which optional tensors are passed: no query_start_loc is
            decode, num_accepted_tokens is spec, otherwise prefill. With
            token_indices, T is its length rather than inputs.shape[0].
        Allowed values: K >= 1, dilation >= 1. Dims that do not fit the layout
            raise ValueError (no perf).
        Dtypes: bf16 or fp16 activations; each tensor uses its own dtype.

    Expected Input Dims from trace:
        [(T, C), (T, C), (slots, C, W), (C, K), (R,), (T, C) or (),
         (), (R + 1,) or (), (R,) or (), (R,) or (), (), (T',) or ()]
        e.g. [(31, 8192), (31, 8192), (67125, 8192, 9), (8192, 4), (31,),
              (31, 8192), (), (), (), (31,), (), ()]

    Expected Input type from trace:
        [dtype_x, dtype_res, dtype_state, dtype_w, 'int', dtype_res, 'Scalar',
         ..., 'Scalar', ...]

    Concrete Inputs[6] = dilation
    Concrete Inputs[10] = spec_query_len

    Annotation: not used.

    Roofline -- FLOPs:
        T * C * (2 * K + silu + 2 * fuse_residual)
        Counts: the K multiply-adds per output, SiLU, and the two fused
        residual adds. Leaves out: the request lookup and the casts.

    Roofline -- bytes moved:
        bytes_read_x        = T * C * bpe_x
        bytes_read_w        = C * K * bpe_w
        bytes_read_res      = 2 * T * C * bpe_res     (residual and outer_residual; fused only)
        bytes_write_res     = T * C * bpe_res
        bytes_state         = 2 * R * W_eff * C * bpe_state  (read and rewrite)
        Total               = sum of the above
        W_eff = S for decode and prefill, S + spec_query_len - 1 for spec;
        R = T for decode, len(state_indices) otherwise.

    Notes:
        The state is counted as fully read and rewritten for every request,
        because the cache format keeps a sliding window. Requests with no
        initial state or a null slot move fewer bytes; their flags are not
        in the trace, so the state term is an upper bound for them. Index
        tensors are left out. Compute precision is fp32 (vector unit).

    Vendor roofline reference:
        none found beside the kernel.
    """

    category = "CONV_fwd"
    bwd_category = None

    def __init__(self, event, arch=None, **kwargs):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        args = event["args"]
        dims = [tuple(d) for d in args["Input Dims"]]
        types = args["Input type"]
        concrete = args["Concrete Inputs"]
        if len(dims) < 12:
            raise ValueError(f"ple_conv expects 12 arguments, got {len(dims)}")
        x, res, state, w, state_idx = dims[:5]
        if len(x) != 2 or len(state) != 3 or len(w) != 2 or res != x:
            raise ValueError(f"Unsupported ple_conv layout: {dims[:5]}")
        channels, kernel_size = w
        dilation = int(concrete[6])
        if state[1] != x[1] or channels != x[1] or kernel_size < 1 or dilation < 1:
            raise ValueError(f"Unsupported ple_conv layout: {dims[:5]}")
        if not dims[7]:
            mode = "decode"
        elif dims[8]:
            mode = "spec"
        else:
            mode = "prefill"
        spec_query_len = int(concrete[10]) if mode == "spec" else 1
        tokens = prod(dims[11]) if dims[11] else x[0]
        state_len = (kernel_size - 1) * dilation
        return {
            "mode": mode,
            "num_tokens": tokens,
            "num_reqs": tokens if mode == "decode" else prod(state_idx),
            "channels": channels,
            "kernel_size": kernel_size,
            "dilation": dilation,
            "state_len": state_len,
            "state_width": state_len + spec_query_len - 1,
            "spec_query_len": spec_query_len,
            "fuse_residual": bool(dims[5]),
            "dtype_x": types[0],
            "dtype_res": types[1],
            "dtype_state": types[2],
            "dtype_w": types[3],
            "dtype_outer_res": types[5] if dims[5] else None,
        }

    def flops(self):
        p = self.param_details
        per_elem = 2 * p["kernel_size"] + op_flops_per_elem("silu")
        if p["fuse_residual"]:
            per_elem += 2 * op_flops_per_elem("add")
        return p["num_tokens"] * p["channels"] * per_elem

    def bytes(self):
        p = self.param_details
        tc = p["num_tokens"] * p["channels"]
        bpe_res = name2bpe(p["dtype_res"])
        total = (
            tc * name2bpe(p["dtype_x"])
            + p["channels"] * p["kernel_size"] * name2bpe(p["dtype_w"])
            + tc * bpe_res
            + 2
            * p["num_reqs"]
            * p["state_width"]
            * p["channels"]
            * name2bpe(p["dtype_state"])
        )
        if p["fuse_residual"]:
            total += tc * (bpe_res + name2bpe(p["dtype_outer_res"]))
        return total

    def get_maf_type(self):
        return "vector"

    def get_compute_precision(self):
        return "fp32"
