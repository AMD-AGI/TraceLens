###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Performance models for custom collective operation extensions.
"""

from math import prod
from TraceLens.PerfModel.perf_model import RMSNorm
from TraceLens.PerfModel.utils import dense_counted_tensor, name2bpe, torch_dtype_map


class CustomCollective:
    category = "CustomCollective"
    bwd_category = None


class aiter_fused_allreduce_rmsnorm(CustomCollective):
    """
    Performance model for aiter::fused_allreduce_rmsnorm.

    Fused AllReduce + residual-add + RMSNorm in a single kernel.
    Signature: ops.fused_allreduce_rmsnorm(ptr, reg, inp, res_inp, res_out, out, w, eps, ...)
        inp     — shape [M, N], dtype BFloat16 (local shard, to be all-reduced)
        res_inp — shape [M, N], dtype BFloat16 (residual to add after all-reduce)
        res_out — shape [M, N], dtype BFloat16 (updated residual = allreduce(inp) + res_inp)
        out     — shape [M, N], dtype BFloat16 (RMSNorm output)
        w       — shape [N],    dtype BFloat16 (RMSNorm affine weight)
        eps     — float scalar

    Expected Input Dims from trace (C-side args):
        [ptr, reg, inp_shape, res_inp_shape, res_out_shape, out_shape, w_shape, eps, ...]
        e.g. [(1,), (), (4, 7168), (4, 7168), (4, 7168), (4, 7168), (7168,), (), (), ()]

    FLOPs: residual-add + RMSNorm (allreduce is bandwidth-bound, not counted).
    Bytes: memory traffic per GPU (read inp+res_inp+weight, write res_out+out).
    """

    def __init__(self, event, arch=None):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)
        self.num_elems = prod(self.param_details["op_shape"])
        self.num_channels = self.param_details["num_channels"]
        self.bpe_in = name2bpe(self.param_details["dtype_in"])

    @staticmethod
    def get_param_details(event):
        op_shape = tuple(event["args"]["Input Dims"][2])  # inp: [M, N]
        dtype_in = event["args"]["Input type"][2]  # BFloat16
        stride_input = tuple(event["args"]["Input Strides"][2])
        num_channels = event["args"]["Input Dims"][6][0]  # weight.shape[0] = N
        return {
            "op_shape": op_shape,
            "dtype_in": dtype_in,
            "stride_input": stride_input,
            "num_channels": num_channels,
        }

    def flops(self):
        # Residual add, then the same affine RMSNorm the standalone model prices.
        return self.num_elems + RMSNorm.flops_func(
            self.num_elems, self.num_channels, True
        )

    def bytes(self):
        # memory traffic per GPU (inter-GPU allreduce bandwidth is separate)
        # Reads:  inp, res_inp, weight
        # Writes: res_out, out
        bytes_read = 2 * self.num_elems * self.bpe_in + self.num_channels * self.bpe_in
        bytes_write = 2 * self.num_elems * self.bpe_in
        return bytes_read + bytes_write


class aiter_fused_allreduce_rmsnorm_(aiter_fused_allreduce_rmsnorm):
    """
    Performance model for the high-level Python op aiter::fused_allreduce_rmsnorm_.

    Same fused AllReduce + residual-add + RMSNorm math as the base class, but the
    recorded argument layout follows the Python wrapper's signature
    (inp, res_inp, w, eps, group_name, prefill_support, x_pad_to_multiple, gemma_norm)
    rather than the low-level C++ op's (ptr, reg, inp, res_inp, res_out, out, w, eps, ...).

    Expected Input Dims from trace:
        [inp_shape, res_inp_shape, w_shape, eps, group_name, prefill_support, x_pad_to_multiple]
        e.g. ((64, 7168), (64, 7168), (7168,), (), (), (), ())

    So inp is at index 0 and weight at index 2 (vs [2] / [6] in the base class).
    __init__, flops(), and bytes() are inherited unchanged.
    """

    @staticmethod
    def get_param_details(event):
        op_shape = tuple(event["args"]["Input Dims"][0])  # inp: [M, N]
        dtype_in = event["args"]["Input type"][0]  # BFloat16
        stride_input = tuple(event["args"]["Input Strides"][0])
        num_channels = event["args"]["Input Dims"][2][0]  # weight.shape[0] = N
        return {
            "op_shape": op_shape,
            "dtype_in": dtype_in,
            "stride_input": stride_input,
            "num_channels": num_channels,
        }


class aiter_fused_allreduce_rmsnorm_quant_per_group(CustomCollective):
    """
    Performance model for aiter::fused_allreduce_rmsnorm_quant_per_group.

    Reference implementation:
        aiter/ops/custom_all_reduce.py                       # fused_allreduce_rmsnorm_quant_per_group binding
        aiter/dist/device_communicators/custom_all_reduce.py # CustomAllreduce.fused_ar_rms_per_group_quant
        aiter_meta/csrc/include/custom_all_reduce.cuh        # allreduce_fusion_kernel_{1stage,2stage,split}_per_group

    One kernel: all-reduce of the local shard across the TP group, residual add
    (res_out = allreduce(inp) + res_inp), affine RMSNorm, then dynamic per-group
    FP8 quantization (one FP32 scale per group_size elements along N). When
    bf16_out_ptr is non-zero the kernel also writes the pre-quantization normed
    output in the input dtype.

    Signature:
        def fused_allreduce_rmsnorm_quant_per_group(
            _fa: int,                 # [1] scalar, custom all-reduce handle
            inp: torch.Tensor,        # [2] input, bf16/fp16 [M, N], local shard to all-reduce
            res_inp: torch.Tensor,    # [3] input, same dtype [M, N], residual
            res_out: torch.Tensor,    # [4] output, same dtype [M, N], allreduce(inp) + res_inp
            out: torch.Tensor,        # [5] output, fp8 [M, N], quantized normed output
            scale_out: torch.Tensor,  # [6] output, fp32 [M, N // group_size] (or its transpose view)
            w: torch.Tensor,          # [7] input, same dtype as inp [N], RMSNorm weight
            eps: float,               # [8] scalar
            group_size: int,          # [9] scalar, elements per quant group along N
            reg_ptr: int,             # [10] scalar, 0 when inp is a registered buffer
            reg_bytes: int,           # [11] scalar
            use_1stage: bool,         # [12] scalar, 1-stage kernel switch
            bf16_out_ptr: int = 0,    # [13] scalar, non-zero: also write the normed output unquantized
            transpose_scale: bool = False,  # [14] scalar, scale layout only
            gemma_norm: bool = False,       # [15] scalar, weight applied as (1 + w)
        ) -> None
        Input Dims[0] is a (1,) float tensor recorded ahead of the C++ arguments; unused.

    Options:
        Shape variants: 1-stage, 2-stage and split kernels, picked by use_1stage,
            N and the input size; same algorithmic traffic, all covered.
            transpose_scale and gemma_norm do not change FLOPs or bytes.
        Allowed values: N % group_size == 0, N / (16 / bpe_in) <= 1024.
        Dtypes: inp/res/w bf16 or fp16; out fp8 (e4m3fn or e4m3fnuz); scale fp32.

    Expected Input Dims from trace:
        [(1,), (), (M, N), (M, N), (M, N), (M, N), (M, N // group_size), (N,), (), ..., ()]
        e.g. ((1,), (), (32, 4096), (32, 4096), (32, 4096), (32, 4096), (32, 32), (4096,), (), ...)

    Expected Input type from trace:
        ['float', 'Scalar', 'c10::BFloat16', 'c10::BFloat16', 'c10::BFloat16',
         'c10::Float8_e4m3fnuz', 'float', 'c10::BFloat16', 'Scalar', ...]

    Concrete Inputs[9] = group_size
    Concrete Inputs[13] = bf16_out_ptr ('0' when the unquantized output is not written)

    Annotation: not used.

    Roofline -- FLOPs:
        num_elems (residual add) + RMSNorm.flops_func(num_elems, N, affine)
        + 2 * num_elems (per-group max-abs + scale multiply)
        Counts: residual add, RMSNorm, quantization. Leaves out: the cross-GPU
        reduction adds (communication), as the non-quant sibling model does.

    Roofline -- bytes moved (local HBM, per GPU):
        bytes_read   = M * N * bpe_in (inp) + M * N * bpe_in (res_inp) + N * bpe_in (w)
        bytes_write  = M * N * bpe_in (res_out) + M * N * bpe_out (out)
                       + M * (N // group_size) * 4 (scale_out)
                       + M * N * bpe_in (bf16 out, only when bf16_out_ptr != 0)
        Total        = bytes_read + bytes_write
        Peer reads of other ranks' shards and the IPC staging buffers are
        inter-GPU traffic and are left out, as in aiter_fused_allreduce_rmsnorm.

    Notes:
        output_bpe (fp8, 1 byte) differs from input_bpe; scale bpe is 4.
        Kernel time includes waiting on peer ranks at the start/end barriers.

    Vendor roofline reference:
        none found in the installed aiter package.
    """

    def __init__(self, event, arch=None):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)
        self.num_elems = prod(self.param_details["op_shape"])
        self.num_channels = self.param_details["num_channels"]
        self.bpe_in = name2bpe(self.param_details["dtype_in"])
        self.bpe_out = name2bpe(self.param_details["dtype_out"])
        self.bpe_scale = name2bpe(self.param_details["dtype_scale"])

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"]["Input type"]
        concrete = event["args"].get("Concrete Inputs") or []
        group_size = int(concrete[9]) if len(concrete) > 9 and concrete[9] else 0
        bf16_out = len(concrete) > 13 and concrete[13] not in ("", "0", "False")
        return {
            "op_shape": tuple(dims[2]),
            "dtype_in": types[2],
            "dtype_out": types[5],
            "dtype_scale": types[6],
            "scale_shape": tuple(dims[6]),
            "num_channels": dims[7][0],
            "group_size": group_size,
            "emit_bf16": bf16_out,
        }

    def flops(self):
        return (
            self.num_elems
            + RMSNorm.flops_func(self.num_elems, self.num_channels, True)
            + 2 * self.num_elems
        )

    def bytes(self):
        bytes_read = 2 * self.num_elems * self.bpe_in + self.num_channels * self.bpe_in
        bytes_write = (
            self.num_elems * self.bpe_in
            + self.num_elems * self.bpe_out
            + prod(self.param_details["scale_shape"]) * self.bpe_scale
        )
        if self.param_details["emit_bf16"]:
            bytes_write += self.num_elems * self.bpe_in
        return bytes_read + bytes_write

    def get_compute_precision(self):
        return torch_dtype_map(self.param_details["dtype_in"])


class custom_ar_all_reduce(CustomCollective):
    """
    Performance model for _C_custom_ar::all_reduce.

    Pure all-reduce (no fused norm). Communication-bound — no meaningful compute FLOPs.
    Signature: all_reduce(fa, inp, out, reg_buffer, reg_buffer_sz_bytes)
        fa               — int handle (Scalar)
        inp              — shape [M, N], dtype BFloat16
        out              — shape [M, N], dtype BFloat16 (allreduced result)
        reg_buffer       — int pointer (Scalar)
        reg_buffer_sz    — int (Scalar)

    Expected Input Dims from trace:
        [fa_scalar, inp_shape, out_shape, reg_buffer_scalar, reg_buffer_sz_scalar]
        e.g. [(), (4, 7168), (4, 7168), (), ()]

    FLOPs: None — purely inter-GPU communication, no on-chip compute.
    Bytes: memory traffic per GPU (read inp + write out).
    """

    def __init__(self, event, arch=None):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)
        self.num_elems = prod(self.param_details["op_shape"])
        self.bpe_in = name2bpe(self.param_details["dtype_in"])

    @staticmethod
    def get_param_details(event):
        op_shape = tuple(event["args"]["Input Dims"][1])  # inp: [M, N]
        dtype_in = event["args"]["Input type"][1]  # BFloat16
        stride_input = tuple(event["args"]["Input Strides"][1])
        return {
            "op_shape": op_shape,
            "dtype_in": dtype_in,
            "stride_input": stride_input,
        }

    def flops(self):
        # Pure collective — no meaningful on-chip compute FLOPs
        return 0

    def bytes(self):
        # memory traffic per GPU: read inp + write out
        return 2 * self.num_elems * self.bpe_in


class vllm_all_reduce(custom_ar_all_reduce):
    """HBM bytes of the local BF16 shard read and the reduced shard write; peer and IPC traffic are omitted."""

    def __init__(self, event, arch=None, python_path=None):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)
        shape = self.param_details["op_shape"]
        self.num_elems = prod(shape) if shape else 0
        self.bpe_in = name2bpe(self.param_details["dtype_in"]) if shape else None

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"].get("Input type") or []
        shape = tuple(dims[0]) if dims and dims[0] else ()
        return {
            "op_shape": shape,
            "dtype_in": types[0] if types else "",
            "stride_input": (),
        }

    def bytes(self):
        if not self.num_elems or self.bpe_in is None:
            return None
        if not dense_counted_tensor(self.event, (0,)):
            return None
        return 2 * self.num_elems * self.bpe_in


class sglang_outplace_all_reduce(vllm_all_reduce):
    """
    Performance model for sglang::outplace_all_reduce.

    Reference implementation:
        python/sglang/srt/distributed/parallel_state.py  # outplace_all_reduce -> GroupCoordinator._all_reduce_out_place

    Out-of-place sum of this rank's tensor over the TP group into a new tensor
    of the same shape and dtype. No on-chip compute is counted; bytes are the
    local read of the input and write of the result.

    Signature:
        def outplace_all_reduce(
            tensor: torch.Tensor,             # [0] input, bf16/fp16/fp32 [..., N], this rank's partial sum
            group_name: str,                  # [1] scalar, process group name
            outplace_all_reduce_method: str,  # [2] scalar, "ca", "pcie_ipc", "qr", "pymscclpp", "torch_symm_mem", "pynccl" or "auto"
        ) -> torch.Tensor                     # new tensor, same shape and dtype as tensor

    Options:
        Shape variants: any tensor rank (e.g. (T, N) or (T, H, D)), counted as
            the product of its dims; a non-dense input returns no-perf.
            Method: the backend kernel (aiter custom all-reduce, including its
            Lamport one-shot / two-shot kernels, QuickReduce, mscclpp,
            symmetric memory, PCIe IPC or RCCL) is not recorded in Concrete
            Inputs, so one formula covers every method. It is a payload
            lower bound: the measured HBM traffic depends on the kernel the
            backend picks (see the bytes section).
        Allowed values: none beyond the backend's size caps.
        Dtypes: the reduced dtype of tensor; output dtype equals input dtype.

    Expected Input Dims from trace:
        [(T, N) or (T, H, D), (), ()]
        e.g. ((32, 2048), (), ()), ((32, 16, 128), (), ())

    Expected Input type from trace:
        ['c10::BFloat16', '', '']

    Annotation: not used.

    Roofline -- FLOPs:
        0. Leaves out: the (world_size - 1) * numel / world_size reduction adds
        per rank, as the other all-reduce models do.

    Roofline -- bytes moved (local HBM, per GPU):
        bytes_read   = numel * bpe   (input)
        bytes_write  = numel * bpe   (result)
        Total        = 2 * numel * bpe   (payload lower bound)
        The kernels move more local HBM traffic than the payload. Measured on
        8x MI325X (TP=8) against the formula, from the kernel source in
        aiter custom_all_reduce.cuh:
          - 2-stage kernel (prefill, fp32, mid-size): reads 2 * payload and
            writes payload * (1 + 1/8), about 1.6x the formula.
          - 2-stage write mode (large messages): three stages each read and
            write the payload, 3.0x the formula.
          - Lamport two-shot (bf16/fp16 decode): output write plus sentinel
            re-arm, incoming peer slots and polling, about 4.2 to 4.5x the
            formula.
        The extra input clone of the pymscclpp method is not counted.

    Notes:
        flops/bytes and get_param_details inherited from vllm_all_reduce
        (reads Input Dims[0] / Input type[0]). Compute precision is the input
        dtype. The hardware 32-bit op counter is dominated by polling and
        integer ops, not by the reduction adds.

    Vendor roofline reference:
        none found.
    """

    def get_compute_precision(self):
        return torch_dtype_map(self.param_details["dtype_in"])


class sgl_kernel_all_reduce_reg(custom_ar_all_reduce):
    """
    Performance model for sgl_kernel::all_reduce_reg.

    Reference implementation:
        python/sglang/srt/distributed/device_communicators/custom_all_reduce_ops.py  # all_reduce_reg(fa, inp, out)

    SGLang's registered-buffer custom all-reduce. Pure inter-GPU communication;
    no on-chip compute FLOPs.

    Signature: all_reduce_reg(fa, inp, out) -> None
        fa   - int handle (Scalar in trace)
        inp  - shape [M, N], dtype BFloat16
        out  - shape [M, N], dtype BFloat16 (allreduced result)

    Expected Input Dims from trace:
        [(), (M, N), (M, N)]
        e.g. [(), (32, 7168), (32, 7168)]   # DSR1 hidden=7168, batch=32

    Expected Input type from trace:
        ['Scalar', 'c10::BFloat16', 'c10::BFloat16']

    flops/bytes inherited from custom_ar_all_reduce (FLOPs=0; memory bytes per GPU
    = 2 * num_elems * bpe_in for the local read+write; inter-GPU bandwidth is
    a separate concern from the on-chip roofline).
    """


class sgl_kernel_qr_all_reduce(custom_ar_all_reduce):
    """
    Performance model for sgl_kernel::qr_all_reduce.

    Reference implementation:
        python/sglang/srt/distributed/device_communicators/custom_all_reduce_ops.py  # qr_all_reduce(fa, inp, out, quant_level, cast_bf2half)
        python/sglang/srt/distributed/device_communicators/quick_all_reduce.py        # QuickAllReduce.quick_all_reduce

    SGLang's QuickReduce all-reduce variant. Launches `quickreduce::allreduce_prototype_twoshot<...>`
    or related kernels. Same per-GPU memory accounting as the registered
    all-reduce: read local input, write allreduced output.

    Signature: qr_all_reduce(fa, inp, out, quant_level, cast_bf2half) -> None
        fa             - int handle (Scalar)
        inp            - shape [M, N], dtype BFloat16
        out            - shape [M, N], dtype BFloat16 (allreduced result)
        quant_level    - int (Scalar; 0=bf16, 3=int4-quantized, ...)
        cast_bf2half   - bool (Scalar)

    Expected Input Dims from trace:
        [(), (M, N), (M, N), (), ()]
        e.g. [(), (1866, 7168), (1866, 7168), (), ()]   # DSR1 prefill, isl=1866

    Expected Input type from trace:
        ['Scalar', 'c10::BFloat16', 'c10::BFloat16', 'Scalar', 'Scalar']

    flops/bytes inherited from custom_ar_all_reduce (uses indices [1]/[2] for
    inp/out shape and dtype; trailing scalars are ignored). This deliberately
    counts only the BF16 memory traffic; intra-kernel int4 quant for higher
    `quant_level` reduces inter-GPU bytes but not the memory read/write step
    modeled here.
    """


class custom_ar_qr_all_reduce(custom_ar_all_reduce):
    """
    Performance model for _C_custom_ar::qr_all_reduce.

    Reference implementation:
        vllm/_custom_ops.py                                       # qr_all_reduce(fa, inp, out, quant_level, cast_bf2half)
        vllm/distributed/device_communicators/quick_all_reduce.py # QuickAllReduce.quick_all_reduce
        csrc/custom_all_reduce/quick_all_reduce.cu                # quickreduce::allreduce_prototype_*

    vLLM's QuickReduce all-reduce variant.  Same per-GPU memory accounting as a plain
    custom all-reduce: read local input, write the allreduced output.

    Signature: qr_all_reduce(fa, inp, out, quant_level, cast_bf2half) -> None
        fa             - int handle (Scalar)
        inp            - shape [M, N], dtype BFloat16
        out            - shape [M, N], dtype BFloat16 (allreduced result)
        quant_level    - int (Scalar; 0=bf16, 3=int4-quantized, ...)
        cast_bf2half   - bool (Scalar)

    Expected Input Dims from trace:
        [(), (M, N), (M, N), (), ()]
        e.g. [(), (1689, 7168), (1689, 7168), (), ()]   # DSR1 prefill

    Expected Input type from trace:
        ['Scalar', 'c10::BFloat16', 'c10::BFloat16', 'Scalar', 'Scalar']

    Concrete Inputs[3] = `quant_level` (e.g. '3' for int4 codec).
    Concrete Inputs[4] = `cast_bf2half` ('True'/'False').

    flops/bytes inherited from custom_ar_all_reduce (uses Input Dims[1] for
    `op_shape` and Input type[1] for dtype; trailing scalar args are ignored).
    The memory read+write is BF16 regardless of the inter-GPU codec; modeled as
    `2 * num_elems * bpe_in` bytes per GPU.
    """


class aiter_reduce_scatter(CustomCollective):
    """
    Performance model for aiter::reduce_scatter.

    Pure reduce-scatter collective — each GPU contributes a shard, result is scattered.
    Signature: reduce_scatter(_fa, inp, out, reg_buffer=None)
        _fa        — int handle (Scalar)
        inp        — shape [M, N], dtype BFloat16 (full local tensor before scatter)
        out        — shape [M // N_gpus, N], dtype BFloat16 (scattered shard)
        reg_buffer — optional int pointer (Scalar)

    Expected Input Dims from trace:
        [(), inp_shape, out_shape, ...]
        e.g. [(), (8, 7168), (4, 7168)]

    FLOPs: None — purely inter-GPU communication.
    Bytes: memory traffic per GPU (read inp + write out).
    """

    def __init__(self, event, arch=None):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)
        self.num_elems = prod(self.param_details["op_shape"])
        self.bpe_in = name2bpe(self.param_details["dtype_in"])

    @staticmethod
    def get_param_details(event):
        op_shape = tuple(event["args"]["Input Dims"][1])  # inp: [M, N]
        out_shape = tuple(event["args"]["Input Dims"][2])  # out: [M // N_gpus, N]
        dtype_in = event["args"]["Input type"][1]  # BFloat16
        stride_input = tuple(event["args"]["Input Strides"][1])
        return {
            "op_shape": op_shape,
            "out_shape": out_shape,
            "dtype_in": dtype_in,
            "stride_input": stride_input,
        }

    def flops(self):
        return 0

    def bytes(self):
        # read inp (full) + write out (scattered shard, smaller)
        num_elems_out = prod(self.param_details["out_shape"])
        return (self.num_elems + num_elems_out) * self.bpe_in


class aiter_all_gather_reg(CustomCollective):
    """
    Performance model for aiter::all_gather_reg.

    Pure all-gather collective — each GPU contributes a shard, all get the full tensor.
    Signature: all_gather_reg(_fa, inp, out)
        _fa — int handle (Scalar)
        inp — shape [M // N_gpus, N], dtype BFloat16 (local shard)
        out — shape [M, N],           dtype BFloat16 (gathered full tensor)

    Expected Input Dims from trace:
        [(), inp_shape, out_shape]
        e.g. [(), (4, 7168), (8, 7168)]

    FLOPs: None — purely inter-GPU communication.
    Bytes: memory traffic per GPU (read inp shard + write full out).
    """

    def __init__(self, event, arch=None):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)
        self.num_elems = prod(self.param_details["op_shape"])
        self.bpe_in = name2bpe(self.param_details["dtype_in"])

    @staticmethod
    def get_param_details(event):
        op_shape = tuple(event["args"]["Input Dims"][1])  # inp shard: [M // N_gpus, N]
        out_shape = tuple(event["args"]["Input Dims"][2])  # out: [M, N]
        dtype_in = event["args"]["Input type"][1]  # BFloat16
        stride_input = tuple(event["args"]["Input Strides"][1])
        return {
            "op_shape": op_shape,
            "out_shape": out_shape,
            "dtype_in": dtype_in,
            "stride_input": stride_input,
        }

    def flops(self):
        return 0

    def bytes(self):
        # read inp shard + write full gathered out
        num_elems_out = prod(self.param_details["out_shape"])
        return (self.num_elems + num_elems_out) * self.bpe_in


class sgl_kernel_reg_all_gather_into_tensor(CustomCollective):
    """
    Performance model for sglang::reg_all_gather_into_tensor.

    Reference implementation:
        python/sglang/srt/distributed/device_communicators/custom_all_reduce.py     # CustomAllreduce.all_gather (registered buffer path)
        sgl-kernel/csrc/allreduce/custom_all_reduce.cu                              # all_gather_reg kernel

    SGLang's registered-buffer all-gather: each rank contributes a shard
    `[M / W, N]`, the output is the gathered `[M, N]` tensor. Pure inter-GPU
    communication; no FLOPs.

    Signature: reg_all_gather_into_tensor(out, inp, fa) -> None
        out - shape [M, N],          dtype BFloat16 (gathered)
        inp - shape [M / W, N],      dtype BFloat16 (this rank's shard)
        fa  - int handle (Scalar)

    Expected Input Dims from trace:
        [out_shape, inp_shape, ()]
        e.g. [(256, 16160), (32, 16160), ()]   # W=8, M=32 -> gathered M=256

    Expected Input type from trace:
        ['c10::BFloat16', 'c10::BFloat16', 'Scalar']

    Roofline -- FLOPs:
        0 (pure communication).

    Roofline -- bytes moved:
        bytes_read_inp  = num_elems_inp_shard * bpe_in
        bytes_write_out = num_elems_out_full  * bpe_in
        Total           = bytes_read_inp + bytes_write_out

    Notes:
        get_param_details reads Input Dims[0] for `out_shape` and Input Dims[1]
        for the per-rank `op_shape` (shard). dtype is taken from Input type[0].
    """

    def __init__(self, event, arch=None):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)
        self.num_elems = prod(self.param_details["op_shape"])
        self.num_elems_out = prod(self.param_details["out_shape"])
        self.bpe_in = name2bpe(self.param_details["dtype_in"])

    @staticmethod
    def get_param_details(event):
        out_shape = tuple(event["args"]["Input Dims"][0])
        op_shape = tuple(event["args"]["Input Dims"][1])
        dtype_in = event["args"]["Input type"][0]
        return {
            "out_shape": out_shape,
            "op_shape": op_shape,
            "dtype_in": dtype_in,
        }

    def flops(self):
        return 0

    def bytes(self):
        return (self.num_elems + self.num_elems_out) * self.bpe_in


class record_param_comms_all_reduce(custom_ar_all_reduce):
    """
    Performance model for record_param_comms (torch.distributed collective wrapper).

    PyTorch records one such event for every c10d collective, with its metadata in
    named args: "Collective name", "dtype", "In msg nelems". Only "allreduce" is
    modeled; other collectives raise NotImplementedError.

    Expected args from trace (allreduce):
        {"Collective name": "allreduce", "dtype": "BFloat16",
         "In msg nelems": 5242880, ...}

    flops/bytes inherited from custom_ar_all_reduce (FLOPs=0; bytes per GPU =
    2 * num_elems * bpe_in for the local read+write).
    """

    @staticmethod
    def get_param_details(event):
        args = event["args"]
        return {
            "collective": args.get("Collective name"),
            "op_shape": (args.get("In msg nelems"),),
            "dtype_in": args.get("dtype"),
            "stride_input": (),
        }

    def _check_all_reduce(self):
        if self.param_details["collective"] != "allreduce":
            raise NotImplementedError(
                f"{self.param_details['collective']} is not modeled"
            )

    def flops(self):
        self._check_all_reduce()
        return super().flops()

    def bytes(self):
        self._check_all_reduce()
        return super().bytes()
