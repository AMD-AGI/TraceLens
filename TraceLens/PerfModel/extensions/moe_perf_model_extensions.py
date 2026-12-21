###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Performance models for pseudo-op extensions.
"""

from math import prod

from TraceLens.ModelUtils.config_resolve import NO_TRACE_CONSTANTS, TraceConstants
from TraceLens.PerfModel.perf_model import BinaryElementwise
from TraceLens.PerfModel.utils import (
    dense_counted_tensor,
    name2bpe,
    torch_dtype_map,
)
from TraceLens.TraceUtils.utils.annotation_utils import (
    add_logical_batch_size,
)


def _weight_bpe_on_unpacked_k(dtype):
    """Bytes per logical weight element when K has been unpacked.

    ``name2bpe`` counts one traced ``Float4_e2m1fn_x2`` element: one byte,
    two values. These models multiply by the unpacked K, so the logical
    width is half of that.
    """
    bpe = name2bpe(dtype)
    if bpe is None:
        return None
    key = str(dtype).strip().lower().split("::")[-1]
    if key == "float4_e2m1fn_x2":
        return bpe / 2
    return bpe


def _wider_compute_precision(input_dtype, weight_dtype):
    """
    Compute precision of a GEMM whose activations and weights differ in width.

    A narrow-weight kernel such as Triton's bf16 x mxfp4 matmul_ogs upcasts the
    weights and multiplies at the activation width, so its roof is the wider
    dtype's matrix peak, not the weight dtype's. Falls back to the weight
    dtype when the wider spelling has no simulation equivalent.
    """
    known = [d for d in (input_dtype, weight_dtype) if name2bpe(d) is not None]
    wider = torch_dtype_map(max(known, key=name2bpe)) if known else None
    return wider or torch_dtype_map(weight_dtype)


# ==============================================================================
# MoE Performance Models
# ==============================================================================


class FusedMoE:
    """
    Base class for Fused MoE operations.

    Fused MoE operations combine the entire MoE computation (up/gate projection,
    activation, and down projection) into a single kernel launch.
    """

    category = "MoE_fused"
    bwd_category = None

    def __init__(self, event, arch=None):
        self.event = event
        self.arch = arch

    @staticmethod
    def flops_func(num_tokens, hidden_dim, inter_dim, topk, gated):
        """
        Calculate FLOPs for MoE forward pass.

        Args:
            num_tokens (int): Number of input tokens (M)
            hidden_dim (int): Hidden dimension size (K)
            inter_dim (int): Intermediate dimension size (N)
            topk (int): Number of experts per token
            gated (bool): Whether gated activation is used (e.g., SwiGLU)

        Returns:
            int: Total FLOPs for the MoE operation
        """
        M = num_tokens
        K = hidden_dim
        N = inter_dim

        # FC1: M×K @ K×N for each of topk experts (×2 if gated)
        fc1_flops = 2 * M * K * N * topk * (2 if gated else 1)

        # Activation FLOPs (ignored, activation-dependent?)
        activation_flops = 0

        # FC2: M×N @ N×K for each of topk experts
        fc2_flops = 2 * M * K * N * topk

        # Aggregation: weighted sum of expert outputs
        # For each output element: multiply by weight (topk ops) + sum (topk-1 ops)
        aggregation_flops = M * K * (2 * topk - 1)

        total_flops = fc1_flops + activation_flops + fc2_flops + aggregation_flops

        return total_flops

    @staticmethod
    def bytes_func(
        num_tokens,
        hidden_dim,
        inter_dim,
        num_experts,
        topk,
        gated,
        input_bpe,
        weight_bpe,
        output_bpe,
    ):
        """
        Calculate bytes moved for fused MoE forward pass.

        For fused MoE, only count:
        - Input: M×K
        - FC1 weights: E_active × N×K (×2 if gated)
        - FC2 weights: E_active × N×K
        - Output: M×K

        Ignores intermediate activations and scales (fused operation).

        Args:
            num_tokens (int): Number of input tokens (M)
            hidden_dim (int): Hidden dimension size (K)
            inter_dim (int): Intermediate dimension size (N)
            num_experts (int): Total number of experts (E)
            topk (int): Number of experts per token
            gated (bool): Whether gated activation is used
            input_bpe (int): Bytes per element for input
            weight_bpe (int): Bytes per element for weights
            output_bpe (int): Bytes per element for output

        Returns:
            int: Total bytes moved
        """
        if None in {input_bpe, weight_bpe, output_bpe}:
            return None

        M = num_tokens
        K = hidden_dim
        N = inter_dim

        # Uniform routing estimate of unique active experts across M tokens
        E_active = num_experts * (1 - ((num_experts - topk) / num_experts) ** M)

        input_bytes = M * K * input_bpe
        fc1_weight_bytes = E_active * N * K * weight_bpe * (2 if gated else 1)
        fc2_weight_bytes = E_active * N * K * weight_bpe
        output_bytes = M * K * output_bpe

        total_bytes = input_bytes + fc1_weight_bytes + fc2_weight_bytes + output_bytes

        return total_bytes


class moe_aiter_fused_1stage(FusedMoE):
    """
    Performance model for only AITER-based fused MoE operation. Handles AITER fused_moe_1stage launches.

    TO DO: Expand support for other AITER MoE kernels.
    """

    def __init__(self, event, arch=None):
        super().__init__(event, arch)
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        """
        Extract MoE dimensions and data types from event args.

        Expected Input Dims format (from vllm::rocm_aiter_fused_moe):
        [[tokens, hidden_dim], [experts, inter_dim×(gated+1), hidden_dim],
         [experts, hidden_dim, inter_dim], [tokens, topk], ...]

        Expected Input type format:
        [dtype_input, dtype_w1, dtype_w2, dtype_topk_weights, ...]
        """

        args = event.get("args", {})

        kernel_input_shape = args["Input Dims"]
        input_shape = kernel_input_shape[0]
        w1_shape = kernel_input_shape[1]
        w2_shape = kernel_input_shape[2]
        topk_weights_shape = kernel_input_shape[3]

        num_tokens = input_shape[0]
        ## Based on the w1 and w2 shapes, calculate the hidden_dim and inter_dim
        ## This logic is based on aiter_fused_moe https://github.com/ROCm/aiter/blob/c4a3ff2a044ef0f433d235986afd7979b7b7d147/aiter/fused_moe.py#L119
        ## # Account for INT4 weight compression: scale inter_dim by the packing ratio
        ## to get the true logical intermediate dimension from stored shape
        E, _, hidden_dim = w1_shape
        E, hidden_dim, inter_dim = w2_shape

        int4_war = hidden_dim // w1_shape[-1]
        inter_dim *= int4_war
        num_experts = w1_shape[0]
        topk = topk_weights_shape[1]

        # Check if MoE is using gated activation (SwiGLU)
        gated = w1_shape[1] == 2 * inter_dim

        input_dtype = args["Input type"][0]
        weight_dtype = args["Input type"][1]

        return {
            "num_tokens": num_tokens,
            "hidden_dim": hidden_dim,
            "inter_dim": inter_dim,
            "num_experts": num_experts,
            "topk": topk,
            "gated": gated,
            "input_dtype": input_dtype,
            "weight_dtype": weight_dtype,
        }

    def flops(self):
        """Calculate FLOPs using the static flops_func."""

        return self.flops_func(
            self.param_details["num_tokens"],
            self.param_details["hidden_dim"],
            self.param_details["inter_dim"],
            self.param_details["topk"],
            self.param_details["gated"],
        )

    def bytes(self):
        """Calculate bytes moved using the static bytes_func."""

        input_bpe = name2bpe(self.param_details["input_dtype"])
        if input_bpe is None:
            input_bpe = 2
        weight_bpe = _weight_bpe_on_unpacked_k(self.param_details["weight_dtype"])
        if weight_bpe is None:
            weight_bpe = 1
        output_bpe = input_bpe

        return self.bytes_func(
            self.param_details["num_tokens"],
            self.param_details["hidden_dim"],
            self.param_details["inter_dim"],
            self.param_details["num_experts"],
            self.param_details["topk"],
            self.param_details["gated"],
            input_bpe,
            weight_bpe,
            output_bpe,
        )

    def flops_bwd(self):
        """Backward pass FLOPs (not implemented for inference-only MoE)."""
        raise NotImplementedError("Backward pass for fused MoE is not defined.")

    def bytes_bwd(self):
        """Backward pass bytes (not implemented for inference-only MoE)."""
        raise NotImplementedError("Backward pass for fused MoE is not defined.")

    def get_compute_precision(self):
        """Return the compute precision for this operation."""
        dtype = self.param_details.get("input_dtype")
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        """Return the MAF type for this operation (matrix for MoE)."""
        return "matrix"


class moe_aiter_fused_blockscale(FusedMoE):
    """
    Performance model for AITER FP8 block-scale fused MoE (aiter::fmoe_fp8_blockscale_g1u1).

    Used by SGLang and other frameworks that call AITER's fused MoE directly (without a vLLM wrapper).
    """

    def __init__(self, event, arch=None):
        super().__init__(event, arch)
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        """
        Extract MoE dimensions and data types from event args.

        Expected Input Dims format (from aiter::fmoe_fp8_blockscale_g1u1):
        [[M, K], [M, K], [E, N*(gated+1), K], [E, K, N], ...]
          [0] out    (BF16 output buffer)
          [1] input  (FP8 quantized input)
          [2] gate   (FP8 W1 weights)
          [3] down   (FP8 W2 weights)

        Expected Input type format:
        [dtype_out, dtype_input, dtype_w1, dtype_w2, ...]

        Expected Concrete Inputs format:
        [..., topk, ..., fc_scale_blkn, fc_scale_blkk, ...]
          [8]  topk (scalar)
          [13] fc_scale_blkn (scalar)
          [14] fc_scale_blkk (scalar)
        """
        args = event.get("args", {})

        kernel_input_shape = args["Input Dims"]
        out_shape = kernel_input_shape[0]  # [M, K] output buffer
        w1_shape = kernel_input_shape[2]  # [E, N*(gated+1), K] gate/W1
        w2_shape = kernel_input_shape[3]  # [E, K, N] down/W2

        num_tokens = out_shape[0]
        ## Based on the w1 and w2 shapes, calculate the hidden_dim and inter_dim
        ## This logic is based on aiter_fused_moe https://github.com/ROCm/aiter/blob/c4a3ff2a044ef0f433d235986afd7979b7b7d147/aiter/fused_moe.py#L119
        ## # Account for INT4 weight compression: scale inter_dim by the packing ratio
        ## to get the true logical intermediate dimension from stored shape
        E, _, hidden_dim = w1_shape
        E, hidden_dim, inter_dim = w2_shape

        int4_war = hidden_dim // w1_shape[-1]
        inter_dim *= int4_war
        num_experts = w1_shape[0]
        gated = w1_shape[1] == 2 * inter_dim

        concrete = args.get("Concrete Inputs", [])
        if len(concrete) <= 8 or not concrete[8]:
            raise ValueError(
                f"Cannot extract topk: Concrete Inputs[8] missing or empty "
                f"(got {len(concrete)} entries)"
            )
        topk = int(concrete[8])

        input_types = args.get("Input type", [])
        output_dtype = input_types[0]
        input_dtype = input_types[1]
        weight_dtype = input_types[2]

        return {
            "num_tokens": num_tokens,
            "hidden_dim": hidden_dim,
            "inter_dim": inter_dim,
            "num_experts": num_experts,
            "topk": topk,
            "gated": gated,
            "input_dtype": input_dtype,
            "weight_dtype": weight_dtype,
            "output_dtype": output_dtype,
        }

    def flops(self):
        return self.flops_func(
            self.param_details["num_tokens"],
            self.param_details["hidden_dim"],
            self.param_details["inter_dim"],
            self.param_details["topk"],
            self.param_details["gated"],
        )

    def bytes(self):
        input_bpe = name2bpe(self.param_details["input_dtype"])
        if input_bpe is None:
            input_bpe = 1
        weight_bpe = _weight_bpe_on_unpacked_k(self.param_details["weight_dtype"])
        if weight_bpe is None:
            weight_bpe = 1
        output_bpe = name2bpe(self.param_details["output_dtype"])
        if output_bpe is None:
            output_bpe = 2

        return self.bytes_func(
            self.param_details["num_tokens"],
            self.param_details["hidden_dim"],
            self.param_details["inter_dim"],
            self.param_details["num_experts"],
            self.param_details["topk"],
            self.param_details["gated"],
            input_bpe,
            weight_bpe,
            output_bpe,
        )

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for fused MoE is not defined.")

    def bytes_bwd(self):
        raise NotImplementedError("Backward pass for fused MoE is not defined.")

    def get_compute_precision(self):
        dtype = self.param_details.get("input_dtype")
        if not dtype:
            return None
        return "fp8" if dtype == "fp8" or dtype == "bf16" else torch_dtype_map(dtype)

    def get_maf_type(self):
        return "matrix"


class UnfusedMoE_Up:
    """
    Base class for Unfused MoE up projection operations.

    Handles the first stage of unfused MoE which performs:
    - Up projection: [tokens, hidden_dim] → [tokens, inter_dim]
    - Optionally gated (e.g., SwiGLU): both up and gate projections
    """

    category = "MoE_unfused"
    bwd_category = None

    @staticmethod
    def flops_func(num_tokens, hidden_dim, inter_dim, topk, gated):
        """
        Calculate FLOPs for unfused MoE up projection.

        Args:
            num_tokens (int): Number of input tokens (M)
            hidden_dim (int): Hidden dimension size (K)
            inter_dim (int): Intermediate dimension size (N)
            topk (int): Number of experts per token
            gated (bool): Whether gated activation is used (e.g., SwiGLU)

        Returns:
            int: Total FLOPs for up projection stage
        """

        M = num_tokens
        K = hidden_dim
        N = inter_dim

        # Up projection: M×K @ K×N for each of topk experts. If gated (e.g., SwiGLU), multiply by 2 for up+gate projections
        gating_factor = 2 if gated else 1
        up_flops = 2 * M * K * N * topk * gating_factor

        return up_flops

    @staticmethod
    def bytes_func(
        num_tokens,
        hidden_dim,
        inter_dim,
        num_experts,
        topk,
        gated,
        input_bpe,
        weight_bpe,
        output_bpe,
    ):
        """
        Calculate bytes moved for unfused MoE up projection.

        For unfused up projection:
        - Read: M×K (input) + E_active×gating_factor×K×N (weights)
        - Write: M×N (intermediate output)

        Args:
            num_tokens (int): Number of input tokens (M)
            hidden_dim (int): Hidden dimension size (K)
            inter_dim (int): Intermediate dimension size (N)
            num_experts (int): Total number of experts (E)
            topk (int): Number of experts per token
            gated (bool): Whether gated activation is used
            input_bpe (int): Bytes per element for input
            weight_bpe (int): Bytes per element for weights
            output_bpe (int): Bytes per element for output

        Returns:
            int: Total bytes moved
        """

        if None in {input_bpe, weight_bpe, output_bpe}:
            return None

        M = num_tokens
        K = hidden_dim
        N = inter_dim
        # Uniform routing estimate of unique active experts across M tokens
        E_active = num_experts * (1 - ((num_experts - topk) / num_experts) ** M)

        gating_factor = 2 if gated else 1
        input_bytes = M * K * input_bpe
        weight_bytes = E_active * gating_factor * K * N * weight_bpe
        output_bytes = M * N * topk * output_bpe
        total_bytes = input_bytes + weight_bytes + output_bytes

        return total_bytes


class MoEStage1(UnfusedMoE_Up):
    """
    Base perf model for a MoE stage-1 kernel: one grouped GEMM computing the
    gate(+up) projection over the top-k routed experts, with the activation
    (e.g. SwiGLU) fused into its epilogue.

    FLOPs and bytes come from ``UnfusedMoE_Up.flops_func`` / ``bytes_func``.
    Subclasses only parse their event's arg layout in ``get_param_details``,
    returning:

        num_tokens, hidden_dim, inter_dim, num_experts, topk, gated
        input_bpe, weight_bpe, output_bpe  bytes per element of each operand
        compute_dtype                      dtype of the roofline peak (or None)
        scale_block, scale_bpe             optional MX block scales: one scale
                                           per ``scale_block`` values of the
                                           activations and active weights

    or ``{"_no_perf": True}`` when the event has no usable shapes.
    """

    def __init__(self, event, arch=None):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        raise NotImplementedError("MoEStage1 subclasses parse their own arg layout.")

    def flops(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        return self.flops_func(
            p["num_tokens"], p["hidden_dim"], p["inter_dim"], p["topk"], p["gated"]
        )

    def bytes(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        total = self.bytes_func(
            p["num_tokens"],
            p["hidden_dim"],
            p["inter_dim"],
            p["num_experts"],
            p["topk"],
            p["gated"],
            p["input_bpe"],
            p["weight_bpe"],
            p["output_bpe"],
        )
        if total is None or not p.get("scale_block"):
            return total
        # MX block scales on the activations and the active experts' weights.
        M, K, N = p["num_tokens"], p["hidden_dim"], p["inter_dim"]
        E, topk = p["num_experts"], p["topk"]
        e_active = E * (1 - ((E - topk) / E) ** M)
        gating_factor = 2 if p["gated"] else 1
        scale_elems = (M * K + e_active * gating_factor * K * N) / p["scale_block"]
        return total + scale_elems * p.get("scale_bpe", 1)

    def get_compute_precision(self):
        dtype = self.param_details.get("compute_dtype")
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        return "matrix"

    def flops_bwd(self):
        raise NotImplementedError(
            f"Backward pass for {type(self).__name__} is not defined."
        )

    def bytes_bwd(self):
        raise NotImplementedError(
            f"Backward pass for {type(self).__name__} is not defined."
        )


class UnfusedMoE_Down:
    """
    Base class for Unfused MoE down projection operations.

    Handles the second stage of unfused MoE which performs:
    - Down projection: [tokens, inter_dim] → [tokens, hidden_dim]

    This base class only provides static calculation functions.
    Child classes implement get_param_details() to extract parameters from events.
    """

    category = "MoE_unfused"
    bwd_category = None

    @staticmethod
    def flops_func(num_tokens, hidden_dim, inter_dim, topk):
        """
        Calculate FLOPs for unfused MoE down projection.

        Args:
            num_tokens (int): Number of input tokens (M)
            hidden_dim (int): Hidden dimension size (K)
            inter_dim (int): Intermediate dimension size (N)
            topk (int): Number of experts per token

        Returns:
            int: Total FLOPs for down projection stage
        """
        M = num_tokens
        K = hidden_dim
        N = inter_dim

        # Down projection: M×N @ N×K for each of topk experts
        down_flops = 2 * M * N * K * topk

        return down_flops

    @staticmethod
    def bytes_func(
        num_tokens,
        hidden_dim,
        inter_dim,
        num_experts,
        topk,
        input_bpe,
        weight_bpe,
        output_bpe,
    ):
        """
        Calculate bytes moved for unfused MoE down projection.

        For unfused down projection:
        - Read: M×N (intermediate input) + E_active×N×K (weights)
        - Write: M×K (output)

        Args:
            num_tokens (int): Number of input tokens (M)
            hidden_dim (int): Hidden dimension size (K)
            inter_dim (int): Intermediate dimension size (N)
            num_experts (int): Total number of experts (E)
            topk (int): Number of experts per token
            input_bpe (int): Bytes per element for input
            weight_bpe (int): Bytes per element for weights
            output_bpe (int): Bytes per element for output

        Returns:
            int: Total bytes moved
        """
        if None in {input_bpe, weight_bpe, output_bpe}:
            return None

        M = num_tokens
        K = hidden_dim
        N = inter_dim
        # Uniform routing estimate of unique active experts across M tokens
        E_active = num_experts * (1 - ((num_experts - topk) / num_experts) ** M)

        input_bytes = M * N * topk * input_bpe
        weight_bytes = E_active * N * K * weight_bpe
        output_bytes = M * K * output_bpe

        total_bytes = input_bytes + weight_bytes + output_bytes

        return total_bytes


class moe_triton_unfused_up(UnfusedMoE_Up):
    """
    Performance model for Triton-based unfused MoE up projection stage (Applicable to GPTOSS)

    Handles the first stage of unfused MoE which performs:
    - Up projection: [tokens, hidden_dim] → [tokens, inter_dim]
    - Optionally gated (e.g., SwiGLU): both up and gate projections

    LIMITATION: Perf. model assumes that the inter_dim is equal to the hidden_dim. (Not available in Trace)
    """

    def __init__(self, event, arch=None):
        self.event = event
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        """
        Extract MoE up projection parameters from event args.

        Expected args structure (from moe_unfused_pseudo_ops.py):
        - Input Dims: [[tokens, hidden_dim], [tokens, num_experts], ...]
        - MoE GEMM type: 'up'
        - MoE GEMM gated: True/False
        - MoE topk: Number of active experts per token

        Raises:
            KeyError: If required args keys are missing
            ValueError: If extracted values are invalid
        """
        args = event.get("args", {})

        # Extract Input Dims
        input_dims = args["Input Dims"]
        if len(input_dims) < 2:
            raise ValueError(
                f"Expected at least 2 Input Dims for unfused MoE, got {len(input_dims)}"
            )

        input_shape = input_dims[0]  # [tokens, hidden_dim]
        router_shape = input_dims[1]  # [tokens, num_experts]

        num_tokens = input_shape[0]
        hidden_dim = input_shape[1]
        num_experts = router_shape[1]

        # Extract topk (REQUIRED)
        if "MoE topk" not in args:
            raise KeyError(f"'MoE topk' not found in event args")
        topk = args["MoE topk"]

        # Extract gated flag (REQUIRED)
        if "MoE GEMM gated" not in args:
            raise KeyError(f"'MoE GEMM gated' not found in event args")
        gated = args["MoE GEMM gated"]

        # LIMITATION: inter_dim is not present in the trace (GPTOSS default used)
        inter_dim = hidden_dim

        # Detect weight dtype from kernel name (may be quantized)
        weight_dtype_actual = None
        if "kernel_details" in event and event["kernel_details"]:
            kernel_name = event["kernel_details"][0].get("name", "")
            if "mxfp4" in kernel_name.lower() or "fp4" in kernel_name.lower():
                weight_dtype_actual = "FP4"
            elif "fp8" in kernel_name.lower() or "e4m3" in kernel_name.lower():
                weight_dtype_actual = "FP8"
        else:
            raise ValueError(f"Kernel details not found in event")

        # Extract data types
        input_types = args.get("Input type", [])
        if len(input_types) < 2:
            raise ValueError(f"Expected at least 2 Input types, got {len(input_types)}")

        input_dtype = input_types[0]

        return {
            "num_tokens": num_tokens,
            "hidden_dim": hidden_dim,
            "inter_dim": inter_dim,
            "num_experts": num_experts,
            "topk": topk,
            "gated": gated,
            "input_dtype": input_dtype,
            "weight_dtype": weight_dtype_actual,
        }

    def flops(self):
        """Calculate FLOPs for up projection."""
        return self.flops_func(
            self.param_details["num_tokens"],
            self.param_details["hidden_dim"],
            self.param_details["inter_dim"],
            self.param_details["topk"],
            self.param_details["gated"],
        )

    def bytes(self):
        """Calculate bytes moved for up projection."""
        input_dtype = self.param_details["input_dtype"]
        weight_dtype = self.param_details["weight_dtype"]

        input_bpe = name2bpe(input_dtype)
        weight_bpe = _weight_bpe_on_unpacked_k(weight_dtype)
        if input_bpe is None:
            raise ValueError(f"Unknown input dtype '{input_dtype}'")
        if weight_bpe is None:
            raise ValueError(f"Unknown weight dtype '{weight_dtype}'")
        output_bpe = input_bpe  # Output same dtype as input

        return self.bytes_func(
            self.param_details["num_tokens"],
            self.param_details["hidden_dim"],
            self.param_details["inter_dim"],
            self.param_details["num_experts"],
            self.param_details["topk"],
            self.param_details["gated"],
            input_bpe,
            weight_bpe,
            output_bpe,
        )

    def flops_bwd(self):
        """Backward pass FLOPs (not implemented for inference-only MoE)."""
        raise NotImplementedError("Backward pass for unfused MoE is not defined.")

    def bytes_bwd(self):
        """Backward pass bytes (not implemented for inference-only MoE)."""
        raise NotImplementedError("Backward pass for unfused MoE is not defined.")

    def get_compute_precision(self):
        """Return the compute precision for this operation."""
        dtype = self.param_details.get("weight_dtype")
        if not dtype:
            return None
        return _wider_compute_precision(self.param_details.get("input_dtype"), dtype)

    def get_maf_type(self):
        """Return the MAF type for this operation (matrix for MoE)."""
        return "matrix"


class moe_triton_unfused_down(UnfusedMoE_Down):
    """
    Performance model for Triton-based unfused MoE down projection stage (Applicable to GPTOSS)

    Handles the second stage of unfused MoE which performs:
    - Down projection: [tokens, inter_dim] → [tokens, hidden_dim]

    LIMITATION: Perf. model assumes that the inter_dim is equal to the hidden_dim. (Not available in Trace)
    """

    def __init__(self, event, arch=None):
        self.event = event
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        """
        Extract MoE down projection parameters from event args.

        Same structure as moe_2stage_up but gated is always False for down projection.
        """
        args = event.get("args", {})

        # Extract Input Dims
        input_dims = args["Input Dims"]
        if len(input_dims) < 2:
            raise ValueError(
                f"Expected at least 2 Input Dims for unfused MoE, got {len(input_dims)}"
            )

        input_shape = input_dims[0]  # [tokens, hidden_dim]
        router_shape = input_dims[1]  # [tokens, num_experts]

        num_tokens = input_shape[0]
        hidden_dim = input_shape[1]
        num_experts = router_shape[1]

        # Extract topk (REQUIRED)
        if "MoE topk" not in args:
            raise KeyError(f"'MoE topk' not found in event args")
        topk = args["MoE topk"]

        # Extract gated flag (REQUIRED) - typically False for down projection
        if "MoE GEMM gated" not in args:
            raise KeyError(f"'MoE GEMM gated' not found in event args")
        gated = args["MoE GEMM gated"]

        # LIMITATION: inter_dim is not present in the trace (GPTOSS default used)
        inter_dim = hidden_dim

        # Detect weight dtype from kernel name
        weight_dtype_actual = None
        if "kernel_details" in event and event["kernel_details"]:
            kernel_name = event["kernel_details"][0].get("name", "")
            if "mxfp4" in kernel_name.lower() or "fp4" in kernel_name.lower():
                weight_dtype_actual = "FP4"
            elif "fp8" in kernel_name.lower() or "e4m3" in kernel_name.lower():
                weight_dtype_actual = "FP8"
        else:
            raise ValueError(f"Kernel details not found in event")

        # Extract data types
        input_types = args.get("Input type", [])
        if len(input_types) < 2:
            raise ValueError(f"Expected at least 2 Input types, got {len(input_types)}")

        input_dtype = input_types[0]

        return {
            "num_tokens": num_tokens,
            "hidden_dim": hidden_dim,
            "inter_dim": inter_dim,
            "num_experts": num_experts,
            "topk": topk,
            "gated": gated,
            "input_dtype": input_dtype,
            "weight_dtype": weight_dtype_actual,
        }

    def flops(self):
        """Calculate FLOPs for down projection."""
        return self.flops_func(
            self.param_details["num_tokens"],
            self.param_details["hidden_dim"],
            self.param_details["inter_dim"],
            self.param_details["topk"],
        )

    def bytes(self):
        """Calculate bytes moved for down projection."""
        input_dtype = self.param_details["input_dtype"]
        weight_dtype = self.param_details["weight_dtype"]

        input_bpe = name2bpe(input_dtype)
        weight_bpe = _weight_bpe_on_unpacked_k(weight_dtype)
        if input_bpe is None:
            raise ValueError(f"Unknown input dtype '{input_dtype}'")
        if weight_bpe is None:
            raise ValueError(f"Unknown weight dtype '{weight_dtype}'")
        output_bpe = input_bpe  # Output same dtype as input

        return self.bytes_func(
            self.param_details["num_tokens"],
            self.param_details["hidden_dim"],
            self.param_details["inter_dim"],
            self.param_details["num_experts"],
            self.param_details["topk"],
            input_bpe,
            weight_bpe,
            output_bpe,
        )

    def flops_bwd(self):
        """Backward pass FLOPs (not implemented for inference-only MoE)."""
        raise NotImplementedError("Backward pass for unfused MoE is not defined.")

    def bytes_bwd(self):
        """Backward pass bytes (not implemented for inference-only MoE)."""
        raise NotImplementedError("Backward pass for unfused MoE is not defined.")

    def get_compute_precision(self):
        """Return the compute precision for this operation."""
        dtype = self.param_details.get("weight_dtype")
        if not dtype:
            return None
        return _wider_compute_precision(self.param_details.get("input_dtype"), dtype)

    def get_maf_type(self):
        """Return the MAF type for this operation (matrix for MoE)."""
        return "matrix"


class moe_aiter_unfused_up(UnfusedMoE_Up):
    """
    Performance model for AITER-based unfused MoE up projection.
    Handles aiter::moe_cktile2stages_gemm1_ck launches (CK-tile 2-stage GEMM1).
    """

    def __init__(self, event, arch=None):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        """
        Extract MoE dimensions and data types from event args.

        Expected Input Dims format (from aiter::moe_cktile2stages_gemm1_ck):
        [[tokens, hidden_dim], [experts, inter_dim×(gated+1), hidden_dim_packed],
         [tokens, topk, inter_dim], [sorted_ids], [sorted_expert_ids], [max_token_ids], ...]

        Expected Input type format:
        [dtype_XQ, dtype_WQ, dtype_Y, ...]
        """

        args = event.get("args", {})

        kernel_input_shape = args["Input Dims"]
        input_shape = kernel_input_shape[0]
        w1_shape = kernel_input_shape[1]
        w2_shape = kernel_input_shape[2]
        num_tokens, hidden_dim = input_shape

        num_experts, _, _ = w1_shape
        _, topk, inter_dim = w2_shape

        # Check if MoE is using gated activation (SwiGLU)
        gated = w1_shape[1] == 2 * inter_dim

        input_dtype = args["Input type"][0]
        weight_dtype = args["Input type"][1]
        output_dtype = args["Input type"][2]
        return {
            "num_tokens": num_tokens,
            "hidden_dim": hidden_dim,
            "inter_dim": inter_dim,
            "num_experts": num_experts,
            "topk": topk,
            "gated": gated,
            "input_dtype": input_dtype,
            "weight_dtype": weight_dtype,
            "output_dtype": output_dtype,
        }

    def flops(self):
        """Calculate FLOPs using the static flops_func."""

        return self.flops_func(
            self.param_details["num_tokens"],
            self.param_details["hidden_dim"],
            self.param_details["inter_dim"],
            self.param_details["topk"],
            self.param_details["gated"],
        )

    def bytes(self):
        """Calculate bytes moved using the static bytes_func."""

        input_bpe = name2bpe(self.param_details["input_dtype"])
        if input_bpe is None:
            input_bpe = 2
        weight_bpe = _weight_bpe_on_unpacked_k(self.param_details["weight_dtype"])
        if weight_bpe is None:
            weight_bpe = 1
        output_bpe = name2bpe(self.param_details["output_dtype"])
        if output_bpe is None:
            output_bpe = 2

        return self.bytes_func(
            self.param_details["num_tokens"],
            self.param_details["hidden_dim"],
            self.param_details["inter_dim"],
            self.param_details["num_experts"],
            self.param_details["topk"],
            self.param_details["gated"],
            input_bpe,
            weight_bpe,
            output_bpe,
        )

    def flops_bwd(self):
        """Backward pass FLOPs (not implemented for inference-only MoE)."""
        raise NotImplementedError("Backward pass for fused MoE is not defined.")

    def bytes_bwd(self):
        """Backward pass bytes (not implemented for inference-only MoE)."""
        raise NotImplementedError("Backward pass for fused MoE is not defined.")

    def get_compute_precision(self):
        """Return the compute precision for this operation."""
        dtype = self.param_details.get("input_dtype")
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        """Return the MAF type for this operation (matrix for MoE)."""
        return "matrix"


class moe_aiter_unfused_down(UnfusedMoE_Down):
    """
    Performance model for AITER-based unfused MoE down projection.
    Handles aiter::moe_cktile2stages_gemm2_ck launches (CK-tile 2-stage GEMM2).
    """

    def __init__(self, event, arch=None):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        """
        Extract MoE dimensions and data types from event args.

        Expected Input Dims format (from aiter::moe_cktile2stages_gemm2_ck):
        [[tokens, topk, inter_dim], [experts, hidden_dim, inter_dim_packed],
         [tokens, hidden_dim], [sorted_ids], [sorted_expert_ids], [max_token_ids], ...]

        Expected Input type format:
        [dtype_XQ, dtype_WQ, dtype_Y, ...]
        """

        args = event.get("args", {})

        kernel_input_shape = args["Input Dims"]
        input_shape = kernel_input_shape[0]
        w1_shape = kernel_input_shape[1]

        num_tokens, topk, inter_dim = input_shape

        num_experts, hidden_dim, _ = w1_shape

        # Check if MoE is using gated activation (SwiGLU)

        input_dtype = args["Input type"][0]
        weight_dtype = args["Input type"][1]
        out_dtype = args["Input type"][2]

        return {
            "num_tokens": num_tokens,
            "hidden_dim": hidden_dim,
            "inter_dim": inter_dim,
            "num_experts": num_experts,
            "topk": topk,
            "input_dtype": input_dtype,
            "weight_dtype": weight_dtype,
            "output_dtype": out_dtype,
        }

    def flops(self):
        """Calculate FLOPs using the static flops_func."""

        return self.flops_func(
            self.param_details["num_tokens"],
            self.param_details["hidden_dim"],
            self.param_details["inter_dim"],
            self.param_details["topk"],
        )

    def bytes(self):
        """Calculate bytes moved using the static bytes_func."""

        input_bpe = name2bpe(self.param_details["input_dtype"])
        if input_bpe is None:
            input_bpe = 2
        weight_bpe = _weight_bpe_on_unpacked_k(self.param_details["weight_dtype"])
        if weight_bpe is None:
            weight_bpe = 1
        output_bpe = name2bpe(self.param_details["output_dtype"])
        if output_bpe is None:
            output_bpe = 2

        return self.bytes_func(
            self.param_details["num_tokens"],
            self.param_details["hidden_dim"],
            self.param_details["inter_dim"],
            self.param_details["num_experts"],
            self.param_details["topk"],
            input_bpe,
            weight_bpe,
            output_bpe,
        )

    def flops_bwd(self):
        """Backward pass FLOPs (not implemented for inference-only MoE)."""
        raise NotImplementedError("Backward pass for fused MoE is not defined.")

    def bytes_bwd(self):
        """Backward pass bytes (not implemented for inference-only MoE)."""
        raise NotImplementedError("Backward pass for fused MoE is not defined.")

    def get_compute_precision(self):
        """Return the compute precision for this operation."""
        dtype = self.param_details.get("input_dtype")
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        """Return the MAF type for this operation (matrix for MoE)."""
        return "matrix"


class moe_aiter_ck_stage1(UnfusedMoE_Up):
    """
    Performance model for AITER CK-based unfused MoE stage1 (up projection).
    Handles aiter::ck_moe_stage1 launches (ck_moe_stage1_fwd).

    Unlike moe_cktile2stages_gemm1_ck, this op receives both w1 and w2 tensors,
    allowing direct extraction of hidden_dim and inter_dim from weight shapes.
    """

    def __init__(self, event, arch=None):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        """
        Extract MoE dimensions and data types from event args.

        Expected Input Dims format (from aiter::ck_moe_stage1):
        [[tokens, hidden_dim_packed], [E, N, K_packed], [E, hidden_dim, inter_dim_packed],
         [sorted_ids], [sorted_expert_ids], [num_valid_ids],
         [tokens, topk, inter_dim], ...]

        Expected Input type format:
        [dtype_input, dtype_w1, dtype_w2, ...]
        """
        args = event.get("args", {})

        kernel_input_shape = args["Input Dims"]
        input_shape = kernel_input_shape[0]
        w1_shape = kernel_input_shape[1]
        w2_shape = kernel_input_shape[2]
        out_shape = kernel_input_shape[6]

        num_tokens = input_shape[0]

        E, hidden_dim, inter_dim = w2_shape

        # Account for FP4/INT4 weight packing: w1's K dim may be compressed.
        # The packing factor is the ratio of the unpacked hidden_dim (from w2)
        # to w1's packed K dim, and also applies to inter_dim.
        int4_war = hidden_dim // w1_shape[-1]
        inter_dim *= int4_war

        num_experts = E
        topk = out_shape[1]

        gated = w1_shape[1] == 2 * inter_dim

        input_dtype = args["Input type"][0]
        weight_dtype = args["Input type"][1]
        return {
            "num_tokens": num_tokens,
            "hidden_dim": hidden_dim,
            "inter_dim": inter_dim,
            "num_experts": num_experts,
            "topk": topk,
            "gated": gated,
            "input_dtype": input_dtype,
            "weight_dtype": weight_dtype,
        }

    def flops(self):
        return self.flops_func(
            self.param_details["num_tokens"],
            self.param_details["hidden_dim"],
            self.param_details["inter_dim"],
            self.param_details["topk"],
            self.param_details["gated"],
        )

    def bytes(self):
        input_bpe = name2bpe(self.param_details["input_dtype"])
        if input_bpe is None:
            input_bpe = 2
        weight_bpe = _weight_bpe_on_unpacked_k(self.param_details["weight_dtype"])
        if weight_bpe is None:
            weight_bpe = 1
        output_bpe = input_bpe

        return self.bytes_func(
            self.param_details["num_tokens"],
            self.param_details["hidden_dim"],
            self.param_details["inter_dim"],
            self.param_details["num_experts"],
            self.param_details["topk"],
            self.param_details["gated"],
            input_bpe,
            weight_bpe,
            output_bpe,
        )

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for unfused MoE is not defined.")

    def bytes_bwd(self):
        raise NotImplementedError("Backward pass for unfused MoE is not defined.")

    def get_compute_precision(self):
        dtype = self.param_details.get("input_dtype")
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        return "matrix"


class moe_opus_stage1_a8w4(UnfusedMoE_Up):
    """HBM bytes of the routed FP8 tokens, the active FP4 experts, and their scales; the padded sort buffers are not read."""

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
        offset = 0
        if (
            dims
            and dims[0]
            and len(dims[0]) == 1
            and len(dims) > 1
            and dims[1]
            and len(dims[1]) == 2
        ):
            offset = 1
        try:
            activation = dims[offset]
            weight = dims[offset + 1]
            out = dims[offset + 8]
            num_tokens, hidden_packed = activation
            num_experts, n_packed, k_packed = weight
            if n_packed % 2 or "float4" not in str(types[offset + 1]).lower():
                raise ValueError
            inter_dim = n_packed // 2
            hidden_dim = k_packed * 2
            topk = out[1]
        except (IndexError, TypeError, ValueError):
            return {"_no_perf": True}
        return add_logical_batch_size(
            {
                "num_tokens": num_tokens,
                "hidden_dim": hidden_dim,
                "inter_dim": inter_dim,
                "num_experts": num_experts,
                "topk": topk,
                "gated": True,
                "input_dtype": types[offset] if len(types) > offset else "",
                "weight_dtype": types[offset + 1],
                "output_dtype": types[offset + 8] if len(types) > offset + 8 else "",
                "a_scale_shape": tuple(dims[offset + 2]) if dims[offset + 2] else (),
                "w_scale_shape": tuple(dims[offset + 3]) if dims[offset + 3] else (),
                "out_scale_shape": (
                    tuple(dims[offset + 9])
                    if len(dims) > offset + 9 and dims[offset + 9]
                    else ()
                ),
                "scale_dtype": types[offset + 2] if len(types) > offset + 2 else "",
            },
            event,
        )

    def flops(self):
        if self.param_details.get("_no_perf"):
            return None
        return self.flops_func(
            self.param_details["num_tokens"],
            self.param_details["hidden_dim"],
            self.param_details["inter_dim"],
            self.param_details["topk"],
            True,
        )

    def bytes(self):
        if self.param_details.get("_no_perf"):
            return None
        input_bpe = name2bpe(self.param_details["input_dtype"])
        weight_bpe = _weight_bpe_on_unpacked_k(self.param_details["weight_dtype"])
        output_bpe = name2bpe(self.param_details["output_dtype"])
        scale_bpe = name2bpe(self.param_details["scale_dtype"])
        if None in {input_bpe, weight_bpe, output_bpe, scale_bpe}:
            return None
        total = self.bytes_func(
            self.param_details["num_tokens"],
            self.param_details["hidden_dim"],
            self.param_details["inter_dim"],
            self.param_details["num_experts"],
            self.param_details["topk"],
            True,
            input_bpe,
            weight_bpe,
            output_bpe,
        )
        if total is None:
            return None
        M = self.param_details["num_tokens"]
        topk = self.param_details["topk"]
        E = self.param_details["num_experts"]
        a_scale = self.param_details["a_scale_shape"]
        w_scale = self.param_details["w_scale_shape"]
        out_scale = self.param_details["out_scale_shape"]
        if a_scale:
            total += M * a_scale[-1] * scale_bpe
        if w_scale and E:
            active = E * (1 - ((E - topk) / E) ** M)
            total += active * (prod(w_scale) / E) * scale_bpe
        if out_scale:
            total += M * topk * out_scale[-1] * scale_bpe
        return total

    def get_compute_precision(self):
        if self.param_details.get("_no_perf"):
            return None
        return torch_dtype_map("mxfp4")

    def get_maf_type(self):
        return "matrix"


class mfma_moe1_silu_mul(MoEStage1):
    """Perf model for ``pseudo_op::mfma_moe1_silu_mul`` (Muse-Spark).

    MXFP4 MoE stage-1: the grouped gate+up projection fused with SwiGLU
    (``silu_mul``) over the top-k routed experts -- one
    ``mfma_moe1_silu_mul_afp4_wfp4_fp4_*`` kernel launched via ``run_a4w4 ->
    flydsl_moe_stage1``. fp4 activations x fp4 weights with e8m0 MX scales.

    ``launcher_shapes::run_a4w4`` (the shape-profiler cpu_op) launches the whole
    MXFP4 MoE -- quant, sort, this stage-1 kernel, stage-2 and finalize -- so the
    stage-1 kernel is isolated under the pseudo op (see
    TraceLens/Trace2Tree/extensions/moe_flydsl_pseudo_ops.py), the same level as
    ``pseudo_op::moe_flydsl_stage1``. The pseudo op inherits run_a4w4's
    Input Dims / type:
        0  x / hidden  [num_tokens, hidden]   bf16
        1  scores      [num_tokens, top_k]    float
        2  ids         [num_tokens, top_k]    int
        3  norm_weight [hidden]               bf16
    num_tokens / hidden / top_k are read from these. The intermediate size is the
    model config's ``moe_intermediate_size``; without it the op is no-perf. The
    expert count stays a Muse-Spark constant (32 local experts on an EP=8 rank).

    FLOPs (:class:`MoEStage1`, gated gate+up):
        2 * (num_tokens * top_k) * hidden * (2 * inter)
    Bytes (:class:`MoEStage1`): fp4 activations + active experts' fp4 weights,
    bf16 output, plus the e8m0 MX scales (1 per 32 fp4 values).
    """

    NUM_EXPERTS = 32  # TEMPORARY HARDCODE: local expert shard on this EP=8 rank (global 256 / 8); weights are hidden in the experts object so not derivable from args  # fmt: skip
    MX_BLOCK = 32  # TEMPORARY HARDCODE: MXFP4 block (1 e8m0 / 32 fp4)
    INPUT_BPE = 0.5  # TEMPORARY HARDCODE: fp4 activation dtype
    WEIGHT_BPE = 0.5  # TEMPORARY HARDCODE: fp4 weight dtype
    OUTPUT_BPE = 2  # TEMPORARY HARDCODE: bf16 output dtype
    SCALE_BPE = 1  # TEMPORARY HARDCODE: e8m0 scale dtype
    TRACE_CONSTANTS = (TraceConstants.MOE_INTERMEDIATE_SIZE,)

    def __init__(self, event, arch=None, trace_constants=NO_TRACE_CONSTANTS):
        self.trace_constants = trace_constants
        super().__init__(event, arch)

    def get_param_details(self, event):
        # run_a4w4 tensor args: x (num_tokens, hidden), scores/ids
        # (num_tokens, top_k), norm_weight (hidden).
        dims = (event.get("args") or {}).get("Input Dims")
        try:
            num_tokens, hidden = dims[0][0], dims[0][1]
            topk = dims[1][1]
        except (IndexError, TypeError):
            return {"_no_perf": True}
        inter_dim = self.trace_constants.get(TraceConstants.MOE_INTERMEDIATE_SIZE)
        if num_tokens <= 0 or hidden <= 0 or topk <= 0 or inter_dim is None:
            return {"_no_perf": True}
        return {
            "num_tokens": num_tokens * topk,  # routed token-expert rows
            "hidden_dim": hidden,
            "inter_dim": inter_dim,
            "num_experts": self.NUM_EXPERTS,
            "topk": 1,
            "gated": True,
            "input_bpe": self.INPUT_BPE,
            "weight_bpe": self.WEIGHT_BPE,
            "output_bpe": self.OUTPUT_BPE,
            "compute_dtype": "mxfp4",
            "scale_block": self.MX_BLOCK,
            "scale_bpe": self.SCALE_BPE,
        }


class moe_aiter_ck_stage2(UnfusedMoE_Down):
    """
    Performance model for AITER CK-based unfused MoE stage2 (down projection).
    Handles aiter::ck_moe_stage2 launches (ck_moe_stage2_fwd).

    Unlike moe_cktile2stages_gemm2_ck, this op receives w1, w2 and output tensors
    at different arg positions: inter_states[0], w1[1], w2[2], ..., out[6].
    """

    def __init__(self, event, arch=None):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        """
        Extract MoE dimensions and data types from event args.

        Expected Input Dims format (from aiter::ck_moe_stage2):
        [[tokens, topk, inter_dim_packed], [E, N, K_packed], [E, hidden_dim, inter_dim_packed],
         [sorted_ids], [sorted_expert_ids], [num_valid_ids],
         [tokens, hidden_dim], ...]

        Expected Input type format:
        [dtype_inter_states, dtype_w1, dtype_w2, ...]
        """
        args = event.get("args", {})

        kernel_input_shape = args["Input Dims"]
        input_shape = kernel_input_shape[0]
        w1_shape = kernel_input_shape[1]
        w2_shape = kernel_input_shape[2]

        num_tokens, topk, inter_dim = input_shape
        num_experts, hidden_dim, _ = w2_shape

        # Account for FP4/INT4 packing: inter_states' last dim (and w2's last
        # dim) may be packed. The packing factor is the ratio of the unpacked
        # hidden_dim (w2's middle dim) to w1's packed K dim.
        int4_war = hidden_dim // w1_shape[-1] if w1_shape else 1
        inter_dim *= int4_war

        input_dtype = args["Input type"][0]
        weight_dtype = args["Input type"][2]

        return {
            "num_tokens": num_tokens,
            "hidden_dim": hidden_dim,
            "inter_dim": inter_dim,
            "num_experts": num_experts,
            "topk": topk,
            "input_dtype": input_dtype,
            "weight_dtype": weight_dtype,
        }

    def flops(self):
        return self.flops_func(
            self.param_details["num_tokens"],
            self.param_details["hidden_dim"],
            self.param_details["inter_dim"],
            self.param_details["topk"],
        )

    def bytes(self):
        input_bpe = name2bpe(self.param_details["input_dtype"])
        if input_bpe is None:
            input_bpe = 2
        weight_bpe = _weight_bpe_on_unpacked_k(self.param_details["weight_dtype"])
        if weight_bpe is None:
            weight_bpe = 1
        output_bpe = input_bpe

        return self.bytes_func(
            self.param_details["num_tokens"],
            self.param_details["hidden_dim"],
            self.param_details["inter_dim"],
            self.param_details["num_experts"],
            self.param_details["topk"],
            input_bpe,
            weight_bpe,
            output_bpe,
        )

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for unfused MoE is not defined.")

    def bytes_bwd(self):
        raise NotImplementedError("Backward pass for unfused MoE is not defined.")

    def get_compute_precision(self):
        dtype = self.param_details.get("input_dtype")
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        return "matrix"


# ==============================================================================
# MoE flydsl Performance Models (aiter::fused_moe_ flydsl two-stage)
# ==============================================================================


def _flydsl_extract_param_details(event):
    """
    Shared shape/dtype extraction for flydsl stage1/stage2 pseudo ops.

    Both pseudo ops inherit Input Dims / Input type from the parent
    aiter::fused_moe_ event, whose layout matches moe_aiter_fused_1stage:

    Expected Input Dims format:
    [[tokens, hidden_dim], [experts, inter_dim*(gated+1), hidden_dim_packed],
     [experts, hidden_dim, inter_dim_packed], [tokens, topk], ...]

    Expected Input type format:
    [dtype_input, dtype_w1, dtype_w2, ...]
    """
    args = event.get("args", {})

    kernel_input_shape = args["Input Dims"]
    input_shape = kernel_input_shape[0]
    w1_shape = kernel_input_shape[1]
    w2_shape = kernel_input_shape[2]
    topk_weights_shape = kernel_input_shape[3]

    num_tokens = input_shape[0]
    E, _, hidden_dim = w1_shape
    E, hidden_dim, inter_dim = w2_shape

    # Account for FP4/INT4 weight packing: w1's K dim may be compressed
    int4_war = hidden_dim // w1_shape[-1]
    inter_dim *= int4_war
    num_experts = w1_shape[0]
    topk = topk_weights_shape[1]

    gated = w1_shape[1] == 2 * inter_dim

    input_dtype = args["Input type"][0]
    weight_dtype = args["Input type"][1]

    return {
        "num_tokens": num_tokens,
        "hidden_dim": hidden_dim,
        "inter_dim": inter_dim,
        "num_experts": num_experts,
        "topk": topk,
        "gated": gated,
        "input_dtype": input_dtype,
        "weight_dtype": weight_dtype,
    }


class moe_flydsl_stage1(MoEStage1):
    """
    Performance model for pseudo_op::moe_flydsl_stage1 (up/gate projection).

    Injected below the flydsl stage1 wrapper under each aiter::fused_moe_ event
    (see TraceLens/Trace2Tree/extensions/moe_flydsl_pseudo_ops.py). Shapes are
    inherited from the parent aiter::fused_moe_ op; the FLOPs / bytes are the
    shared :class:`MoEStage1` ones.
    """

    @staticmethod
    def get_param_details(event):
        p = _flydsl_extract_param_details(event)
        input_bpe = name2bpe(p["input_dtype"])
        if input_bpe is None:
            input_bpe = 2
        weight_bpe = _weight_bpe_on_unpacked_k(p["weight_dtype"])
        if weight_bpe is None:
            weight_bpe = 1
        p["input_bpe"] = input_bpe
        p["weight_bpe"] = weight_bpe
        p["output_bpe"] = input_bpe
        # flydsl A4W4 MoE GEMMs (moe_gemm1_0/moe_gemm2_0) consume FP4
        # activations + FP4 weights via native MXFP4 MFMA scaled instructions;
        # the BF16 hidden_states are quantized to FP4 before the matmul. Roof
        # against the weight dtype's matrix peak.
        p["compute_dtype"] = p["weight_dtype"]
        return p


class moe_flydsl_stage2(UnfusedMoE_Down):
    """
    Performance model for pseudo_op::moe_flydsl_stage2 (down projection).

    Injected below the flydsl stage2 wrapper under each aiter::fused_moe_ event
    (see TraceLens/Trace2Tree/extensions/moe_flydsl_pseudo_ops.py). Shapes are
    inherited from the parent aiter::fused_moe_ op.
    """

    def __init__(self, event, arch=None):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        return _flydsl_extract_param_details(event)

    def flops(self):
        return self.flops_func(
            self.param_details["num_tokens"],
            self.param_details["hidden_dim"],
            self.param_details["inter_dim"],
            self.param_details["topk"],
        )

    def bytes(self):
        input_bpe = name2bpe(self.param_details["input_dtype"])
        if input_bpe is None:
            input_bpe = 2
        weight_bpe = _weight_bpe_on_unpacked_k(self.param_details["weight_dtype"])
        if weight_bpe is None:
            weight_bpe = 1
        output_bpe = input_bpe

        return self.bytes_func(
            self.param_details["num_tokens"],
            self.param_details["hidden_dim"],
            self.param_details["inter_dim"],
            self.param_details["num_experts"],
            self.param_details["topk"],
            input_bpe,
            weight_bpe,
            output_bpe,
        )

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for flydsl MoE is not defined.")

    def bytes_bwd(self):
        raise NotImplementedError("Backward pass for flydsl MoE is not defined.")

    def get_compute_precision(self):
        # See moe_flydsl_stage1.get_compute_precision: FP4 MFMA on gfx950.
        dtype = self.param_details.get("weight_dtype")
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        return "matrix"


# ==============================================================================
# SGLang Triton fused-MoE grouped GEMM (single invoke_fused_moe_kernel launch)
# ==============================================================================


class moe_triton_invoke_grouped_gemm:
    """
    SGLang's Triton fused-MoE path calls invoke_fused_moe_kernel TWICE per MoE
    block. Both launches share this profiler name so this single grouped-GEMM
    model handles both directions by deriving (M_work, N, K) generically from
    the args.

    Signature: invoke_fused_moe_kernel(A, B, C, A_scale, B_scale, topk_weights,
        topk_ids, sorted_token_ids, expert_ids, num_tokens_post_padded, ...)

    Expected Input Dims from trace:
        [0] A            = (tokens, K) or (tokens*topk, K)   activations
        [1] B            = (E, N, K)                          per-expert weights (fp8)
        [3] C            = (tokens*topk, N)                   output buffer
        :
        e.g. gate/up: [(64,2048), (128,1536,2048), (), (512,1536), (), (128,), ...]
             down:    [(512,768),  (128,2048,768),  (), (64,8,2048), (), (128,), ...]

    Roofline -- FLOPs (single grouped GEMM):
        M_work = tokens * topk          # expanded token-expert rows
        flops  = 2 * M_work * N * K     # N already encodes the SwiGLU 2x on gate/up

    Roofline -- bytes moved:
        E_active       = E * (1 - ((E - topk)/E)^tokens)   # uniform-routing estimate
        bytes_read_A   = M_work * K * input_bpe            # gathered activations
        bytes_read_B   = E_active * N * K * weight_bpe
        bytes_write_C  = M_work * N * output_bpe
        Total          = bytes_read_A + bytes_read_B + bytes_write_C
    """

    category = "MoE_unfused"
    bwd_category = None

    def __init__(self, event, arch=None):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        args = event.get("args", {})
        input_dims = args["Input Dims"]
        input_types = args.get("Input type", [])

        if len(input_dims) < 9:
            raise ValueError(
                f"Expected >=9 Input Dims for invoke_fused_moe_kernel, got {len(input_dims)}"
            )

        b_shape = input_dims[1]  # [E, N, K]
        if len(b_shape) != 3:
            raise ValueError(
                f"Expected 3D weight tensor at Input Dims[1], got {b_shape}"
            )
        num_experts, N, K = b_shape

        topk_ids_shape = input_dims[8]  # [tokens, topk]
        if len(topk_ids_shape) != 2:
            raise ValueError(
                f"Expected 2D topk_ids at Input Dims[8], got {topk_ids_shape}"
            )
        num_tokens, topk = topk_ids_shape
        m_work = num_tokens * topk

        input_dtype = input_types[0] if len(input_types) > 0 else None
        weight_dtype = input_types[1] if len(input_types) > 1 else None
        output_dtype = (
            input_types[3] if len(input_types) > 3 and input_types[3] else input_dtype
        )

        return {
            "m_work": m_work,
            "num_tokens": num_tokens,
            "topk": topk,
            "N": N,
            "K": K,
            "num_experts": num_experts,
            "input_dtype": input_dtype,
            "weight_dtype": weight_dtype,
            "output_dtype": output_dtype,
        }

    def flops(self):
        p = self.param_details
        return 2 * p["m_work"] * p["N"] * p["K"]

    def bytes(self):
        p = self.param_details
        input_bpe = name2bpe(p["input_dtype"])
        if input_bpe is None:
            input_bpe = 2
        # K is the traced weight dimension, already K_packed for Float4.
        weight_bpe = name2bpe(p["weight_dtype"])
        if weight_bpe is None:
            weight_bpe = 1
        output_bpe = name2bpe(p["output_dtype"])
        if output_bpe is None:
            output_bpe = 2

        if None in {input_bpe, weight_bpe, output_bpe}:
            return None

        E = p["num_experts"]
        topk = p["topk"]
        num_tokens = p["num_tokens"]
        # Uniform routing estimate of unique active experts across the token batch.
        e_active = E * (1 - ((E - topk) / E) ** num_tokens) if E > 0 else 0

        a_read = p["m_work"] * p["K"] * input_bpe
        b_read = e_active * p["N"] * p["K"] * weight_bpe
        c_write = p["m_work"] * p["N"] * output_bpe

        return a_read + b_read + c_write

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for fused MoE is not defined.")

    def bytes_bwd(self):
        raise NotImplementedError("Backward pass for fused MoE is not defined.")

    def get_compute_precision(self):
        # Weights are fp8 and activations are dynamically quantized to fp8 before
        # the MFMA, so the dominant matrix-engine dtype is fp8.
        dtype = self.param_details.get("weight_dtype")
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        return "matrix"


# ==============================================================================
# MoE GPTQ/AWQ Performance Models (vllm::outplace_fused_experts)
# ==============================================================================

# INT4 weight dtype (GPTQ/AWQ packs 2 INT4 values into one unsigned char)
_INT4_BPE = 0.5


class moe_gptq_awq_up(UnfusedMoE_Up):
    """
    Performance model for pseudo_op::moe_gptq_awq_up.

    Up/gate projection stage of GPTQ/AWQ quantized MoE
    (vllm::outplace_fused_experts).  Weights are INT4 packed two-per-byte
    (unsigned char storage).

    Input Dims layout (from vllm::outplace_fused_experts):
        [0] hidden_states       [T, K]
        [1] w1 (gate+up, INT4)  [E, N_rows, K_packed]
                                 N_rows   = inter_dim * 2  (SwiGLU gated)
                                 K_packed = hidden_dim / 2
        [4] topk_ids            [T, topk]

    Extra args (injected by moe_gptq_awq_pseudo_ops.py):
        MoE topk        - number of active experts per token
        MoE GEMM gated  - True for up projection (SwiGLU)
    """

    def __init__(self, event, arch=None):
        self.event = event
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        args = event.get("args", {})
        input_dims = args["Input Dims"]

        num_tokens = input_dims[0][0]  # T
        hidden_dim = input_dims[0][1]  # K
        num_experts = input_dims[1][0]  # E
        n_rows = input_dims[1][1]  # combined gate+up output features
        topk = args["MoE topk"]
        gated = args.get("MoE GEMM gated", True)

        # N_rows = inter_dim * 2 when gated (SwiGLU stores gate and up together)
        inter_dim = n_rows // 2 if gated else n_rows

        input_dtype = args.get("Input type", ["BFloat16"])[0]

        return {
            "num_tokens": num_tokens,
            "hidden_dim": hidden_dim,
            "inter_dim": inter_dim,
            "num_experts": num_experts,
            "topk": topk,
            "gated": gated,
            "input_dtype": input_dtype,
        }

    def flops(self):
        p = self.param_details
        return self.flops_func(
            p["num_tokens"], p["hidden_dim"], p["inter_dim"], p["topk"], p["gated"]
        )

    def bytes(self):
        p = self.param_details
        input_bpe = name2bpe(p["input_dtype"])
        if input_bpe is None:
            input_bpe = 2
        return self.bytes_func(
            p["num_tokens"],
            p["hidden_dim"],
            p["inter_dim"],
            p["num_experts"],
            p["topk"],
            p["gated"],
            input_bpe=input_bpe,
            weight_bpe=_INT4_BPE,
            output_bpe=input_bpe,
        )

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for GPTQ/AWQ MoE is not defined.")

    def bytes_bwd(self):
        raise NotImplementedError("Backward pass for GPTQ/AWQ MoE is not defined.")

    def get_compute_precision(self):
        # W4A16 kernel: weights dequantized to activation dtype before tl.dot.
        # compute_type = tl.bfloat16/float16 driven by hidden_states.dtype.
        dtype = self.param_details.get("input_dtype")
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        return "matrix"


class moe_gptq_awq_down(UnfusedMoE_Down):
    """
    Performance model for pseudo_op::moe_gptq_awq_down.

    Down projection stage of GPTQ/AWQ quantized MoE
    (vllm::outplace_fused_experts).  Weights are INT4 packed two-per-byte
    (unsigned char storage).

    Input Dims layout (from vllm::outplace_fused_experts):
        [0] hidden_states       [T, K]  (K = hidden_dim, also the output dim)
        [2] w2 (down, INT4)     [E, K_actual, N_packed]
                                 K_actual = hidden_dim
                                 N_packed = inter_dim / 2
        [4] topk_ids            [T, topk]

    Extra args (injected by moe_gptq_awq_pseudo_ops.py):
        MoE topk        - number of active experts per token
        MoE GEMM gated  - False for down projection
    """

    def __init__(self, event, arch=None):
        self.event = event
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        args = event.get("args", {})
        input_dims = args["Input Dims"]

        num_tokens = input_dims[0][0]  # T
        hidden_dim = input_dims[0][1]  # K (= output dim of down projection)
        num_experts = input_dims[2][0]  # E
        n_packed = input_dims[2][2]  # N_packed = inter_dim / 2
        inter_dim = n_packed * 2  # recover actual inter_dim

        topk = args["MoE topk"]
        input_dtype = args.get("Input type", ["BFloat16"])[0]

        return {
            "num_tokens": num_tokens,
            "hidden_dim": hidden_dim,
            "inter_dim": inter_dim,
            "num_experts": num_experts,
            "topk": topk,
            "input_dtype": input_dtype,
        }

    def flops(self):
        p = self.param_details
        return self.flops_func(
            p["num_tokens"], p["hidden_dim"], p["inter_dim"], p["topk"]
        )

    def bytes(self):
        p = self.param_details
        input_bpe = name2bpe(p["input_dtype"])
        if input_bpe is None:
            input_bpe = 2
        return self.bytes_func(
            p["num_tokens"],
            p["hidden_dim"],
            p["inter_dim"],
            p["num_experts"],
            p["topk"],
            input_bpe=input_bpe,
            weight_bpe=_INT4_BPE,
            output_bpe=input_bpe,
        )

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for GPTQ/AWQ MoE is not defined.")

    def bytes_bwd(self):
        raise NotImplementedError("Backward pass for GPTQ/AWQ MoE is not defined.")

    def get_compute_precision(self):
        # W4A16 kernel: weights dequantized to activation dtype before tl.dot.
        # compute_type = tl.bfloat16/float16 driven by hidden_states.dtype.
        dtype = self.param_details.get("input_dtype")
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        return "matrix"


class sglang_fused_append_shared_experts(BinaryElementwise):
    """
    Performance model for
    sglang_profiler::fused_moe_triton_kernels_fused_append_shared_experts.

    Reference implementation:
        sglang/python/sglang/srt/layers/moe/fused_moe_triton/
        fused_moe_triton_kernels.py (fused_append_shared_experts)
        called from sglang/srt/layers/moe/topk.py:1264 (_post_process_topk_ids)

    Appends shared-expert routing entries onto the per-token (topk_ids,
    topk_weights) tensors produced by the router. This is a routing/metadata op:
    no GEMM-style arithmetic, dominated by reading + rewriting the small
    (num_tokens, topk) id/weight tensors.

    Expected Input Dims from trace:
        [0] = (M, topk)   ids      (int32)
        [1] = (M, topk)   weights  (float32)

    Roofline -- FLOPs:
        ~0 (index/weight gather + write); modeled as 1 op/element for a
        non-zero roofline floor.

    Roofline -- bytes moved:
        read + write both id and weight tensors:
        2 * (M*topk*bpe_ids + M*topk*bpe_wts)

    Reuses core BinaryElementwise (2-input machinery, get_maf_type);
    overrides the roofline for the read+write pattern.
    """

    category = "MoE_aux"
    bwd_category = None
    sheet_category = "MoE_aux"

    @staticmethod
    def get_param_details(event):
        dims = event["args"]["Input Dims"]
        types = event["args"]["Input type"]
        ids_shape = tuple(dims[0])
        wts_shape = tuple(dims[1]) if len(dims) > 1 and dims[1] else ids_shape
        dtype_ids = types[0] if types else "int"
        dtype_wts = types[1] if len(types) > 1 else "float"
        return {
            "shape_in1": ids_shape,
            "shape_in2": wts_shape,
            "dtype_in1_in2_out": (dtype_ids, dtype_wts, dtype_wts),
            "stride_input1": None,
            "stride_input2": None,
            "stride_output": None,
        }

    def flops(self):
        return prod(self.param_details["shape_in1"])

    def bytes(self):
        n_ids = self.nelems_in1
        n_wts = self.nelems_in2
        bpe_ids = self.bpe_in1 or 4
        bpe_wts = self.bpe_in2 or 4
        return 2 * (n_ids * bpe_ids + n_wts * bpe_wts)

    def get_compute_precision(self):
        dtype = self.param_details["dtype_in1_in2_out"][1]
        return torch_dtype_map(dtype) if dtype else None


# ==============================================================================
# MoE routing / sort auxiliary models (non-matmul, MoE_aux)
# ==============================================================================


class BiasedGroupedTopk:
    """
    Performance model for aiter::biased_grouped_topk_hip (DeepSeek grouped MoE
    router top-k). Memory-bound: 1 flop/element over the dominant tensor, bytes
    summed over all operands.

    Reference:
        sglang/python/sglang/srt/layers/moe/topk.py (biased_grouped_topk).

    Expected Input Dims:
        [[M, E], [E], [M, topk], [M, topk], ...]
          [0] gating_output  (logits)
          [1] correction_bias
          [2] topk_weights   (out)
          [3] topk_ids        (out)
    """

    category = "MoE_aux"
    bwd_category = None
    sheet_category = "MoE_aux"

    def __init__(self, event, arch=None):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        args = event.get("args", {})
        dims = args["Input Dims"]
        types = args.get("Input type", [])
        operands = [
            (tuple(shape), types[i] if i < len(types) else None)
            for i, shape in enumerate(dims)
            if shape and all(isinstance(d, int) for d in shape)
        ]
        return {"operands": operands}

    def flops(self):
        operands = self.param_details["operands"]
        if not operands:
            return 0
        return max(prod(shape) for shape, _ in operands)

    def bytes(self):
        total = 0
        for shape, dtype in self.param_details["operands"]:
            bpe = name2bpe(dtype)
            if bpe is not None:
                total += prod(shape) * bpe
        return total if total > 0 else None

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for MoE top-k routing is not defined.")

    def bytes_bwd(self):
        raise NotImplementedError("Backward pass for MoE top-k routing is not defined.")

    def get_compute_precision(self):
        operands = self.param_details["operands"]
        if not operands:
            return None
        _, dtype = max(operands, key=lambda o: prod(o[0]))
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        return "vector"


class MoeSortScatterGather:
    """
    Performance model for the MoE token sort/scatter kernels
    aiter::moe_sorting_fwd and aiter::mxfp4_moe_sort_hip (permute per-token data
    into the expert-contiguous layout). Memory-bound: 1 flop/element over the
    dominant tensor, bytes summed over all operands.

    Reference:
        aiter/aiter/ops/triton/moe_op_mxfp4.py (mxfp4_moe_sort_hip); SGLang
        AITER fused_moe sort path (moe_align_block_size).

    Expected Input Dims (examples):
        moe_sorting_fwd:    [[M, topk], [M, topk], [P], [P], [blocks], [2],
                             [M, hidden], ...]
        mxfp4_moe_sort_hip: [[P, S], [M, S], [P], [2], ...]
    """

    category = "MoE_aux"
    bwd_category = None
    sheet_category = "MoE_aux"

    def __init__(self, event, arch=None):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        args = event.get("args", {})
        dims = args.get("Input Dims", [])
        types = args.get("Input type", [])
        operands = [
            (tuple(shape), types[i] if i < len(types) else None)
            for i, shape in enumerate(dims)
            if shape and all(isinstance(d, int) for d in shape)
        ]
        return {"operands": operands}

    def flops(self):
        operands = self.param_details["operands"]
        if not operands:
            return 0
        return max(prod(shape) for shape, _ in operands)

    def bytes(self):
        total = 0
        for shape, dtype in self.param_details["operands"]:
            bpe = name2bpe(dtype)
            if bpe is None:
                continue
            total += prod(shape) * bpe
        return total if total > 0 else None

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for MoE sort/scatter is not defined.")

    def bytes_bwd(self):
        raise NotImplementedError("Backward pass for MoE sort/scatter is not defined.")

    def get_compute_precision(self):
        operands = self.param_details["operands"]
        if not operands:
            return None
        _, dtype = max(operands, key=lambda o: prod(o[0]))
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        return "vector"


def _next_pow2(n):
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _moe_sort_block_size(sorted_len, max_blocks, pairs, topk):
    """Invert ``sorted_ids = pairs + num_experts * block_size - topk``."""
    for block in (16, 32, 64, 128, 256):
        if (sorted_len + block - 1) // block != max_blocks:
            continue
        expert_slots = sorted_len - pairs + topk
        if expert_slots > 0 and expert_slots % block == 0:
            return block, expert_slots // block
    return None, None


def _compact_sort_ops(p2):
    """Integer ops in the compact P x P ranking tile."""
    return 9 * p2 * p2 + 5 * p2


def _distributed_sort_ops(pairs, p2, num_experts):
    """Integer ops in the distributed sort used when P > 64."""
    p_chunk = 64
    e_ceil = -(-num_experts // p_chunk) * p_chunk
    n_chunks = e_ceil // p_chunk

    def chunk_ops():
        return 2 * p2 * p_chunk + p_chunk

    per_chunk_cta = chunk_ops() * (1 + n_chunks) + 2 * p_chunk * p_chunk
    per_pair = 4 * p2 + n_chunks * chunk_ops()
    return n_chunks * per_chunk_cta + pairs * per_pair


class SglangMoeSortingSmall(MoeSortScatterGather):
    """HBM bytes of the routed pairs and the compiled pad stores; the unused tail of sorted_ids is not written."""

    @staticmethod
    def get_param_details(event):
        details = MoeSortScatterGather.get_param_details(event)
        dims = event.get("args", {}).get("Input Dims") or []
        if len(dims) >= 5 and dims[0] and dims[2] and dims[4]:
            rows, topk = dims[0]
            pairs = rows * topk
            block, num_experts = _moe_sort_block_size(
                dims[2][0], dims[4][0], pairs, topk
            )
            details.update(
                {
                    "rows": rows,
                    "topk": topk,
                    "pairs": pairs,
                    "block_size": block,
                    "num_experts": num_experts,
                    "compact": bool(block and pairs <= 64 and pairs <= 2 * block),
                }
            )
        return add_logical_batch_size(details, event)

    def flops(self):
        pairs = self.param_details.get("pairs")
        block = self.param_details.get("block_size")
        num_experts = self.param_details.get("num_experts")
        if not pairs or not block or not num_experts:
            return None
        p2 = _next_pow2(pairs)
        if self.param_details.get("compact"):
            return _compact_sort_ops(p2)
        return _distributed_sort_ops(pairs, p2, num_experts)

    def bytes(self):
        if not dense_counted_tensor(self.event, (0, 1)):
            return None
        pairs = self.param_details.get("pairs")
        block = self.param_details.get("block_size")
        if not pairs or not block:
            return None
        p2 = _next_pow2(pairs)
        pad = _next_pow2(pairs * block)
        # ids and weights, int32 and fp32.
        pair_bytes = pairs * 4 + pairs * 4
        pad_bytes = pad * 4 + pad * 4
        expert_bytes = 2 * p2 * 4
        num_valid_bytes = 8
        dims = self.event.get("args", {}).get("Input Dims") or []
        types = self.event.get("args", {}).get("Input type") or []
        moe_bytes = 0
        if len(dims) > 6 and dims[6] and prod(dims[6]) > 0:
            bpe = name2bpe(types[6]) if len(types) > 6 else None
            if bpe is None:
                return None
            moe_bytes = prod(dims[6]) * bpe
        return pair_bytes + pad_bytes + expert_bytes + num_valid_bytes + moe_bytes

    def get_compute_precision(self):
        return None


class moe_sorting_opus_fwd(MoeSortScatterGather):
    """Linear integer work over routed pairs and block-padded slots; HBM is those slots, moe_buf, and workspace."""

    @staticmethod
    def get_param_details(event):
        details = MoeSortScatterGather.get_param_details(event)
        args = event.get("args") or {}
        dims = args.get("Input Dims") or []
        concrete = args.get("Concrete Inputs") or []
        if not dims or not dims[0] or len(dims[0]) < 2:
            return add_logical_batch_size(details, event)
        try:
            rows, topk = dims[0]
        except (TypeError, ValueError):
            return add_logical_batch_size(details, event)
        if not rows or not topk:
            return add_logical_batch_size(details, event)
        pairs = rows * topk
        block, num_experts = None, None
        sorted_len = dims[2][0] if len(dims) > 2 and dims[2] else None
        if sorted_len and len(dims) > 4 and dims[4]:
            block, num_experts = _moe_sort_block_size(
                sorted_len, dims[4][0], pairs, topk
            )
        if (not block or not num_experts) and len(concrete) > 8:
            try:
                num_experts = int(concrete[7])
                block = int(concrete[8])
            except (TypeError, ValueError):
                block, num_experts = None, None
        written = None
        if block and sorted_len:
            # Empty experts are not stored. pairs * block bounds the padded slots.
            written = min(sorted_len, pairs * block)
        details.update(
            {
                "rows": rows,
                "topk": topk,
                "pairs": pairs,
                "block_size": block,
                "num_experts": num_experts,
                "written": written,
            }
        )
        return add_logical_batch_size(details, event)

    def flops(self):
        pairs = self.param_details.get("pairs")
        experts = self.param_details.get("num_experts")
        written = self.param_details.get("written")
        if not pairs or not experts or not written:
            return None
        dims = self.event.get("args", {}).get("Input Dims") or []
        moe_elems = (
            prod(dims[6]) if len(dims) > 6 and dims[6] and prod(dims[6]) > 0 else 0
        )
        return 2 * pairs + experts + 2 * written + moe_elems

    def bytes(self):
        if not dense_counted_tensor(self.event, (0, 1)):
            return None
        pairs = self.param_details.get("pairs")
        written = self.param_details.get("written")
        block = self.param_details.get("block_size")
        if not pairs or not written or not block:
            return None
        dims = self.event.get("args", {}).get("Input Dims") or []
        types = self.event.get("args", {}).get("Input type") or []
        moe_bytes = _optional_tensor_bytes(dims, types, 6)
        workspace_bytes = _optional_tensor_bytes(dims, types, 11)
        if moe_bytes is None or workspace_bytes is None:
            return None
        return (
            pairs * 8
            + written * 8
            + ((written + block - 1) // block) * 4
            + 8
            + moe_bytes
            + workspace_bytes
        )

    def get_compute_precision(self):
        return None


class sgl_kernel_moe_align_block_size:
    """
    Performance model for sgl_kernel::moe_align_block_size.

    Reference implementation:
        sglang/kernels/aot/csrc/moe/moe_align_kernel.cu (wrapper:
        sglang/srt/layers/moe/moe_runner/triton_utils/moe_align_block_size.py)

    Buckets the routed (token, expert) pairs by expert: counts the pairs per
    expert, pads each count to a multiple of block_size, scans the padded
    counts, writes one expert id per block, and scatters each pair index to
    its slot in sorted_token_ids. Integer work only.

    Signature:
        def moe_align_block_size(
            topk_ids: torch.Tensor,          # [0] input, int32/int64 [T, topk]; expert id per pair
            num_experts: int,                # [1] scalar, expert buckets including the -1 bucket
            block_size: int,                 # [2] scalar, padding multiple per expert
            sorted_token_ids: torch.Tensor,  # [3] output (in place), int32 [P]
            experts_ids: torch.Tensor,       # [4] output (in place), int32 [P / block_size]
            num_tokens_post_pad: torch.Tensor,  # [5] output (in place), int32 [1] or [2]
            cumsum_buffer: torch.Tensor,     # [6] output (in place), int32 [num_experts + 1]
            pad_sorted_token_ids: bool,      # [7] scalar, fill all of sorted_token_ids with T*topk first
            ignore_invalid_expert: bool,     # [8] scalar, skip ids < 0
        ) -> None

    Options:
        Shape variants: the two-kernel path (align + count_and_sort) and the
            single-block small-batch path (T*topk < 1024 and num_experts <= 64),
            which writes no cumsum_buffer; both are covered. With
            pad_sorted_token_ids False and ignore_invalid_expert True the number
            of scattered pairs is runtime-only; that variant returns no-perf.
        Allowed values: block_size > 0; P = sorted_token_ids length.
        Dtypes: topk_ids int32 or int64; every output int32.

    Expected Input Dims from trace:
        [(T, topk), (), (), (P,), (B,), (1,), (num_experts + 1,), (), ()]

    Expected Input type from trace:
        [int, Scalar, Scalar, int, int, int, int, Scalar, Scalar]

    Concrete Inputs[1] = num_experts
    Concrete Inputs[2] = block_size
    Concrete Inputs[7] = pad_sorted_token_ids
    Concrete Inputs[8] = ignore_invalid_expert

    Roofline -- FLOPs (integer ops):
        2 * pairs + num_experts,  pairs = T * topk
        Counts: one histogram increment and one scatter-rank increment per
        pair, one round-up per expert. Leaves out: the scan and the
        binary search per block.

    Roofline -- bytes moved:
        bytes_read_ids     = pairs * bpe(topk_ids)
        bytes_write_sorted = (P if pad_sorted_token_ids else pairs) * 4
        bytes_write_blocks = min(B, ceil(pairs / block_size)) * 4
        bytes_write_cumsum = (num_experts + 1) * 4   (0 on the small-batch path)
        bytes_write_total  = 4
        Total              = sum of the above

    Notes:
        The written expert-block count is runtime-only (num_tokens_post_pad /
        block_size); ceil(pairs / block_size) is its lower bound, so the model
        never over-predicts it. The kernel reads topk_ids twice (count and
        scatter); the model counts one read. compute precision is None (no
        floating-point math).

    Vendor roofline reference:
        sglang/test/kernels/moe_align.py (correctness only, no roofline)
    """

    category = "MoE_aux"
    bwd_category = None
    sheet_category = "MoE_aux"

    def __init__(self, event, arch=None):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        args = event.get("args") or {}
        dims = args.get("Input Dims") or []
        types = args.get("Input type") or []
        concrete = args.get("Concrete Inputs") or []
        details = {}
        if len(dims) < 7 or len(concrete) < 9 or not dims[0] or not dims[3]:
            return add_logical_batch_size(details, event)
        try:
            num_experts = int(concrete[1])
            block_size = int(concrete[2])
        except (TypeError, ValueError):
            return add_logical_batch_size(details, event)
        pairs = prod(dims[0])
        details.update(
            {
                "pairs": pairs,
                "num_experts": num_experts,
                "block_size": block_size,
                "sorted_len": dims[3][0],
                "max_blocks": dims[4][0] if dims[4] else None,
                "pad_sorted_token_ids": str(concrete[7]).strip() == "True",
                "ignore_invalid_expert": str(concrete[8]).strip() == "True",
                "small_batch": pairs < 1024 and num_experts <= 64,
                "ids_bpe": name2bpe(types[0]) if types else None,
            }
        )
        return add_logical_batch_size(details, event)

    def flops(self):
        pairs = self.param_details.get("pairs")
        num_experts = self.param_details.get("num_experts")
        if not pairs or not num_experts:
            return None
        return 2 * pairs + num_experts

    def bytes(self):
        p = self.param_details
        pairs, block = p.get("pairs"), p.get("block_size")
        if not pairs or not block or not p.get("ids_bpe"):
            return None
        if not dense_counted_tensor(self.event, (0, 3)):
            return None
        if p["pad_sorted_token_ids"]:
            sorted_elems = p["sorted_len"]
        elif p["ignore_invalid_expert"]:
            return None
        else:
            sorted_elems = pairs
        blocks = (pairs + block - 1) // block
        if p.get("max_blocks"):
            blocks = min(blocks, p["max_blocks"])
        cumsum_elems = 0 if p["small_batch"] else p["num_experts"] + 1
        return (
            pairs * p["ids_bpe"] + sorted_elems * 4 + blocks * 4 + cumsum_elems * 4 + 4
        )

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for MoE align is not defined.")

    def bytes_bwd(self):
        raise NotImplementedError("Backward pass for MoE align is not defined.")

    def get_compute_precision(self):
        return None

    def get_maf_type(self):
        return "vector"


def _optional_tensor_bytes(dims, types, index):
    if len(dims) <= index or not dims[index] or prod(dims[index]) <= 0:
        return 0
    if index >= len(types):
        return None
    bpe = name2bpe(types[index])
    if bpe is None:
        return None
    return prod(dims[index]) * bpe


class compact_a4_experts:
    """Perf model for ``launcher_shapes::compact_a4_experts`` (Muse-Spark MXFP4
    MoE), the shape-profiler cpu_op. It covers the whole op, so the report emits
    one row for all of its kernels. The launcher fires three kernels:
    ``_route_quant_a4`` (quantize activations + route) and two ``_expert_a4``
    GEMMs (gate+up with SwiGLU, then down). fp4 activations x fp4 expert weights
    with e8m0 MX scales, bf16 output. Weight-/bandwidth-bound.

    Launcher Input Dims / type:
        0 act         [num_tokens, hidden]              bf16
        1 ids         [num_tokens, top_k]               int
        2 w1 (gate+up)[num_experts, 2*inter, hidden/2]  fp4 (uint8-packed)
        3 w2 (down)   [num_experts, hidden, inter/2]    fp4
        4 w1 scale    [num_experts, 2*inter, hidden/32] e8m0
        5 w2 scale    [num_experts, hidden, inter/32]   e8m0
        6 act_q       [num_tokens, hidden/2]            fp4
        7 act scale   [num_tokens, hidden/32]           e8m0

    num_rows = num_tokens * top_k.
    FLOPs (the two expert GEMMs; ``_route_quant_a4`` is elementwise, negligible):
        2 * num_rows * hidden * (2*inter + inter).
    Bytes -- summed over the three kernels:
        route_quant  read bf16 act, write fp4 act_q + e8m0 scale  (only when the
                     activations are actually quantized -- else it just routes)
        gate+up      read act_q+scale, read active w1+scale, write intermediate
        down         read intermediate, read active w2+scale, write bf16 output
    Per-expert weights are discounted to the active experts (E_active,
    uniform-routing estimate), since only routed experts' weights are loaded.
    """

    category = "MoE_unfused"
    bwd_category = None

    def __init__(self, event, arch=None):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        try:
            dims = event["args"]["Input Dims"]
            types = event["args"]["Input type"]
            num_tokens, hidden = dims[0][0], dims[0][1]
            top_k = dims[1][1]
            num_experts = dims[2][0]
            two_inter = dims[2][1]
            return {
                "num_tokens": num_tokens,
                "hidden": hidden,
                "top_k": top_k,
                "num_experts": num_experts,
                "two_inter": two_inter,
                "inter": two_inter // 2,
                "num_rows": num_tokens * top_k,
                "dims": dims,
                "types": types,
            }
        except (IndexError, KeyError, TypeError):
            return {"_no_perf": True}

    def flops(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        rows, hidden, two_inter, inter = (
            p["num_rows"],
            p["hidden"],
            p["two_inter"],
            p["inter"],
        )
        return 2 * rows * hidden * (two_inter + inter)

    def bytes(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        dims, types = p["dims"], p["types"]
        topk, M = p["top_k"], p["num_tokens"]
        rows, inter, hidden = p["num_rows"], p["inter"], p["hidden"]
        E = p["num_experts"] * 8  # TEMPORARY HARDCODE: this trace is typically run with EP=8. Scaling local shards -> global shards  # fmt: skip
        # Only the routed experts' weights are read from HBM (uniform-routing
        # estimate of the active fraction).
        active = (1 - ((E - topk) / E) ** M) if E else 1.0

        # Bytes of each recorded operand (layout: 0 act, 2 w1, 3 w2, 4 w1_scale,
        # 5 w2_scale, 6 act_q, 7 act_scale).
        bpe = [name2bpe(t) or 0 for t in types]
        act = prod(dims[0]) * bpe[0]  # bf16 activations
        act_q = prod(dims[6]) * bpe[6]  # quantized fp4 activations
        act_scale = prod(dims[7]) * bpe[7]  # e8m0 activation scale
        w1 = prod(dims[2]) * bpe[2]  # gate+up weight (fp4)
        w1_scale = prod(dims[4]) * bpe[4]
        w2 = prod(dims[3]) * bpe[3]  # down weight (fp4)
        w2_scale = prod(dims[5]) * bpe[5]
        out = rows * hidden * (bpe[0] or 2)  # bf16 output
        # Intermediate (gate+up output re-quantized to fp4 + scale): scale the
        # quantized activations from [num_tokens, hidden] to [num_rows, inter].
        interm = (
            (act_q + act_scale) * (rows / M) * (inter / hidden) if M and hidden else 0.0
        )

        total = 0.0
        # route_quant: quantize activations (bf16 -> fp4 + scale), only when the
        # input is higher precision than the quantized form (else it just routes).
        if bpe[6] and bpe[0] > bpe[6]:
            total += act + act_q + act_scale  # read bf16 act, write fp4 act_q + scale
        # gate+up: read quantized act + active w1, write intermediate
        total += act_q + act_scale + active * (w1 + w1_scale) + interm
        # down: read intermediate + active w2, write bf16 output
        total += interm + active * (w2 + w2_scale) + out
        return total

    def get_compute_precision(self):
        if self.param_details.get("_no_perf"):
            return None
        return torch_dtype_map("mxfp4")

    def get_maf_type(self):
        return "matrix"

    def flops_bwd(self):
        raise NotImplementedError("Backward not defined for compact_a4_experts.")

    def bytes_bwd(self):
        raise NotImplementedError("Backward not defined for compact_a4_experts.")
