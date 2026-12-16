###############################################################################
# Copyright (c) 2024 - 2025 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Activation / quantization test harnesses for ``validate_perf_model``.

The "other" category bucket covers gated activations (silu/gelu *and_mul*),
the aiter dynamic per-token FP8 quant, and the vLLM Triton group-quant
variant that don't naturally fit gemm/moe/attention/rmsnorm.
"""

# NOTE: torch is imported lazily inside each function so that this module can
# be imported by the parent process for argv-building without paying the cost
# (and side effects) of importing torch.

from ._dtypes import resolve_dtype as _resolve_dtype

# ---------------------------------------------------------------------------
# Activation _and_mul kernels (SwiGLU-style: input [M, 2N] -> out [M, N])
# ---------------------------------------------------------------------------


def _activation_and_mul(
    fn_name,
    M,
    N,
    in_dtype="bf16",
    out_dtype="bf16",
):
    """Generic ``aiter.<fn_name>(out, inp)`` driver for SwiGLU-style activations.

    Allocates ``inp`` of shape ``[M, 2 * N]`` (gate || up) and ``out`` of
    shape ``[M, N]`` then invokes ``aiter.<fn_name>`` with the (out, inp)
    signature used by aiter's elementwise activations.
    """
    import torch
    import aiter

    in_t = _resolve_dtype(in_dtype)
    out_t = _resolve_dtype(out_dtype)

    device = "cuda"
    print(
        f"test: {fn_name} M={M} N={N} in={in_dtype} out={out_dtype}",
        flush=True,
    )
    fn = getattr(aiter, fn_name)

    inp = torch.randn(M, 2 * N, dtype=in_t, device=device)
    out = torch.empty(M, N, dtype=out_t, device=device)

    def call():
        fn(out, inp)

    return call


def test_silu_and_mul(M, N, in_dtype="bf16", out_dtype="bf16", **_):
    """``aiter.silu_and_mul`` (SwiGLU gate*up).

    Kernel supports BF16 / FP16 input and BF16 / FP16 / FP32 output (with
    upcast accumulation). Production deployments use BF16 in / BF16 out.
    """
    return _activation_and_mul(
        "silu_and_mul",
        M,
        N,
        in_dtype=in_dtype,
        out_dtype=out_dtype,
    )


def test_gelu_and_mul(M, N, in_dtype="bf16", out_dtype="bf16", **_):
    """``aiter.gelu_and_mul`` (GeGLU)."""
    return _activation_and_mul(
        "gelu_and_mul",
        M,
        N,
        in_dtype=in_dtype,
        out_dtype=out_dtype,
    )


def test_gelu_tanh_and_mul(M, N, in_dtype="bf16", out_dtype="bf16", **_):
    """``aiter.gelu_tanh_and_mul`` (tanh-approximated GeGLU)."""
    return _activation_and_mul(
        "gelu_tanh_and_mul",
        M,
        N,
        in_dtype=in_dtype,
        out_dtype=out_dtype,
    )


# ---------------------------------------------------------------------------
# Quantization kernels
# ---------------------------------------------------------------------------


def test_dynamic_per_token_scaled_quant(
    M,
    N,
    in_dtype="bf16",
    out_dtype="fp8",
    scale_dtype="fp32",
    **_,
):
    """``aiter.dynamic_per_token_scaled_quant`` (per-token FP8 quantization).

    Parameters
    ----------
    in_dtype : {"bf16", "fp16"}
    out_dtype : {"fp8"}
        FP8 output. Storage selected by the active aiter dtype namespace
        (``float8_e4m3fnuz`` on gfx942, ``float8_e4m3fn`` on gfx950).
    scale_dtype : {"fp32"}
        Per-token scale dtype.
    """
    import torch
    import aiter

    in_t = _resolve_dtype(in_dtype)
    out_t = _resolve_dtype(out_dtype)
    scl_t = _resolve_dtype(scale_dtype)

    device = "cuda"
    print(
        f"test: dynamic_per_token_scaled_quant M={M} N={N} "
        f"in={in_dtype} out={out_dtype}",
        flush=True,
    )

    inp = torch.randn(M, N, dtype=in_t, device=device)
    out = torch.empty(M, N, dtype=out_t, device=device)
    scales = torch.empty(M, 1, dtype=scl_t, device=device)

    def call():
        aiter.dynamic_per_token_scaled_quant(out, inp, scales)

    return call


def test_vllm_triton_group_quant_fp8(
    M,
    N,
    in_dtype="bf16",
    out_dtype="fp8",
    scale_dtype="fp32",
    group_size=128,
    **_,
):
    """``vllm::triton_per_token_group_quant_fp8`` (Triton FP8 group quant).

    Parameters
    ----------
    in_dtype : {"bf16", "fp16"}
    out_dtype : {"fp8"}
        FP8 output. Storage selected by the active aiter dtype namespace.
    scale_dtype : {"fp32"}
    group_size : int (default 128). Last-dim chunking for the per-group
        scales.
    """
    import torch
    from vllm.model_executor.layers.quantization.utils import fp8_utils  # noqa: F401

    in_t = _resolve_dtype(in_dtype)
    _resolve_dtype(out_dtype)  # validate

    device = "cuda"
    print(
        f"test: vllm_triton_group_quant_fp8 M={M} N={N} group_size={group_size} "
        f"in={in_dtype} out={out_dtype}",
        flush=True,
    )

    x = torch.randn(M, N, dtype=in_t, device=device)
    fn = torch.ops.vllm.triton_per_token_group_quant_fp8

    def call():
        return fn(x, group_size)

    return call


# ---------------------------------------------------------------------------
# fused_flatten_mxfp4_quant  — SGLang triton fused flatten + MXFP4 quant
# ---------------------------------------------------------------------------


def test_fused_flatten_mxfp4_quant(
    M,
    N,
    in_dtype="bf16",
    group_size=128,
    **_,
):
    """SGLang triton fused flatten + MXFP4 quantization kernel.

    Accepts a 3-D input ``[M, N // group_size, group_size]`` (or equivalently
    the reshaped 2-D ``[M, N]``), quantizes each group to 4-bit MXFP4, and
    emits FP4x2-packed output plus per-group FP32 scales.

    Parameters
    ----------
    M : int
        Token count.
    N : int
        Hidden dimension (must be divisible by group_size).
    in_dtype : {"bf16", "fp16"}
    group_size : int (default 128)
    """
    import torch

    in_t = _resolve_dtype(in_dtype)
    device = "cuda"

    if N % group_size != 0:
        raise ValueError(f"N ({N}) must be divisible by group_size ({group_size})")

    N1 = N // group_size
    N2 = group_size

    print(
        f"test: fused_flatten_mxfp4_quant M={M} N={N} group_size={group_size} "
        f"in={in_dtype}",
        flush=True,
    )

    x = torch.randn(M, N1, N2, dtype=in_t, device=device)

    try:
        import sgl_kernel

        _fn = sgl_kernel.fused_mxfp4_quant

        def _call():
            return _fn(x)  # noqa: E731

    except (ImportError, AttributeError):
        try:
            from aiter.triton import fused_flatten_mxfp4_quant as _triton_fn

            def _call():
                return _triton_fn(x)  # noqa: E731

        except (ImportError, AttributeError) as exc:
            raise ImportError(
                "Neither sgl_kernel.fused_mxfp4_quant nor "
                "aiter.triton.fused_flatten_mxfp4_quant is available."
            ) from exc

    return _call


def test_vllm_qwen4_ple_conv(
    M,
    N,
    K,
    dilation,
    num_reqs=None,
    ple_mode="decode",
    spec_query_len=1,
    token_map=0,
    fuse_residual=1,
    in_dtype="bf16",
    **_,
):
    """vLLM Qwen4 n-gram embedding short conv (``ple_conv``, Triton).

    M is the token count, N the channels, K the kernel size. Decode runs one
    token per request; prefill splits the M tokens evenly over ``num_reqs``
    requests; spec runs ``spec_query_len`` tokens for each of ``num_reqs``
    requests. Every request has an initial state in its own slot of a
    [slots, C, W] pool view with channel stride 1, the vLLM cache layout.
    ``token_map`` makes the inputs a 2M-row batch whose odd rows belong to
    another launch, read through token_indices as in a mixed batch;
    ``fuse_residual=0`` drops outer_residual.
    """
    import torch
    from vllm.models.qwen4_exp.common.ops.ple import ple_conv
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    if ple_mode not in ("decode", "prefill", "spec"):
        raise ValueError(f"unknown ple_conv mode {ple_mode!r}")
    dt = _resolve_dtype(in_dtype)
    device = "cuda"
    reqs = M if ple_mode == "decode" else num_reqs
    q = spec_query_len if ple_mode == "spec" else 1
    if ple_mode == "spec" and M != reqs * q:
        raise ValueError(f"spec needs M = num_reqs * spec_query_len, got {M}")
    width = (K - 1) * dilation + q - 1
    print(
        f"test: ple_conv mode={ple_mode} M={M} N={N} K={K} dilation={dilation} "
        f"reqs={reqs} q={q} token_map={token_map} fuse={fuse_residual}",
        flush=True,
    )

    rows = 2 * M if token_map else M
    x = torch.randn(rows, N, dtype=dt, device=device)
    residual = torch.randn(rows, N, dtype=dt, device=device)
    outer_residual = (
        torch.randn(rows, N, dtype=dt, device=device) if fuse_residual else None
    )
    weights = torch.randn(N, K, dtype=dt, device=device)
    pool = torch.randn(reqs + 1, width, N, dtype=dt, device=device)
    conv_state = pool.transpose(1, 2)
    slots = [s for s in range(reqs + 1) if s != NULL_BLOCK_ID][:reqs]
    state_indices = torch.tensor(slots, dtype=torch.int32, device=device)
    kwargs = {"mode": ple_mode, "dilation": dilation}
    if token_map:
        kwargs["token_indices"] = torch.arange(
            0, rows, 2, dtype=torch.int32, device=device
        )
    if ple_mode == "spec":
        kwargs["query_start_loc"] = torch.arange(
            0, M + 1, q, dtype=torch.int32, device=device
        )
        kwargs["num_accepted_tokens"] = torch.randint(
            1, q + 1, (reqs,), dtype=torch.int32, device=device
        )
        kwargs["spec_query_len"] = q
    else:
        kwargs["has_initial_states"] = torch.ones(reqs, dtype=torch.bool, device=device)
    if ple_mode == "prefill":
        lens = [M // reqs + (1 if r < M % reqs else 0) for r in range(reqs)]
        qsl = [0]
        for n in lens:
            qsl.append(qsl[-1] + n)
        kwargs["query_start_loc"] = torch.tensor(qsl, dtype=torch.int32, device=device)

    def call():
        ple_conv(
            x, residual, conv_state, weights, state_indices, outer_residual, **kwargs
        )

    return call
