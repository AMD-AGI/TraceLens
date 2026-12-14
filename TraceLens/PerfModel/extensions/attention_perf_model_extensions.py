###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Performance models for pseudo-op extensions.
"""

from TraceLens.PerfModel import perf_model
from TraceLens.PerfModel.utils import (
    dense_counted_tensor,
    name2bpe,
    torch_dtype_map,
)
from TraceLens.TraceUtils.utils.annotation_utils import (
    IterationAnnotation,
    add_logical_batch_size,
)
import math


class InferenceAttention:
    """
    Base class for Unified Attention operations.

    Unified Attention operations combine the entire attention computation
    (query, key, value, output) into a single kernel launch.

    Subclasses only need to implement ``get_param_details`` to extract
    parameters from their framework-specific event format. The returned
    dict must contain at least the keys listed in ``REQUIRED_PARAM_KEYS``.

    **No perf estimate:** If parsing fails, :meth:`get_param_details` returns
    :meth:`no_perf_param_details` (includes ``_no_perf: True``). In that case
    :meth:`flops`, :meth:`bytes`, and :meth:`get_compute_precision` return
    ``None``. Subclasses that extend the parent dict should return early when
    ``params.get("_no_perf")`` is true.
    """

    category = "InferenceAttention"
    bwd_category = None

    REQUIRED_PARAM_KEYS = (
        "B",
        "N_Q",
        "H_Q",
        "N_KV",
        "H_KV",
        "d_h_qk",
        "d_h_v",
        "c_sq",
        "c_sk",
        "c_sqsq",
        "c_sqsk",
        "g_sq",
        "g_sk",
        "g_sqsq",
        "g_sqsk",
    )

    def __init__(self, event, arch=None):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)
        self.B = self.param_details["B"]
        self.N_Q = self.param_details["N_Q"]
        self.H_Q = self.param_details["H_Q"]
        self.N_KV = self.param_details["N_KV"]
        self.H_KV = self.param_details["H_KV"]
        self.d_h_qk = self.param_details["d_h_qk"]
        self.d_h_v = self.param_details["d_h_v"]

    @staticmethod
    def no_perf_param_details():
        """Placeholder params when annotation/inputs cannot be parsed; disables FLOPs/bytes."""
        return {
            "B": 1,
            "N_Q": 0,
            "H_Q": 0,
            "N_KV": 0,
            "H_KV": 0,
            "d_h_qk": 0,
            "d_h_v": 0,
            "c_sq": 0,
            "c_sk": 0,
            "c_sqsq": 0,
            "c_sqsk": 0,
            "g_sq": 0,
            "g_sk": 0,
            "g_sqsq": 0,
            "g_sqsk": 0,
            "dropout": 0.0,
            "causal": False,
            "flash_impl": True,
            "dtype_Q": None,
            "_no_perf": True,
        }

    @staticmethod
    def _parse_chunk_stats(annotation):
        """context/generation sq-sk aggregates; raises if not a full sq/sk annotation."""
        return IterationAnnotation(annotation).chunk_stats()

    @staticmethod
    def _row_fraction(rows, stats):
        """Share of ``c_sq + g_sq`` covered by a launch that handles one row chunk."""
        total = stats["c_sq"] + stats["g_sq"]
        if not rows or not total:
            return 1.0
        return min(rows / total, 1.0)

    @staticmethod
    def _causal_kv_pairs(stats, topk=None):
        """(query, key) pairs a causal scorer visits, from the sq/sk aggregates.

        Accepts ``topk`` for sparse attention: each row then counts at most topk
        keys.
        """
        if topk is None:
            return sum(
                stats[f"{p}_sqsk"] - (stats[f"{p}_sqsq"] - stats[f"{p}_sq"]) // 2
                for p in ("c", "g")
            )
        total = 0.0
        for p in ("c", "g"):
            sq, sqsq, sqsk = stats[f"{p}_sq"], stats[f"{p}_sqsq"], stats[f"{p}_sqsk"]
            if not sq:
                continue
            n = max(1, round(sq * sq / sqsq))  # requests, uniform
            q, k = sq / n, sqsk / sq  # rows and context keys per request
            first = k - q + 1  # keys the first row sees
            uncapped = max(min(k, topk - 1) - first + 1, 0)  # rows below topk
            total += n * (
                uncapped * first + uncapped * (uncapped - 1) / 2 + (q - uncapped) * topk
            )
        return round(total)

    @staticmethod
    def get_param_details(event):
        try:
            annotation = str(event.get("annotation"))
            stats = InferenceAttention._parse_chunk_stats(annotation)
            c_sq = stats["c_sq"]
            c_sk = stats["c_sk"]
            c_sqsq = stats["c_sqsq"]
            c_sqsk = stats["c_sqsk"]
            g_sq = stats["g_sq"]
            g_sk = stats["g_sk"]
            g_sqsq = stats["g_sqsq"]
            g_sqsk = stats["g_sqsk"]

            input_dims = event["args"]["Input Dims"]
            q_shape, k_shape = input_dims[0], input_dims[1]
            N_Q, H_Q, d_h_qk = q_shape
            N_KV, H_KV, d_h_v = k_shape[-3:]
            input_types = event["args"]["Input type"]
            dtype_Q = input_types[0]

            propagated_kv = (event.get("attention_perf_meta") or {}).get(
                "k_cache_dtype"
            )
            dtype_KV = (
                propagated_kv
                if propagated_kv
                else (input_types[1] if len(input_types) > 1 else dtype_Q)
            )
            return {
                "B": 1,
                "N_Q": N_Q,
                "H_Q": H_Q,
                "H_V": H_KV,
                "H_K": H_KV,
                "N_KV": N_KV,
                "H_KV": H_KV,
                "d_h_qk": d_h_qk,
                "d_h_v": d_h_v,
                "dropout": 0.0,
                "causal": False,
                "flash_impl": True,
                "c_sq": c_sq,
                "c_sk": c_sk,
                "c_sqsq": c_sqsq,
                "c_sqsk": c_sqsk,
                "g_sq": g_sq,
                "g_sk": g_sk,
                "g_sqsq": g_sqsq,
                "g_sqsk": g_sqsk,
                "dtype_Q": dtype_Q,
                "dtype_KV": dtype_KV,
            }
        except (NotImplementedError, ValueError, IndexError, KeyError, TypeError):
            return InferenceAttention.no_perf_param_details()

    # ------------------------------------------------------------------
    # Static helpers – reusable across subclasses
    # ------------------------------------------------------------------

    @staticmethod
    def flops_func(H_Q, d_h_qk, d_h_v, c_sqsk, c_sqsq, g_sqsk):
        """Calculate attention FLOPs for chunked-prefill + generation.

        Considers non-causal attention between the current and previous
        chunks and causal attention within the current chunk.

        Args:
            H_Q: Number of query heads.
            d_h_qk: Head dimension for Q/K.
            d_h_v: Head dimension for V.
            c_sqsk: Sum-of-products sq*sk across context requests.
            c_sqsq: Sum-of-products sq*sq across context requests (causal part).
            g_sqsk: Sum-of-products sq*sk across generation requests.
        """
        ctx_flops_qk = H_Q * (2 * c_sqsk * d_h_qk)
        ctx_flops_pv = H_Q * (2 * c_sqsk * d_h_v)
        ctx_flops_qk -= H_Q * (1 * c_sqsq * d_h_qk)
        ctx_flops_pv -= H_Q * (1 * c_sqsq * d_h_v)

        gen_flops_qk = H_Q * (2 * g_sqsk * d_h_qk)
        gen_flops_pv = H_Q * (2 * g_sqsk * d_h_v)

        return ctx_flops_qk + ctx_flops_pv + gen_flops_qk + gen_flops_pv

    @staticmethod
    def bytes_func(
        B,
        H_Q,
        H_KV,
        d_h_qk,
        d_h_v,
        c_sq,
        c_sk,
        g_sq,
        g_sk,
        bytes_per_element,
        bytes_per_element_KV=None,
    ):
        """Calculate bytes moved for attention (context + generation).

        Args:
            B: Batch size.
            H_Q / H_KV: Number of query / key-value heads.
            d_h_qk / d_h_v: Head dimensions for Q-K / V.
            c_sq / c_sk: Aggregate sequence lengths for context Q / KV.
            g_sq / g_sk: Aggregate sequence lengths for generation Q / KV.
            bytes_per_element: Bytes per Q / output / current-chunk K-V element.
            bytes_per_element_KV: Bytes per cached K / V element. Defaults to
                ``bytes_per_element`` (e.g. when KV-cache dtype matches Q).
        """
        if bytes_per_element_KV is None:
            bytes_per_element_KV = bytes_per_element
        ctx_elems_q = (
            B * c_sq * H_Q * d_h_qk  # Q read
            + B * c_sq * H_Q * d_h_v  # output write
            + B * c_sq * H_KV * d_h_qk  # K read (current chunk, Q-dtype)
            + B * c_sq * H_KV * d_h_v  # V read (current chunk, Q-dtype)
        )
        ctx_elems_kv = (
            B * (c_sk - c_sq) * H_KV * d_h_qk  # K read (cached, KV-dtype)
            + B * (c_sk - c_sq) * H_KV * d_h_v  # V read (cached, KV-dtype)
        )
        gen_elems_q = (
            B * g_sq * H_Q * d_h_qk
            + B * g_sq * H_Q * d_h_v
            + B * g_sq * H_KV * d_h_qk  # K read (current token, Q-dtype)
            + B * g_sq * H_KV * d_h_v  # V read (current token, Q-dtype)
        )
        gen_elems_kv = (
            B * (g_sk - g_sq) * H_KV * d_h_qk  # K read (cached, KV-dtype)
            + B * (g_sk - g_sq) * H_KV * d_h_v  # V read (cached, KV-dtype)
        )

        return (ctx_elems_q + gen_elems_q) * bytes_per_element + (
            ctx_elems_kv + gen_elems_kv
        ) * bytes_per_element_KV

    # ------------------------------------------------------------------
    # Instance methods – work for any subclass with valid param_details
    # ------------------------------------------------------------------

    def _cap_gen_kv(self, value):
        """Cap a generation KV aggregate to the sliding window.

        Opt-in via ``param_details["sliding_window"]`` (W). Generation (decode)
        tokens have ``sq = 1``, so each attends to ``min(ctx_i, W)`` KV tokens.
        With only aggregates available (``g_sk = Σ ctx``, ``g_sq = #requests``),
        ``Σ min(ctx_i, W)`` is approximated by ``min(value, g_sq * W)`` -- exact
        when all contexts are on one side of W (typical in steady-state decode),
        an upper bound otherwise. No-op when ``sliding_window`` is unset or <= 0,
        so non-windowed attention models are unaffected.
        """
        w = self.param_details.get("sliding_window")
        if w and w > 0 and self.param_details.get("g_sq"):
            return min(value, self.param_details["g_sq"] * w)
        return value

    def _require_annotation_stats(self):
        """Raise when the step annotation has no query tokens (c_sq == g_sq == 0)."""
        if self.param_details["c_sq"] == 0 and self.param_details["g_sq"] == 0:
            raise NotImplementedError(
                "Attention perf model for decode phase requires custom annotations"
            )

    def flops(self):
        if self.param_details.get("_no_perf"):
            return None
        self._require_annotation_stats()
        return self.flops_func(
            self.H_Q,
            self.d_h_qk,
            self.d_h_v,
            self.param_details["c_sqsk"],
            self.param_details["c_sqsq"],
            self._cap_gen_kv(self.param_details["g_sqsk"]),
        )

    def _resolve_bytes_per_element(self, bytes_per_element, kv_bytes_per_element):
        """Fill in ``(bytes_per_element, kv_bytes_per_element)`` from the trace.

        The same rule as ``SDPA._resolve_bytes_per_element``. A caller who
        passes ``bytes_per_element`` and no KV width gets one width for every
        tensor. A caller who passes neither gets the widths the trace records
        (``dtype_Q`` and ``dtype_KV``), or 2 bytes where it records none. A
        KV width alone overrides only the traced KV width.
        """
        if bytes_per_element is not None:
            return bytes_per_element, kv_bytes_per_element
        q_bpe = name2bpe(self.param_details.get("dtype_Q")) or 2
        if kv_bytes_per_element is not None:
            return q_bpe, kv_bytes_per_element
        dtype_kv = self.param_details.get("dtype_KV")
        return q_bpe, (name2bpe(dtype_kv) if dtype_kv else None) or q_bpe

    def bytes(self, bytes_per_element=None, kv_bytes_per_element=None):
        if self.param_details.get("_no_perf"):
            return None
        bpe, bpe_kv = self._resolve_bytes_per_element(
            bytes_per_element, kv_bytes_per_element
        )
        return self.bytes_func(
            self.B,
            self.H_Q,
            self.H_KV,
            self.d_h_qk,
            self.d_h_v,
            self.param_details["c_sq"],
            self.param_details["c_sk"],
            self.param_details["g_sq"],
            self._cap_gen_kv(self.param_details["g_sk"]),
            bpe,
            bpe_kv,
        )

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for attention is not defined.")

    def bytes_bwd(self):
        raise NotImplementedError("Backward pass for attention is not defined.")

    def get_compute_precision(self):
        if self.param_details.get("_no_perf"):
            return None
        dtype = self.param_details.get("dtype_Q", None)
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        return "matrix"


class _V4PagedDecodeBase(InferenceAttention):
    """Base perf model for the DeepSeek-V4 sparse paged-decode pseudo ops.

    Decode-only kernel: context aggregates (``c_*``) are zeroed so only the
    generation (``g_*``) terms remain, and KV cache is modeled as bf16. Per-mode KV span (``sliding_window``) is set by ``MODE``:
    ``swa`` = window, ``csa`` = window + min(ctx / CSA stride, index_topk)
    compressed slots, ``hca`` = window + hierarchical-compressed history.
    """

    MODE = "swa"

    CSA_COMPRESS_STRIDE = 4
    HCA_COMPRESS_STRIDE = 128

    # Hardcoded per-variant scalars not recoverable from a single decode op:
    #   index_topk = sparse indexer budget, window = sliding-window size,
    #   n_heads = global query-head count (H_Q fallback = n_heads // tp),
    #   d_h = head dim fallback.
    _CONFIGS = {
        "DeepSeek-V4-Pro": {
            "index_topk": 1024,
            "window": 128,
            "n_heads": 128,
            "d_h": 512,
        },
        "DeepSeek-V4-Flash": {
            "index_topk": 512,
            "window": 128,
            "n_heads": 64,
            "d_h": 512,
        },
    }

    @classmethod
    def _config_for(cls, model_name):
        """Config for a DeepSeek-V4 variant (substring match, Flash fallback)."""
        if model_name:
            for key, cfg in cls._CONFIGS.items():
                if key.lower() in str(model_name).lower():
                    return cfg
        return cls._CONFIGS["DeepSeek-V4-Flash"]

    @classmethod
    def get_param_details(cls, event):
        try:
            args = event.get("args") or {}
            annotation = str(event.get("annotation"))
            stats = InferenceAttention._parse_chunk_stats(annotation)

            # Decode-only kernel: drop any context (prefill) aggregates
            stats["c_sq"] = stats["c_sk"] = stats["c_sqsq"] = stats["c_sqsk"] = 0

            model_name = args.get("v4_model_name")
            cfg = cls._config_for(model_name)

            H_Q = args.get("v4_H_Q")
            if not H_Q:
                tp = args.get("v4_tp") or 1
                H_Q = max(1, cfg["n_heads"] // int(tp))
            d_h = args.get("v4_d_h") or cfg["d_h"]
            H_Q = int(H_Q)
            d_h = int(d_h)

            N_Q = stats["g_sq"]
            dims = args.get("Input Dims") or []
            if dims and dims[0] and len(dims[0]) >= 1:
                N_Q = dims[0][0] or N_Q

            window = int(args.get("v4_window") or cfg["window"])
            index_topk = int(args.get("v4_index_topk") or cfg["index_topk"])
            sliding_window = cls._sliding_window(stats, window, index_topk)

            return {
                "B": 1,
                "N_Q": N_Q,
                "H_Q": H_Q,
                "H_V": 1,
                "H_K": 1,
                "N_KV": stats["g_sk"],
                "H_KV": 1,  # single MLA-absorbed latent KV head
                "d_h_qk": d_h,
                "d_h_v": d_h,
                "dropout": 0.0,
                "causal": False,
                "flash_impl": True,
                **stats,
                "dtype_Q": "c10::bfloat16",
                "dtype_KV": "c10::bfloat16",  # V4 KV cache modeled as bf16
                "sliding_window": sliding_window,
            }
        except (NotImplementedError, ValueError, IndexError, KeyError, TypeError):
            return InferenceAttention.no_perf_param_details()

    def get_compute_precision(self):
        if self.param_details.get("_no_perf"):
            return None
        return torch_dtype_map("c10::bfloat16")

    @classmethod
    def _sliding_window(cls, stats, window, index_topk):
        """Per-mode cap on the KV span each decode query attends to."""
        if cls.MODE == "csa":
            # CSA attends window + min(ceil(ctx / stride), index_topk) compressed slots per query.
            g_sq = stats.get("g_sq") or 0
            g_sk = stats.get("g_sk") or 0
            if g_sq <= 0:
                return window + index_topk  # saturated fallback (no annotation)
            mean_ctx = g_sk / g_sq
            n_committed = math.ceil(mean_ctx / cls.CSA_COMPRESS_STRIDE)
            return int(window + min(n_committed, index_topk))
        if cls.MODE == "hca":
            g_sq = stats.get("g_sq") or 0
            g_sk = stats.get("g_sk") or 0
            if g_sq <= 0:
                return 0  # uncapped / dense fallback when annotation missing
            mean_ctx = g_sk / g_sq
            return int(window + math.ceil(mean_ctx / cls.HCA_COMPRESS_STRIDE))
        return window  # swa (dense sliding window)


class pseudo_v4_paged_decode_swa(_V4PagedDecodeBase):
    """DeepSeek-V4 dense / sliding-window sparse paged decode."""

    MODE = "swa"


class pseudo_v4_paged_decode_csa(_V4PagedDecodeBase):
    """DeepSeek-V4 compressed sparse attention (CSA) paged decode."""

    MODE = "csa"


class pseudo_v4_paged_decode_hca(_V4PagedDecodeBase):
    """DeepSeek-V4 hierarchical compressed attention (HCA) paged decode."""

    MODE = "hca"


class vllm_sparse_attn_decode(_V4PagedDecodeBase):
    """HBM bytes of the BF16 query and output, the FP8 KV records and their slot indices, and the fp32 split partials written by the partial kernel and read back by the reduce; the page pool is not read.

    Each query reads the rows in its ``main_indptr`` / ``extra_indptr`` ranges,
    so the attended KV comes from the step annotation: ``min(ctx, window)``
    window rows plus ``min(ctx // 4, index_topk)`` CSA rows. Only CSA layers
    (``v4_mode == "csa"``, stamped by the injector) are modeled; HCA and
    SWA-only layers launch the same kernel and are no-perf.
    """

    _KV_RECORD_BYTES = 576
    _INDEX_BYTES = 4
    WINDOW = 128
    INDEX_TOPK = 1024

    @classmethod
    def get_param_details(cls, event):
        try:
            args = event.get("args") or {}
            dims = args.get("Input Dims") or []
            q, partial = dims[0], dims[1]
            tokens, heads, d_h = int(q[0]), int(q[1]), int(q[2])
            block_k = int(args["v4_block_k"])
            if partial[0] != tokens:
                raise ValueError
            if partial[2] == heads:
                splits = int(partial[1])
            elif partial[1] == heads:
                splits = int(partial[2])
            else:
                raise ValueError
            if tokens <= 0 or heads <= 0 or d_h <= 0 or splits <= 0 or block_k <= 0:
                raise ValueError
            if args.get("v4_mode") != "csa":
                raise ValueError
            ann = IterationAnnotation(str(event.get("annotation")))
            if not ann.has_sqsk or ann.g_sq <= 0 or ann.g_sk <= 0:
                raise ValueError
            window = int(args.get("v4_window") or cls.WINDOW)
            index_topk = int(args.get("v4_index_topk") or cls.INDEX_TOPK)
            mean_ctx = int(ann.g_sk // ann.g_sq)
            attended = min(mean_ctx, window) + min(
                mean_ctx // cls.CSA_COMPRESS_STRIDE, index_topk
            )
            live = min(ann.g_sq, tokens)
            details = {
                "B": 1,
                "N_Q": tokens,
                "H_Q": heads,
                "H_V": 1,
                "H_K": 1,
                "N_KV": attended,
                "H_KV": 1,
                "d_h_qk": d_h,
                "d_h_v": d_h,
                "dropout": 0.0,
                "causal": False,
                "flash_impl": True,
                "c_sq": 0,
                "c_sk": 0,
                "c_sqsq": 0,
                "c_sqsk": 0,
                "g_sq": tokens,
                "g_sk": live * attended,
                "g_sqsq": tokens,
                "g_sqsk": live * attended,
                "dtype_Q": "c10::BFloat16",
                "dtype_KV": "c10::Float8_e4m3fn",
                "sliding_window": attended,
                "attended_kv": attended,
                "live_queries": live,
                "num_splits": splits,
                "v4_mode": "csa",
                "window": window,
                "index_topk": index_topk,
            }
            return add_logical_batch_size(details, event)
        except (IndexError, KeyError, TypeError, ValueError):
            return InferenceAttention.no_perf_param_details()

    def bytes(self, bytes_per_element=None):
        if self.param_details.get("_no_perf"):
            return None
        tokens = self.param_details["g_sq"]
        kv_rows = self.param_details["g_sqsk"]
        splits = self.param_details["num_splits"]
        q_bytes = 2 * tokens * self.H_Q * self.d_h_qk * 2
        kv_bytes = kv_rows * (self._KV_RECORD_BYTES + self._INDEX_BYTES)
        # part_m, part_l and part_acc [tokens, splits, H, d]: written, then read by the reduce.
        partial_bytes = 2 * tokens * splits * self.H_Q * (2 + self.d_h_qk) * 4
        return q_bytes + kv_bytes + partial_bytes


class SparseMLAAttention(InferenceAttention):
    """
    Base perf model for top-k sparse MLA attention.

    Each query attends an explicit set of KV slots; every slot is one latent row
    shared by all query heads (no KV heads). Subclasses set
    ``param_details["pairs"]`` (attended (query, slot) pairs), ``d_h_qk`` (latent
    row width, K incl. rope), ``d_h_v``, and ``dtype_Q``, ``dtype_KV`` and
    ``dtype_out`` (an unrecognized dtype gives no bytes), ``kv_rows`` (latent
    rows read: ``pairs`` for one gather per pair, fewer when queries share rows)
    and ``index_bytes`` (slot-index reads; None gives no bytes).

    Roofline -- FLOPs:
        pairs * H_Q * 2 * (d_h_qk + d_h_v)    # QK^T + P.V per pair and head

    Roofline -- bytes moved:
        bytes_read_q   = N_Q * H_Q * d_h_qk * bpe_q
        bytes_read_kv  = kv_rows * d_h_qk * bpe_kv
        bytes_read_idx = index_bytes
        bytes_write    = N_Q * H_Q * d_h_v * bpe_out

    Compute precision: the Q dtype.
    """

    @staticmethod
    def flops_func(pairs, H_Q, d_h_qk, d_h_v):
        """QK^T over d_h_qk plus P.V over d_h_v, per attended (query, slot)
        pair and query head."""
        return pairs * H_Q * 2 * (d_h_qk + d_h_v)

    def flops(self):
        if self.param_details.get("_no_perf"):
            return None
        return self.flops_func(
            self.param_details["pairs"], self.H_Q, self.d_h_qk, self.d_h_v
        )

    def _sparse_bpe(self, bytes_per_element, kv_bytes_per_element):
        """(bpe_q, bpe_kv, bpe_out). An explicit ``bytes_per_element`` sets every
        tensor's width and ``kv_bytes_per_element`` overrides only the KV width
        (the ``SDPA`` rule); unset, each width comes from its traced dtype."""
        p = self.param_details
        if bytes_per_element is not None:
            bpe_q = bpe_out = bpe_kv = bytes_per_element
        else:
            bpe_q = name2bpe(p.get("dtype_Q"))
            bpe_kv = name2bpe(p.get("dtype_KV"))
            bpe_out = name2bpe(p.get("dtype_out"))
        if kv_bytes_per_element is not None:
            bpe_kv = kv_bytes_per_element
        return bpe_q, bpe_kv, bpe_out

    def bytes(self, bytes_per_element=None, kv_bytes_per_element=None):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        bpe_q, bpe_kv, bpe_out = self._sparse_bpe(
            bytes_per_element, kv_bytes_per_element
        )
        if None in (bpe_q, bpe_kv, bpe_out, p["index_bytes"]):
            return None
        return (
            self.N_Q * self.H_Q * self.d_h_qk * bpe_q
            + p["kv_rows"] * self.d_h_qk * bpe_kv
            + p["index_bytes"]
            + self.N_Q * self.H_Q * self.d_h_v * bpe_out
        )

    def get_compute_precision(self):
        if self.param_details.get("_no_perf"):
            return None
        dtype = self.param_details.get("dtype_Q")
        return torch_dtype_map(dtype) if dtype else None


class pa_sparse_prefill_opus_fwd(SparseMLAAttention):
    """Perf model for ``aiter::pa_sparse_prefill_opus_fwd`` (DeepSeek-V4 sparse
    prefill main attention).

        Input Dims[0] = Q                 (N_Q, H_Q, d_h)
        Input Dims[2] = kv_indices_prefix (P_prefix,)   selected history slots
        Input Dims[5] = kv_indices_extend (P_extend,)   in-chunk local-window slots

    ``pairs = P_prefix + P_extend`` is the exact number of (query-token, KV-slot)
    pairs the kernel attends

    Roofline -- FLOPs:
        inherited from SparseMLAAttention:
        pairs * H * 2 * (d_h_qk + d_h_v), with d_h_qk = d_h_v = d_h.
        Counts QK^T and P.V. Leaves out: softmax.

    Roofline -- bytes moved (SparseMLAAttention.bytes, with dtype_out = dtype_Q,
    kv_rows = pairs and index_bytes = 0; the kv_indices reads are not counted):
        bytes_read_q       = N_Q * H * d_h * bpe_q
        bytes_read_kv      = pairs * d_h * bpe_kv      # one gather per pair
        bytes_write_out    = N_Q * H * d_h * bpe_q
        Total              = sum of the above
    """

    @staticmethod
    def get_param_details(event):
        try:
            dims = event["args"]["Input Dims"]
            types = event["args"]["Input type"]
            q_shape = dims[0]
            N_Q, H_Q, d_h = q_shape[0], q_shape[1], q_shape[2]
            pairs = int(dims[2][0]) + int(dims[5][0])
            dtype_Q = types[0]
            dtype_KV = types[1] if len(types) > 1 else dtype_Q
            return {
                "B": 1,
                "N_Q": N_Q,
                "H_Q": H_Q,
                "H_V": 1,
                "H_K": 1,
                "N_KV": pairs,
                "H_KV": 1,  # single MLA-absorbed latent KV head
                "d_h_qk": d_h,
                "d_h_v": d_h,
                "dropout": 0.0,
                "causal": False,
                "flash_impl": True,
                "pairs": pairs,
                "kv_rows": pairs,  # one KV gather per pair
                "index_bytes": 0,  # kv_indices reads not counted
                "dtype_Q": dtype_Q,
                "dtype_KV": dtype_KV,
                "dtype_out": dtype_Q,
            }
        except (ValueError, IndexError, KeyError, TypeError):
            return InferenceAttention.no_perf_param_details()

    def get_compute_precision(self):
        """Compute precision: BF16 (bf16 MFMA), taken from the Q dtype.

        DeepSeek-V4 sparse prefill runs bf16 MFMA (validated against
        ``SQ_INSTS_VALU_MFMA_MOPS_BF16`` counters). Falls back to bf16 if the
        Q dtype is missing from the trace.
        """
        if self.param_details.get("_no_perf"):
            return None
        dtype = self.param_details.get("dtype_Q")
        return torch_dtype_map(dtype) if dtype else torch_dtype_map("c10::bfloat16")


class sglang_triton_sparse_mla_fwd(SparseMLAAttention):
    """
    Performance model for launcher_shapes::_triton_sparse_mla_fwd_splitk and
    launcher_shapes::triton_sparse_mla_decode_splitk.

    Reference implementation:
        python/sglang/srt/layers/attention/dsa/triton_sparse_mla.py
        python/sglang/srt/layers/attention/dsa/triton_sparse_mla_decode.py

    triton_sparse_mla_decode_splitk (EAGLE draft decode) takes the same first
    four inputs and always runs split-K + reduce; its trailing args (kv_splits
    and the optional split-K workspaces) are not read.

    DSA sparse MLA attention: every query row attends only the KV slots its top-k
    index list selects. Each selected slot is one shared MLA latent row (no KV
    heads), read once per query row and shared by all query heads: QK^T over the
    full latent width (nope + rope), softmax, then P.V over the nope width.

    Signature:
        def _triton_sparse_mla_fwd_splitk(
            q_nope: torch.Tensor,   # [0] input, fp8 e4m3 [rows, H, d_nope]
            q_rope: torch.Tensor,   # [1] input, fp8 e4m3 [rows, H, d_rope]
            kv: torch.Tensor,       # [2] input, fp8 e4m3 paged latent cache [slots, 1, d_nope + d_rope]
            indices: torch.Tensor,  # [3] input, int32 [rows, 1, topk] selected slots, -1 padded
            ...                     # scalars (softmax scale, kv_splits, ...)
        ) -> torch.Tensor           # bf16 [rows, H, d_nope]

    Options:
        Shape variants: prefill (rows fill the GPU: one fused kernel) and decode
            (few rows: split-K kernel + reduce kernel). The split-K partials are a
            kernel artifact and are left out; both variants use the same formula.
        Allowed values: d_nope + d_rope == latent width of kv.
        Dtypes (the kernel picks the dot type from the KV cache):
            fp8 KV, raw (d_nope + d_rope)-wide rows: FP8 dots; bf16 q is cast
                to fp8 (the MI300X FNUZ path).
            fp8 KV, scaled fp8_ds_mla rows (656 B: fp8 NoPE, fp32 scales,
                bf16 RoPE tail): dequantized, BF16 dots.
            bf16 KV: BF16 dots.
            Output bf16.

    Expected Input Dims from trace:
        [(rows, H, d_nope), (rows, H, d_rope), (slots, 1, d_nope + d_rope), (rows, 1, topk), ...]
        e.g. [(1362, 16, 512), (1362, 16, 64), (2931584, 1, 576), (1362, 1, 2048)]

    Expected Input type from trace:
        [Float8_e4m3fn, Float8_e4m3fn, Float8_e4m3fn, int]

    Annotation: required. Each query row attends min(topk, keys it can see)
        slots (_causal_kv_pairs with topk). Without a step annotation, or with one
        that has no query tokens, the model reports no perf.

    Roofline -- FLOPs:
        inherited from SparseMLAAttention:
        pairs * H * 2 * (d_h_qk + d_h_v), with d_h_qk = d_nope + d_rope
        and d_h_v = d_nope. Counts QK^T and P.V. Leaves out: softmax, split-K reduction.

    Roofline -- bytes moved (SparseMLAAttention.bytes, with kv_rows, index_bytes
    and dtype_out set here):
        bytes_read_q       = rows * H * (d_nope + d_rope) * bpe_q
        bytes_read_indices = rows * topk * 4
        bytes_read_kv      = kv_rows * kv_row_width * bpe_kv   # 576 raw, 656 scaled
        bytes_write_out    = rows * H * d_nope * bpe_out     # bf16, output_bpe = 2
        Total              = sum of the above

    Notes:
        pairs = attended (query, slot) pairs. kv_rows = min(pairs, KV tokens of
        the step): rows of one request select from a shared pool, so each KV row
        is read at most once.
    """

    @staticmethod
    def get_param_details(event):
        try:
            dims = event["args"]["Input Dims"]
            types = event["args"]["Input type"]
            rows, heads, d_nope = dims[0]
            topk = dims[3][-1]
            # Dot type as the kernel picks it (use_fp8_dot): FP8 only for an fp8 KV
            # cache with raw rows; bf16 KV and scaled (fp8_ds_mla) rows run BF16.
            kv_row_width = dims[2][-1]
            kv_bf16 = name2bpe(types[2]) == 2
            kv_scaled = not kv_bf16 and kv_row_width != d_nope + dims[1][2]
            fp8_dot = not kv_bf16 and not kv_scaled
            stats = InferenceAttention._parse_chunk_stats(str(event.get("annotation")))
            if stats["c_sq"] == 0 and stats["g_sq"] == 0:
                raise ValueError("annotation has no query tokens")
            pairs = min(rows * topk, InferenceAttention._causal_kv_pairs(stats, topk))
            kv_rows = min(pairs, stats["c_sk"] + stats["g_sk"])
            return {
                "B": 1,
                "N_Q": rows,
                "H_Q": heads,
                "N_KV": dims[2][0],
                "H_KV": 1,
                "d_h_qk": d_nope + dims[1][2],
                "d_h_v": d_nope,
                "topk": topk,
                "pairs": pairs,
                "kv_rows": kv_rows,
                "index_bytes": (
                    rows * topk * name2bpe(types[3]) if name2bpe(types[3]) else None
                ),
                "dtype_Q": types[0],
                "dtype_KV": types[2],
                "dtype_out": "c10::BFloat16",
                "kv_row_width": kv_row_width,
                "dtype_compute": "c10::Float8_e4m3fn" if fp8_dot else "c10::BFloat16",
                **stats,
            }
        except (NotImplementedError, ValueError, IndexError, KeyError, TypeError):
            return InferenceAttention.no_perf_param_details()

    def bytes(self, bytes_per_element=None, kv_bytes_per_element=None):
        total = super().bytes(bytes_per_element, kv_bytes_per_element)
        if total is None:
            return None
        # The base reads d_h_qk elements per KV row; a scaled row is wider.
        p = self.param_details
        extra = p["kv_row_width"] - self.d_h_qk
        _, bpe_kv, _ = self._sparse_bpe(bytes_per_element, kv_bytes_per_element)
        return total + p["kv_rows"] * extra * bpe_kv

    def get_compute_precision(self):
        if self.param_details.get("_no_perf"):
            return None
        return torch_dtype_map(self.param_details["dtype_compute"])


class vllm_unified_attention_with_output(InferenceAttention):
    """Attention perf model for vLLM unified_attention_with_output events."""

    pass


class mha_varlen_fwd(InferenceAttention):
    pass


class aiter_fmha_v3_varlen_fwd(InferenceAttention):
    """
    Annotation-aware perf model for ``aiter::fmha_v3_varlen_fwd`` (inference:
    sglang / vLLM).

    Uses the same chunk statistics as :class:`InferenceAttention` (``annotation``
    on the event). Sets ``d_h_v`` from the **v** tensor (``Input Dims[2]``) so MLA
    shapes with differing Q/K vs V head dims are modeled correctly.

    If annotation parsing fails, this class falls back to the core shape-based
    SDPA model so regular training traces still get FLOPs/bytes coverage while
    annotated inference traces use the more accurate per-request sequence stats.
    """

    category = "SDPA_fwd"
    bwd_category = None

    @staticmethod
    def _core_param_details(event):
        params = perf_model.aiter__fmha_v3_varlen_fwd.get_param_details(event).copy()
        params["_fallback_core"] = True
        return params

    def _core_model(self):
        return perf_model.aiter__fmha_v3_varlen_fwd(
            self.event,
            self.arch,
        )

    @staticmethod
    def get_param_details(event):
        params = InferenceAttention.get_param_details(event)
        if params.get("_no_perf"):
            try:
                return aiter_fmha_v3_varlen_fwd._core_param_details(event)
            except (ValueError, IndexError, KeyError, TypeError):
                return params
        args = event.get("args") or {}
        dims = args.get("Input Dims") or []
        if len(dims) > 2 and len(dims[2]) >= 1:
            params["d_h_v"] = dims[2][-1]
        return params

    def flops(self):
        if self.param_details.get("_fallback_core"):
            return self._core_model().flops()
        return super().flops()

    def bytes(self, bytes_per_element=None, kv_bytes_per_element=None):
        if self.param_details.get("_fallback_core"):
            return self._core_model().bytes(bytes_per_element, kv_bytes_per_element)
        return super().bytes(bytes_per_element, kv_bytes_per_element)

    def get_compute_precision(self):
        if self.param_details.get("_fallback_core"):
            return self._core_model().get_compute_precision()
        return super().get_compute_precision()


class aiter_paged_attention_ragged(InferenceAttention):
    """
    Performance model for ``aiter::paged_attention_ragged`` (inference: sglang),
    surfaced in traces as ``sglang_profiler::attention_paged_attention_ragged``
    (per-layer ``_<idx>`` suffix is stripped upstream).

    TODO: account for fp8 KV-cache dtype (``kv_cache_dtype`` ``"fp8"`` /
    ``"fp8_e4m3"`` stores K/V as 1 B/elem while Q and output remain BF16/FP16);
    we will make that change later.

    Uses the same chunk statistics as :class:`InferenceAttention` (``annotation``
    on the event) for packed variable-length decode requests. Reads ``Q`` from
    ``Input Dims[2]`` and paged ``K``/``V`` caches from ``Input Dims[3]``/``[4]``
    (shape ``[num_pages, page_size, H_KV, head_dim]``); ``d_h_v`` is taken from
    the **v** tensor so MLA-style shapes with differing Q/K vs V head dims are
    modeled correctly.

    Unparseable annotation or unexpected input dims yields
    :meth:`InferenceAttention.no_perf_param_details` (see base class).
    """

    @staticmethod
    def get_param_details(event):
        try:
            annotation = str(event.get("annotation"))
            stats = InferenceAttention._parse_chunk_stats(annotation)

            dims = event["args"]["Input Dims"]
            q_shape = dims[2]
            k_shape = dims[3]
            v_shape = dims[4]
            N_Q, H_Q, d_h_qk = q_shape
            H_KV = k_shape[-2]
            d_h_v = v_shape[-1]
            N_KV = stats["c_sk"] + stats["g_sk"]
            dtype_Q = event["args"]["Input type"][2]

            return {
                "B": 1,
                "N_Q": N_Q,
                "H_Q": H_Q,
                "H_V": H_KV,
                "H_K": H_KV,
                "N_KV": N_KV,
                "H_KV": H_KV,
                "d_h_qk": d_h_qk,
                "d_h_v": d_h_v,
                "dropout": 0.0,
                "causal": False,
                "flash_impl": True,
                **stats,
                "dtype_Q": dtype_Q,
            }
        except (NotImplementedError, ValueError, IndexError, KeyError, TypeError):
            return InferenceAttention.no_perf_param_details()


class aiter_mha_batch_prefill(InferenceAttention):
    """
    Performance model for ``aiter::mha_batch_prefill`` (inference: sglang) — the
    paged chunked-prefill / extend kernel.

    TODO: account for fp8 (``q_descale`` / ``k_descale`` / ``v_descale`` /
    ``kv_block_descale`` paths store K/V in lower precision than Q/output); we
    will make that change later.

    Uses the same chunk statistics as :class:`InferenceAttention` (``annotation``
    on the event), which naturally cover mixed chunked-prefill + decode batches
    via the ``c_*`` and ``g_*`` aggregates. Sets ``d_h_v`` from the **v** tensor
    (``Input Dims[2]``) so MLA shapes with differing Q/K vs V head dims are
    modeled correctly.

    Unparseable annotation yields :meth:`InferenceAttention.no_perf_param_details`
    (see base class).
    """

    @staticmethod
    def get_param_details(event):
        params = InferenceAttention.get_param_details(event)
        if params.get("_no_perf"):
            return params
        args = event.get("args") or {}
        dims = args.get("Input Dims") or []
        if len(dims) > 2 and len(dims[2]) >= 1:
            params["d_h_v"] = dims[2][-1]
        return params


class mla_decode_fwd(InferenceAttention):
    pass


class pseudo_mla_prefill_fwd(InferenceAttention):
    @staticmethod
    def get_param_details(event):
        params = InferenceAttention.get_param_details(event)
        if params.get("_no_perf"):
            return params
        args = event.get("args") or {}
        dims = args.get("Input Dims") or []
        if len(dims) > 2 and len(dims[2]) >= 1:
            params["d_h_v"] = dims[2][-1]
        return params


class mla_tilelang_sparse_fwd(InferenceAttention):
    """
    Performance model for ``sglang::tilelang_sparse_fwd`` (TileLang SparseMLA;
    inference: sglang).

    Indices topk from ``Input Dims[2][-1]`` → ``sliding_window`` /
    :meth:`InferenceAttention._cap_gen_kv`.
    """

    @staticmethod
    def get_param_details(event):
        params = InferenceAttention.get_param_details(event)
        if params.get("_no_perf"):
            return params
        concrete = event.get("Concrete Inputs", [])
        if len(concrete) < 5:
            params["d_h_v"] = 512
        else:
            params["d_h_v"] = int(concrete[4])
        args = event.get("args") or {}
        dims = args.get("Input Dims") or []
        if len(dims) <= 2 or len(dims[2]) < 1:
            return InferenceAttention.no_perf_param_details()
        topk = int(dims[2][-1])
        if topk <= 0:
            return InferenceAttention.no_perf_param_details()
        params["sliding_window"] = topk
        return params


class vllm_unified_mla_attention_with_output(InferenceAttention):
    pass


class pa_decode_gluon(InferenceAttention):
    """
    Performance model for ``aiter::pa_decode_gluon`` (gluon Triton kernel
    ``paged_attention_decode_sliding_window``; inference: ATOM/vLLM).

    Grouped-query paged decode attention over an FP8 E4M3 KV cache.

    Decode-only kernel — it never processes prefill/context requests (a separate
    extend kernel does). So ``get_param_details`` forces the context aggregates
    (``c_*``) to 0, which collapses the inherited ``flops``/``bytes`` to the
    generation-only roofline, and sets ``dtype_KV`` from the FP8 cache.

    Sliding window: the ``sliding_window`` arg (``Concrete Inputs[19]``) caps the
    KV each query attends to at ``min(ctx_i, W)``. It is surfaced as
    ``param_details["sliding_window"]`` and the base roofline applies the cap
    (aggregate approximation ``min(g_sk, g_sq*W)``). ``-1`` layers (full
    attention) are unaffected.
    """

    @staticmethod
    def get_param_details(event):
        try:
            annotation = str(event.get("annotation"))
            stats = InferenceAttention._parse_chunk_stats(annotation)

            dims = event["args"]["Input Dims"]
            types = event["args"]["Input type"]
            q_shape = dims[0]
            N_Q, H_Q, d_h_qk = q_shape[0], q_shape[1], q_shape[2]
            # k_cache: [num_blocks, H_KV, ...] -> H_KV at index 1
            H_KV = dims[2][1]
            d_h_v = d_h_qk  # logical V head dim matches Q for this kernel
            # Decode-only kernel: it never processes prefill/context requests
            stats["c_sq"] = stats["c_sk"] = stats["c_sqsq"] = stats["c_sqsk"] = 0
            N_KV = stats["g_sk"]
            dtype_Q = types[0]
            dtype_KV = types[2] if len(types) > 2 else types[0]
            # sliding_window is the positional `sliding_window` arg; <= 0 (e.g.
            # -1) means full attention. Capping is applied by the base roofline.
            conc = event["args"].get("Concrete Inputs") or []
            try:
                sliding_window = int(conc[19])
            except (IndexError, ValueError, TypeError):
                sliding_window = 0

            return {
                "B": 1,
                "N_Q": N_Q,
                "H_Q": H_Q,
                "H_V": H_KV,
                "H_K": H_KV,
                "N_KV": N_KV,
                "H_KV": H_KV,
                "d_h_qk": d_h_qk,
                "d_h_v": d_h_v,
                "dropout": 0.0,
                "causal": False,
                "flash_impl": True,
                **stats,
                "dtype_Q": dtype_Q,
                "dtype_KV": dtype_KV,
                "sliding_window": sliding_window,
            }
        except (NotImplementedError, ValueError, IndexError, KeyError, TypeError):
            return InferenceAttention.no_perf_param_details()


class gdn_attention_core(InferenceAttention):
    """
    Performance model for vllm::gdn_attention_core (Gated Delta Network).

    Recurrent linear attention used by Qwen3-Next/Qwen3.5.  Each value head
    maintains a state S ∈ R^{d_v × d_k} that is decayed, updated, and queried
    per token.  There is no KV cache — compute per token is O(d_v * d_k)
    regardless of past context length.

    Head relationship: num_v_heads = 2 * num_k_heads.  Multiple v-heads share
    one q/k head.

    Input Dims layout:
        [0] mixed_qkv       [T, 2*H_K*d_k + H_V*d_v]
        [1] b                [T, H_V]
        [2] a                [T, H_V]
        [3] core_attn_out    [T, H_V, d_v]
        [4] layer_name       ()

    Per token per v-head FLOPs (recurrent delta rule):
        decay S:         1 * d_v * d_k
        retrieval S^T k: 2 * d_v * d_k
        state update:    2 * d_v * d_k
        output S^T q:    2 * d_v * d_k
        total:           7 * d_v * d_k
    """

    def __init__(self, event, arch=None):
        super().__init__(event, arch)
        self.H_V = self.param_details["H_V"]
        self.d_k = self.param_details["d_h_qk"]
        self.d_v = self.param_details["d_h_v"]

    @staticmethod
    def get_param_details(event):
        stats = IterationAnnotation(str(event.get("annotation"))).chunk_stats()
        c_sq = stats["c_sq"]
        g_sq = stats["g_sq"]

        input_dims = event["args"]["Input Dims"]
        D = input_dims[0][1]  # 2*H_K*d_k + H_V*d_v
        H_V = input_dims[1][1]  # num_v_heads / tp
        d_v = input_dims[3][2]  # head_v_dim

        H_K = H_V // 2
        key_dim_tp = (D - H_V * d_v) // 2
        d_k = key_dim_tp // H_K

        dtype_Q = event["args"]["Input type"][0]

        return {
            "B": 1,
            "N_Q": c_sq + g_sq,
            "H_Q": H_K,
            "N_KV": 0,
            "H_KV": H_K,
            "H_V": H_V,
            "H_K": H_K,
            "d_h_qk": d_k,
            "d_h_v": d_v,
            "c_sq": c_sq,
            "c_sk": c_sq,
            "c_sqsq": 0,
            "c_sqsk": 0,
            "g_sq": g_sq,
            "g_sk": g_sq,
            "g_sqsq": 0,
            "g_sqsk": 0,
            "dtype_Q": dtype_Q,
        }

    @staticmethod
    def _gdn_flops_func(H_V, d_k, d_v, total_tokens):
        """GDN recurrent delta rule FLOPs.

        Per token per v-head: 7 * d_v * d_k
        (decay: 1, retrieval: 2, state update: 2, output query: 2)
        """
        return total_tokens * H_V * 7 * d_v * d_k

    @staticmethod
    def _gdn_bytes_func(H_V, d_k, d_v, total_tokens, bytes_per_element):
        """GDN memory traffic.  State S stays in registers during recurrence.

        Per token read:  q(d_k) + k(d_k) shared across 2 v-heads → H_V*d_k
                         v(d_v) per v-head → H_V*d_v
                         a(1) + b(1) per v-head → 2*H_V
        Per token write: o(d_v) per v-head → H_V*d_v
        """
        elems_per_token = H_V * (d_k + 2 * d_v + 2)
        return total_tokens * elems_per_token * bytes_per_element

    def flops(self):
        total_tokens = self.param_details["c_sq"] + self.param_details["g_sq"]
        if total_tokens == 0:
            raise NotImplementedError(
                "GDN perf model requires annotation with non-zero c_sq or g_sq"
            )
        return self._gdn_flops_func(self.H_V, self.d_k, self.d_v, total_tokens)

    def bytes(self, bytes_per_element=2):
        total_tokens = self.param_details["c_sq"] + self.param_details["g_sq"]
        return self._gdn_bytes_func(
            self.H_V, self.d_k, self.d_v, total_tokens, bytes_per_element
        )

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for GDN attention is not defined.")

    def bytes_bwd(self):
        raise NotImplementedError("Backward pass for GDN attention is not defined.")

    def get_compute_precision(self):
        dtype = self.param_details.get("dtype_Q", None)
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        return "matrix"


class sglang_gdn_packed_decode:
    """
    Performance model for sglang_profiler::fused_recurrent_fused_recurrent_gated_delta_rule_packed_decode.

    Reference implementation:
        sglang/python/sglang/kernels/ops/attention/fla/fused_recurrent.py
        (fused_recurrent_gated_delta_rule_packed_decode and its Triton
        fused_recurrent_gated_delta_rule_packed_decode_kernel), called from
        sglang/python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py
        (TritonGDNKernel.packed_decode)

    One decode token per sequence of the gated delta rule (GDN). For each
    sequence and value head the kernel gathers the V x K fp32 state from the
    state pool, L2-normalises q and k, computes g = -exp(A_log) *
    softplus(a + dt_bias) and beta = sigmoid(b), then decays the state, applies
    the delta-rule update and reads the output:
        S *= exp(g);  v' = beta * (v - S k);  S += v' k^T;  o = S (scale * q)
    The updated state is written back to the same slot.

    Signature:
        def fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv: torch.Tensor,      # [0] input, bf16 [B, 2*H*K + HV*V] (q | k | v)
            a: torch.Tensor,              # [1] input, bf16 [B, HV] decay gate input
            b: torch.Tensor,              # [2] input, bf16 [B, HV] beta gate input
            A_log: torch.Tensor,          # [3] input, fp32 [HV]
            dt_bias: torch.Tensor,        # [4] input, bf16 [HV]
            scale: float,                 # not recorded, K ** -0.5
            initial_state: torch.Tensor,  # [5] in place, fp32 [num_slots, HV, V, K] state pool
            out: torch.Tensor,            # [6] output, bf16 [B, 1, HV, V]
            ssm_state_indices: torch.Tensor,  # [7] input, int32 [B] state slot per sequence
            use_qk_l2norm_in_kernel: bool = False,  # not recorded, True from packed_decode
        ) -> tuple[torch.Tensor, torch.Tensor]

    Options:
        Shape variants: T = 1 decode only (the binding has no sequence axis);
            requires NK = 1 (K a power of two that fits one block). The BV tile
            choice does not change the work.
        Allowed values: HV a multiple of H; qkv_dim = 2*H*K + HV*V.
        Dtypes: mixed_qkv, a, b, dt_bias and out in bf16, fp16 or fp32; the
            state pool in fp32, bf16 or fp16; arithmetic always in fp32.

    Expected Input Dims from trace:
        [(B, 2*H*K + HV*V), (B, HV), (B, HV), (HV,), (HV,),
         (num_slots, HV, V, K), (B, 1, HV, V), (B,)]

    Expected Input type from trace:
        [c10::BFloat16, c10::BFloat16, c10::BFloat16, float, c10::BFloat16,
         float, c10::BFloat16, int]

    Annotation: not used.

    Roofline -- FLOPs:
        B * HV * (7 * V * K + 2 * V) + B * H * 7 * K
        Counts: decay (V*K), S k (2*V*K), rank-1 update (2*V*K), S q (2*V*K),
        v correction and beta scaling (2*V), q/k L2 norm and q scaling (7*K
        per q/k head). Leaves out: the scalar gate math and the kernel's
        recomputation of the q/k norms in every value-head and V-tile program.

    Roofline -- bytes moved:
        bytes_read_qkv   = B * (2*H*K + HV*V) * bpe_qkv
        bytes_read_gates = B * HV * (bpe_a + bpe_b) + HV * (bpe_A_log + bpe_dt_bias)
        bytes_read_idx   = B * bpe_idx
        bytes_read_state = B * HV * V * K * bpe_state
        bytes_write_state= B * HV * V * K * bpe_state
        bytes_write_out  = B * HV * V * bpe_out
        Total            = sum of the above

    Notes:
        Only the B gathered state slots are counted, not the whole pool.
        Every slot index is assumed valid; a negative index makes the kernel
        write zeros for that sequence and skip its state, which this model
        does not see. Compute precision is fp32 vector math (no MFMA).
    """

    category = "InferenceAttention"
    bwd_category = None

    def __init__(self, event, arch=None, python_path=None):
        self.event = event
        self.arch = arch
        self.python_path = python_path
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        try:
            dims = event["args"]["Input Dims"]
            types = event["args"]["Input type"]
            B, qkv_dim = dims[0]
            _, HV, V, K = dims[5]
            if (
                tuple(dims[1]) != (B, HV)
                or tuple(dims[2]) != (B, HV)
                or tuple(dims[6]) != (B, 1, HV, V)
                or tuple(dims[7]) != (B,)
            ):
                return {"_no_perf": True}
            qk_dim = qkv_dim - HV * V
            if qk_dim <= 0 or qk_dim % (2 * K):
                return {"_no_perf": True}
            H = qk_dim // (2 * K)
            if HV % H:
                return {"_no_perf": True}
            return {
                "B": B,
                "H": H,
                "HV": HV,
                "K": K,
                "V": V,
                "dtype_qkv": types[0],
                "dtype_a": types[1],
                "dtype_b": types[2],
                "dtype_A_log": types[3],
                "dtype_dt_bias": types[4],
                "dtype_state": types[5],
                "dtype_out": types[6],
                "dtype_idx": types[7],
            }
        except (ValueError, IndexError, KeyError, TypeError):
            return {"_no_perf": True}

    def flops(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        B, H, HV, K, V = p["B"], p["H"], p["HV"], p["K"], p["V"]
        return B * HV * (7 * V * K + 2 * V) + B * H * 7 * K

    def bytes(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        bpe = {
            k: name2bpe(p[f"dtype_{k}"])
            for k in ("qkv", "a", "b", "A_log", "dt_bias", "state", "out", "idx")
        }
        if None in bpe.values():
            return None
        B, H, HV, K, V = p["B"], p["H"], p["HV"], p["K"], p["V"]
        read_qkv = B * (2 * H * K + HV * V) * bpe["qkv"]
        read_gates = B * HV * (bpe["a"] + bpe["b"]) + HV * (
            bpe["A_log"] + bpe["dt_bias"]
        )
        read_idx = B * bpe["idx"]
        state = B * HV * V * K * bpe["state"]
        write_out = B * HV * V * bpe["out"]
        return read_qkv + read_gates + read_idx + 2 * state + write_out

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for GDN decode is not defined.")

    def bytes_bwd(self):
        raise NotImplementedError("Backward pass for GDN decode is not defined.")

    def get_compute_precision(self):
        if self.param_details.get("_no_perf"):
            return None
        return "fp32"

    def get_maf_type(self):
        return "vector"


class mla_decode_v4_asm(InferenceAttention):
    """HBM bytes of the gathered KV pages, not the page pool; a multi-split launch leaves the BF16 output to stage 2.

    ``kv_page_indices`` is sized for the maximum context under CUDA graphs, so
    with a sq/sk step annotation the attended KV rows come from the annotated
    context: ``min(ctx, window)`` plus ``ctx / stride`` compressed rows, where
    the layer (SWA / CSA / HCA) is inferred from the per-request index
    capacity. The buffer length remains the upper bound and the fallback.
    ``v4_window`` / ``v4_index_topk`` event args override the defaults.
    """

    WINDOW = 128
    # Upper bound on the CSA index budget; only separates CSA from HCA capacity.
    MAX_INDEX_TOPK = 1024
    INDEX_ALIGN = 64
    COMPRESS_STRIDE = {
        "swa": None,
        "csa": _V4PagedDecodeBase.CSA_COMPRESS_STRIDE,
        "hca": _V4PagedDecodeBase.HCA_COMPRESS_STRIDE,
    }

    @classmethod
    def _layer_mode(cls, capacity_per_req, window, index_topk):
        """SWA / CSA / HCA from the per-request ``kv_page_indices`` capacity."""
        if capacity_per_req <= window + cls.INDEX_ALIGN:
            return "swa"
        if capacity_per_req <= window + index_topk + cls.INDEX_ALIGN:
            return "csa"
        return "hca"

    @classmethod
    def _live_kv(cls, event, capacity, num_seqs):
        """Attended KV rows from the step annotation, or None without one."""
        annotation = event.get("annotation")
        if not annotation or num_seqs <= 0:
            return None
        ann = IterationAnnotation(str(annotation))
        if not ann.has_sqsk or ann.g_sq <= 0 or ann.g_sk <= 0:
            return None
        args = event.get("args") or {}
        window = int(args.get("v4_window") or cls.WINDOW)
        index_topk = int(args.get("v4_index_topk") or cls.MAX_INDEX_TOPK)
        capacity_per_req = capacity // num_seqs
        mode = cls._layer_mode(capacity_per_req, window, index_topk)
        mean_ctx = ann.g_sk / ann.g_sq
        per_req = min(math.ceil(mean_ctx), window)
        stride = cls.COMPRESS_STRIDE[mode]
        if stride:
            per_req += math.ceil(mean_ctx / stride)
        per_req = min(per_req, capacity_per_req)
        return mode, min(per_req * min(ann.g_sq, num_seqs), capacity)

    @staticmethod
    def _buffer_base(dims):
        """Index of the split partials: 13 when the scalars precede the output
        buffers (older aiter), 9 when the buffers come first (current aiter)."""
        for base in (13, 9):
            if (
                len(dims) > base + 2
                and len(dims[base]) == 4
                and len(dims[base + 1]) == 4
                and len(dims[base + 2]) == 3
            ):
                return base
        return None

    @classmethod
    def get_param_details(cls, event):
        args = event.get("args", {})
        dims = args.get("Input Dims") or []
        types = args.get("Input type") or []
        base = cls._buffer_base(dims)
        if base is None or len(dims[0]) != 3 or len(dims[2]) != 4 or not dims[6]:
            return add_logical_batch_size(
                InferenceAttention.no_perf_param_details(), event
            )
        page_size = dims[2][1]
        h_kv = dims[2][2]
        kv_capacity = dims[6][0] * page_size
        q_tokens, h_q, d_qk = dims[0]
        d_v = dims[base + 2][-1]
        ints = []
        for item in args.get("Concrete Inputs") or []:
            if item in ("", None):
                continue
            try:
                ints.append(int(item))
            except (TypeError, ValueError):
                continue
        max_seqlen_q = ints[0] if ints else 1
        num_kv_splits = ints[2] if len(ints) > 2 else 1
        write_valid = len(ints) > 3 and ints[3] == 1
        if (
            page_size != 1
            or h_kv != 1
            or max_seqlen_q != 1
            or q_tokens <= 0
            or kv_capacity <= 0
            or d_qk != 512
        ):
            return add_logical_batch_size(
                InferenceAttention.no_perf_param_details(), event
            )
        num_seqs = dims[5][0] - 1 if dims[5] else 0
        live = cls._live_kv(event, kv_capacity, num_seqs)
        num_kv, kv_mode = kv_capacity, None
        if live is not None:
            kv_mode, num_kv = live
        # One query token per attended KV row, so g_sqsk equals the KV row count.
        details = {
            "B": 1,
            "N_Q": q_tokens,
            "H_Q": h_q,
            "N_KV": num_kv,
            "H_KV": h_kv,
            "d_h_qk": d_qk,
            "d_h_v": d_v,
            "c_sq": 0,
            "c_sk": 0,
            "c_sqsq": 0,
            "c_sqsk": 0,
            "g_sq": q_tokens,
            "g_sk": num_kv,
            "g_sqsq": q_tokens,
            "g_sqsk": num_kv,
            "dtype_Q": types[0] if types else None,
            "q_tokens": q_tokens,
            "num_kv": num_kv,
            "kv_capacity": kv_capacity,
            "kv_mode": kv_mode,
            "num_kv_splits": num_kv_splits,
            "dtype_rope": types[1] if len(types) > 1 else None,
            "dtype_kv": types[2] if len(types) > 2 else None,
            "dtype_kvrope": types[3] if len(types) > 3 else None,
            "dtype_index": types[6] if len(types) > 6 else "int",
            "buffer_base": base,
            "split_shape": dims[base],
            "lse_shape": dims[base + 1],
            "out_shape": dims[base + 2],
            "indptr_elems": sum(dims[i][0] for i in (4, 5, 7) if dims[i]),
            "sink_elems": dims[8][0] if dims[8] else 0,
            "valid_elems": (
                dims[base + 3][0]
                if write_valid and len(dims) > base + 3 and dims[base + 3]
                else 0
            ),
            "rope_elems": math.prod(dims[1]) if len(dims) > 1 and dims[1] else 0,
            "kv_rope_dim": dims[3][-1] if len(dims) > 3 and dims[3] else 64,
        }
        return add_logical_batch_size(details, event)

    def flops(self):
        # QK + PV via InferenceAttention.flops_func; FlashAttention arXiv:2205.14135, Section 2.
        return super().flops()

    def bytes(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        base = p["buffer_base"]
        if not dense_counted_tensor(
            self.event, (0, 1, 2, 3, 6, 8, base, base + 1, base + 2)
        ):
            return None
        bpe_q = name2bpe(str(p["dtype_Q"]).lower())
        bpe_kv = name2bpe(str(p["dtype_kv"]).lower())
        bpe_rope = name2bpe(str(p["dtype_rope"]).lower())
        bpe_kvrope = name2bpe(str(p["dtype_kvrope"]).lower())
        bpe_index = name2bpe(str(p["dtype_index"]).lower())
        if None in (bpe_q, bpe_kv, bpe_rope, bpe_kvrope, bpe_index):
            return None
        read = (
            p["q_tokens"] * p["H_Q"] * p["d_h_qk"] * bpe_q
            + p["rope_elems"] * bpe_rope
            + p["num_kv"] * p["d_h_qk"] * bpe_kv
            + p["num_kv"] * p["kv_rope_dim"] * bpe_kvrope
            + p["num_kv"] * bpe_index
            + p["indptr_elems"] * 4
            + p["sink_elems"] * 4
        )
        if p["num_kv_splits"] == 1:
            written = math.prod(p["out_shape"]) * 2
        else:
            written = math.prod(p["split_shape"]) * 4 + math.prod(p["lse_shape"]) * 4
        return read + written + p["valid_elems"] * 4

    def get_maf_type(self):
        if self.param_details.get("_no_perf"):
            return None
        return super().get_maf_type()


class sparse_gqa:
    """
    Performance model for SGLang's sparse grouped-query attention.

    The kernel is named _sparse_gqa_chunk_prefill and runs for both extend
    and decode.

    One query token and one KV head group attend the selected keys. The
    GROUP_SIZE query heads each do a QK and a PV dot against that shared K
    and V. A causal query attends min(topk, visible) keys, where topk is the
    index-row width and visible counts the keys up to the query's position.

        _sparse_gqa_chunk_prefill(q, k, v, out, indices, ...)

    Ksel is the total number of (query, selected key) pairs. Per annotation
    group (context c_*, generation g_*) with R requests, L = sq / R new
    tokens and P = sk / R - L prefix keys per request:
        n    = min(max(topk - P, 0), L)
        Ksel = R * (n * P + n * (n + 1) / 2 + (L - n) * topk)
    The first n queries see fewer than topk keys; the rest are capped at
    topk. Decode (L = 1) reduces to min(topk, context) per query. This is
    exact for equal-length requests and over-counts when lengths vary. With
    no annotation every query is counted at topk.

    Roofline calculation -- FLOPs:
        FLOPs = 4 * H * D * Ksel

    Roofline calculation -- Bytes:
        bytes_Q   = Q * H * D * bpe(Q)
        bytes_KV  = Hkv * Ksel * D * (bpe(K) + bpe(V))
        bytes_idx = Ksel * index_heads * 4
        bytes_out = Q * H * D * bpe(out)
        Total     = bytes_Q + bytes_KV + bytes_idx + bytes_out
    """

    category = "InferenceAttention"
    bwd_category = None

    def __init__(self, event, arch=None):
        self.event = event
        self.arch = arch
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        try:
            args = event.get("args") or {}
            dims = args.get("Input Dims") or []
            types = args.get("Input type") or []
            q, k, v, out, indices = dims[:5]
            if len(q) != 3 or len(k) != 3 or len(v) != 3 or not indices:
                raise ValueError
            q_tokens, heads, dim = (int(q[0]), int(q[1]), int(q[2]))
            kv_heads = int(k[1])
            topk = int(indices[-1])
            index_heads = int(indices[1]) if len(indices) == 3 else 1
            if min(q_tokens, heads, dim, kv_heads, topk) <= 0:
                raise ValueError
            selected_keys = q_tokens * topk
            annotation = event.get("annotation")
            if annotation:
                try:
                    queries, keys = sparse_gqa._annotated_selection(
                        str(annotation), topk
                    )
                except (NotImplementedError, ValueError):
                    queries = 0
                if queries > 0:
                    q_tokens = min(q_tokens, queries)
                    selected_keys = keys
            return {
                "q_tokens": q_tokens,
                "heads": heads,
                "kv_heads": kv_heads,
                "dim": dim,
                "topk": topk,
                "selected_keys": selected_keys,
                "index_heads": index_heads,
                "dtype_q": types[0] if types else None,
                "dtype_k": types[1] if len(types) > 1 else None,
                "dtype_v": types[2] if len(types) > 2 else None,
                "dtype_out": (
                    types[3] if len(types) > 3 else (types[0] if types else None)
                ),
            }
        except (NotImplementedError, ValueError, IndexError, KeyError, TypeError):
            return {"_no_perf": True}

    @staticmethod
    def _annotated_selection(annotation, topk):
        """(queries, Ksel) from the annotation's per-group request and sq/sk counts."""
        ann = IterationAnnotation(annotation)
        stats = ann.chunk_stats()
        queries = selected_keys = 0
        for group, group_requests in (
            ("c", ann.context_requests),
            ("g", ann.generation_requests),
        ):
            sq, sk = stats[f"{group}_sq"], stats[f"{group}_sk"]
            if sq == 0:
                continue
            # VERIFY counts its requests as generation but emits draft tokens as c_*.
            requests = group_requests or ann.num_requests
            if requests <= 0:
                raise ValueError(f"no requests for annotated {group}_sq={sq}")
            new_tokens = sq / requests
            prefix = sk / requests - new_tokens
            n = min(max(topk - prefix, 0), new_tokens)
            queries += sq
            selected_keys += requests * (
                n * prefix + n * (n + 1) / 2 + (new_tokens - n) * topk
            )
        return queries, selected_keys

    def flops(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        return 4 * p["heads"] * p["dim"] * p["selected_keys"]

    def bytes(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        if not dense_counted_tensor(self.event, (0, 1, 2, 3, 4)):
            return None
        bpe_q = name2bpe(str(p["dtype_q"]).lower())
        bpe_k = name2bpe(str(p["dtype_k"]).lower())
        bpe_v = name2bpe(str(p["dtype_v"]).lower())
        bpe_out = name2bpe(str(p["dtype_out"]).lower())
        if None in (bpe_q, bpe_k, bpe_v, bpe_out):
            return None
        q_elems = p["q_tokens"] * p["heads"] * p["dim"]
        kv_elems = p["kv_heads"] * p["selected_keys"] * p["dim"]
        return (
            q_elems * bpe_q
            + kv_elems * (bpe_k + bpe_v)
            + p["selected_keys"] * p["index_heads"] * 4
            + q_elems * bpe_out
        )

    def get_compute_precision(self):
        dtype = self.param_details.get("dtype_q")
        return None if self.param_details.get("_no_perf") else torch_dtype_map(dtype)

    def get_maf_type(self):
        return None if self.param_details.get("_no_perf") else "matrix"


class mla_decode_v4_stage2_asm(mla_decode_v4_asm):
    """
    Performance model for AITER's _fwd_kernel_stage2_asm.

    Merges the FP32 split partials and LSEs written by mla_decode_v4_asm
    into the BF16 output. For each query, head, and split the kernel
    rescales the accumulator (D multiplies), blends in the partial
    (D multiplies and D adds), and updates the running maximum and LSE
    (2 exp, 2 sub, 1 max, 2 flops). It then divides the accumulator by
    the LSE sum (D divides). The loop runs once per launched split.

        _fwd_kernel_stage2_asm(partial, lse, out, ..., num_kv_splits)

    Roofline calculation -- FLOPs:
        FLOPs = Q * H * (splits * (3 * D + 7) + D)

    Roofline calculation -- Bytes:
        bytes_partial = numel(partial) * 4
        bytes_lse     = numel(lse) * 4
        bytes_output  = numel(output) * 2
        Total         = bytes_partial + bytes_lse + bytes_output
    """

    def flops(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        q, h, d, splits = p["q_tokens"], p["H_Q"], p["d_h_v"], p["num_kv_splits"]
        return q * h * (splits * (3 * d + 7) + d)

    def bytes(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        base = p["buffer_base"]
        if not dense_counted_tensor(self.event, (base, base + 1, base + 2)):
            return None
        return (
            math.prod(p["split_shape"]) * 4
            + math.prod(p["lse_shape"]) * 4
            + math.prod(p["out_shape"]) * 2
        )

    def get_compute_precision(self):
        if self.param_details.get("_no_perf"):
            return None
        return "fp32"

    def get_maf_type(self):
        if self.param_details.get("_no_perf"):
            return None
        return "vector"


class sgl_kernel_fast_topk_transform_fused:
    """
    Performance model for sgl_kernel::fast_topk_transform_fused (DSA indexer
    top-k + page-table transform).

    The score buffer is padded to the max context length, so the number of
    valid scores per row comes from the step annotation (causal within a
    request).

    Expected Input Dims from trace:
        [0] score (rows, L_max)  [1] lengths (rows,)
        [2] dst_page_table (rows, topk)  [3] src_page_table (B, max_kv)
    """

    category = "InferenceAttention"
    bwd_category = None

    def __init__(self, event, arch=None, python_path=None):
        self.event = event
        self.arch = arch
        self.python_path = python_path
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        try:
            stats = InferenceAttention._parse_chunk_stats(str(event.get("annotation")))
            dims = event["args"]["Input Dims"]
            types = event["args"]["Input type"]
            params = {
                "rows": dims[0][0],
                "topk": dims[2][1],
                "dtype_score": types[0],
                "dtype_page_table": types[2],
            }
        except (NotImplementedError, ValueError, IndexError, KeyError, TypeError):
            return {"_no_perf": True}
        params.update(stats)
        params["valid_scores"] = InferenceAttention._causal_kv_pairs(
            stats
        ) * InferenceAttention._row_fraction(params["rows"], stats)
        return params

    def flops(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        return p["valid_scores"]

    def bytes(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        bpe_score = name2bpe(p["dtype_score"])
        bpe_idx = name2bpe(p["dtype_page_table"])
        if None in {bpe_score, bpe_idx}:
            return None
        rows, topk = p["rows"], p["topk"]
        gathered = min(topk, p["valid_scores"] / rows) if rows else 0
        read_scores = p["valid_scores"] * bpe_score
        return read_scores + rows * (gathered + topk) * bpe_idx

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for indexer top-k is not defined.")

    def bytes_bwd(self):
        raise NotImplementedError("Backward pass for indexer top-k is not defined.")

    def get_compute_precision(self):
        dtype = self.param_details.get("dtype_score")
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        return "vector"


class LightningIndexerScores(InferenceAttention):
    """
    Base perf model for DSA lightning-indexer scoring.

    Each query row scores its keys, ``logit[r, j] = sum_h w[r, h] * relu(q[r, h] . k[j])``;
    one key per token is shared by all index heads (MQA). Subclasses set
    ``param_details["scored_pairs"]`` (scored (query, key) pairs), ``H_Q``,
    ``d_h_qk`` (the index head dim D), ``dtype_Q``, ``weight_bytes_per_head`` and
    ``key_rows`` / ``key_row_bytes`` (keys read). Optional keys: ``q_bytes_per_head``
    (default D * bpe of ``dtype_Q``) and ``logits_bytes``, ``topk_bytes`` and
    ``extra_bytes`` (default 0: the model has no such term). A None term gives no bytes.

    Roofline -- FLOPs:
        scored_pairs * H * 2 * D          # q.k per pair and head
        Leaves out: relu and the head-weighted sum.

    Roofline -- bytes moved:
        bytes_read_q_w  = N_Q * H * (q_bytes_per_head + weight_bytes_per_head)
        bytes_read_keys = key_rows * key_row_bytes
        Total           = bytes_read_q_w + bytes_read_keys
                          + logits_bytes + topk_bytes + extra_bytes

    Compute precision: the Q dtype.
    """

    def flops(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        self._require_annotation_stats()
        return p["scored_pairs"] * self.H_Q * 2 * self.d_h_qk

    def bytes(self, bytes_per_element=None):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        q_head = p.get("q_bytes_per_head")
        if q_head is None:
            bpe_q = name2bpe(p.get("dtype_Q"))
            q_head = self.d_h_qk * bpe_q if bpe_q else None
        w_head = p["weight_bytes_per_head"]
        key_row = p["key_row_bytes"]
        tail = [p.get(k, 0) for k in ("logits_bytes", "topk_bytes", "extra_bytes")]
        if None in (q_head, w_head, key_row, *tail):
            return None
        return (
            self.N_Q * self.H_Q * (q_head + w_head)
            + p["key_rows"] * key_row
            + sum(tail)
        )

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for the indexer is not defined.")

    def bytes_bwd(self):
        raise NotImplementedError("Backward pass for the indexer is not defined.")

    def get_compute_precision(self):
        if self.param_details.get("_no_perf"):
            return None
        dtype = self.param_details.get("dtype_Q")
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        return None if self.param_details.get("_no_perf") else "matrix"


class pa_mqa_logits_mxfp4(LightningIndexerScores):
    """HBM bytes of the MXFP4 query, its e8m0 scales and per-head BF16 weights, and per scored key its MXFP4 row, scale, page id share and FP32 logit.

    Each row scores ``out[r, k] = sum_h relu(q[r, h] . K[k]) * w[r, h]`` over its
    CSA-compressed context. The cache and logits buffers are sized for the
    longest context, so the scored keys come from the step annotation: the
    causal (query, key) pairs over the CSA compression stride. The
    ``q_per_block`` rows of a CTA share each KV tile they load.

    Expected Input Dims (aiter::_fwd_sched_raw):
        [1] q (T, H, D/2) uint8          [2] q_scale (T, H, D/32) uint8
        [3] kv_cache (pages, P, D/2)     [4] kv_scale (pages, P, D/32)
        [6] weights (T, H) bf16          Concrete Inputs[16] = q_per_block
    """

    category = "InferenceAttention"
    bwd_category = None

    _PAGE_ID_BYTES = 4
    _LOGIT_BYTES = 4

    @staticmethod
    def get_param_details(event):
        try:
            stats = InferenceAttention._parse_chunk_stats(str(event.get("annotation")))
            dims = event["args"]["Input Dims"]
            rows, heads, q_row = dims[1]
            params = {
                "B": 1,
                "N_Q": min(stats["c_sq"] + stats["g_sq"], rows),
                "H_Q": heads,
                "H_KV": 1,
                "d_h_qk": 2 * q_row,
                "d_h_v": 2 * q_row,
                "q_bytes_per_head": q_row + dims[2][2],
                "kv_row_bytes": dims[3][2] + dims[4][2],
                "page_size": dims[3][1],
                "weight_bytes_per_head": name2bpe(event["args"]["Input type"][6]),
                "q_per_block": max(int(event["args"]["Concrete Inputs"][16]), 1),
                **stats,
            }
        except (NotImplementedError, ValueError, IndexError, KeyError, TypeError):
            return InferenceAttention.no_perf_param_details()
        params["scored_pairs"] = (
            InferenceAttention._causal_kv_pairs(stats)
            // _V4PagedDecodeBase.CSA_COMPRESS_STRIDE
        )
        params["N_KV"] = params["key_rows"] = params["scored_pairs"]
        params["key_row_bytes"] = (
            params["kv_row_bytes"]
            + pa_mqa_logits_mxfp4._PAGE_ID_BYTES / params["page_size"]
        ) / params["q_per_block"]
        params["logits_bytes"] = (
            params["scored_pairs"] * pa_mqa_logits_mxfp4._LOGIT_BYTES
        )
        return params

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for MQA logits is not defined.")

    def bytes_bwd(self):
        raise NotImplementedError("Backward pass for MQA logits is not defined.")

    def get_compute_precision(self):
        return None if self.param_details.get("_no_perf") else torch_dtype_map("mxfp4")

    def get_maf_type(self):
        return None if self.param_details.get("_no_perf") else "matrix"


class rocm_aiter_sparse_attn_indexer(LightningIndexerScores):
    """
    Performance model for vllm::rocm_aiter_sparse_attn_indexer (DeepSeek sparse
    attention "lightning indexer": fp8 MQA index-score + top-k selection).

    Scores each query token against its context keys (single shared MQA key)
    and writes a top-k index list; no value aggregation, so only the QK score
    term is counted.

    Expected Input Dims from trace:
        [2] k cache (num_slots, 1, cache_row); cache_row = head_dim + block scales
        [3] q       (N_Q, H, head_dim)
        [4] k current-chunk (N_Q, head_dim)
    Expected Input type from trace:
        [2] unsigned char (fp8 k cache), [3] Float8_e4m3fn (q), [4] BFloat16 (k)
    Expected Concrete Inputs from trace:
        [8] index_topk
    """

    @staticmethod
    def get_param_details(event):
        try:
            annotation = str(event.get("annotation"))
            stats = InferenceAttention._parse_chunk_stats(annotation)

            dims = event["args"]["Input Dims"]
            types = event["args"].get("Input type", []) or []
            N_Q, H, head_dim = dims[3][0], dims[3][1], dims[3][2]
            # Cache row width (fp8 key + per-block e8m0 scales), 1 B/elem.
            cache_row = dims[2][-1] if len(dims) > 2 and dims[2] else head_dim

            concrete = event["args"].get("Concrete Inputs", []) or []
            index_topk = 0
            if len(concrete) > 8 and str(concrete[8]).strip().isdigit():
                index_topk = int(concrete[8])

            params = {
                "B": 1,
                "N_Q": N_Q,
                "H_Q": H,
                "H_KV": 1,  # MQA: single shared key per token
                "N_KV": stats["c_sk"] + stats["g_sk"],
                "d_h_qk": head_dim,
                "d_h_v": head_dim,
                "dropout": 0.0,
                "causal": True,
                "flash_impl": True,
                "index_topk": index_topk,
                "cache_row": cache_row,
                "dtype_Q": types[3] if len(types) > 3 else "c10::Float8_e4m3fn",
                "dtype_KV": types[2] if len(types) > 2 else "unsigned char",
                "dtype_Kcur": types[4] if len(types) > 4 else "c10::BFloat16",
            }
            total_sk = stats["c_sk"] + stats["g_sk"]
            avg_ctx = total_sk / N_Q if N_Q else 0
            topk = min(index_topk, avg_ctx) if index_topk else avg_ctx
            bpe_kcur = name2bpe(params["dtype_Kcur"])
            params.update(stats)
            params.update(
                scored_pairs=InferenceAttention._causal_kv_pairs(stats),
                weight_bytes_per_head=4,  # fp32 per-head weights
                key_rows=max(total_sk - N_Q, 0),  # cached keys, read once
                key_row_bytes=cache_row,  # fp8 key + scales, 1 B/elem
                extra_bytes=N_Q * head_dim * bpe_kcur if bpe_kcur else None,
                topk_bytes=N_Q * topk * 4,  # int32 top-k list; logits are streamed
            )
            return params
        except (NotImplementedError, ValueError, IndexError, KeyError, TypeError):
            return InferenceAttention.no_perf_param_details()

    def get_compute_precision(self):
        if self.param_details.get("_no_perf"):
            return None
        dtype = self.param_details.get("dtype_Q")
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        return "matrix"


class sglang_fp8_mqa_logits(LightningIndexerScores):
    """
    Performance model for launcher_shapes::fp8_mqa_logits.

    Reference implementation:
        aiter/ops/triton/attention/fp8_mqa_logits.py

    DSA lightning-indexer scores on the ragged prefill path:
    logits[r, j] = sum_h weights[r, h] * relu(q[r, h] . kv[j]) * kv_scale[j] for
    j in row r's causal range [ks[r], ke[r]). One shared key per KV token (MQA).

    Signature:
        def fp8_mqa_logits(
            q: torch.Tensor,           # [0] input, fp8 e4m3 [rows, H, D]
            kv: torch.Tensor,          # [1] input, fp8 e4m3 [kv_tokens, D]
            kv_scales: torch.Tensor,   # [2] input, fp32 [kv_tokens]
            weights: torch.Tensor,     # [3] input, fp32 [rows, H]
            cu_seqlen_ks: torch.Tensor,  # [4] input, int32 [rows] range start
            cu_seqlen_ke: torch.Tensor,  # [5] input, int32 [rows] range end
        ) -> torch.Tensor              # fp32 [rows, kv_tokens] logits

    Options:
        Shape variants: Gluon (gfx950) vs Triton kernel, BLOCK_M 1/2, KV split
            0/1 are tiling choices with the same math; all covered.
        Dtypes: fp8 e4m3 q/kv, fp32 scales/weights/logits.

    Expected Input Dims from trace:
        [(rows, H, D), (kv_tokens, D), (kv_tokens,), (rows, H), (rows,), (rows,)]
        e.g. [(1362, 32, 128), (166546, 128), (166546,), (1362, 32), (1362,), (1362,)]

    Expected Input type from trace:
        [Float8_e4m3fn, Float8_e4m3fn, float, float, int, int]

    Annotation: required. The ks/ke ranges are runtime values; the step sq/sk
        sums give the scored (query, key) pairs: causal pairs of the step,
        capped at rows * kv_tokens. Without an annotation, no-perf.

    Roofline -- FLOPs:
        inherited from LightningIndexerScores: scored_pairs * H * 2 * D.
        Counts: the q.k dot products. Leaves out: relu, head-weighted sum.

    Roofline -- bytes moved (LightningIndexerScores.bytes, with key_rows,
    key_row_bytes, extra_bytes and logits_bytes set here):
        bytes_read_q       = rows * H * D * bpe_q
        bytes_read_weights = rows * H * 4
        bytes_read_ranges  = rows * 2 * 4
        bytes_read_kv      = kv_tokens * (D * bpe_kv + 4)     # keys read once + fp32 scale
        bytes_write_logits = scored_pairs * 4                         # fp32, valid range only
        Total              = sum of the above
    """

    @staticmethod
    def get_param_details(event):
        try:
            dims = event["args"]["Input Dims"]
            types = event["args"]["Input type"]
            rows, heads, head_dim = dims[0]
            kv_tokens = dims[1][0]
            stats = InferenceAttention._parse_chunk_stats(str(event.get("annotation")))
            scored = min(
                InferenceAttention._causal_kv_pairs(stats)
                * InferenceAttention._row_fraction(rows, stats),
                rows * kv_tokens,
            )
            bpe_kv, bpe_scale, bpe_ks, bpe_ke = (
                name2bpe(t) for t in types[1:3] + types[4:6]
            )
            return {
                "B": 1,
                "N_Q": rows,
                "H_Q": heads,
                "H_KV": 1,
                "N_KV": kv_tokens,
                "d_h_qk": head_dim,
                "d_h_v": head_dim,
                "scored_pairs": scored,
                "weight_bytes_per_head": name2bpe(types[3]),
                "key_rows": kv_tokens,
                "key_row_bytes": (
                    head_dim * bpe_kv + bpe_scale if bpe_kv and bpe_scale else None
                ),
                "extra_bytes": rows * (bpe_ks + bpe_ke) if bpe_ks and bpe_ke else None,
                "logits_bytes": scored * 4,  # fp32 output (not an input)
                "dtype_Q": types[0],
                "dtype_KV": types[1],
                **stats,
            }
        except (NotImplementedError, ValueError, IndexError, KeyError, TypeError):
            return InferenceAttention.no_perf_param_details()


class sglang_gfx950_fused_indexer(LightningIndexerScores):
    """
    Performance model for launcher_shapes::Gfx950FusedIndexer_run.

    Reference implementation:
        python/sglang/srt/layers/attention/dsa/gfx950_fused_indexer.py

    DSA decode lightning indexer, four kernels per call:
    dual_gemv (oq = q_lora @ wq_b^T, ok = x @ [wk; weights_proj]^T),
    qk_rope_hadamard_quant (rope, Hadamard, fp8 quant of q, quant-and-cache of k),
    logits_hist (paged fp8 MQA logits over each row's context, histogram),
    k_scatter (top-k selection, page-table transform).

    Signature:
        def run(
            x: torch.Tensor,            # [0] input, bf16 [rows, hidden]
            q_lora: torch.Tensor,       # [1] input, bf16 [rows, q_lora_rank]
            positions: torch.Tensor,    # [2] input, int64 [rows]
            out_cache_loc: torch.Tensor,  # [3] input, int64 [rows]
            kv_cache: torch.Tensor,     # [4] in place, fp8 [pages, page_size, D + 4]
            kv_cache_read: torch.Tensor,  # [5] input, fp8 view [pages, page_size * (D + 4)]
            seqlens: torch.Tensor,      # [6] input, int32 [rows]
            ...: torch.Tensor,          # [7] input, int32 [rows]
            page_table: torch.Tensor,   # [8] input, int32 [rows, max_pages]
        ) -> torch.Tensor               # int32 [rows, topk] selected KV slots

    Options:
        Shape variants: the fused path only runs for decode / target-verify with
            n_heads == 32, head_dim == 128, index_topk == 2048 (gfx950 shape gate);
            this model covers bf16 indexer weights (dual_gemv). Block-FP8 weights
            run separate GEMM ops instead of dual_gemv and are not covered.
        Dtypes: bf16 x/q_lora/weights, fp8 e4m3 cache (+ fp32 per-token scale).

    Expected Input Dims from trace:
        [(rows, hidden), (rows, q_lora_rank), (rows,), (rows,),
         (pages, page_size, D + 4), (pages, page_size * (D + 4)), (rows,), (rows,),
         (rows, max_pages)]
        e.g. [(12, 6144), (12, 2048), (12,), (12,), (45806, 64, 132),
              (45806, 8448), (12,), (12,), (12, 16386)]

    Expected Input type from trace:
        [BFloat16, BFloat16, long, long, Float8_e4m3fn, Float8_e4m3fn, int, int, int]

    Annotation: required. Each row scores its whole context, a runtime length
        (seqlens) not in Input Dims; the step sq/sk sums supply it. Decode
        steps replayed from a
        CUDA graph usually carry no annotation, so those calls are no-perf.

    Model constants (fixed by the fused path's shape gate, not in Input Dims):
        H = 32 index heads, topk = 2048. D = cache row width - 4 (fp32 scale).

    Roofline -- FLOPs:
        2 * rows * (q_lora_rank * H * D + hidden * (D + H))     # dual_gemv
      + scored_pairs * H * 2 * D                              # LightningIndexerScores
        Counts: projections and q.k scores. Leaves out: rope, Hadamard, quant,
        histogram, top-k.

    Roofline -- bytes moved:
        LightningIndexerScores.bytes (scoring, nodes 3-4):
        bytes_read_q_gate  = rows * H * (D * bpe_kv + 4)    # fp8 q, fp32 head gate
        bytes_read_kv      = cached_keys * (D + 4) * bpe_kv  # cached_keys = total_sk - rows
        bytes_logits       = scored_pairs * 4 * 2            # fp32 logits written, then read by top-k
        bytes_write_topk   = rows * topk * 4                 # int32 KV slot ids
      + this op (nodes 1-2):
        bytes_read_weights = (H * D * q_lora_rank + (D + H) * hidden) * 2
        bytes_read_act     = rows * (hidden + q_lora_rank) * 2
        bytes_gemv_out     = rows * (H * D + D + H) * 2 * 2  # q_proj, kw written then read
        bytes_write_q_gate = rows * H * (D * bpe_kv + 4)     # fp8 q, head gate written by node 2
        bytes_write_kcache = rows * (D + 4) * bpe_kv
        bytes_read_pages   = total_sk / page_size * bpe_page
    """

    _HEADS = 32
    _TOPK = 2048
    _SCALE_BYTES = 4

    @staticmethod
    def get_param_details(event):
        try:
            args = event["args"]
            dims, types = args["Input Dims"], args["Input type"]
            rows, hidden = dims[0]
            q_lora_rank = dims[1][1]
            _, page_size, cache_row = dims[4]
            dtype_kv, dtype_act, dtype_page_table = types[4], types[0], types[8]
            stats = InferenceAttention._parse_chunk_stats(str(event.get("annotation")))
        except (NotImplementedError, ValueError, IndexError, KeyError, TypeError):
            return InferenceAttention.no_perf_param_details()
        cls = sglang_gfx950_fused_indexer
        head_dim = cache_row - cls._SCALE_BYTES
        params = {
            "B": 1,
            "N_Q": rows,
            "H_Q": cls._HEADS,
            "H_KV": 1,
            "N_KV": stats["c_sk"] + stats["g_sk"],
            "d_h_qk": head_dim,
            "d_h_v": head_dim,
            "hidden": hidden,
            "q_lora_rank": q_lora_rank,
            "page_size": page_size,
            "cache_row": cache_row,
            "index_topk": cls._TOPK,
            "scored_pairs": InferenceAttention._causal_kv_pairs(stats),
            "weight_bytes_per_head": 4,  # fp32 head gate (workspace)
            "key_rows": max(stats["c_sk"] + stats["g_sk"] - rows, 0),
            "key_row_bytes": (
                cache_row * name2bpe(dtype_kv) if name2bpe(dtype_kv) else None
            ),
            "logits_bytes": InferenceAttention._causal_kv_pairs(stats) * 4 * 2,
            "topk_bytes": rows * cls._TOPK * 4,  # int32 KV slot ids
            "dtype_Q": dtype_kv,
            "dtype_KV": dtype_kv,
            "dtype_act": dtype_act,
            "dtype_page_table": dtype_page_table,
        }
        params.update(stats)
        return params

    def _gemv_flops(self):
        p = self.param_details
        heads, d = self.H_Q, self.d_h_qk
        return 2 * self.N_Q * (p["q_lora_rank"] * heads * d + p["hidden"] * (d + heads))

    def flops(self):
        scores = super().flops()
        if scores is None:
            return None
        return scores + self._gemv_flops()

    def _prep_bytes(self):
        """Nodes 1-2: projections and the q/k preparation feeding the scoring kernels."""
        p = self.param_details
        bpe_act = name2bpe(p["dtype_act"])
        bpe_kv = name2bpe(p["dtype_KV"])
        bpe_page = name2bpe(p["dtype_page_table"])
        if None in (bpe_act, bpe_kv, bpe_page):
            return None
        rows, heads, d = self.N_Q, self.H_Q, self.d_h_qk
        weights = (heads * d * p["q_lora_rank"] + (d + heads) * p["hidden"]) * bpe_act
        acts = rows * (p["hidden"] + p["q_lora_rank"]) * bpe_act
        gemv_out = rows * (heads * d + d + heads) * bpe_act * 2
        q_gate_write = rows * heads * (d * bpe_kv + p["weight_bytes_per_head"])
        kcache_write = rows * p["cache_row"] * bpe_kv
        pages = (p["c_sk"] + p["g_sk"]) / p["page_size"] * bpe_page
        return weights + acts + gemv_out + q_gate_write + kcache_write + pages

    def bytes(self, bytes_per_element=None):
        scoring = super().bytes()
        if scoring is None:
            return None
        prep = self._prep_bytes()
        return None if prep is None else scoring + prep


def _compressed_indexer_valid_scores(stats, stride=None):
    """Causal-corrected sq*sk mapped into compressed indexer slots.

    Annotation ``sk`` is in token space. Flash CSA lightning-indexer scores
    against keys compressed by ``stride`` (default
    ``_V4PagedDecodeBase.CSA_COMPRESS_STRIDE``). Using uncompressed sqsk
    over-counts decode bytes vs hardware counters by roughly that factor.
    """
    if stride is None:
        stride = _V4PagedDecodeBase.CSA_COMPRESS_STRIDE
    stride = max(int(stride), 1)
    total = 0
    for phase in ("c", "g"):
        dense = (
            stats[f"{phase}_sqsk"]
            - (stats[f"{phase}_sqsq"] - stats[f"{phase}_sq"]) // 2
        )
        if dense > 0:
            total += (int(dense) + stride - 1) // stride
    return total


class sgl_kernel_deepseek_v4_topk_transform_512:
    """
    Perf model for ``sgl_kernel::deepseek_v4_topk_transform_512``.

    Flash / DeepSeek-V4 indexer path: select top-k score indices and rewrite
    them into a paged dst page-table (optionally gathering from a src table).
    Despite the ``_512`` suffix in the op name, ``topk`` is the dst page-table
    width from ``Input Dims`` (commonly 512 on Flash, 1024 on DSV4-Pro).

    Approximate signature (SGLang / sgl_kernel)::

        deepseek_v4_topk_transform_512(
            score,           # [rows, L_max], score dtype (often float/fp32)
            lengths,         # [rows], int — valid score count per row
            src_page_table,  # [rows, aux] or similar, int indices
            dst_page_table,  # [rows, topk], int — top-k / page indices
            ...              # scalars / unused trailing args
        )

    Expected ``Input Dims`` / ``Input type``:
        [0] score (rows, L_max) — dtype score
        [1] lengths (rows,) — int
        [2] src/aux indices — int
        [3] dst / topk indices (rows, topk) — int; ``topk`` from this width
    Non-tensor: step annotation supplies causal sq/sk; valid score traffic is
    compressed by the CSA indexer stride (see ``_compressed_indexer_valid_scores``).
    """

    category = "InferenceAttention"
    bwd_category = None

    def __init__(self, event, arch=None, python_path=None):
        self.event = event
        self.arch = arch
        self.python_path = python_path
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        try:
            stats = InferenceAttention._parse_chunk_stats(str(event.get("annotation")))
            dims = event["args"]["Input Dims"]
            types = event["args"]["Input type"]
            rows = dims[0][0]
            # topk from dst page-table width (Flash 512 / Pro 1024), not the op name.
            topk = dims[3][1] if len(dims) > 3 and dims[3] and len(dims[3]) > 1 else 512
            params = {
                "rows": rows,
                "topk": topk,
                "dtype_score": types[0],
                "dtype_page_table": types[3] if len(types) > 3 else "int",
            }
        except (NotImplementedError, ValueError, IndexError, KeyError, TypeError):
            return {"_no_perf": True}
        params.update(stats)
        params["valid_scores"] = _compressed_indexer_valid_scores(stats)
        return params

    def flops(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        return p["valid_scores"]

    def bytes(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        bpe_score = name2bpe(p["dtype_score"])
        bpe_idx = name2bpe(p["dtype_page_table"]) or 4
        if bpe_score is None:
            return None
        rows, topk = p["rows"], p["topk"]
        gathered = min(topk, p["valid_scores"] / rows) if rows else 0
        read_scores = p["valid_scores"] * bpe_score
        return read_scores + rows * (gathered + topk) * bpe_idx

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for indexer top-k is not defined.")

    def bytes_bwd(self):
        raise NotImplementedError("Backward pass for indexer top-k is not defined.")

    def get_compute_precision(self):
        dtype = self.param_details.get("dtype_score")
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        return "vector"


class sgl_kernel_fast_topk:
    """
    Perf model for ``sgl_kernel::fast_topk`` (Flash decode indexer selection).

    Selects the top-k score indices per row from a (possibly padded) score
    buffer; used on the Flash decode indexer path alongside
    ``deepseek_v4_topk_transform_512``.

    Approximate signature (SGLang / sgl_kernel)::

        fast_topk(
            score,      # [rows, L_max], score dtype (often float/fp32)
            topk_idx,   # [rows, topk], int — written top-k indices
            lengths,    # [rows], int — valid score count per row
            ...
        )

    Expected ``Input Dims`` / ``Input type``:
        [0] score (rows, L_max) — dtype score
        [1] topk_idx (rows, topk) — int; ``topk`` from this width
        [2] lengths (rows,) — int
    Non-tensor: step annotation supplies causal sq/sk; valid score traffic is
    compressed by the CSA indexer stride (see ``_compressed_indexer_valid_scores``).
    """

    category = "InferenceAttention"
    bwd_category = None

    def __init__(self, event, arch=None, python_path=None):
        self.event = event
        self.arch = arch
        self.python_path = python_path
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        try:
            stats = InferenceAttention._parse_chunk_stats(str(event.get("annotation")))
            dims = event["args"]["Input Dims"]
            types = event["args"]["Input type"]
            rows, l_max = dims[0][0], dims[0][1]
            topk = dims[1][1] if len(dims) > 1 and dims[1] and len(dims[1]) > 1 else 0
            params = {
                "rows": rows,
                "l_max": l_max,
                "topk": topk,
                "dtype_score": types[0],
                "dtype_idx": types[1] if len(types) > 1 else "int",
            }
        except (NotImplementedError, ValueError, IndexError, KeyError, TypeError):
            return {"_no_perf": True}
        params.update(stats)
        params["valid_scores"] = _compressed_indexer_valid_scores(stats)
        return params

    def flops(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        return p["valid_scores"]

    def bytes(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        bpe_score = name2bpe(p["dtype_score"])
        bpe_idx = name2bpe(p["dtype_idx"]) or 4
        if bpe_score is None:
            return None
        rows, topk = p["rows"], p["topk"]
        return p["valid_scores"] * bpe_score + rows * topk * bpe_idx

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for fast_topk is not defined.")

    def bytes_bwd(self):
        raise NotImplementedError("Backward pass for fast_topk is not defined.")

    def get_compute_precision(self):
        dtype = self.param_details.get("dtype_score")
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        return "vector"


def _uniform_row_tokens(stats):
    """Tokens each query row sees, per phase, assuming uniform requests.

    The annotation carries only sums, so a phase's requests are taken as
    ``n = round(sq^2 / sqsq)`` equal requests of ``q = sq / n`` rows and
    ``s = sk / n`` tokens (the convention ``chunk_stats_annotation`` uses);
    row ``i`` of a request sees ``s - q + i + 1`` tokens (causal). Returns None
    when the sums do not split into whole requests.
    """
    tokens = []
    for p in ("c", "g"):
        sq, sk, sqsq = stats[f"{p}_sq"], stats[f"{p}_sk"], stats[f"{p}_sqsq"]
        if not sq:
            continue
        if not sqsq:
            return None
        n = max(1, round(sq * sq / sqsq))
        if sq % n:
            return None
        q, s = sq // n, round(sk / n)
        tokens.extend(max(s - q + i + 1, 0) for _ in range(n) for i in range(q))
    return tokens


class sglang_topk_transform_paged_v2:
    """
    Performance model for launcher_shapes::topk_transform_paged_v2.

    Reference implementation:
        python/sglang/kernels/ops/attention/dsv4/topk.py (topk_transform_paged_v2)
        python/sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh (TopKKernel::transform_paged)

    Fused top-k + page-table transform: row ``b`` selects the top ``k`` of
    ``scores[b, 0:seq_lens[b]]`` and writes them as page-table slots (and raw
    positions when ``out_raw_indices`` is given), -1 padded. A row with
    ``seq_lens[b] <= k`` takes the trivial path and reads no scores.

    Signature:
        def topk_transform_paged_v2(
            scores: torch.Tensor,            # [0] input, fp32 [rows, W] (capacity; row b valid below seq_lens[b])
            seq_lens: torch.Tensor,          # [1] input, int32 [rows]
            page_tables: Optional[torch.Tensor],  # [2] optional input, int32 [rows, P]
            out_page_indices: torch.Tensor,  # [3] output, int32 [rows, k]
            page_size: int,                  # [4] scalar, power of two
            metadata: torch.Tensor,          # [5] input, int32 [rows + 1, 2] (plan_topk_v2)
            out_raw_indices: Optional[torch.Tensor] = None,  # [6] optional output, int32 [rows, k]
        ) -> None

    Options:
        Shape variants (the call sites, told apart by the recorded shapes;
            t = tokens a query row sees, from the step annotation):
            paged   -- page_tables [rows, P > 1], W < P * page_size: a FULL or
                       candidate-producer indexer row. K2i sizes it as
                       min(P * page_size, bound_max), where bound_max is the
                       server's longest context in ratio-1 positions
                       (sgl_amd_mono deepseek_v41/gfx950/indexer/runner.py score,
                       spec.py enable_k2i), so a row capped below its page-table
                       capacity scores token positions: seq_len = max(t, 1).
            paged at full capacity (W == P * page_size) -- the layer's compress
                       ratio (columns = t // ratio) is not recorded: no-perf.
            block   -- no page_tables, page_size == 1: level-one candidate-block
                       top-k (candidate_blocks_hip.select_candidate_blocks_hip);
                       seq_len = ceil(t / CANDIDATE_BLOCK_SIZE), block size 8
                       (kernels/ops/attention/dsv4/candidate_table.py).
            compact -- page_tables [rows, 1], page_size >= W: top-k within the
                       compact candidate row (topk_compact_candidate_rows,
                       K2iRunner.select reindex); seq_len = min(t, W).
            Any other layout: no-perf. Every seq_len is capped at W.
            The candidate path (block, compact) scores token positions, as
            low_ratio_decode_rows_fit_candidate_span compares token lengths with
            the candidate span.
        Allowed values: k <= 2048, page_size a power of two.
        Dtypes: fp32 scores; int32 seq_lens, page tables, metadata and outputs.

    Expected Input Dims from trace:
        [(rows, W), (rows,), (rows, P) or (), (rows, k), (), (rows + 1, 2), (rows, k) or ()]
        e.g. [(12, 1048704), (12,), (12, 16392), (12, 512), (), (13, 2), (12, 512)]

    Expected Input type from trace:
        [float, int, int or '', int, Scalar, int, int or '']

    Concrete Inputs[4] = page_size

    Annotation: required, the detailed step form with sq/sk sums (for verify:
        step[VERIFY bs=N g_sq= g_sqsq= g_sqsk= g_sk= forward_id=N]). Rows guard:
        c_sq + g_sq must equal rows. Per-row lengths assume uniform requests
        within a phase (see _uniform_row_tokens). Without the sums the model is
        no-perf; it never falls back to the buffer width W.

    Roofline -- FLOPs:
        scored = sum over rows with seq_len > k of seq_len
        flops  = scored    # one compare / histogram update per scored element
        Counts: selection over the valid prefix. Leaves out: radix passes,
        split-path second pass, tie refinement, trivial rows.

    Roofline -- bytes moved:
        bytes_read_scores  = scored * bpe_score
        bytes_read_lens    = rows * bpe_int
        bytes_read_meta    = (rows + 1) * 2 * bpe_int
        bytes_read_pages   = sum over rows of min(ceil(seq_len / page_size), P, min(seq_len, k)) * bpe_int
                             (only with page_tables)
        bytes_write_out    = rows * k * bpe_int * (2 if out_raw_indices else 1)
        Total              = sum of the above

    Notes:
        The split path (topk_split_hist + topk_split_select) scans a long row
        twice and the radix passes may rescan it; those are kernel artifacts and
        stay out of the model.
    """

    category = "InferenceAttention"
    bwd_category = None
    CANDIDATE_BLOCK_SIZE = 8

    def __init__(self, event, arch=None, python_path=None):
        self.event = event
        self.arch = arch
        self.python_path = python_path
        self.param_details = self.get_param_details(event)

    @staticmethod
    def _site(width, pt_dims, page_size):
        if not pt_dims:
            return "block" if page_size == 1 else None
        pages = pt_dims[1]
        if pages == 1 and page_size >= width:
            return "compact"
        if pages > 1 and width < pages * page_size:
            return "paged"
        return None

    @classmethod
    def get_param_details(cls, event):
        try:
            args = event["args"]
            dims, types = args["Input Dims"], args["Input type"]
            rows, width = dims[0]
            topk = dims[3][1]
            pt_dims = list(dims[2]) if dims[2] else []
            has_raw = len(dims) > 6 and bool(dims[6])
            page_size = int(args["Concrete Inputs"][4])
            stats = InferenceAttention._parse_chunk_stats(str(event.get("annotation")))
        except (NotImplementedError, ValueError, IndexError, KeyError, TypeError):
            return {"_no_perf": True}
        site = cls._site(width, pt_dims, page_size)
        tokens = _uniform_row_tokens(stats)
        if site is None or tokens is None or len(tokens) != rows:
            return {"_no_perf": True, "site": site, **stats}
        if site == "block":
            b = cls.CANDIDATE_BLOCK_SIZE
            lens = [min(-(-t // b), width) for t in tokens]
        elif site == "compact":
            lens = [min(t, width) for t in tokens]
        else:
            lens = [min(max(t, 1), width) for t in tokens]
        pages = pt_dims[1] if pt_dims else 0
        params = {
            "site": site,
            "rows": rows,
            "width": width,
            "topk": topk,
            "page_size": page_size,
            "page_table_cols": pages,
            "has_raw": has_raw,
            "seq_lens_sum": sum(lens),
            "scored": sum(n for n in lens if n > topk),
            "pages_read": (
                sum(min(-(-n // page_size), pages, min(n, topk)) for n in lens)
                if pages
                else 0
            ),
            "dtype_score": types[0],
            "dtype_int": types[1],
        }
        params.update(stats)
        return params

    def flops(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        return p["scored"]

    def bytes(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        bpe_score = name2bpe(p["dtype_score"])
        bpe_int = name2bpe(p["dtype_int"])
        if bpe_score is None or bpe_int is None:
            return None
        rows, topk = p["rows"], p["topk"]
        outputs = rows * topk * bpe_int * (2 if p["has_raw"] else 1)
        return (
            p["scored"] * bpe_score
            + rows * bpe_int
            + (rows + 1) * 2 * bpe_int
            + p["pages_read"] * bpe_int
            + outputs
        )

    def flops_bwd(self):
        raise NotImplementedError("Backward pass for top-k transform is not defined.")

    def bytes_bwd(self):
        raise NotImplementedError("Backward pass for top-k transform is not defined.")

    def get_compute_precision(self):
        dtype = self.param_details.get("dtype_score")
        return torch_dtype_map(dtype) if dtype else None

    def get_maf_type(self):
        return "vector"


class fused_k_norm_rope_q_flashmla:
    """
    FlashMLA fused K-RMSNorm + RoPE + Q prep
    (`fused_k_norm_rope_q_flashmla` / `fused_k_norm_rope_flashmla_with_q`).

    Geometry from injector stamps (tokens, head_dim=512, rope_dim=64 defaults).
    """

    category = "FusedRoPE"
    bwd_category = None

    def __init__(self, event, arch=None, python_path=None):
        self.event = event
        self.arch = arch
        self.python_path = python_path
        self.param_details = self.get_param_details(event)

    @staticmethod
    def get_param_details(event):
        try:
            args = event.get("args") or {}
            annotation = str(event.get("annotation", "NA"))
            try:
                stats = InferenceAttention._parse_chunk_stats(annotation)
                tokens = stats["c_sq"] + stats["g_sq"]
            except (NotImplementedError, ValueError, TypeError):
                tokens = int(args.get("num_tokens") or 0)
            d_h = int(args.get("d_h") or 512)
            rope_dim = int(args.get("rope_dim") or 64)
            if tokens <= 0:
                return {"_no_perf": True}
            return {
                "tokens": tokens,
                "d_h": d_h,
                "rope_dim": rope_dim,
                "dtype": "c10::BFloat16",
            }
        except (ValueError, KeyError, TypeError):
            return {"_no_perf": True}

    def flops(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        # RMSNorm ~2*d_h + RoPE ~6*rope_dim per token (sin/cos apply pair)
        return p["tokens"] * (2 * p["d_h"] + 6 * p["rope_dim"])

    def bytes(self):
        p = self.param_details
        if p.get("_no_perf"):
            return None
        bpe = name2bpe(p["dtype"]) or 2
        # read K + write rotated K (+ optional Q touch ~ same width)
        return 3 * p["tokens"] * p["d_h"] * bpe

    def get_compute_precision(self):
        if self.param_details.get("_no_perf"):
            return None
        return "bf16"

    def get_maf_type(self):
        return "vector"


class muse_extend(InferenceAttention):
    """Perf model for ``launcher_shapes::muse_extend_attention`` (Muse-Spark
    target-model EXTEND), the shape-profiler cpu_op that launches the Gluon
    ``_muse_extend_kernel``.

    Target-model EXTEND / speculative-verify attention for Muse-Spark, issued
    through the aiter extend backend (``_forward_extend_unified``). Standard
    causal GQA attention over a paged KV cache; not MLA.

    Arg layout (sglang kernels/ops/attention/muse_extend_gluon.py):
        0  Q        (N_Q, H_Q, d_h_qk)                    fp8 e4m3
        1  K cache  (num_blocks, block_size, H_KV, d_h)   fp8 e4m3  (paged)
        2  V cache  (num_blocks, block_size, H_KV, d_h)   fp8 e4m3  (paged)
        3  output   (N_Q, H_Q, d_h_v)                     bf16
        4..9        scalars / metadata (scales, cu_seqlens)
    """

    category = "InferenceAttention"
    bwd_category = None

    @classmethod
    def get_param_details(cls, event, arch=None):
        # The launcher cpu_op records Input Dims/type, so this is a vanilla
        # InferenceAttention: delegate Q/K geometry and dtype parsing to the base. Patch only the
        # two muse specifics: the value/output head dim (from the output
        # tensor, arg 3) and the causal flag.
        params = InferenceAttention.get_param_details(event)
        if params.get("_no_perf"):
            return params
        try:
            out_shape = event["args"]["Input Dims"][3]
            params["d_h_v"] = out_shape[-1]
            params["dtype_out"] = event["args"]["Input type"][3]
        except (IndexError, KeyError, TypeError):
            pass
        params["causal"] = True
        return params

    def bytes(self, bytes_per_element=None):
        """Correct the output write to its real dtype.

        The shared :meth:`InferenceAttention.bytes` counts the output write in
        the Q-dtype bucket (fp8 for muse); the muse output is bf16
        (``Input type[3]``). Add the extra bytes for the output elements.
        """
        base = super().bytes(bytes_per_element)
        if base is None:
            return None
        dtype_out = self.param_details.get("dtype_out")
        if not dtype_out:
            return base
        bpe_out = name2bpe(dtype_out)
        bpe_q = (
            bytes_per_element
            if bytes_per_element is not None
            else (name2bpe(self.param_details.get("dtype_Q")) or 2)
        )
        if not bpe_out or bpe_out == bpe_q:
            return base
        p = self.param_details
        out_elems = p["B"] * (p["c_sq"] + p["g_sq"]) * p["H_Q"] * p["d_h_v"]
        return base + out_elems * (bpe_out - bpe_q)


class muse_extend_fly(muse_extend):
    """Perf model for ``launcher_shapes::muse_extend_attention_fly``, the
    shape-profiler cpu_op that launches the FlyDSL ``muse_extend_fly`` kernel.

    Identical attention to the Gluon :class:`muse_extend`
    (``_muse_extend_kernel``), except this kernel computes the softmax
    denominator on the matrix cores as a ``ones x P^T`` row-sum (the Gluon
    kernel does it with VALU adds). That row-sum is a rank-1 reduction over the
    keys, so it adds **one depth** of matrix work over the same interaction
    count I.

        flops = H_Q * I * (d_h_qk + d_h_v + 1)
    """

    def flops(self):
        base = super().flops()
        if base is None:
            return None
        depth = self.d_h_qk + self.d_h_v
        if depth <= 0:
            return base
        # ones x P^T softmax denominator: a rank-1 (depth-1) row-sum over the
        # keys, adding H_Q * I matrix MACs. base = H_Q * I * depth, so this is
        # base + base/depth.
        return base // depth * (depth + 1)
