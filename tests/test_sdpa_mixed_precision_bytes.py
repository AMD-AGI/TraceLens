###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""SDPA byte counts when Q has a different dtype from K and V.

An fp8 KV cache with a bfloat16 query moves K and V at one byte and Q and the
output at two. The forward formula, the backward formula, the perf report's
``bytes()`` call, and the SDPA tile model all have to count them that way.
"""

from TraceLens.PerfModel import sdpa_tile
from TraceLens.PerfModel.extensions.attention_perf_model_extensions import (
    InferenceAttention,
    aiter_fmha_v3_varlen_fwd,
    pa_sparse_prefill_opus_fwd,
)
from TraceLens.PerfModel.perf_model import (
    SDPA,
    aiter__fmha_v3_backward,
    aiter__fmha_v3_bwd,
    aiter__fmha_v3_varlen_backward,
    aiter__fmha_v3_varlen_bwd,
    aiter__mha_bwd,
    flash_attention,
    flash_attention_backward,
    flash_attention_varlen_backward,
)

BF16 = "c10::BFloat16"
FP8 = "c10::Float8_e4m3fn"

# (B=2, N=512, H=16, d_h=64) in bnhd order
_SHAPE = [2, 512, 16, 64]
_ELEMS = 2 * 512 * 16 * 64
_STRIDE = (512 * 16 * 64, 16 * 64, 64, 1)


def _fwd_event(q=BF16, k=BF16, v=BF16):
    return {
        "name": "flash_attn::_flash_attn_forward",
        "args": {
            "Input Dims": [_SHAPE, _SHAPE, _SHAPE],
            "Input type": [q, k, v],
            "Input Strides": [_STRIDE] * 3,
            "Concrete Inputs": ["", "", "", "0.0", "", "True"],
        },
    }


def _bwd_event(dout=BF16, q=BF16, k=BF16, v=BF16):
    return {
        "name": "flash_attn::_flash_attn_backward",
        "args": {
            "Input Dims": [_SHAPE] * 4,
            "Input type": [dout, q, k, v],
            "Input Strides": [_STRIDE] * 4,
            "Concrete Inputs": ["", "", "", "", "", "", "", "", "0.0", "", "True"],
        },
    }


class TestForward:
    def test_the_widths_come_from_the_trace_unless_a_call_overrides_them(self):
        # The report calls bytes() with no argument. Q and Out count at 2
        # bytes and K and V at 1.
        mixed = flash_attention(_fwd_event(q=BF16, k=FP8, v=FP8))
        assert mixed.bytes() == 2 * _ELEMS * 2 + 2 * _ELEMS * 1

        # A uniform trace is unchanged, at either width.
        bf16 = flash_attention(_fwd_event())
        assert bf16.bytes() == 4 * _ELEMS * 2
        assert bf16.bytes() == bf16.bytes(bytes_per_element=2)
        assert flash_attention(_fwd_event(FP8, FP8, FP8)).bytes() == 4 * _ELEMS

        # An explicit width is uniform, whatever the trace says.
        assert mixed.bytes(bytes_per_element=2) == 4 * _ELEMS * 2
        # An explicit KV width overrides only the traced KV width.
        assert bf16.bytes(kv_bytes_per_element=1) == 2 * _ELEMS * 2 + 2 * _ELEMS

        # K and V with different dtypes count at the wider one.
        model = flash_attention(_fwd_event(q=BF16, k=FP8, v=BF16))
        assert model.bytes() == 4 * _ELEMS * 2


class TestBackward:
    def test_the_formula_and_the_report_call_split_q_side_and_kv_side(self):
        full = SDPA.bytes_bwd_func(2, 512, 16, 512, 16, 64, 64, True, 2)
        mixed = SDPA.bytes_bwd_func(
            2, 512, 16, 512, 16, 64, 64, True, 2, kv_bytes_per_element=1
        )
        # Q, dOut and dQ at the activation width. K, V, dK and dV at the cache width.
        assert full == 7 * _ELEMS * 2
        assert mixed == 3 * _ELEMS * 2 + 4 * _ELEMS * 1
        # Without a KV width the formula is uniform.
        assert SDPA.bytes_bwd_func(
            2, 512, 16, 512, 16, 64, 64, True, 4
        ) == SDPA.bytes_bwd_func(
            2, 512, 16, 512, 16, 64, 64, True, 4, kv_bytes_per_element=4
        )

        # dout is input 0. Q, K and V are inputs 1 to 3.
        model = flash_attention_backward(_bwd_event(q=BF16, k=FP8, v=FP8))
        assert model.bytes() == 3 * _ELEMS * 2 + 4 * _ELEMS * 1
        assert model.bytes() == model.bytes_bwd()
        # The dout dtype never sets the KV width.
        fp8_dout = flash_attention_backward(_bwd_event(dout=FP8))
        assert fp8_dout.bytes() == 7 * _ELEMS * 2

        # The wrapper's varlen backward drops any aiter dummy, then leads with dout.
        assert aiter__fmha_v3_varlen_backward.qkv_input_idx == (1, 2, 3)


class TestTileModel:
    def test_tile_model_prices_the_same_bytes_as_the_report(self):
        captured = {}

        def fake_time(arch, dtype, dtype_A_B, nbytes, *args, **kwargs):
            captured["bytes"] = nbytes
            return 1.0

        model = flash_attention(_fwd_event(q=BF16, k=FP8, v=FP8))
        arch = {"mem_bw_gbps": 8000, "num_cus": 256}
        original = sdpa_tile.sdpa_fwd_time_us
        sdpa_tile.sdpa_fwd_time_us = fake_time
        try:
            sdpa_tile.sdpa_tile_time_us(model, arch, gemm_time=None)
        finally:
            sdpa_tile.sdpa_fwd_time_us = original
        assert captured["bytes"] == model.bytes()

    def test_forward_flash_needs_no_l1_bandwidth(self):
        # l1_bw_gbps is only required for backward. A flash forward on an arch
        # that omits it times its softmax against HBM instead of raising.
        model = flash_attention(_fwd_event())
        arch = {
            "mem_bw_gbps": 5300,
            "num_cus": 304,
            "gemm_units_per_cu": 4,
            "freq_mhz": 2100,
        }

        def gemm_time(*args, **kwargs):
            return 1.0

        without_l1 = sdpa_tile.sdpa_tile_time_us(model, arch, gemm_time)
        with_l1 = sdpa_tile.sdpa_tile_time_us(
            model, {**arch, "l1_bw_gbps": 100}, gemm_time
        )

        assert without_l1 > 0
        assert with_l1 > 0


class TestMissingTrace:
    class _NoTrace(SDPA):
        @staticmethod
        def get_param_details(event):
            dims = dict(B=1, N_Q=8, H_Q=2, N_KV=8, H_KV=2, d_h_qk=4, d_h_v=4)
            return {**dims, "causal": False}

    def test_a_missing_trace_falls_back_to_two_bytes_and_does_not_raise(self):
        model = self._NoTrace({})
        assert model.bytes() == model.bytes(bytes_per_element=2)

        # A short input type list is a missing trace too.
        for types in ([], [BF16], [BF16, BF16]):
            event = _fwd_event()
            event["args"]["Input type"] = types
            assert flash_attention(event).bytes() > 0, types


class TestBackwardBytesForwarding:
    def test_every_backward_op_hands_both_widths_to_bytes_bwd(self, monkeypatch):
        for cls in [
            flash_attention_backward,
            flash_attention_varlen_backward,
            aiter__fmha_v3_backward,
            aiter__fmha_v3_bwd,
            aiter__fmha_v3_varlen_bwd,
            aiter__fmha_v3_varlen_backward,
            aiter__mha_bwd,
        ]:
            calls = []

            def fake_bytes_bwd(
                self, bytes_per_element=None, kv_bytes_per_element=None, calls=calls
            ):
                calls.append((bytes_per_element, kv_bytes_per_element))
                return 123

            with monkeypatch.context() as patch:
                patch.setattr(cls, "bytes_bwd", fake_bytes_bwd)
                op = cls.__new__(cls)

                assert op.bytes(2, 1) == 123, cls
                assert op.bytes() == 123, cls
            assert calls == [(2, 1), (None, None)], cls


class TestInferenceAttention:
    """Inference attention takes widths the way ``SDPA`` does.

    Only the cached K and V are read at the KV-cache width. The current chunk
    is still in the query dtype.
    """

    _DIMS = dict(B=1, H_Q=8, H_KV=2, d_h_qk=64, d_h_v=64)
    _DECODE = dict(c_sq=0, c_sk=0, g_sq=1, g_sk=1025)

    def _expected(self, bpe, kv_bpe):
        return InferenceAttention.bytes_func(
            *self._DIMS.values(), *self._DECODE.values(), bpe, kv_bpe
        )

    def _model(self, dtype_q=BF16, dtype_kv=FP8):
        params = {
            **self._DIMS,
            **self._DECODE,
            "N_Q": 1,
            "N_KV": 1025,
            "dtype_Q": dtype_q,
            "dtype_KV": dtype_kv,
        }

        class _Decode(InferenceAttention):
            @staticmethod
            def get_param_details(event):
                return params

        return _Decode({})

    def test_the_widths_come_from_the_trace_unless_a_call_overrides_them(self):
        # The report call reads each width from the trace.
        assert self._model().bytes() == self._expected(2, 1)
        # An explicit width alone applies to every tensor.
        assert self._model().bytes(2) == self._expected(2, 2)
        assert self._model().bytes(1) == self._expected(1, 1)
        # An explicit KV width overrides only the traced KV width.
        assert self._model().bytes(kv_bytes_per_element=2) == self._expected(2, 2)
        assert self._model().bytes(kv_bytes_per_element=1) == self._expected(2, 1)
        # Both explicit.
        assert self._model().bytes(2, 1) == self._expected(2, 1)
        assert self._model().bytes(1, 2) == self._expected(1, 2)
        # No dtype anywhere is two bytes, and a missing KV dtype is the query's.
        assert self._model(None, None).bytes() == self._expected(2, 2)
        assert self._model(dtype_kv=None).bytes() == self._expected(2, 2)

    def test_the_varlen_core_fallback_passes_both_widths_on(self, monkeypatch):
        calls = []

        class _Core:
            def bytes(self, bytes_per_element=None, kv_bytes_per_element=None):
                calls.append((bytes_per_element, kv_bytes_per_element))
                return 7

        model = aiter_fmha_v3_varlen_fwd.__new__(aiter_fmha_v3_varlen_fwd)
        model.param_details = {"_fallback_core": True}
        monkeypatch.setattr(
            aiter_fmha_v3_varlen_fwd, "_core_model", lambda self: _Core()
        )

        assert model.bytes() == 7
        assert model.bytes(2, 1) == 7
        assert calls == [(None, None), (2, 1)]

    def test_sparse_prefill_reads_the_cache_at_the_kv_width(self):
        model = pa_sparse_prefill_opus_fwd.__new__(pa_sparse_prefill_opus_fwd)
        model.param_details = {
            "dtype_Q": BF16,
            "dtype_KV": FP8,
            "dtype_out": BF16,
            "pairs": 1000,
            "kv_rows": 1000,
            "index_bytes": 0,
        }
        model.N_Q, model.H_Q, model.d_h_qk, model.d_h_v = 16, 8, 64, 64
        qo = 2 * 16 * 8 * 64
        assert model.bytes() == qo * 2 + 1000 * 64 * 1
        assert model.bytes(2) == qo * 2 + 1000 * 64 * 2
        assert model.bytes(kv_bytes_per_element=2) == qo * 2 + 1000 * 64 * 2
