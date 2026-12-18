###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""KV-cache dtype propagation from paged-attention leaves to attention parents."""

from TraceLens.PerfModel.extensions.attention_perf_model_extensions import (
    vllm_unified_attention_with_output,
)
from TraceLens.Trace2Tree.extensions.paged_attn_perf_meta import (
    mark_aiter_paged_attn_kvcache_dtype,
    mark_rocm_paged_attn_kvcache_dtype,
)
from TraceLens.Trace2Tree.extensions.pseudo_ops_registry import (
    apply_pseudo_op_extensions,
)

_ANN = "step[DECODE bs=1 g_sq=32 g_sk=55086 g_sqsq=32 g_sqsk=55086]"
_FP8 = "c10::Float8_e4m3fn"
_BF16 = "c10::BFloat16"


class _Tree:
    def __init__(self, events):
        self.events = list(events.values())
        self.events_by_uid = events
        self.name2event_uids = {}
        for event in self.events:
            self.name2event_uids.setdefault(event["name"], []).append(event["UID"])

    def get_UID2event(self, uid):
        return self.events_by_uid[uid]

    def get_parent_event(self, event):
        parent = event.get("parent")
        if parent is None:
            return None
        return self.events_by_uid[parent]


def _attention_parent():
    return {
        "UID": 1,
        "name": "vllm::unified_attention_with_output",
        "cat": "cpu_op",
        "parent": None,
        "annotation": _ANN,
        "args": {
            "Input Dims": [[32, 64, 64], [32, 8, 64], [32, 8, 64], [32, 64, 64]],
            "Input type": [_BF16, _BF16, _BF16, _BF16],
        },
    }


def test_rocm_paged_attention_propagates_fp8_kv_dtype():
    events = {
        1: _attention_parent(),
        2: {
            "UID": 2,
            "name": "hipModuleLaunchKernel",
            "cat": "cuda_runtime",
            "parent": 1,
            "args": {},
        },
        3: {
            "UID": 3,
            "name": "_rocm_C::paged_attention",
            "cat": "cpu_op",
            "parent": 2,
            "args": {
                "Input type": [
                    _BF16,
                    "float",
                    "float",
                    "float",
                    _BF16,
                    _FP8,
                    _FP8,
                ]
            },
        },
    }
    tree = _Tree(events)
    apply_pseudo_op_extensions(tree)

    parent = tree.get_UID2event(1)
    assert parent["attention_perf_meta"] == {
        "k_cache_dtype": _FP8,
        "v_cache_dtype": _FP8,
    }
    assert "attention_perf_meta" not in tree.get_UID2event(2)

    model = vllm_unified_attention_with_output(parent)
    plain = vllm_unified_attention_with_output(
        {"annotation": _ANN, "args": parent["args"]}
    )
    assert model.param_details["dtype_Q"] == _BF16
    assert model.param_details["dtype_KV"] == _FP8
    assert plain.param_details["dtype_KV"] == _BF16
    assert model.bytes() < plain.bytes()


def test_aiter_paged_attention_v1_propagates_fp8_kv_dtype():
    events = {
        1: _attention_parent(),
        2: {
            "UID": 2,
            "name": "aiter::paged_attention_v1",
            "cat": "cpu_op",
            "parent": 1,
            "args": {"Input type": [_BF16, _BF16, _BF16, _FP8, _FP8]},
        },
    }
    tree = _Tree(events)
    mark_aiter_paged_attn_kvcache_dtype(tree)
    parent = tree.get_UID2event(1)
    model = vllm_unified_attention_with_output(parent)
    assert parent["attention_perf_meta"]["k_cache_dtype"] == _FP8
    assert parent["attention_perf_meta"]["v_cache_dtype"] == _FP8
    assert model.param_details["dtype_KV"] == _FP8


def test_short_input_type_list_is_skipped():
    tree = _Tree(
        {
            1: {
                "UID": 1,
                "name": "_rocm_C::paged_attention",
                "cat": "cpu_op",
                "parent": None,
                "args": {"Input type": [_BF16]},
            }
        }
    )
    mark_rocm_paged_attn_kvcache_dtype(tree)
    assert "attention_perf_meta" not in tree.get_UID2event(1)
