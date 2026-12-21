###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit tests for TraceLens.TraceUtils.annotation_utils.

Covers every worked annotation examples
- vLLM native / detailed (``execute_...``)
- SGLang native / detailed (``step[...]``)
- ATOM (``prefill[]`` / ``decode[]``)
- capture annotations and non-matching input.

Each case asserts the parsed ``kind``, the populated ``IterationAnnotation``
fields, and (where relevant) ``meta`` and ``has_sqsk`` / ``chunk_stats()``.

The ``iter_details()`` / ``full_details()`` dicts are covered separately, since
both are consumed by key elsewhere and must agree on ``batch_size``.
"""

import pytest

from TraceLens.TraceUtils.utils.annotation_utils import (
    PHASE_DECODE_ONLY,
    PHASE_PREFILL_ONLY,
    PHASE_PREFILLDECODE,
    CAPTURE_ROLE_DRAFTER,
    CAPTURE_ROLE_DRAFTER_EXTEND,
    CAPTURE_ROLE_TARGET,
    SPEC_PHASE_DRAFT_DECODE,
    SPEC_PHASE_DRAFT_EXTEND,
    SPEC_PHASE_DRAFT_PREFILL,
    SPEC_PHASE_MIXED,
    SPEC_PHASE_PREFILL,
    SPEC_PHASE_VERIFY,
    CaptureAnnotation,
    IterationAnnotation,
    average_detail,
    classify_phase,
    find_known_annotations,
    find_phase_from_window,
    find_spec_decode_annotations,
    has_context,
    has_generation,
    is_decode_only,
    is_mixed,
    is_prefill_only,
    iteration_details,
    spec_decode_batch_sizes,
    spec_span_roles,
)

# Case tables: (name, kind, expected_fields, expected_meta)
VLLM_CASES = [
    (
        "execute_context_2(14721)_generation_0(0)",
        "vllm_native",
        dict(
            batch_size=14721,
            context_requests=2,
            context_sum=14721,
            generation_requests=0,
            generation_sum=0,
            has_sqsk=False,
        ),
        {},
    ),
    (
        "execute_context_0(0)_generation_64(64)",
        "vllm_native",
        dict(
            batch_size=64,
            context_requests=0,
            context_sum=0,
            generation_requests=64,
            generation_sum=64,
            has_sqsk=False,
        ),
        {},
    ),
    (  # spec-decode / MTP: generation_sum (128) exceeds request count (32)
        "execute_context_0(0)_generation_32(128)",
        "vllm_native",
        dict(
            batch_size=128,
            context_requests=0,
            context_sum=0,
            generation_requests=32,
            generation_sum=128,
            has_sqsk=False,
        ),
        {},
    ),
    (  # mixed: both phases populated
        "execute_context_2(6144)_generation_3(3)",
        "vllm_native",
        dict(
            batch_size=6147,
            context_requests=2,
            context_sum=6144,
            generation_requests=3,
            generation_sum=3,
            has_sqsk=False,
        ),
        {},
    ),
    # --- detailed (detailed_trace_annotation) ---
    (  # fresh prefill -> sk == sq, sqsk == sqsq
        "execute_14721_context_2(sq14721sk14721sqsq108745533sqsk108745533)"
        "_generation_0(sq0sk0sqsq0sqsk0)",
        "vllm_detailed",
        dict(
            batch_size=14721,
            context_requests=2,
            c_sq=14721,
            c_sk=14721,
            c_sqsq=108745533,
            c_sqsk=108745533,
            context_sum=14721,
            generation_requests=0,
            g_sq=0,
            g_sk=0,
            g_sqsq=0,
            g_sqsk=0,
            generation_sum=0,
            has_sqsk=True,
        ),
        {},
    ),
    (  # chunked prefill -> sk / sqsk diverge from fresh case
        "execute_14721_context_2(sq14721sk16221sqsq108745533sqsk120007533)"
        "_generation_0(sq0sk0sqsq0sqsk0)",
        "vllm_detailed",
        dict(
            batch_size=14721,
            context_requests=2,
            c_sq=14721,
            c_sk=16221,
            c_sqsq=108745533,
            c_sqsk=120007533,
            context_sum=14721,
            generation_requests=0,
            g_sq=0,
            g_sk=0,
            g_sqsq=0,
            g_sqsk=0,
            generation_sum=0,
            has_sqsk=True,
        ),
        {},
    ),
    (  # chunked 6 requests -> sqsq unchanged, sk / sqsk grow
        "execute_17408_context_6(sq17408sk52224sqsq59768832sqsk179306496)"
        "_generation_0(sq0sk0sqsq0sqsk0)",
        "vllm_detailed",
        dict(
            batch_size=17408,
            context_requests=6,
            c_sq=17408,
            c_sk=52224,
            c_sqsq=59768832,
            c_sqsk=179306496,
            context_sum=17408,
            generation_requests=0,
            g_sq=0,
            g_sk=0,
            g_sqsq=0,
            g_sqsk=0,
            generation_sum=0,
            has_sqsk=True,
        ),
        {},
    ),
    (  # plain decode: query_len == 1 -> g_sqsq == request count, g_sqsk == g_sk
        "execute_64_context_0(sq0sk0sqsq0sqsk0)"
        "_generation_64(sq64sk131072sqsq64sqsk131072)",
        "vllm_detailed",
        dict(
            batch_size=64,
            context_requests=0,
            context_sum=0,
            c_sq=0,
            c_sk=0,
            c_sqsq=0,
            c_sqsk=0,
            generation_requests=64,
            g_sq=64,
            g_sk=131072,
            g_sqsq=64,
            g_sqsk=131072,
            generation_sum=64,
            has_sqsk=True,
        ),
        {},
    ),
    (  # spec-decode / MTP decode: query_len == 4
        "execute_128_context_0(sq0sk0sqsq0sqsk0)"
        "_generation_32(sq128sk65536sqsq512sqsk262144)",
        "vllm_detailed",
        dict(
            batch_size=128,
            context_requests=0,
            context_sum=0,
            c_sq=0,
            c_sk=0,
            c_sqsq=0,
            c_sqsk=0,
            generation_requests=32,
            g_sq=128,
            g_sk=65536,
            g_sqsq=512,
            g_sqsk=262144,
            generation_sum=128,
            has_sqsk=True,
        ),
        {},
    ),
    (  # mixed: both groups populated
        "execute_6147_context_2(sq6144sk7144sqsq20971520sqsk23019520)"
        "_generation_3(sq3sk6144sqsq3sqsk6144)",
        "vllm_detailed",
        dict(
            batch_size=6147,
            context_requests=2,
            c_sq=6144,
            c_sk=7144,
            c_sqsq=20971520,
            c_sqsk=23019520,
            context_sum=6144,
            generation_requests=3,
            g_sq=3,
            g_sk=6144,
            g_sqsq=3,
            g_sqsk=6144,
            generation_sum=3,
            has_sqsk=True,
        ),
        {},
    ),
]

DETAILED_VERIFY = (
    "step[TARGET_VERIFY bs=32 c_sq=128 c_sqsq=512 c_sqsk=188244 c_sk=47061]"
)

SGLANG_CASES = [
    # --- native (no roofline_annotations) ---
    (
        "step[EXTEND bs=2 toks=14721]",
        "sglang_native",
        dict(
            batch_size=14721,
            context_requests=2,
            context_sum=14721,
            c_sq=14721,
            has_sqsk=False,
        ),
        {},
    ),
    (
        "step[DECODE bs=64]",
        "sglang_native",
        dict(
            batch_size=64,
            generation_requests=64,
            generation_sum=64,
            g_sq=64,
            context_requests=0,
            has_sqsk=False,
        ),
        {},
    ),
    (  # spec-decode verify: bs counts requests, not draft tokens
        "step[VERIFY bs=32]",
        "sglang_native",
        dict(
            batch_size=32,
            generation_requests=32,
            g_sq=32,
            context_requests=0,
            has_sqsk=False,
        ),
        {},
    ),
    (
        "step[TARGET_VERIFY bs=7]",
        "sglang_native",
        dict(batch_size=7, generation_requests=7, context_requests=0),
        {},
    ),
    (  # roofline-patched verify: decode requests, causal c_* aggregates
        DETAILED_VERIFY,
        "sglang_detailed",
        dict(
            batch_size=128,
            generation_requests=32,
            generation_sum=128,
            context_requests=0,
            c_sq=128,
            c_sqsq=512,
            c_sqsk=188244,
            c_sk=47061,
            g_sq=0,
            has_sqsk=True,
        ),
        {},
    ),
    (  # no toks / sq data -> bs is the only usable batch_size proxy
        "step[MIXED bs=2]",
        "sglang_native",
        dict(
            batch_size=2,
            context_requests=2,
            has_sqsk=False,
        ),
        {},
    ),
    # --- detailed (roofline_annotations) ---
    (  # fresh EXTEND -> c_sqsk == c_sqsq
        "step[EXTEND bs=2 toks=14721 c_sq=14721 c_sqsq=108745533 "
        "c_sqsk=108745533 c_sk=14721]",
        "sglang_detailed",
        dict(
            batch_size=14721,
            context_requests=2,
            context_sum=14721,
            c_sq=14721,
            c_sk=14721,
            c_sqsq=108745533,
            c_sqsk=108745533,
            has_sqsk=True,
        ),
        {},
    ),
    (  # chunked EXTEND
        "step[EXTEND bs=2 toks=14721 c_sq=14721 c_sqsq=108745533 "
        "c_sqsk=120007533 c_sk=16221]",
        "sglang_detailed",
        dict(
            batch_size=14721,
            context_requests=2,
            c_sq=14721,
            c_sk=16221,
            c_sqsq=108745533,
            c_sqsk=120007533,
            has_sqsk=True,
        ),
        {},
    ),
    (  # 6 fresh EXTEND
        "step[EXTEND bs=6 toks=17408 c_sq=17408 c_sqsq=59768832 "
        "c_sqsk=59768832 c_sk=17408]",
        "sglang_detailed",
        dict(
            batch_size=17408,
            context_requests=6,
            c_sq=17408,
            c_sk=17408,
            c_sqsq=59768832,
            c_sqsk=59768832,
            has_sqsk=True,
        ),
        {},
    ),
    (  # plain DECODE -> g_sq == bs
        "step[DECODE bs=64 g_sq=64 g_sqsq=64 g_sqsk=131072 g_sk=131072]",
        "sglang_detailed",
        dict(
            batch_size=64,
            generation_requests=64,
            generation_sum=64,
            g_sq=64,
            g_sk=131072,
            g_sqsq=64,
            g_sqsk=131072,
            has_sqsk=True,
        ),
        {},
    ),
    (  # MTP DECODE -> g_sq (128) != bs (64), so batch_size counts tokens
        "step[DECODE bs=64 g_sq=128 g_sqsq=256 g_sqsk=262144 g_sk=131072]",
        "sglang_detailed",
        dict(
            batch_size=128,
            generation_requests=64,
            generation_sum=128,
            g_sq=128,
            g_sk=131072,
            g_sqsq=256,
            g_sqsk=262144,
            has_sqsk=True,
        ),
        {},
    ),
    (  # MIXED -> c=/g= are per-group request counts
        "step[MIXED bs=2 c=1 g=1 c_sq=5 c_sk=8 c_sqsq=25 c_sqsk=40 "
        "g_sq=1 g_sk=12 g_sqsq=1 g_sqsk=12]",
        "sglang_detailed",
        dict(
            batch_size=6,
            context_requests=1,
            generation_requests=1,
            c_sq=5,
            c_sk=8,
            c_sqsq=25,
            c_sqsk=40,
            g_sq=1,
            g_sk=12,
            g_sqsq=1,
            g_sqsk=12,
            context_sum=5,
            generation_sum=1,
            has_sqsk=True,
        ),
        {},
    ),
    (  # MIXED with multiple chunks + decodes
        "step[MIXED bs=5 c=2 g=3 c_sq=6144 c_sk=7144 c_sqsq=20971520 "
        "c_sqsk=23019520 g_sq=3 g_sk=6144 g_sqsq=3 g_sqsk=6144]",
        "sglang_detailed",
        dict(
            batch_size=6147,
            context_requests=2,
            generation_requests=3,
            c_sq=6144,
            c_sk=7144,
            c_sqsq=20971520,
            c_sqsk=23019520,
            g_sq=3,
            g_sk=6144,
            g_sqsq=3,
            g_sqsk=6144,
            has_sqsk=True,
        ),
        {},
    ),
    (  # MIXED all-context edge case (zeros for empty group)
        "step[MIXED bs=1 c=1 g=0 c_sq=3 c_sk=3 c_sqsq=9 c_sqsk=9 "
        "g_sq=0 g_sk=0 g_sqsq=0 g_sqsk=0]",
        "sglang_detailed",
        dict(
            batch_size=3,
            context_requests=1,
            generation_requests=0,
            c_sq=3,
            c_sk=3,
            c_sqsq=9,
            c_sqsk=9,
            g_sq=0,
            has_sqsk=True,
        ),
        {},
    ),
]

ATOM_CASES = [
    # --- prefill: native (no detailed suffix) vs detailed (has_sqsk reflects fields) ---
    (
        "prefill[bs=2 tok=14721 ctx=[7803, 6918]]",
        "atom_native",
        dict(
            batch_size=14721,
            context_requests=2,
            context_sum=14721,
            c_sq=14721,
            generation_requests=0,
            has_sqsk=False,
        ),
        dict(ctx="[7803, 6918]"),
    ),
    (  # fresh prefill detailed -> sqsk == sqsq
        "prefill[bs=2 tok=14721 ctx=[7803, 6918] sqsq=108745533 "
        "sqsk=108745533 sk=14721]",
        "atom_detailed",
        dict(
            batch_size=14721,
            context_requests=2,
            context_sum=14721,
            c_sq=14721,
            c_sk=14721,
            c_sqsq=108745533,
            c_sqsk=108745533,
            has_sqsk=True,
        ),
        dict(ctx="[7803, 6918]"),
    ),
    (  # chunked prefill detailed -> sqsk diverges
        "prefill[bs=2 tok=14721 ctx=[7803, 6918] sqsq=108745533 "
        "sqsk=119025333 sk=16221]",
        "atom_detailed",
        dict(
            batch_size=14721,
            c_sqsq=108745533,
            c_sqsk=119025333,
            c_sk=16221,
            has_sqsk=True,
        ),
        {},
    ),
    (  # 6 requests, ctx truncated (>5)
        "prefill[bs=6 tok=17408 ctx=[4096, 4096, 4096]...+3]",
        "atom_native",
        dict(
            batch_size=17408,
            context_requests=6,
            context_sum=17408,
            c_sq=17408,
            has_sqsk=False,
        ),
        dict(ctx="[4096, 4096, 4096]...+3"),
    ),
    (  # 6 requests truncated, detailed
        "prefill[bs=6 tok=17408 ctx=[4096, 4096, 4096]...+3 sqsq=59768832 "
        "sqsk=59768832 sk=17408]",
        "atom_detailed",
        dict(
            batch_size=17408,
            context_requests=6,
            c_sq=17408,
            c_sqsq=59768832,
            c_sqsk=59768832,
            c_sk=17408,
            has_sqsk=True,
        ),
        dict(ctx="[4096, 4096, 4096]...+3"),
    ),
    (  # prefill with Two-Batch-Overlap -> meta tbo
        "prefill[bs=6 tok=17408 ctx=[4096, 4096, 4096]...+3 sqsq=59768832 "
        "sqsk=59768832 sk=17408 tbo=1]",
        "atom_detailed",
        dict(
            batch_size=17408,
            context_requests=6,
            context_sum=17408,
            c_sq=17408,
            c_sk=17408,
            c_sqsq=59768832,
            c_sqsk=59768832,
            has_sqsk=True,
        ),
        dict(tbo=True),
    ),
    # --- decode ---
    (
        "decode[bs=64 tok=64 d=64]",
        "atom_native",
        dict(
            batch_size=64,
            generation_requests=64,
            generation_sum=64,
            g_sq=64,
            context_requests=0,
            has_sqsk=False,
        ),
        dict(d=64),
    ),
    (  # decode detailed
        "decode[bs=64 tok=64 d=64 sqsq=64 sqsk=131072 sk=131072]",
        "atom_detailed",
        dict(
            batch_size=64,
            generation_requests=64,
            generation_sum=64,
            g_sq=64,
            g_sk=131072,
            g_sqsq=64,
            g_sqsk=131072,
            has_sqsk=True,
        ),
        dict(d=64),
    ),
    (  # CUDAGraph padding bs=117/128 -> real batch 117
        "decode[bs=117/128 tok=117 d=117]",
        "atom_native",
        dict(
            batch_size=117,
            generation_requests=117,
            generation_sum=117,
            g_sq=117,
            has_sqsk=False,
        ),
        dict(d=117),
    ),
    (  # padding, detailed
        "decode[bs=117/128 tok=117 d=117 sqsq=117 sqsk=239616 sk=239616]",
        "atom_detailed",
        dict(
            batch_size=117,
            generation_requests=117,
            g_sq=117,
            g_sk=239616,
            g_sqsq=117,
            g_sqsk=239616,
            has_sqsk=True,
        ),
        dict(d=117),
    ),
    (  # spec-decode / MTP, non-detailed -> meta spec
        "decode[bs=32 tok=128 d=32 spec=3]",
        "atom_native",
        dict(
            batch_size=128,
            generation_requests=32,
            generation_sum=128,
            g_sq=128,
            has_sqsk=False,
        ),
        dict(d=32, spec=3),
    ),
    (  # spec-decode / MTP, detailed
        "decode[bs=32 tok=128 d=32 spec=3 sqsq=512 sqsk=262144 sk=65536]",
        "atom_detailed",
        dict(
            batch_size=128,
            generation_requests=32,
            g_sq=128,
            g_sk=65536,
            g_sqsq=512,
            g_sqsk=262144,
            has_sqsk=True,
        ),
        dict(d=32, spec=3),
    ),
    (  # mixed batch on decode path with TBO -> meta p, d, tbo
        "decode[bs=128 tok=384 p=2 d=126 sqsq=132612 sqsk=1114112 sk=258048 tbo=1]",
        "atom_detailed",
        dict(
            batch_size=384,
            generation_requests=128,
            generation_sum=384,
            g_sq=384,
            g_sk=258048,
            g_sqsq=132612,
            g_sqsk=1114112,
            has_sqsk=True,
        ),
        dict(p=2, d=126, tbo=True),
    ),
]

ALL_ITERATION_CASES = VLLM_CASES + SGLANG_CASES + ATOM_CASES


def _check(name, kind, fields, meta):
    ann = IterationAnnotation(name)
    assert ann.matched, f"{name!r} did not match any format"
    assert ann.kind == kind, f"{name!r}: kind {ann.kind} != {kind}"
    for attr, expected in fields.items():
        got = getattr(ann, attr)
        assert got == expected, f"{name!r}: {attr} {got} != {expected}"
    for key, expected in meta.items():
        assert (
            ann.meta.get(key) == expected
        ), f"{name!r}: meta[{key}] {ann.meta.get(key)} != {expected}"
    return ann


@pytest.mark.parametrize("name,kind,fields,meta", VLLM_CASES)
def test_vllm_annotations(name, kind, fields, meta):
    _check(name, kind, fields, meta)


@pytest.mark.parametrize("name,kind,fields,meta", SGLANG_CASES)
def test_sglang_annotations(name, kind, fields, meta):
    _check(name, kind, fields, meta)


@pytest.mark.parametrize("name,kind,fields,meta", ATOM_CASES)
def test_atom_annotations(name, kind, fields, meta):
    _check(name, kind, fields, meta)


@pytest.mark.parametrize("name,kind,fields,meta", ALL_ITERATION_CASES)
def test_chunk_stats_gated_on_has_sqsk(name, kind, fields, meta):
    """chunk_stats() returns aggregates iff detailed fields are present."""
    ann = _check(name, kind, fields, meta)
    if ann.has_sqsk:
        stats = ann.chunk_stats()
        assert stats["c_sq"] == ann.c_sq and stats["g_sk"] == ann.g_sk
    else:
        with pytest.raises(NotImplementedError):
            ann.chunk_stats()


@pytest.mark.parametrize(
    "name",
    [
        "some_random_op",
        "aten::matmul",
        "ProfilerStep#42",
        "",
    ],
)
def test_non_matching_annotations(name):
    ann = IterationAnnotation(name)
    assert not ann.matched
    assert ann.kind is None


# --------------------------------------------------------------------------- #
# Detail dicts (iter_details / full_details)
# --------------------------------------------------------------------------- #

ITER_DETAIL_KEYS = {
    "batch_size",
    "num_requests",
    "context_requests",
    "context_sum",
    "generation_requests",
    "generation_sum",
}

FULL_DETAIL_KEYS = {
    "name",
    "context_requests",
    "generation_requests",
    "c_sq",
    "c_sk",
    "c_sqsq",
    "c_sqsk",
    "g_sq",
    "g_sk",
    "g_sqsq",
    "g_sqsk",
    "num_requests",
    "batch_size",
    "has_sqsk",
}


@pytest.mark.parametrize("name,kind,fields,meta", ALL_ITERATION_CASES)
def test_detail_dict_keys(name, kind, fields, meta):
    """Both shapes are consumed by key, so the key sets are part of the API."""
    ann = _check(name, kind, fields, meta)
    assert set(ann.iter_details()) == ITER_DETAIL_KEYS
    assert set(ann.full_details()) == FULL_DETAIL_KEYS


@pytest.mark.parametrize("name,kind,fields,meta", ALL_ITERATION_CASES)
def test_detail_dicts_track_parsed_fields(name, kind, fields, meta):
    ann = _check(name, kind, fields, meta)
    iter_d, full_d = ann.iter_details(), ann.full_details()
    # batch_size follows one rule for both shapes (meta override included).
    assert iter_d["batch_size"] == full_d["batch_size"] == ann.batch_size
    assert iter_d["num_requests"] == full_d["num_requests"] == ann.num_requests
    for key in ("context_requests", "generation_requests"):
        assert iter_d[key] == full_d[key] == getattr(ann, key)
    assert iter_d["context_sum"] == ann.context_sum
    assert iter_d["generation_sum"] == ann.generation_sum
    assert full_d["name"] == name
    assert full_d["has_sqsk"] == ann.has_sqsk


@pytest.mark.parametrize(
    "name,expected",
    [
        ("execute_context_2(14721)_generation_0(0)", 14721),
        # Spec-decode / MTP: tokens (128), not the 32/64 requests behind them.
        (
            "execute_128_context_0(sq0sk0sqsq0sqsk0)"
            "_generation_32(sq128sk65536sqsq512sqsk262144)",
            128,
        ),
        ("decode[bs=32 tok=128 d=32 spec=3]", 128),
        ("step[DECODE bs=64 g_sq=128 g_sqsq=256 g_sqsk=262144 g_sk=131072]", 128),
        # SGLang bs= counts requests, so it loses to the sq sums when present.
        (
            "step[MIXED bs=5 c=2 g=3 c_sq=6144 c_sk=7144 c_sqsq=20971520 "
            "c_sqsk=23019520 g_sq=3 g_sk=6144 g_sqsq=3 g_sqsk=6144]",
            6147,
        ),
        ("step[EXTEND bs=2 toks=14721]", 14721),
        # Only labels without any token counts fall back to bs=.
        ("step[MIXED bs=2]", 2),
    ],
)
def test_batch_size_counts_tokens(name, expected):
    ann = IterationAnnotation(name)
    assert ann.batch_size == expected
    assert ann.iter_details()["batch_size"] == expected
    assert ann.full_details()["batch_size"] == expected


def test_details_exact_shape_for_mixed_vllm():
    """Pins both dicts for one mixed step; batch_size (6147) spans both groups
    while context_sum (6144) covers only the context group."""
    name = (
        "execute_6147_context_2(sq6144sk7144sqsq20971520sqsk23019520)"
        "_generation_3(sq3sk6144sqsq3sqsk6144)"
    )
    ann = IterationAnnotation(name)
    assert ann.iter_details() == {
        "batch_size": 6147,
        "num_requests": 5,
        "context_requests": 2,
        "context_sum": 6144,
        "generation_requests": 3,
        "generation_sum": 3,
    }
    assert ann.full_details() == {
        "name": name,
        "context_requests": 2,
        "generation_requests": 3,
        "c_sq": 6144,
        "c_sk": 7144,
        "c_sqsq": 20971520,
        "c_sqsk": 23019520,
        "g_sq": 3,
        "g_sk": 6144,
        "g_sqsq": 3,
        "g_sqsk": 6144,
        "num_requests": 5,
        "batch_size": 6147,
        "has_sqsk": True,
    }


def test_iter_details_fallback_for_unmatched():
    """Unmatched annotations (e.g. generic diffusion) count as one decode step.

    ``full_details()`` reports no requests, since no parser claimed the name,
    but still carries the single-token default batch_size.
    """
    ann = IterationAnnotation("some_random_op")
    assert ann.batch_size == 1
    assert ann.iter_details() == {
        "batch_size": 1,
        "num_requests": 1,
        "context_requests": 0,
        "context_sum": 0,
        "generation_requests": 1,
        "generation_sum": 1,
    }
    full = ann.full_details()
    assert full["batch_size"] == 1
    assert full["num_requests"] == 0
    assert full["has_sqsk"] is False


# --------------------------------------------------------------------------- #
# Capture annotations
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "name,batch_size,mode",
    [
        ("capture_128_decode", 128, "decode"),
        ("capture_1_prefill", 1, "prefill"),
        ("capture_256_mixed_prefill", 256, "mixed_prefill"),
        ("capture_64_draft_FULL", 64, "FULL"),
        ("capture_152_draft_PIECEWISE", 152, "PIECEWISE"),
        ("capture_512_encoder_default", 512, "default"),
    ],
)
def test_capture_annotations(name, batch_size, mode):
    ann = CaptureAnnotation(name)
    assert ann.matched
    assert ann.kind == "capture"
    assert ann.batch_size == batch_size
    assert ann.mode == mode


@pytest.mark.parametrize(
    "name", ["execute_context_2(10)_generation_0(0)", "not_capture"]
)
def test_capture_non_matching(name):
    ann = CaptureAnnotation(name)
    assert not ann.matched
    assert ann.batch_size is None


# --------------------------------------------------------------------------- #
# Event / root discovery
# --------------------------------------------------------------------------- #

DETAILED_DECODE = (
    "execute_64_context_0(sq0sk0sqsq0sqsk0)_generation_64(sq64sk131072sqsq64sqsk131072)"
)
DETAILED_MIXED = (
    "execute_6147_context_2(sq6144sk7144sqsq20971520sqsk23019520)"
    "_generation_3(sq3sk6144sqsq3sqsk6144)"
)
NATIVE_DECODE = "execute_context_0(0)_generation_64(64)"


def _event(name, ts=0, cat="user_annotation"):
    return {"name": name, "ts": ts, "cat": cat}


def test_find_known_annotations_prefers_preferred_tier():
    events = [
        _event("scheduler.run_batch", ts=5),
        _event(DETAILED_DECODE, ts=10),
        _event(NATIVE_DECODE, ts=20),
        _event("step[DECODE bs=64]", ts=30),
    ]
    roots = find_known_annotations(events)
    assert [e["name"] for e in roots] == ["scheduler.run_batch"]


def test_find_known_annotations_prefers_the_detailed_tier():
    events = [
        _event(DETAILED_DECODE, ts=10),
        _event(NATIVE_DECODE, ts=20),
        _event("step[DECODE bs=64]", ts=30),
    ]
    roots = find_known_annotations(events)
    assert [e["name"] for e in roots] == [DETAILED_DECODE]


def test_find_known_annotations_falls_back_to_the_native_tier():
    events = [_event(NATIVE_DECODE, ts=20), _event("step[DECODE bs=64]", ts=10)]
    roots = find_known_annotations(events)
    assert [e["ts"] for e in roots] == [10, 20]


def test_find_known_annotations_on_no_match():
    assert find_known_annotations([_event("unrelated")]) == []
    wrong_cat = [_event(DETAILED_DECODE, cat="cpu_op")]
    assert find_known_annotations(wrong_cat) == []


# --------------------------------------------------------------------------- #
# Speculative decoding roots
# --------------------------------------------------------------------------- #
DETAILED_EXTEND = (
    "step[EXTEND bs=2 toks=14721 c_sq=14721 c_sqsq=108745533 "
    "c_sqsk=108745533 c_sk=14721]"
)


def _span(name, ts, dur=10, cat="user_annotation"):
    return {"name": name, "ts": ts, "dur": dur, "cat": cat}


def test_verify_is_decode_only_but_not_an_iteration_root():
    detail = IterationAnnotation("step[VERIFY bs=32]").iter_details()
    assert classify_phase(detail) == PHASE_DECODE_ONLY
    events = [_event("step[DECODE bs=8]", ts=10), _event("step[VERIFY bs=8]", ts=20)]
    assert [e["ts"] for e in find_known_annotations(events)] == [10]


def test_detailed_verify_is_a_primary_iteration_root():
    detail = IterationAnnotation(DETAILED_VERIFY).iter_details()
    assert classify_phase(detail) == PHASE_DECODE_ONLY
    events = [_event(DETAILED_EXTEND, ts=0), _event(DETAILED_VERIFY, ts=20)]
    assert [e["ts"] for e in find_known_annotations(events)] == [0, 20]
    assert [e["ts"] for e in find_spec_decode_annotations(events)] == [20]


@pytest.mark.parametrize("name", ["draft", "draft_extend", "step[DRAFT bs=32]"])
def test_draft_spans_are_not_iteration_roots(name):
    assert not IterationAnnotation(name).matched
    assert find_known_annotations([_event(name)]) == []


def test_spec_span_roles_capture():
    assert spec_span_roles("step[VERIFY bs=32]").capture == CAPTURE_ROLE_TARGET
    assert spec_span_roles("step[TARGET_VERIFY bs=7]").capture == CAPTURE_ROLE_TARGET
    assert spec_span_roles("draft").capture == CAPTURE_ROLE_DRAFTER
    assert spec_span_roles("draft_extend").capture == CAPTURE_ROLE_DRAFTER_EXTEND
    assert spec_span_roles("step[DRAFT bs=32]").capture == CAPTURE_ROLE_DRAFTER
    assert spec_span_roles("step[DRAFT bs=1 toks=1362]").capture is None
    assert spec_span_roles("step[DECODE bs=32]").capture is None


DFLASH_DRAFT = "step[DRAFT bs=1 g_sq=8 g_sqsq=64 g_sqsk=16512 g_sk=2064 forward_id=7]"
DFLASH_VERIFY = (
    "step[VERIFY bs=1 g_sq=8 g_sqsq=64 g_sqsk=1335040 g_sk=166880 forward_id=47]"
)


def test_draft_step_is_drafter_root_without_stage_spans():
    # DFlash / DSpark: the drafter graph replays under step[DRAFT], no draft span.
    events = [_span(DFLASH_DRAFT, ts=0), _span(DFLASH_VERIFY, ts=20)]
    roots = find_spec_decode_annotations(events)
    assert [e["name"] for e in roots] == [DFLASH_DRAFT, DFLASH_VERIFY]
    assert spec_decode_batch_sizes(roots) == [(1,), (1,)]


def test_draft_step_is_not_a_root_beside_stage_spans():
    # EAGLE / MTP: draft owns the drafter graph replays.
    events = [_span("step[DRAFT bs=32]", ts=0), _span("draft", ts=1)]
    assert [e["name"] for e in find_spec_decode_annotations(events)] == ["draft"]


def test_find_spec_decode_annotations_coexists_with_detailed_tier():
    events = [
        _event(DETAILED_EXTEND, ts=0),
        _event("draft_extend", ts=40),
        _event("step[DRAFT bs=32]", ts=41),
        _event("step[VERIFY bs=32]", ts=30),
        _event("draft", ts=20),
        _event("draft", ts=50, cat="cpu_op"),
    ]
    assert [e["name"] for e in find_known_annotations(events)] == [DETAILED_EXTEND]
    roots = find_spec_decode_annotations(events)
    assert [e["name"] for e in roots] == ["draft", "step[VERIFY bs=32]", "draft_extend"]


VLLM_SAMPLE = (
    "sample_128_context_0(sq0sk0sqsq0sqsk0)"
    "_generation_32(sq128sk42473sqsq512sqsk169892)"
)
VLLM_SAMPLE_PARTIAL = (
    "sample_124_context_0(sq0sk0sqsq0sqsk0)"
    "_generation_31(sq124sk41406sqsq496sqsk165624)"
)


def test_vllm_sample_is_drafter_not_an_iteration_root():
    assert spec_span_roles(VLLM_SAMPLE).capture == CAPTURE_ROLE_DRAFTER
    assert not IterationAnnotation(VLLM_SAMPLE).matched
    assert find_known_annotations([_event(VLLM_SAMPLE)]) == []
    assert [e["name"] for e in find_spec_decode_annotations([_event(VLLM_SAMPLE)])] == [
        VLLM_SAMPLE
    ]


def test_vllm_sample_batch_is_generation_requests():
    execute = (
        "execute_128_context_0(sq0sk0sqsq0sqsk0)"
        "_generation_32(sq128sk42473sqsq512sqsk169892)"
    )
    assert spec_decode_batch_sizes(
        [
            _span(VLLM_SAMPLE, ts=0),
            _span(execute, ts=10),
            _span(VLLM_SAMPLE_PARTIAL, ts=20),
        ]
    ) == [(32, 128), None, (31, 124)]


def test_spec_decode_batch_sizes_borrow_from_nearest_verify():
    roots = [
        _span("draft", ts=0),
        _span("step[VERIFY bs=32]", ts=20),
        _span("draft_extend", ts=40),
        _span("draft", ts=1000),
        _span("step[TARGET_VERIFY bs=7]", ts=1020),
        _span(DETAILED_EXTEND, ts=2000),
        _span("draft", ts=3000),
        _span(DETAILED_VERIFY, ts=3020),  # requests, not its 128 tokens
    ]
    assert spec_decode_batch_sizes(roots) == [
        (32,),
        (32,),
        (32,),
        (7,),
        (7,),
        None,
        (32,),
        (32,),
    ]
    assert spec_decode_batch_sizes([_span("draft", ts=0)]) == [None]


# --------------------------------------------------------------------------- #
# ATOM speculative decoding roots
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "name",
    [
        "propose_eagle[0/3 tok=4 bs=1]",
        "propose_eagle[1/3 tok=1 bs=1/1 graph]",
    ],
)
def test_atom_proposer_spans_are_not_iteration_roots(name):
    assert not IterationAnnotation(name).matched
    assert find_known_annotations([_event(name)]) == []


def test_atom_spec_span_roles_capture():
    assert (
        spec_span_roles("decode[bs=32 tok=128 d=32 spec=3]").capture
        == CAPTURE_ROLE_TARGET
    )
    assert (
        spec_span_roles(
            "decode[bs=32 tok=128 d=32 spec=3 sqsq=512 sqsk=262144 sk=65536]"
        ).capture
        == CAPTURE_ROLE_TARGET
    )
    assert spec_span_roles("decode[bs=64 tok=64 d=64]").capture is None
    assert spec_span_roles("prefill[bs=2 tok=14721 ctx=[7803, 6918]]").capture is None
    assert (
        spec_span_roles("propose_eagle[0/3 tok=4 bs=1]").capture
        == CAPTURE_ROLE_DRAFTER_EXTEND
    )
    assert (
        spec_span_roles("propose_eagle[1/3 tok=1 bs=1/1 graph]").capture
        == CAPTURE_ROLE_DRAFTER
    )
    assert (
        spec_span_roles("propose_eagle[2/3 tok=1 bs=1/1 graph]").capture
        == CAPTURE_ROLE_DRAFTER
    )


def test_atom_find_spec_decode_annotations():
    events = [
        _event("prefill[bs=2 tok=14721 ctx=[7803, 6918]]", ts=0),
        _event("decode[bs=32 tok=128 d=32 spec=3]", ts=100),
        _event("propose_eagle[0/3 tok=4 bs=1]", ts=80),
        _event("propose_eagle[1/3 tok=1 bs=1/1 graph]", ts=85),
        _event("dspark_sched[bs=32]", ts=90),
    ]
    known = find_known_annotations(events)
    assert len(known) == 2
    spec = find_spec_decode_annotations(events)
    names = [e["name"] for e in spec]
    assert "propose_eagle[0/3 tok=4 bs=1]" in names
    assert "propose_eagle[1/3 tok=1 bs=1/1 graph]" in names
    assert "decode[bs=32 tok=128 d=32 spec=3]" in names
    assert "dspark_sched[bs=32]" not in names


def test_atom_spec_decode_batch_sizes_borrow_from_nearest_verify():
    roots = [
        _span("propose_eagle[0/3 tok=4 bs=1]", ts=0),
        _span("propose_eagle[1/3 tok=1 bs=1/1 graph]", ts=5),
        _span("decode[bs=32 tok=128 d=32 spec=3]", ts=20),
        _span("propose_eagle[0/3 tok=4 bs=1]", ts=1000),
        _span("decode[bs=64 tok=256 d=64 spec=3]", ts=1020),
        _span("prefill[bs=2 tok=14721 ctx=[7803, 6918]]", ts=2000),
    ]
    sizes = spec_decode_batch_sizes(roots)
    assert sizes == [(32,), (32,), (32,), (64,), (64,), None]


# --------------------------------------------------------------------------- #
# Phase classification
# --------------------------------------------------------------------------- #

PREFILL_ONLY = {"context_requests": 2, "generation_requests": 0}
MIXED = {"context_requests": 2, "generation_requests": 8}
DECODE_ONLY = {"context_requests": 0, "generation_requests": 8}
IDLE = {"context_requests": 0, "generation_requests": 0}


@pytest.mark.parametrize(
    "detail,context,generation,prefill_only,mixed,decode_only,phase",
    [
        (PREFILL_ONLY, True, False, True, False, False, PHASE_PREFILL_ONLY),
        (MIXED, True, True, False, True, False, PHASE_PREFILLDECODE),
        (DECODE_ONLY, False, True, False, False, True, PHASE_DECODE_ONLY),
        (IDLE, False, False, False, False, False, None),
        ({}, False, False, False, False, False, None),
    ],
)
def test_phase_predicates(
    detail, context, generation, prefill_only, mixed, decode_only, phase
):
    assert has_context(detail) is context
    assert has_generation(detail) is generation
    assert is_prefill_only(detail) is prefill_only
    assert is_mixed(detail) is mixed
    assert is_decode_only(detail) is decode_only
    assert classify_phase(detail) == phase


# --------------------------------------------------------------------------- #
# Per-window aggregation
# --------------------------------------------------------------------------- #


def test_iteration_details_parses_both_shapes():
    roots = [{"name": DETAILED_MIXED}, {"name": DETAILED_DECODE}]

    brief = iteration_details(roots)
    assert [d["batch_size"] for d in brief] == [6147, 64]
    assert "c_sq" not in brief[0]

    full = iteration_details(roots, full=True)
    assert [d["batch_size"] for d in full] == [6147, 64]
    assert full[0]["c_sq"] == 6144
    assert full[0]["has_sqsk"] is True


def test_iteration_details_on_empty_input():
    assert iteration_details([]) == []


def test_average_detail():
    details = [{"batch_size": 10}, {"batch_size": 20}, {"batch_size": 30}]
    assert average_detail(details, "batch_size") == 20.0
    # Missing keys count as zero, and an empty window averages to zero.
    assert average_detail(details, "num_requests") == 0.0
    assert average_detail([], "batch_size") == 0.0


def test_find_phase_from_window_counts_each_phase_separately():
    """A mixed step counts as prefilldecode, never as prefill or decode."""
    details = [
        {**PREFILL_ONLY, "batch_size": 100, "num_requests": 2},
        {**MIXED, "batch_size": 200, "num_requests": 10},
        {**MIXED, "batch_size": 300, "num_requests": 10},
        {**DECODE_ONLY, "batch_size": 400, "num_requests": 8},
        {**IDLE, "batch_size": 0, "num_requests": 0},
    ]
    assert find_phase_from_window(details) == {
        "num_prefill": 1,
        "num_prefilldecode": 2,
        "num_decode": 1,
        "avg_bs": 200,  # int(1000 / 5)
        "avg_conc": 6,  # int(30 / 5)
    }


def test_find_phase_from_window_accepts_full_details():
    roots = [{"name": DETAILED_MIXED}, {"name": DETAILED_DECODE}]
    assert find_phase_from_window(iteration_details(roots, full=True)) == (
        find_phase_from_window(iteration_details(roots))
    )


def test_find_phase_from_window_on_empty_input():
    assert find_phase_from_window([]) == {
        "num_prefill": 0,
        "num_prefilldecode": 0,
        "num_decode": 0,
        "avg_bs": 0,
        "avg_conc": 0,
    }


@pytest.mark.parametrize(
    "name,phase",
    [
        ("step[VERIFY bs=32]", SPEC_PHASE_VERIFY),
        ("step[TARGET_VERIFY bs=7]", SPEC_PHASE_VERIFY),
        ("draft", SPEC_PHASE_DRAFT_DECODE),
        ("draft_extend", SPEC_PHASE_DRAFT_EXTEND),
        ("step[DRAFT bs=32]", SPEC_PHASE_DRAFT_DECODE),
        ("step[DRAFT bs=1 toks=1362]", SPEC_PHASE_DRAFT_PREFILL),
        ("step[EXTEND bs=2 toks=14721]", SPEC_PHASE_PREFILL),
        ("step[MIXED bs=2]", SPEC_PHASE_MIXED),
        (NATIVE_DECODE, SPEC_PHASE_VERIFY),
        (DETAILED_DECODE, SPEC_PHASE_VERIFY),
        ("execute_context_2(14721)_generation_0(0)", SPEC_PHASE_PREFILL),
        (DETAILED_MIXED, SPEC_PHASE_MIXED),
        (
            "sample_4_context_0(sq0sk0sqsq0sqsk0)_generation_1(sq4sk46sqsq16sqsk184)",
            None,
        ),
        ("scheduler.run_batch", None),
    ],
)
def test_spec_span_roles_phase(name, phase):
    assert spec_span_roles(name).phase == phase
