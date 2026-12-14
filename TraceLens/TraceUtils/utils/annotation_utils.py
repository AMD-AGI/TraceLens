###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Central parsing for vLLM/SGLang/ATOM trace annotations.

Two families, each a class that is constructed from a raw annotation string
and populates its fields from whichever registered pattern matches:
- ``IterationAnnotation`` -> iteration/execution annotations
- ``CaptureAnnotation``   -> graph-capture annotations
"""

import bisect
import re
from functools import lru_cache
from typing import Callable, Dict, Iterable, List, Optional, Tuple

# --- patterns --------------------------------------------------------------
# Each block lists matching annotations, prefill/decode/mixed where the format
# has all three. The detailed variants carry the sq/sk roofline aggregates and
# are supersets of their native counterparts; examples too long for one line
# continue on an indented line.

# execute_14721_context_2(sq14721sk14721sqsq108745533sqsk108745533)
#     _generation_0(sq0sk0sqsq0sqsk0)
# execute_64_context_0(sq0sk0sqsq0sqsk0)_generation_64(sq64sk131072sqsq64sqsk131072)
# execute_6147_context_2(sq6144sk7144sqsq20971520sqsk23019520)
#     _generation_3(sq3sk6144sqsq3sqsk6144)
VLLM_DETAILED_PATTERN = re.compile(
    r"execute_\d+_context_\d+\(sq\d+sk\d+sqsq\d+sqsk\d+\)_generation_\d+\(sq\d+sk\d+sqsq\d+sqsk\d+\)"
)
# execute_context_2(14721)_generation_0(0)
# execute_context_0(0)_generation_64(64)
# execute_context_2(6144)_generation_3(3)
VLLM_NATIVE_PATTERN = re.compile(r"execute_context_\d+\(\d+\)_generation_\d+\(\d+\)")

# step[EXTEND bs=2 toks=14721 c_sq=14721 c_sqsq=108745533 c_sqsk=108745533 c_sk=14721]
# step[DECODE bs=64 g_sq=128 g_sqsq=256 g_sqsk=262144 g_sk=131072]  <- MTP: g_sq > bs
# step[MIXED bs=2 c=1 g=1 c_sq=5 c_sk=8 c_sqsq=25 c_sqsk=40
#     g_sq=1 g_sk=12 g_sqsq=1 g_sqsk=12]
# step[TARGET_VERIFY bs=32 c_sq=128 c_sqsq=512 c_sqsk=188244 c_sk=47061]
# Case-insensitive: some builds emit lowercase phases (``step[decode bs=1]``).
SGLANG_DETAILED_PATTERN = re.compile(
    r"step\[(?:EXTEND|DECODE|MIXED|(?:TARGET_)?VERIFY)\b[^\]]*sqsq=\d+[^\]]*\]",
    re.IGNORECASE,
)
# step[EXTEND bs=2 toks=14721]
# step[DECODE bs=64]
# step[MIXED bs=2]  <- neither toks nor sq/sk, so bs is the only count
SGLANG_NATIVE_PATTERN = re.compile(
    r"step\[(?:EXTEND|DECODE|MIXED)\b.*\]", re.IGNORECASE
)

# Spec-decode roots that replay graphs. EAGLE / MTP drafter graphs replay
# directly under the draft / draft_extend stage spans, and there step[DRAFT]
# only wraps eager draft-model forwards. DFlash / DSpark emit no stage spans:
# their drafter graph replays under the decode-shaped step[DRAFT] label, which
# is a root only in traces without stage spans (find_spec_decode_annotations).
# Native VERIFY parses as sglang_native but stays out of the backup tier so
# native-trace splits are unchanged; the detailed label is a primary-tier root.
# step[VERIFY bs=32]
# step[TARGET_VERIFY bs=7]  <- older builds
SGLANG_VERIFY_PATTERN = re.compile(r"step\[(?:TARGET_)?VERIFY\b[^\]]*\]", re.IGNORECASE)
SPEC_ROLE_TARGET = "target"
SPEC_ROLE_DRAFTER = "drafter"
SPEC_ROLE_DRAFTER_EXTEND = "drafter_extend"
SPEC_ROLE_ENCODER = "encoder"
# SGLang spec-decode drafter annotations.
# draft          <- drafter decode (graph replay)
# draft_extend   <- drafter extend (eager, prefill-shaped)
SGLANG_DRAFT_DECODE_PATTERN = re.compile(r"^draft$")
SGLANG_DRAFT_EXTEND_PATTERN = re.compile(r"^draft_extend$")
SGLANG_STAGE_SPAN_PATTERNS = [SGLANG_DRAFT_DECODE_PATTERN, SGLANG_DRAFT_EXTEND_PATTERN]
# DFlash / DSpark drafter decode. Prefill-shaped labels (toks=) are excluded:
# they only label a draft_extend stage (parse_draft_prefill_tokens).
# step[DRAFT bs=1 g_sq=8 g_sqsq=64 g_sqsk=16512 g_sk=2064 forward_id=7]
SGLANG_DRAFT_STEP_PATTERN = re.compile(
    r"^step\[DRAFT\b(?![^\]]*\btoks=)[^\]]*\]", re.IGNORECASE
)
# vLLM wraps sample_tokens with the execute annotation shape. The HIP graph
# replays under it are the drafter; the lookup key is generation request count,
# not the token batch in sq.
# sample_128_context_0(sq0sk0sqsq0sqsk0)_generation_32(sq128sk42473sqsq512sqsk169892)
VLLM_SAMPLE_PATTERN = re.compile(
    r"sample_\d+_context_\d+\(sq\d+sk\d+sqsq\d+sqsk\d+\)_generation_\d+\(sq\d+sk\d+sqsq\d+sqsk\d+\)"
)
# ATOM spec-decode annotations.
# decode[bs=32 tok=128 d=32 spec=3]  <- target verify (decode with speculative steps)
ATOM_VERIFY_PATTERN = re.compile(r"^decode\[.*\bspec=\d+.*\]")
# propose_eagle[0/3 tok=4 bs=1]       <- step 0: drafter extend (eager, prefill-shaped)
# propose_eagle[1/3 tok=1 bs=1/1 graph] <- step 1+: drafter decode (graph replay)
ATOM_PROPOSE_EXTEND_PATTERN = re.compile(r"^propose_\w+\[0/")
ATOM_PROPOSE_DECODE_PATTERN = re.compile(r"^propose_\w+\[[1-9]\d*/")

SPEC_VERIFY_PATTERNS = [SGLANG_VERIFY_PATTERN, ATOM_VERIFY_PATTERN]
SPEC_DRAFT_PATTERNS = [
    (SGLANG_DRAFT_DECODE_PATTERN, SPEC_ROLE_DRAFTER),
    (SGLANG_DRAFT_EXTEND_PATTERN, SPEC_ROLE_DRAFTER_EXTEND),
    (SGLANG_DRAFT_STEP_PATTERN, SPEC_ROLE_DRAFTER),
    (VLLM_SAMPLE_PATTERN, SPEC_ROLE_DRAFTER),
    (ATOM_PROPOSE_EXTEND_PATTERN, SPEC_ROLE_DRAFTER_EXTEND),
    (ATOM_PROPOSE_DECODE_PATTERN, SPEC_ROLE_DRAFTER),
]

CAPTURE_ROLE_PATTERNS = [
    (re.compile(r"DraftExtend"), SPEC_ROLE_DRAFTER_EXTEND),
    (re.compile(r"Draft|_speculator|draft_step_forward"), SPEC_ROLE_DRAFTER),
    (re.compile(r"_encoder"), SPEC_ROLE_ENCODER),
]

SGLANG_RUNNER_BS_PATTERN = re.compile(r"^\w*CudaGraphRunner_bs_(\d+)_")
ATOM_TARGET_BS_PATTERN = re.compile(r"^bs_(\d+)(?:_q_\d+)?_rank_?\d+")
ATOM_DRAFT_BS_PATTERN = re.compile(r"^draft_step_forward_bs_(\d+)_rank_?\d+")


def filename_request_bs(basename: str):
    """Request count from a capture filename, or None when the name has none."""
    for pattern in (
        ATOM_DRAFT_BS_PATTERN,
        ATOM_TARGET_BS_PATTERN,
        SGLANG_RUNNER_BS_PATTERN,
    ):
        match = pattern.match(basename)
        if match:
            return int(match.group(1))
    return None


# prefill[bs=2 tok=14721 ctx=[7803, 6918]]
# prefill[bs=6 tok=17408 ctx=[4096, 4096, 4096]...+3]  <- ctx truncated past 5
# decode[bs=64 tok=64 d=64]
# decode[bs=117/128 tok=117 d=117]  <- CUDAGraph padding, real batch is 117
ATOM_NATIVE_PATTERN = re.compile(r"^(prefill|decode)\[(.*)\]")
# prefill[bs=2 tok=14721 ctx=[7803, 6918] sqsq=108745533 sqsk=108745533 sk=14721]
# decode[bs=32 tok=128 d=32 spec=3 sqsq=512 sqsk=262144 sk=65536]
# decode[bs=128 tok=384 p=2 d=126 sqsq=132612 sqsk=1114112 sk=258048 tbo=1]
ATOM_DETAILED_PATTERN = re.compile(r"^(prefill|decode)\[.*sqsq=\d+.*\]")

# capture_128_decode
# capture_1_prefill
# capture_256_mixed_prefill
# capture_64_draft_FULL   <- speculator shard; role comes from the file name
# capture_512_encoder_default   <- encoder shard; mode is the encoder graph path
CAPTURE_PATTERN = re.compile(r"capture_(\d+)_(?:draft_|encoder_)?(.*)")

# execute_diffusion_1_1024x1024   (diffusion replay: batch_size, resolution)
DIFFUSION_NATIVE_PATTERN = re.compile(r"execute_diffusion_(\d+)_(\d+x\d+)")

# SGLang scheduler.run_batch encompasses the target model forward pass and is
# a better iteration boundary than the short step[VERIFY/EXTEND] marker.
SGLANG_ENGINE_STEP_PATTERN = re.compile(r"^scheduler\.run_batch$")

# Root-discovery priority: PREFERRED > PRIMARY > BACKUP.  Each tier is tried in
# order; the first tier that produces any matches wins.
ITERATION_PREFERRED_PATTERNS = [
    SGLANG_ENGINE_STEP_PATTERN,
]
ITERATION_PATTERNS = [
    VLLM_DETAILED_PATTERN,
    ATOM_DETAILED_PATTERN,
    SGLANG_DETAILED_PATTERN,
]
ITERATION_BACKUP_PATTERNS = [
    VLLM_NATIVE_PATTERN,
    SGLANG_NATIVE_PATTERN,
    ATOM_NATIVE_PATTERN,
    DIFFUSION_NATIVE_PATTERN,
]

ANNOTATION_CAT = "user_annotation"
PHASE_DECODE_ONLY = "decode_only"
PHASE_PREFILLDECODE = "prefilldecode"
PHASE_PREFILL_ONLY = "prefill_only"


def _safe_int(v) -> int:
    try:
        return int(v)
    except (ValueError, TypeError):
        return 0


def _first_int(v) -> int:
    """First integer in a value (handles CUDAGraph padding, e.g. 'bs=117/128')."""
    m = re.search(r"\d+", str(v))
    return int(m.group()) if m else 0


def _tokenize(name: str) -> List[str]:
    """Flatten an execute_* annotation to a token list (parens dropped, sq/sk letters removed)."""
    return re.sub(r"[sqk]+", "_", name.replace("(", "_").replace(")", "_")).split("_")


# --- field parsers: each populates the instance and returns False if the
#     candidate pattern turned out not to be parseable ------------------------
def _fill_vllm_detailed(ann, name):
    p = _tokenize(name)
    ann.context_requests = _safe_int(p[3])
    ann.c_sq, ann.c_sk = _safe_int(p[5]), _safe_int(p[6])
    ann.c_sqsq, ann.c_sqsk = _safe_int(p[7]), _safe_int(p[8])
    ann.generation_requests = _safe_int(p[11])
    ann.g_sq, ann.g_sk = _safe_int(p[13]), _safe_int(p[14])
    ann.g_sqsq, ann.g_sqsk = _safe_int(p[15]), _safe_int(p[16])
    ann.context_sum, ann.generation_sum = ann.c_sq, ann.g_sq
    ann.batch_size = ann.c_sq + ann.g_sq
    ann.has_sqsk = True


def _fill_vllm_native(ann, name):
    p = _tokenize(name)
    ann.context_requests, ann.generation_requests = _safe_int(p[2]), _safe_int(p[6])
    ann.context_sum, ann.generation_sum = _safe_int(p[3]), _safe_int(p[7])
    ann.c_sq, ann.g_sq = ann.context_sum, ann.generation_sum
    ann.batch_size = ann.c_sq + ann.g_sq


def _fill_sglang_native(ann, name):
    """Base SGLang label with no roofline suffix"""
    # Trailing fields (e.g. ``forward_id=866``) may follow bs/toks; ignore them.
    m = re.match(r"step\[(\w+)\s+bs=(\d+)([^\]]*)\]", name)
    if not m:
        return False
    kind_word, bs = m.group(1).upper(), int(m.group(2))
    toks_m = re.search(r"\btoks=(\d+)", m.group(3))
    toks = int(toks_m.group(1)) if toks_m else 0
    # VERIFY carries no per-request draft-token count, so g_sq is requests here.
    if kind_word in ("DECODE", "VERIFY", "TARGET_VERIFY"):
        ann.generation_requests = ann.generation_sum = ann.g_sq = bs
    else:  # EXTEND / MIXED treated as prefill; toks = total prompt tokens.
        ann.context_requests = bs
        ann.context_sum = ann.c_sq = toks
    ann.batch_size = ann.c_sq + ann.g_sq or bs
    return True


def _fill_sglang_detailed(ann, name):
    """SGLang label with roofline suffix (c_*/g_* aggregates)."""
    m = SGLANG_DETAILED_PATTERN.match(name)
    if not m:
        return False
    body = name[name.index("[") + 1 : name.rindex("]")]
    mode = body.split()[0].upper()
    kv = dict(re.findall(r"(\w+)=(\d+)", body))
    bs, toks = _safe_int(kv.get("bs", 0)), _safe_int(kv.get("toks", 0))
    ann.c_sq, ann.c_sk = _safe_int(kv.get("c_sq", 0)), _safe_int(kv.get("c_sk", 0))
    ann.c_sqsq, ann.c_sqsk = _safe_int(kv.get("c_sqsq", 0)), _safe_int(
        kv.get("c_sqsk", 0)
    )
    ann.g_sq, ann.g_sk = _safe_int(kv.get("g_sq", 0)), _safe_int(kv.get("g_sk", 0))
    ann.g_sqsq, ann.g_sqsk = _safe_int(kv.get("g_sqsq", 0)), _safe_int(
        kv.get("g_sqsk", 0)
    )
    if mode == "DECODE":
        ann.generation_requests, ann.generation_sum = bs, ann.g_sq
    # Verify is a decode step, but its draft tokens are tree-masked against each
    # other, so the roofline patch emits them as c_* for the causal correction.
    elif mode in ("VERIFY", "TARGET_VERIFY"):
        ann.generation_requests, ann.generation_sum = bs, ann.c_sq
    elif mode == "EXTEND":
        ann.context_requests, ann.context_sum = bs, ann.c_sq
    else:  # MIXED: c=/g= are per-group request counts.
        ann.context_requests = _safe_int(kv.get("c", 0))
        ann.generation_requests = _safe_int(kv.get("g", 0))
        ann.context_sum, ann.generation_sum = ann.c_sq, ann.g_sq
    ann.batch_size = ann.c_sq + ann.g_sq or toks or bs
    ann.has_sqsk = True
    return True


def _fill_atom(ann, name):
    """ATOM prefill[...]/decode[...] labels.

    Shared by the native and detailed kinds; the sqsq/sqsk/sk fields are present
    only with ``ATOM_ENABLE_DETAILED_ANNOTATION=1``, and ``has_sqsk`` reflects that.
    """
    m = ATOM_NATIVE_PATTERN.match(name)
    if not m:
        return False
    phase, body = m.group(1), m.group(2)
    kv = dict(re.findall(r"(\w+)=(\[[^\]]*\](?:\.\.\.\+\d+)?|\S+)", body))
    bs = _first_int(kv.get("bs", 0))  # real batch; ignore CUDAGraph pad
    tokens = _safe_int(kv.get("tok", 0))
    sk, sqsq, sqsk = (
        _safe_int(kv.get("sk", 0)),
        _safe_int(kv.get("sqsq", 0)),
        _safe_int(kv.get("sqsk", 0)),
    )
    detailed = "sqsq" in kv and "sqsk" in kv

    if phase == "prefill":
        ann.context_requests, ann.context_sum = bs, tokens
        ann.c_sq, ann.c_sk, ann.c_sqsq, ann.c_sqsk = tokens, sk, sqsq, sqsk
        if "ctx" in kv:
            ann.meta["ctx"] = kv["ctx"]
    else:
        ann.generation_requests, ann.generation_sum = bs, tokens
        ann.g_sq, ann.g_sk, ann.g_sqsq, ann.g_sqsk = tokens, sk, sqsq, sqsk
        for k in ("p", "d", "spec"):
            if k in kv:
                ann.meta[k] = _safe_int(kv[k])
    if "tbo" in kv:
        ann.meta["tbo"] = True
    ann.batch_size = tokens  # tok= is already the whole batch dimension
    ann.has_sqsk = detailed
    return True


def _fill_diffusion(ann, name):
    m = DIFFUSION_NATIVE_PATTERN.match(name)
    if not m:
        return False
    ann.batch_size = int(m.group(1))
    ann.resolution = m.group(2)
    return True


class IterationAnnotation:
    """Iteration/execution annotation.

    Formats are matched by **priority**: ``FORMATS`` is tried top-to-bottom and
    the first entry whose pattern matches. Order is therefore significant.
    """

    # (kind, pattern, parser); tried in priority order at construction time.
    # Each *_detailed entry must precede its *_native superset (see docstring).
    FORMATS: List[tuple] = [
        ("vllm_detailed", VLLM_DETAILED_PATTERN, _fill_vllm_detailed),
        ("vllm_native", VLLM_NATIVE_PATTERN, _fill_vllm_native),
        ("sglang_detailed", SGLANG_DETAILED_PATTERN, _fill_sglang_detailed),
        ("sglang_native", SGLANG_NATIVE_PATTERN, _fill_sglang_native),
        ("sglang_native", SGLANG_VERIFY_PATTERN, _fill_sglang_native),
        ("atom_detailed", ATOM_DETAILED_PATTERN, _fill_atom),
        ("atom_native", ATOM_NATIVE_PATTERN, _fill_atom),
        ("diffusion_native", DIFFUSION_NATIVE_PATTERN, _fill_diffusion),
    ]

    def __init__(self, annotation: str):
        self.name = annotation
        self.kind = None
        self.context_requests = 0
        self.generation_requests = 0
        self.context_sum = 0
        self.generation_sum = 0
        self.batch_size = 1
        self.c_sq = self.c_sk = self.c_sqsq = self.c_sqsk = 0
        self.g_sq = self.g_sk = self.g_sqsq = self.g_sqsk = 0
        self.has_sqsk = False
        # Only _fill_diffusion sets this; declared here so every instance has it.
        self.resolution = None
        self.meta = {}
        for kind, pattern, parser in self.FORMATS:
            if pattern.match(annotation) and parser(self, annotation) is not False:
                self.kind = kind
                break

    @classmethod
    def register_format(
        cls, kind: str, pattern: "re.Pattern", parser: Callable
    ) -> None:
        cls.FORMATS.append((kind, pattern, parser))

    @property
    def matched(self) -> bool:
        return self.kind is not None

    @property
    def num_requests(self) -> int:
        return self.context_requests + self.generation_requests

    def _details(self) -> dict:
        return {
            "batch_size": self.batch_size,
            "num_requests": self.num_requests,
            "context_requests": self.context_requests,
            "context_sum": self.context_sum,
            "generation_requests": self.generation_requests,
            "generation_sum": self.generation_sum,
        }

    def iter_details(self) -> dict:
        """Request/token counts for steady-state and phase logic (legacy shape).

        A matched iteration annotation (vLLM / SGLang / ATOM) always yields its
        real per-request/token details; anything unmatched falls back to a
        single decode-equivalent step (e.g. generic diffusion workloads).
        """
        if not self.matched:
            # Generic workload (e.g. diffusion): one decode-equivalent step.
            return {
                "batch_size": 1,
                "num_requests": 1,
                "context_requests": 0,
                "context_sum": 0,
                "generation_requests": 1,
                "generation_sum": 1,
            }
        return self._details()

    def full_details(self) -> dict:
        """Full per-step detail incl. c_sq/c_sk/g_* aggregates (legacy shape)."""
        return {
            "name": self.name,
            "context_requests": self.context_requests,
            "generation_requests": self.generation_requests,
            "c_sq": self.c_sq,
            "c_sk": self.c_sk,
            "c_sqsq": self.c_sqsq,
            "c_sqsk": self.c_sqsk,
            "g_sq": self.g_sq,
            "g_sk": self.g_sk,
            "g_sqsq": self.g_sqsq,
            "g_sqsk": self.g_sqsk,
            "num_requests": self.num_requests,
            "batch_size": self.batch_size,
            "has_sqsk": self.has_sqsk,
        }

    def chunk_stats(self) -> dict:
        """context/generation sq-sk aggregates; requires a full sq/sk annotation."""
        if not self.has_sqsk:
            raise NotImplementedError(
                "attention without sq/sk annotation is not supported"
            )
        return {
            "c_sq": self.c_sq,
            "c_sk": self.c_sk,
            "c_sqsq": self.c_sqsq,
            "c_sqsk": self.c_sqsk,
            "g_sq": self.g_sq,
            "g_sk": self.g_sk,
            "g_sqsq": self.g_sqsq,
            "g_sqsk": self.g_sqsk,
        }


def add_logical_batch_size(details: dict, event: dict) -> dict:
    """Attach annotation batch metadata without changing captured tensor sizes.

    In graph replay, the logical batch can be smaller than the selected capture
    batch. Performance models must continue to derive FLOPs and bytes from
    ``Input Dims``.
    """
    annotation = event.get("annotation") if isinstance(event, dict) else None
    if not annotation:
        return details
    ann = IterationAnnotation(str(annotation))
    if ann.matched:
        details["logical_batch_size"] = ann.batch_size
        if ann.has_sqsk:
            # Annotation lengths, kept off the g_sq / g_sk formula keys.
            details["annotation_g_sq"] = ann.g_sq
            details["annotation_g_sk"] = ann.g_sk
            details["annotation_g_sqsk"] = ann.g_sqsk
    return details


def _fill_capture(ann, name):
    m = CAPTURE_PATTERN.match(name)
    if not m:
        return False
    ann.batch_size = int(m.group(1))
    ann.mode = m.group(2)
    return True


class CaptureAnnotation:
    """Graph-capture annotation (``capture_{batch_size}_{mode}``)."""

    FORMATS: List[tuple] = [("capture", CAPTURE_PATTERN, _fill_capture)]

    def __init__(self, annotation: str):
        self.name = annotation
        self.kind = None
        self.batch_size = None
        self.mode = None
        for kind, pattern, parser in self.FORMATS:
            if pattern.match(annotation) and parser(self, annotation) is not False:
                self.kind = kind
                break

    @classmethod
    def register_format(
        cls, kind: str, pattern: "re.Pattern", parser: Callable
    ) -> None:
        cls.FORMATS.append((kind, pattern, parser))

    @property
    def matched(self) -> bool:
        return self.kind is not None


def find_known_annotations(annotations: List[dict]) -> List[dict]:
    """Annotations matching a recognized iteration pattern, sorted by timestamp.

    Tries preferred > detailed > native/backup tiers, returning the first tier
    that produces any matches.
    """
    for patterns in (
        ITERATION_PREFERRED_PATTERNS,
        ITERATION_PATTERNS,
        ITERATION_BACKUP_PATTERNS,
    ):
        matches = [
            e
            for e in annotations
            if e.get("cat") == ANNOTATION_CAT
            and any(p.match(e.get("name", "")) for p in patterns)
        ]
        if matches:
            matches.sort(key=lambda x: x.get("ts", 0))
            return matches
    return []


def _match_verify_role(name: str) -> Optional[str]:
    return (
        SPEC_ROLE_TARGET if any(p.match(name) for p in SPEC_VERIFY_PATTERNS) else None
    )


def _match_draft_role(name: str) -> Optional[str]:
    return next((role for p, role in SPEC_DRAFT_PATTERNS if p.match(name)), None)


def spec_decode_role(name: str) -> Optional[str]:
    """Capture role (``SPEC_ROLE_*``) a spec-decode root replays, else ``None``."""
    return _match_verify_role(name) or _match_draft_role(name)


def find_spec_decode_annotations(annotations: List[dict]) -> List[dict]:
    """Spec-decode roots (verify + drafter stages), sorted by timestamp.

    Untiered, unlike ``find_known_annotations``: these roots coexist with
    detailed prefill roots, which would otherwise hide them. ``step[DRAFT]``
    labels are dropped when the trace has draft / draft_extend stage spans,
    which then own the drafter graph replays.
    """
    matches = [
        e
        for e in annotations
        if e.get("cat") == ANNOTATION_CAT and spec_decode_role(e.get("name", ""))
    ]
    if any(
        p.match(e.get("name", "")) for e in matches for p in SGLANG_STAGE_SPAN_PATTERNS
    ):
        matches = [
            e for e in matches if not SGLANG_DRAFT_STEP_PATTERN.match(e.get("name", ""))
        ]
    matches.sort(key=lambda x: x.get("ts", 0))
    return matches


def spec_decode_batch_sizes(
    roots: List[dict],
) -> List[Optional[Tuple[int, ...]]]:
    """Candidate capture batch sizes per root, aligned with *roots*.

    Returns a tuple of batch sizes to try for each root.  vLLM drafter
    ``sample_`` roots return two sizes: the decode batch size
    (``num_requests``) and the prefill batch size
    (``num_requests * (num_speculative_tokens + 1)``), because the drafter
    uses separate CUDA graph managers for each phase.  SGLang / ATOM
    drafter roots and target roots return a single-element tuple with the
    request count.  ``None`` for roots that are not spec-decode roots or
    have no VERIFY to borrow from.
    """

    def requests(root):
        ann = parse_annotation(root["name"])
        return ann.context_requests + ann.generation_requests

    verify = sorted(
        (r for r in roots if _match_verify_role(r.get("name", ""))),
        key=lambda r: r["ts"],
    )
    starts = [r["ts"] for r in verify]

    def gap(a, b):
        return max(0, b["ts"] - a["ts"] - a["dur"], a["ts"] - b["ts"] - b["dur"])

    sizes: List[Optional[Tuple[int, ...]]] = []
    for root in roots:
        name = root.get("name", "")
        if VLLM_SAMPLE_PATTERN.match(name):
            ann = IterationAnnotation("execute_" + name[len("sample_") :])
            decode_bs = ann.context_requests + ann.generation_requests
            prefill_bs = ann.batch_size
            candidates = {decode_bs, prefill_bs}
            sizes.append(tuple(sorted(candidates)) if candidates else None)
            continue
        role = spec_decode_role(name)
        if role == SPEC_ROLE_TARGET:
            sizes.append((requests(root),))
            continue
        i = bisect.bisect_left(starts, root["ts"])
        nearby = verify[max(i - 1, 0) : i + 1]
        if role is None or not nearby:
            sizes.append(None)
            continue
        nearest = min(nearby, key=lambda v: gap(root, v))
        sizes.append((requests(nearest),))
    return sizes


def find_step_annotations(events: List[dict]) -> List[dict]:
    """CPU ``step[...]`` annotations; GPU-side copies (``gpu_user_annotation``) are skipped."""
    return [
        e
        for e in events
        if e.get("cat") == ANNOTATION_CAT and e.get("name", "").startswith("step[")
    ]


def innermost_extend_steps(events: List[dict]) -> List[dict]:
    """``step[EXTEND ...]`` spans that contain no other ``step[EXTEND ...]``."""
    steps = sorted(
        (
            e
            for e in find_step_annotations(events)
            if e["name"].startswith("step[EXTEND") and "dur" in e
        ),
        key=lambda e: (e.get("ts", 0), -e.get("dur", 0)),
    )
    inner = []
    for i, e in enumerate(steps):
        end = e["ts"] + e["dur"]
        nxt = steps[i + 1] if i + 1 < len(steps) else None
        if nxt is not None and nxt["ts"] + nxt["dur"] <= end:
            continue
        inner.append(e)
    return inner


def find_step_label(step_events: List[dict], root: dict) -> Optional[str]:
    """The SGLang ``step[...]`` label of an execution root.

    The root itself when it is a step label; otherwise the first of the
    ts-sorted *step_events* that starts within the root's time span (SGLang
    wraps each forward in ``scheduler.run_batch`` and emits the step label
    alongside it).
    """
    name = root.get("name", "")
    if name.startswith("step["):
        return name
    start = root.get("ts", 0)
    end = start + root.get("dur", 0)
    for e in step_events:
        if start <= e.get("ts", -1) <= end:
            return e["name"]
    return None


def parse_draft_prefill_tokens(step_label: Optional[str]) -> Optional[int]:
    """Prompt tokens of an SGLang ``step[DRAFT ... toks=N]`` label, else None."""
    if not step_label or not step_label.startswith("step[DRAFT"):
        return None
    m = re.search(r"\btoks=(\d+)", step_label)
    return int(m.group(1)) if m else None


# --- family keys ------------------------------------------------------------
_DIGIT_RUN = re.compile(r"\d+")
SKELETON_PLACEHOLDER = "#"


@lru_cache(maxsize=None)
def name_skeleton(name: str) -> str:
    """Canonical family key for an event name.

    Collapses every run of digits so that instances of one logical operation
    share a key regardless of the batch sizes and sequence lengths baked into
    their names::

        execute_1_context_3(sq8sk8) -> execute_#_context_#(sq#sk#)
        execute_7_context_2(sq4sk4) -> execute_#_context_#(sq#sk#)

    Keying on structure rather than on a fixed-length prefix matters both ways:
    a prefix merges families that diverge after the cutoff and splits families
    that differ only in a numeric tail.
    """
    return _DIGIT_RUN.sub(SKELETON_PLACEHOLDER, name)


def cluster_by_skeleton(names: Iterable[str]) -> Dict[str, List[str]]:
    """Group names by skeleton, keeping first-seen order for stable output."""
    groups: Dict[str, List[str]] = {}
    for name in names:
        groups.setdefault(name_skeleton(name), []).append(name)
    return groups


def dominant_cluster(groups: Dict[str, List[str]]) -> Tuple[Optional[str], float]:
    """Largest group's skeleton and its share of every clustered name."""
    if not groups:
        return None, 0.0
    total = sum(len(v) for v in groups.values())
    skeleton = max(groups, key=lambda k: len(groups[k]))
    return skeleton, len(groups[skeleton]) / total


# --- cached identity ---------------------------------------------------------
@lru_cache(maxsize=None)
def parse_annotation(name: str) -> IterationAnnotation:
    """Memoized parse. Treat the result as read-only; instances are shared."""
    return IterationAnnotation(name)


def is_parseable(name: str) -> bool:
    """True when a parser recognized the name, so its metadata is real."""
    return parse_annotation(name).matched


def has_context(detail: dict) -> bool:
    """Step runs at least one prefill (context) request."""
    return detail.get("context_requests", 0) > 0


def has_generation(detail: dict) -> bool:
    """Step runs at least one decode (generation) request."""
    return detail.get("generation_requests", 0) > 0


def is_prefill_only(detail: dict) -> bool:
    return has_context(detail) and not has_generation(detail)


def is_mixed(detail: dict) -> bool:
    """Both prefill and decode requests in the same step."""
    return has_context(detail) and has_generation(detail)


def is_decode_only(detail: dict) -> bool:
    return has_generation(detail) and not has_context(detail)


def classify_phase(detail: dict) -> Optional[str]:
    """``prefilldecode``, ``decode_only``, or ``None`` for an idle step."""
    if has_context(detail) and has_generation(detail):
        return PHASE_PREFILLDECODE
    if has_context(detail):
        return PHASE_PREFILL_ONLY
    if has_generation(detail):
        return PHASE_DECODE_ONLY
    return None


# --- per-window aggregation -------------------------------------------------
def iteration_details(roots: List[dict], full: bool = False) -> List[dict]:
    """Parse iteration-root events into one detail dict per step."""
    annotations = (parse_annotation(r.get("name", "")) for r in roots)
    if full:
        return [a.full_details() for a in annotations]
    return [a.iter_details() for a in annotations]


def average_detail(details: List[dict], key: str) -> float:
    if not details:
        return 0.0
    return sum(d.get(key, 0) for d in details) / len(details)


def find_phase_from_window(details: List[dict]) -> dict:
    """Phase composition and averages over a window of iteration details.

    Accepts either the ``iter_details()`` or the ``full_details()`` shape.
    """
    return {
        "num_prefill": sum(1 for d in details if is_prefill_only(d)),
        "num_prefilldecode": sum(1 for d in details if is_mixed(d)),
        "num_decode": sum(1 for d in details if is_decode_only(d)),
        "avg_bs": int(average_detail(details, "batch_size")),
        "avg_conc": int(average_detail(details, "num_requests")),
    }
