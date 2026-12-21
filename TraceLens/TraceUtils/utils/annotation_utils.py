###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Central parsing for vLLM / SGLang / ATOM / diffusion trace annotations.

- Formats: the annotation regexes per framework, with example labels.
- ``IterationAnnotation`` / ``parse_annotation``: request, token and sq/sk
  counts of an iteration label, and its prefill / decode / mixed phase.
- ``CaptureAnnotation``: graph-capture labels.
- Speculative decoding: ``spec_span_roles`` (spec-decode phase and capture
  role from a span name) and ``SpecDecodeSpans`` (phase of any timestamp).
- Root discovery for the capture merge and the trace splitter.
"""

from typing import Any
import bisect
import re
from functools import lru_cache
from dataclasses import dataclass, field
from typing import ClassVar, Dict, Iterable, List, NamedTuple, Optional, Tuple

from TraceLens.util import TraceEventUtils

# --- event categories and step phases ------------------------------------
_TraceKeys = TraceEventUtils.TraceKeys
ANNOTATION_CAT = "user_annotation"
PYTHON_FUNCTION_CAT = "python_function"
PHASE_DECODE_ONLY = "decode_only"
PHASE_PREFILLDECODE = "prefilldecode"
PHASE_PREFILL_ONLY = "prefill_only"
# IterationAnnotation field groups, in the order the detail dicts list them.
_CHUNK_FIELDS = ("c_sq", "c_sk", "c_sqsq", "c_sqsk", "g_sq", "g_sk", "g_sqsq", "g_sqsk")
_ITER_DETAIL_FIELDS = (
    "batch_size",
    "num_requests",
    "context_requests",
    "context_sum",
    "generation_requests",
    "generation_sum",
)
_FULL_DETAIL_FIELDS = (
    ("name", "context_requests", "generation_requests")
    + _CHUNK_FIELDS
    + ("num_requests", "batch_size", "has_sqsk")
)

# --- iteration annotations ---------------------------------------------------
# Each block lists matching annotations, prefill/decode/mixed where the format
# has all three. The detailed variants carry the sq/sk roofline aggregates and
# are supersets of their native counterparts; examples too long for one line
# continue on an indented line.

# vLLM. execute_* labels the target forward; sample_* wraps sample_tokens (the
# target's sampling and the drafter) with the same shape.
# execute_14721_context_2(sq14721sk14721sqsq108745533sqsk108745533)
#     _generation_0(sq0sk0sqsq0sqsk0)
# execute_64_context_0(sq0sk0sqsq0sqsk0)_generation_64(sq64sk131072sqsq64sqsk131072)
# execute_6147_context_2(sq6144sk7144sqsq20971520sqsk23019520)
#     _generation_3(sq3sk6144sqsq3sqsk6144)
# sample_128_context_0(sq0sk0sqsq0sqsk0)_generation_32(sq128sk42473sqsq512sqsk169892)
# Groups: c_req / g_req are request counts; c_* / g_* the context and
# generation sq, sk, sqsq, sqsk aggregates.
_VLLM_DETAILED_BODY = r"""
    _(?P<tokens>\d+)
    _context_(?P<c_req>\d+)
        \(sq(?P<c_sq>\d+)sk(?P<c_sk>\d+)sqsq(?P<c_sqsq>\d+)sqsk(?P<c_sqsk>\d+)\)
    _generation_(?P<g_req>\d+)
        \(sq(?P<g_sq>\d+)sk(?P<g_sk>\d+)sqsq(?P<g_sqsq>\d+)sqsk(?P<g_sqsk>\d+)\)
"""
VLLM_EXECUTE_PREFIX = "execute"
VLLM_SAMPLE_PREFIX = "sample"
VLLM_DETAILED_PATTERN = re.compile(
    VLLM_EXECUTE_PREFIX + _VLLM_DETAILED_BODY, re.VERBOSE
)
VLLM_SAMPLE_PATTERN = re.compile(VLLM_SAMPLE_PREFIX + _VLLM_DETAILED_BODY, re.VERBOSE)
# execute_context_2(14721)_generation_0(0)
# execute_context_0(0)_generation_64(64)
# execute_context_2(6144)_generation_3(3)
# Groups: c_req / g_req are request counts; c_sum / g_sum token counts.
VLLM_NATIVE_PATTERN = re.compile(
    r"execute_context_(?P<c_req>\d+)\((?P<c_sum>\d+)\)"
    r"_generation_(?P<g_req>\d+)\((?P<g_sum>\d+)\)"
)

# SGLang. Every label is step[<PHASE> key=value ...]; SGLANG_STEP_PATTERN reads
# the phase and fields, the patterns below select label variants.
# Case-insensitive: some builds emit lowercase phases (``step[decode bs=1]``).
SGLANG_STEP_PATTERN = re.compile(r"step\[(\w+)\b([^\]]*)\]")
# step[EXTEND bs=2 toks=14721 c_sq=14721 c_sqsq=108745533 c_sqsk=108745533 c_sk=14721]
# step[DECODE bs=64 g_sq=128 g_sqsq=256 g_sqsk=262144 g_sk=131072]  <- MTP: g_sq > bs
# step[MIXED bs=2 c=1 g=1 c_sq=5 c_sk=8 c_sqsq=25 c_sqsk=40
#     g_sq=1 g_sk=12 g_sqsq=1 g_sqsk=12]
# step[TARGET_VERIFY bs=32 c_sq=128 c_sqsq=512 c_sqsk=188244 c_sk=47061]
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
# SGLang scheduler.run_batch encompasses the target model forward pass and is
# a better iteration boundary than the short step[VERIFY/EXTEND] marker.
SGLANG_ENGINE_STEP_PATTERN = re.compile(r"^scheduler\.run_batch$")

# ATOM.
# prefill[bs=2 tok=14721 ctx=[7803, 6918]]
# prefill[bs=6 tok=17408 ctx=[4096, 4096, 4096]...+3]  <- ctx truncated past 5
# decode[bs=64 tok=64 d=64]
# decode[bs=117/128 tok=117 d=117]  <- CUDAGraph padding, real batch is 117
ATOM_NATIVE_PATTERN = re.compile(r"^(prefill|decode)\[(.*)\]")
# prefill[bs=2 tok=14721 ctx=[7803, 6918] sqsq=108745533 sqsk=108745533 sk=14721]
# decode[bs=32 tok=128 d=32 spec=3 sqsq=512 sqsk=262144 sk=65536]
# decode[bs=128 tok=384 p=2 d=126 sqsq=132612 sqsk=1114112 sk=258048 tbo=1]
ATOM_DETAILED_PATTERN = re.compile(r"^(prefill|decode)\[.*sqsq=\d+.*\]")

# Diffusion.
# execute_diffusion_1_1024x1024   (diffusion replay: batch_size, resolution)
DIFFUSION_NATIVE_PATTERN = re.compile(r"execute_diffusion_(\d+)_(\d+x\d+)")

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

# --- speculative decoding ----------------------------------------------------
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
# draft          <- drafter decode (graph replay)
# draft_extend   <- drafter extend (eager, prefill-shaped)
SGLANG_DRAFT_DECODE_PATTERN = re.compile(r"^draft$")
SGLANG_DRAFT_EXTEND_PATTERN = re.compile(r"^draft_extend$")
SGLANG_STAGE_SPAN_PATTERNS = [SGLANG_DRAFT_DECODE_PATTERN, SGLANG_DRAFT_EXTEND_PATTERN]
# DFlash / DSpark drafter decode. Prefill-shaped labels (toks=) are excluded:
# they label the EAGLE / MTP drafter prefill over the prompt and sit inside a
# draft_extend stage span (parse_draft_prefill_tokens).
# step[DRAFT bs=1 g_sq=8 g_sqsq=64 g_sqsk=16512 g_sk=2064 forward_id=7]
# step[DRAFT bs=1 toks=1362]  <- drafter prefill
SGLANG_DRAFT_STEP_PATTERN = re.compile(
    r"^step\[DRAFT\b(?![^\]]*\btoks=)[^\]]*\]", re.IGNORECASE
)
# decode[bs=32 tok=128 d=32 spec=3]  <- ATOM target verify (decode with speculative steps)
ATOM_VERIFY_PATTERN = re.compile(r"^decode\[.*\bspec=\d+.*\]")
# propose_eagle[0/3 tok=4 bs=1]       <- step 0: drafter extend (eager, prefill-shaped)
# propose_eagle[1/3 tok=1 bs=1/1 graph] <- step 1+: drafter decode (graph replay)
ATOM_PROPOSE_EXTEND_PATTERN = re.compile(r"^propose_\w+\[0/")
ATOM_PROPOSE_DECODE_PATTERN = re.compile(r"^propose_\w+\[[1-9]\d*/")
# vLLM speculator hook that returns after the first draft pass (extend or prefill) has run.
# vllm/v1/worker/gpu/spec_decode/mtp/speculator.py(44): on_prefill_end
VLLM_DRAFT_FIRST_PASS_END_PATTERN = re.compile(r"spec_decode/.*\): on_prefill_end$")

# --- spec-decode step labels. NOT actual annotations found in the trace -------------------------------------------------
# Capture roles: which graph-capture shard a spec-decode root replays.
CAPTURE_ROLE_TARGET = "target"
CAPTURE_ROLE_DRAFTER = "drafter"
CAPTURE_ROLE_DRAFTER_EXTEND = "drafter_extend"
CAPTURE_ROLE_ENCODER = "encoder"
# Spec-decode phases: the part of the speculative cycle (or other step) a
# kernel launch is attributed to by its enclosing span.
SPEC_PHASE_VERIFY = "verify"
SPEC_PHASE_DRAFT_EXTEND = "draft_extend"
SPEC_PHASE_DRAFT_DECODE = "draft_decode"
SPEC_PHASE_DRAFT_PREFILL = "draft_prefill"
SPEC_PHASE_PREFILL = "prefill"
SPEC_PHASE_MIXED = "mixed"
# A vLLM sample_* span whose first draft pass could not be separated from decode.
SPEC_PHASE_DRAFT = "draft"
SPEC_PHASE_UNATTRIBUTED = "unattributed"

# --- graph-capture annotations -------------------------------------------------
# capture_128_decode
# capture_1_prefill
# capture_256_mixed_prefill
# capture_64_draft_FULL   <- speculator shard; role comes from the file name
# capture_512_encoder_default   <- encoder shard; mode is the encoder graph path
CAPTURE_PATTERN = re.compile(r"capture_(\d+)_(?:draft_|encoder_)?(.*)")
CAPTURE_ROLE_PATTERNS = [
    (re.compile(r"DraftExtend"), CAPTURE_ROLE_DRAFTER_EXTEND),
    (re.compile(r"Draft|_speculator|draft_step_forward"), CAPTURE_ROLE_DRAFTER),
    (re.compile(r"_encoder"), CAPTURE_ROLE_ENCODER),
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


def _safe_int(v) -> int:
    try:
        return int(v)
    except (ValueError, TypeError):
        return 0


def _first_int(v) -> int:
    """First integer in a value (handles CUDAGraph padding, e.g. 'bs=117/128')."""
    m = re.search(r"\d+", str(v))
    return int(m.group()) if m else 0


def sglang_step(name: str) -> Optional[Tuple[str, Dict[str, int]]]:
    """``(PHASE, {key: int})`` of an SGLang ``step[...]`` label, else None.

    The phase is upper-cased; non-integer fields are dropped.
    """
    m = SGLANG_STEP_PATTERN.match(name)
    if not m:
        return None
    fields = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", m.group(2))}
    # returns ("PHASE", {key: int}) ex. ("VERIFY", {"bs": 32, "toks": 128})
    return m.group(1).upper(), fields


def sglang_step_phase(name: str) -> Optional[str]:
    """Upper-cased phase of an SGLang ``step[...]`` label, else None."""
    step = sglang_step(name)
    return step[0] if step else None


def is_vllm_execute(name: str) -> bool:
    """True for a vLLM ``execute_*`` step label (detailed or native)."""
    return bool(VLLM_DETAILED_PATTERN.match(name) or VLLM_NATIVE_PATTERN.match(name))


# --- iteration parsers: fill an IterationAnnotation; False rejects the match
def _parse_vllm_detailed(ann, name):
    f = {k: int(v) for k, v in VLLM_DETAILED_PATTERN.match(name).groupdict().items()}
    ann.context_requests, ann.generation_requests = f["c_req"], f["g_req"]
    for key in _CHUNK_FIELDS:
        setattr(ann, key, f[key])
    ann.context_sum, ann.generation_sum = ann.c_sq, ann.g_sq
    ann.batch_size = ann.c_sq + ann.g_sq
    ann.has_sqsk = True


def _parse_vllm_native(ann, name):
    f = {k: int(v) for k, v in VLLM_NATIVE_PATTERN.match(name).groupdict().items()}
    ann.context_requests, ann.generation_requests = f["c_req"], f["g_req"]
    ann.context_sum, ann.generation_sum = f["c_sum"], f["g_sum"]
    ann.c_sq, ann.g_sq = ann.context_sum, ann.generation_sum
    ann.batch_size = ann.c_sq + ann.g_sq


def _parse_sglang_native(ann, name):
    """Base SGLang label with no roofline suffix"""
    # Trailing fields (e.g. ``forward_id=866``) may follow bs/toks; ignore them.
    step = sglang_step(name)
    if step is None or "bs" not in step[1]:
        return False
    kind_word, fields = step
    bs, toks = fields["bs"], fields.get("toks", 0)
    # VERIFY carries no per-request draft-token count, so g_sq is requests here.
    if kind_word in ("DECODE", "VERIFY", "TARGET_VERIFY"):
        ann.generation_requests = ann.generation_sum = ann.g_sq = bs
    else:  # EXTEND / MIXED treated as prefill; toks = total prompt tokens.
        ann.context_requests = bs
        ann.context_sum = ann.c_sq = toks
    ann.batch_size = ann.c_sq + ann.g_sq or bs
    return True


def _parse_sglang_detailed(ann, name):
    """SGLang label with roofline suffix (c_*/g_* aggregates)."""
    step = sglang_step(name) if SGLANG_DETAILED_PATTERN.match(name) else None
    if step is None:
        return False
    mode, kv = step
    bs, toks = kv.get("bs", 0), kv.get("toks", 0)
    for key in _CHUNK_FIELDS:
        setattr(ann, key, kv.get(key, 0))
    if mode == "DECODE":
        ann.generation_requests, ann.generation_sum = bs, ann.g_sq
    # Verify is a decode step, but its draft tokens are tree-masked against each
    # other, so the roofline patch emits them as c_* for the causal correction.
    elif mode in ("VERIFY", "TARGET_VERIFY"):
        ann.generation_requests, ann.generation_sum = bs, ann.c_sq
    elif mode == "EXTEND":
        ann.context_requests, ann.context_sum = bs, ann.c_sq
    else:  # MIXED: c=/g= are per-group request counts.
        ann.context_requests, ann.generation_requests = kv.get("c", 0), kv.get("g", 0)
        ann.context_sum, ann.generation_sum = ann.c_sq, ann.g_sq
    ann.batch_size = ann.c_sq + ann.g_sq or toks or bs
    ann.has_sqsk = True
    return True


def _parse_atom(ann, name):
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


def _parse_diffusion(ann, name):
    m = DIFFUSION_NATIVE_PATTERN.match(name)
    if not m:
        return False
    ann.batch_size = int(m.group(1))
    ann.resolution = m.group(2)
    return True


@dataclass(eq=False)
class IterationAnnotation:
    """Iteration/execution annotation, parsed from its name.

    Formats are matched by **priority**: ``FORMATS`` is tried top-to-bottom and
    the first entry whose pattern matches. Order is therefore significant.
    """

    # (kind, pattern, parser); tried in priority order at construction time.
    # Each *_detailed entry must precede its *_native superset (see docstring).
    # A new framework format is one more entry here.
    FORMATS: ClassVar[List[tuple]] = [
        ("vllm_detailed", VLLM_DETAILED_PATTERN, _parse_vllm_detailed),
        ("vllm_native", VLLM_NATIVE_PATTERN, _parse_vllm_native),
        ("sglang_detailed", SGLANG_DETAILED_PATTERN, _parse_sglang_detailed),
        ("sglang_native", SGLANG_NATIVE_PATTERN, _parse_sglang_native),
        ("sglang_native", SGLANG_VERIFY_PATTERN, _parse_sglang_native),
        ("atom_detailed", ATOM_DETAILED_PATTERN, _parse_atom),
        ("atom_native", ATOM_NATIVE_PATTERN, _parse_atom),
        ("diffusion_native", DIFFUSION_NATIVE_PATTERN, _parse_diffusion),
    ]

    name: str
    kind: Optional[str] = None
    context_requests: int = 0
    generation_requests: int = 0
    context_sum: int = 0
    generation_sum: int = 0
    batch_size: int = 1
    c_sq: int = 0
    c_sk: int = 0
    c_sqsq: int = 0
    c_sqsk: int = 0
    g_sq: int = 0
    g_sk: int = 0
    g_sqsq: int = 0
    g_sqsk: int = 0
    has_sqsk: bool = False
    resolution: Optional[str] = None  # diffusion only
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        for kind, pattern, parser in self.FORMATS:
            if pattern.match(self.name) and parser(self, self.name) is not False:
                self.kind = kind
                break

    @property
    def matched(self) -> bool:
        return self.kind is not None

    @property
    def num_requests(self) -> int:
        return self.context_requests + self.generation_requests

    @property
    def phase(self) -> Optional[str]:
        """``PHASE_*`` of the step, or None for an idle one."""
        return classify_phase(self.iter_details())

    def iter_details(self) -> dict:
        """Request/token counts for steady-state and phase logic.

        An unmatched name (e.g. a generic diffusion workload) counts as one
        decode-equivalent step.
        """
        if not self.matched:
            return {
                "batch_size": 1,
                "num_requests": 1,
                "context_requests": 0,
                "context_sum": 0,
                "generation_requests": 1,
                "generation_sum": 1,
            }
        return {key: getattr(self, key) for key in _ITER_DETAIL_FIELDS}

    def full_details(self) -> dict:
        """Full per-step detail incl. c_sq/c_sk/g_* aggregates."""
        return {key: getattr(self, key) for key in _FULL_DETAIL_FIELDS}

    def chunk_stats(self) -> dict:
        """context/generation sq-sk aggregates; requires a full sq/sk annotation."""
        if not self.has_sqsk:
            raise NotImplementedError(
                "attention without sq/sk annotation is not supported"
            )
        return {key: getattr(self, key) for key in _CHUNK_FIELDS}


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


class CaptureAnnotation:
    """Graph-capture annotation (``capture_{batch_size}_{mode}``)."""

    def __init__(self, annotation: str):
        self.name = annotation
        m = CAPTURE_PATTERN.match(annotation)
        self.kind = "capture" if m else None
        self.batch_size = int(m.group(1)) if m else None
        self.mode = m.group(2) if m else None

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
            if e.get(_TraceKeys.Category) == ANNOTATION_CAT
            and any(p.match(e.get(_TraceKeys.Name, "")) for p in patterns)
        ]
        if matches:
            matches.sort(key=lambda x: x.get(_TraceKeys.TimeStamp, 0))
            return matches
    return []


# --- speculative decoding -------------------------------------------------
class SpanRoles(NamedTuple):
    """Phase and capture role of one spec-decode span; None where it has none."""

    phase: Optional[str]  # SPEC_PHASE_*: spec-decode phase, for the perf report
    capture: Optional[str]  # CAPTURE_ROLE_*: capture shard, for graph-capture merging


def spec_span_roles(name: str) -> SpanRoles:
    """Spec-decode phase and capture role of a span, from its name.

    Each framework function returns None when *name* is not one of its spans,
    and ``SpanRoles(None, None)`` for one of its spans with neither.
    """
    for framework_roles in (_sglang_span_roles, _vllm_span_roles, _atom_span_roles):
        roles = framework_roles(name)
        if roles is not None:
            return roles
    return SpanRoles(None, None)


def _sglang_span_roles(name: str) -> Optional[SpanRoles]:
    if SGLANG_DRAFT_DECODE_PATTERN.match(name):  # draft
        return SpanRoles(SPEC_PHASE_DRAFT_DECODE, CAPTURE_ROLE_DRAFTER)
    if SGLANG_DRAFT_EXTEND_PATTERN.match(name):  # draft_extend
        return SpanRoles(SPEC_PHASE_DRAFT_EXTEND, CAPTURE_ROLE_DRAFTER_EXTEND)
    step = sglang_step(name)
    if step is None:
        return None
    stage, fields = step
    if stage in ("VERIFY", "TARGET_VERIFY"):  # step[VERIFY bs=32]
        return SpanRoles(SPEC_PHASE_VERIFY, CAPTURE_ROLE_TARGET)
    if stage == "DRAFT":  # step[DRAFT bs=1 g_sq=8 ...] / step[DRAFT bs=1 toks=1362]
        # toks= labels the drafter prefill; for EAGLE3 / MTP, the merge roots it at the
        # enclosing draft_extend span, so we don't treat step[DRAFT ...] as a capture root.
        # for DFlash / DSpark, step[DRAFT ...] IS the only drafter span, but it doesn't have an autoregressive prefill phase.
        if "toks" in fields:
            return SpanRoles(SPEC_PHASE_DRAFT_PREFILL, None)
        return SpanRoles(SPEC_PHASE_DRAFT_DECODE, CAPTURE_ROLE_DRAFTER)
    # Target steps: iteration roots for the merge (find_known_annotations).
    if stage == "EXTEND":  # step[EXTEND bs=2 toks=14721]
        return SpanRoles(SPEC_PHASE_PREFILL, None)
    if stage == "MIXED":  # step[MIXED bs=2 c=1 g=1]
        return SpanRoles(SPEC_PHASE_MIXED, None)
    return SpanRoles(None, None)


def _vllm_span_roles(name: str) -> Optional[SpanRoles]:
    # sample_128_context_0(...)_generation_32(...): split into phases by
    # SpecDecodeSpans. Consists of draft prefill, extend, and decode so its not used for step attribution.
    if VLLM_SAMPLE_PATTERN.match(name):
        return SpanRoles(None, CAPTURE_ROLE_DRAFTER)
    if not is_vllm_execute(name):
        return None
    # execute_*: a target step, verify when decode-only.
    batch_phase = parse_annotation(name).phase
    if batch_phase == PHASE_PREFILL_ONLY:
        return SpanRoles(SPEC_PHASE_PREFILL, None)
    if batch_phase == PHASE_PREFILLDECODE:
        return SpanRoles(SPEC_PHASE_MIXED, None)
    if batch_phase == PHASE_DECODE_ONLY:  # a decode step verifies the drafts
        return SpanRoles(SPEC_PHASE_VERIFY, None)
    return SpanRoles(None, None)


def _atom_span_roles(name: str) -> Optional[SpanRoles]:
    # Capture roles only; ATOM is out of scope for spec-decode phases.
    if ATOM_VERIFY_PATTERN.match(name):  # decode[bs=32 tok=128 d=32 spec=3]
        return SpanRoles(None, CAPTURE_ROLE_TARGET)
    if ATOM_PROPOSE_EXTEND_PATTERN.match(name):  # propose_eagle[0/3 tok=4 bs=1]
        return SpanRoles(None, CAPTURE_ROLE_DRAFTER_EXTEND)
    if ATOM_PROPOSE_DECODE_PATTERN.match(name):  # propose_eagle[1/3 tok=1 bs=1/1]
        return SpanRoles(None, CAPTURE_ROLE_DRAFTER)
    return None


def drop_shadowed_draft_steps(events: List[dict]) -> List[dict]:
    """*events* without decode-shaped ``step[DRAFT ...]`` labels when the trace
    has SGLang ``draft`` / ``draft_extend`` stage spans (EAGLE / MTP).

    Stage spans own the drafter work there, and a decode-shaped
    ``step[DRAFT ...]`` only wraps an eager forward inside one (for example the
    draft-extend fallback). DFlash / DSpark emit no stage spans, and their
    decode-shaped ``step[DRAFT ...]`` is the drafter span, so it is kept.
    """
    names: list[Any] = [e.get(_TraceKeys.Name, "") for e in events]
    has_stage_spans = any(p.match(n) for n in names for p in SGLANG_STAGE_SPAN_PATTERNS)
    if not has_stage_spans:
        return list(events)
    return [e for e, n in zip(events, names) if not SGLANG_DRAFT_STEP_PATTERN.match(n)]


class SpecDecodeSpans:
    """Spec-decode phase lookup for one trace, built once from its events.

    Spans are ``(start, end, phase)``; nested spans are flattened so that
    ``phase_at`` returns the innermost one.
    """

    def __init__(self, spans: List[Tuple[float, float, str]]):
        self._starts, self._ends, self._roles = _flatten_spec_spans(spans)

    @classmethod
    def from_events(cls, events: Iterable[dict]) -> "SpecDecodeSpans":
        """Phase spans of a trace from its annotation and Python-frame events.

        Events need ``t_end`` (``TraceKeys.TimeEnd``), which ``TraceToTree``
        sets when it builds the tree.
        """
        events = list(events)
        annotations = [
            e for e in events if e.get(_TraceKeys.Category) == ANNOTATION_CAT
        ]
        frames = [
            e for e in events if e.get(_TraceKeys.Category) == PYTHON_FUNCTION_CAT
        ]
        # EAGLE / MTP: draft / draft_extend own the drafter, so drop the
        # decode-shaped step[DRAFT] labels nested inside them.
        annotations = drop_shadowed_draft_steps(annotations)
        spans = _annotation_spans(annotations)
        spans = _promote_prefill_extends(spans)
        spans += _vllm_sample_spans(annotations, frames)
        return cls(spans)

    def phase_at(self, ts: float) -> str:
        """Phase of the innermost span containing *ts*, else ``unattributed``."""
        i = bisect.bisect_right(self._starts, ts) - 1
        if i >= 0 and ts < self._ends[i]:
            return self._roles[i]
        return SPEC_PHASE_UNATTRIBUTED


def _annotation_spans(annotations: List[dict]) -> List[Tuple[float, float, str]]:
    """``(start, end, phase)`` of every annotation whose name has a phase."""
    spans = []
    for event in annotations:
        phase = spec_span_roles(event.get(_TraceKeys.Name, "")).phase
        if phase is not None:
            spans.append(
                (event[_TraceKeys.TimeStamp], event[_TraceKeys.TimeEnd], phase)
            )
    return spans


def _vllm_sample_spans(
    annotations: List[dict], frames: List[dict]
) -> List[Tuple[float, float, str]]:
    """``(start, end, phase)`` spans of vLLM ``sample_*`` annotations.

    A ``sample_*`` holds the target's sampling, the first draft pass and the
    draft decode passes, so its name gives no single phase. It is split at the
    end of the speculator's ``on_prefill_end`` frame (recorded with with_stack):
    before it is draft extend when the preceding ``execute_*`` was decode-only,
    draft prefill when it had prompt tokens; after it is draft decode. Without
    the frame or a preceding ``execute_*``, the whole span is ``draft``.
    """
    executes = sorted(
        (e[_TraceKeys.TimeStamp], spec_span_roles(e[_TraceKeys.Name]).phase)
        for e in annotations
        if is_vllm_execute(e.get(_TraceKeys.Name, ""))
    )
    first_pass_ends = sorted(
        (f[_TraceKeys.TimeStamp], f[_TraceKeys.TimeEnd])
        for f in frames
        if VLLM_DRAFT_FIRST_PASS_END_PATTERN.search(f.get(_TraceKeys.Name, ""))
    )
    execute_starts = [start for start, _ in executes]
    hook_starts = [start for start, _ in first_pass_ends]

    def preceding_execute_role(ts):
        i = bisect.bisect_right(execute_starts, ts) - 1
        return executes[i][1] if i >= 0 else None

    def first_pass_end_within(start, end):
        j = bisect.bisect_left(hook_starts, start)
        if j < len(hook_starts) and hook_starts[j] <= end:
            return first_pass_ends[j][1]
        return None

    spans = []
    for sample in annotations:
        if not VLLM_SAMPLE_PATTERN.match(sample.get(_TraceKeys.Name, "")):
            continue
        start, end = sample[_TraceKeys.TimeStamp], sample[_TraceKeys.TimeEnd]
        execute_role = preceding_execute_role(start)
        split = first_pass_end_within(start, end)
        if execute_role is None or split is None:
            spans.append((start, end, SPEC_PHASE_DRAFT))
            continue
        first_pass = (
            SPEC_PHASE_DRAFT_EXTEND
            if execute_role == SPEC_PHASE_VERIFY
            else SPEC_PHASE_DRAFT_PREFILL
        )
        spans.append((start, split, first_pass))
        spans.append((split, end, SPEC_PHASE_DRAFT_DECODE))
    return spans


def _promote_prefill_extends(spans):
    """*spans* with each draft extend that contains a draft prefill relabelled.

    SGLang runs the drafter prefill inside a ``draft_extend`` stage span and
    labels it with an inner ``step[DRAFT ... toks=N]``; the whole stage, not
    just the label, is the prefill.
    """
    prefill_starts = sorted(
        start for start, _, phase in spans if phase == SPEC_PHASE_DRAFT_PREFILL
    )

    def contains_prefill(start, end):
        i = bisect.bisect_left(prefill_starts, start)
        return i < len(prefill_starts) and prefill_starts[i] < end

    return [
        (
            (start, end, SPEC_PHASE_DRAFT_PREFILL)
            if phase == SPEC_PHASE_DRAFT_EXTEND and contains_prefill(start, end)
            else (start, end, phase)
        )
        for start, end, phase in spans
    ]


def _flatten_spec_spans(spans):
    """Sorted, non-overlapping ``(starts, ends, phases)``; the innermost span wins."""
    spans = [s for s in spans if s[1] > s[0]]
    points = sorted({t for start, end, _ in spans for t in (start, end)})
    opening: Dict[float, list] = {}
    for span in spans:
        opening.setdefault(span[0], []).append(span)
    active: list = []
    starts, ends, phases = [], [], []
    for left, right in zip(points, points[1:]):
        active = [s for s in active if s[1] > left] + opening.get(left, [])
        if not active:
            continue
        phase = max(active, key=lambda s: (s[0], -s[1]))[2]
        if phases and phases[-1] == phase and ends[-1] == left:
            ends[-1] = right
        else:
            starts.append(left)
            ends.append(right)
            phases.append(phase)
    return starts, ends, phases


def find_spec_decode_annotations(annotations: List[dict]) -> List[dict]:
    """Spec-decode roots (verify + drafter stages), sorted by timestamp.

    Untiered, unlike ``find_known_annotations``: these roots coexist with
    detailed prefill roots, which would otherwise hide them. ``step[DRAFT]``
    labels are dropped when the trace has draft / draft_extend stage spans,
    which then own the drafter graph replays.
    """
    matches = drop_shadowed_draft_steps(
        [
            e
            for e in annotations
            if e.get(_TraceKeys.Category) == ANNOTATION_CAT
            and spec_span_roles(e.get(_TraceKeys.Name, "")).capture
        ]
    )
    matches.sort(key=lambda x: x.get(_TraceKeys.TimeStamp, 0))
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
        ann = parse_annotation(root[_TraceKeys.Name])
        return ann.context_requests + ann.generation_requests

    verify = sorted(
        (
            r
            for r in roots
            if spec_span_roles(r.get(_TraceKeys.Name, "")).capture
            == CAPTURE_ROLE_TARGET
        ),
        key=lambda r: r[_TraceKeys.TimeStamp],
    )
    starts = [r[_TraceKeys.TimeStamp] for r in verify]

    def gap(a, b):
        return max(
            0,
            b[_TraceKeys.TimeStamp] - a[_TraceKeys.TimeStamp] - a[_TraceKeys.Duration],
            a[_TraceKeys.TimeStamp] - b[_TraceKeys.TimeStamp] - b[_TraceKeys.Duration],
        )

    sizes: List[Optional[Tuple[int, ...]]] = []
    for root in roots:
        name = root.get(_TraceKeys.Name, "")
        if VLLM_SAMPLE_PATTERN.match(name):
            ann = IterationAnnotation(
                VLLM_EXECUTE_PREFIX + name[len(VLLM_SAMPLE_PREFIX) :]
            )
            decode_bs = ann.context_requests + ann.generation_requests
            prefill_bs = ann.batch_size
            candidates = {decode_bs, prefill_bs}
            sizes.append(tuple(sorted(candidates)) if candidates else None)
            continue
        role = spec_span_roles(name).capture
        if role == CAPTURE_ROLE_TARGET:
            sizes.append((requests(root),))
            continue
        i = bisect.bisect_left(starts, root[_TraceKeys.TimeStamp])
        nearby = verify[max(i - 1, 0) : i + 1]
        if role is None or not nearby:
            sizes.append(None)
            continue
        nearest = min(nearby, key=lambda v: gap(root, v))
        sizes.append((requests(nearest),))
    return sizes


# --- SGLang step labels -----------------------------------------------------
def find_step_annotations(events: List[dict]) -> List[dict]:
    """CPU ``step[...]`` annotations; GPU-side copies (``gpu_user_annotation``) are skipped."""
    return [
        e
        for e in events
        if e.get(_TraceKeys.Category) == ANNOTATION_CAT
        and SGLANG_STEP_PATTERN.match(e.get(_TraceKeys.Name, ""))
    ]


def innermost_extend_steps(events: List[dict]) -> List[dict]:
    """``step[EXTEND ...]`` spans that contain no other ``step[EXTEND ...]``."""
    steps = sorted(
        (
            e
            for e in find_step_annotations(events)
            if sglang_step_phase(e[_TraceKeys.Name]) == "EXTEND"
            and _TraceKeys.Duration in e
        ),
        key=lambda e: (e.get(_TraceKeys.TimeStamp, 0), -e.get(_TraceKeys.Duration, 0)),
    )
    inner = []
    for i, e in enumerate(steps):
        end = e[_TraceKeys.TimeStamp] + e[_TraceKeys.Duration]
        nxt = steps[i + 1] if i + 1 < len(steps) else None
        if (
            nxt is not None
            and nxt[_TraceKeys.TimeStamp] + nxt[_TraceKeys.Duration] <= end
        ):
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
    name = root.get(_TraceKeys.Name, "")
    if name.startswith("step["):
        return name
    start = root.get(_TraceKeys.TimeStamp, 0)
    end = start + root.get(_TraceKeys.Duration, 0)
    for e in step_events:
        if start <= e.get(_TraceKeys.TimeStamp, -1) <= end:
            return e[_TraceKeys.Name]
    return None


def parse_draft_prefill_tokens(step_label: Optional[str]) -> Optional[int]:
    """Prompt tokens of an SGLang ``step[DRAFT ... toks=N]`` label, else None."""
    step = sglang_step(step_label) if step_label else None
    if step is None or step[0] != "DRAFT":
        return None
    return step[1].get("toks")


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
    return classify_phase(detail) == PHASE_PREFILL_ONLY


def is_mixed(detail: dict) -> bool:
    """Both prefill and decode requests in the same step."""
    return classify_phase(detail) == PHASE_PREFILLDECODE


def is_decode_only(detail: dict) -> bool:
    return classify_phase(detail) == PHASE_DECODE_ONLY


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
    annotations = (parse_annotation(r.get(_TraceKeys.Name, "")) for r in roots)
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
