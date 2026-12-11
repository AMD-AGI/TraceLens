###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""One JAX trace as an ordered list of HLO op executions.

``JaxTraceDiff`` compares two traces op by op. An *op execution* is one run of
one HLO op on the chosen device: all the kernels it launched (a TE attention
call, for instance, launches helper kernels next to the main one) are folded
into one record that is timed over the union of their spans.
"""

import collections
import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..TreePerf.tree_perf import JaxTreePerfAnalyzer
from ..util import TraceEventUtils
from .jax_collectives import resolve_collectives, trace_scope
from .jax_command_buffers import AMBIGUOUS, resolve_command_buffers
from .jax_hlo_schedule import read_hlo_schedule
from .jax_hlo_scopes import find_hlo_proto, read_hlo_op_scopes

logger = logging.getLogger(__name__)

UNCATEGORIZED_PREFIX = "Uncategorized"
XLA_CLASS = "XLA"
GENERIC_COLLECTIVE = "collective"
_LAYOUT = re.compile(r"\{[^{}]*\}")
_COLLECTIVES = {
    "allgather": "all-gather",
    "reducescatter": "reduce-scatter",
    "allreduce": "all-reduce",
    "alltoall": "all-to-all",
    "collectivepermute": "collective-permute",
    "broadcast": "broadcast",
}


def op_class_of(kernel_category: Optional[str]) -> str:
    """Coarse, vendor-independent class of a kernel category."""
    if not kernel_category or kernel_category.startswith(UNCATEGORIZED_PREFIX):
        return XLA_CLASS
    return kernel_category


def collective_type(hlo_op: Optional[str], kernel_name: str) -> str:
    """Collective flavour from the HLO op name, else from the kernel name."""
    for text in (hlo_op or "", kernel_name):
        flat = re.sub(r"[-_.\s]", "", text.lower())
        for key, canonical in _COLLECTIVES.items():
            if key in flat:
                return canonical
    return GENERIC_COLLECTIVE


_ARRAY_SHAPE = re.compile(r"[a-z]+\d*\[[\d,]*\]")
_SCRATCH_DTYPES = ("s8[", "u8[")


def _strip_layout(shape) -> str:
    return _LAYOUT.sub("", str(shape))


def _output_shapes(output) -> Tuple[str, ...]:
    """Array shapes of an op output, without backend scratch buffers.

    GEMM custom calls return ``(result, workspace)`` and the workspace size is a
    backend tuning choice (32 MiB on one vendor, 64 MiB on another), so it must
    not make the same GEMM look different.
    """
    shapes = _ARRAY_SHAPE.findall(_strip_layout(output))
    data = tuple(s for s in shapes if not s.startswith(_SCRATCH_DTYPES))
    return data or tuple(shapes)


def shapes_of(metadata: Optional[dict]) -> Optional[Tuple[tuple, Tuple[str, ...]]]:
    """Layout-free ``(output shapes, operand shapes)`` of an HLO op, if known."""
    if not metadata or metadata.get("output") is None:
        return None
    operands = metadata.get("operands") or []
    return (
        _output_shapes(metadata["output"]),
        tuple(_strip_layout(operand) for operand in operands),
    )


@dataclass
class JaxOpExecution:
    index: int
    op_class: str
    time_us: float
    start_us: float
    hlo_op: Optional[str] = None
    scope: Optional[str] = None
    shapes: Optional[Tuple[tuple, Tuple[str, ...]]] = None
    collective: Optional[str] = None
    kernel_names: List[str] = field(default_factory=list)
    # How the HLO op was found: None (the trace's own metadata), "exact" or "inferred"
    # (see jax_command_buffers and jax_collectives), "shape" when only the shape of
    # the op is known, or "scope" when only its JAX scope is known.
    resolution: Optional[str] = None

    @property
    def attributed(self) -> bool:
        """True when the HLO op (and so its shapes) is known for this execution."""
        return self.shapes is not None

    @property
    def is_anchor(self) -> bool:
        """Anchors (GEMM, attention, collectives, ...) are matched one to one."""
        return self.op_class != XLA_CLASS

    @property
    def signature(self) -> Optional[tuple]:
        if self.shapes is None:
            return None
        return (self.shapes, self.collective)


@dataclass
class TraceSelection:
    """Which part of a trace was compared, and how much of it is understood."""

    module: str
    device: int
    step: int
    n_steps: int
    program_id: Optional[str]
    scopes_available: bool
    kernel_time_us: float = 0.0
    attributed_time_us: float = 0.0
    scoped_time_us: float = 0.0
    # Time of executions whose op was recovered from a command buffer.
    resolved_time_us: float = 0.0


def _kernels(tree) -> list:
    return [
        e
        for e in tree.events
        if e.get("cat") == "kernel" and (e.get("args") or {}).get("hlo_module")
    ]


def available_modules(tree) -> Dict[str, float]:
    """Total kernel time (µs) per HLO module in the trace."""
    totals = collections.Counter()
    for event in _kernels(tree):
        totals[event["args"]["hlo_module"]] += event["dur"]
    return dict(totals)


def pick_module(tree, module: Optional[str]) -> str:
    totals = available_modules(tree)
    if module is None:
        if not totals:
            raise ValueError("The trace has no kernels with an HLO module.")
        return max(totals, key=totals.get)
    if module not in totals:
        raise ValueError(
            f"Module '{module}' not found in the trace. Available: {sorted(totals)}"
        )
    return module


def pick_device(tree, module: str, device: Optional[int]) -> int:
    pids = sorted(
        {e["pid"] for e in _kernels(tree) if e["args"]["hlo_module"] == module}
    )
    if not pids:
        raise ValueError(f"No kernels of module '{module}' in the trace.")
    if device is None:
        return pids[0]
    if device not in pids:
        raise ValueError(f"Device {device} not found for '{module}'. Available: {pids}")
    return device


def step_windows(tree, pid: int, module: str) -> List[Tuple[float, float]]:
    """``(start, end)`` of each execution of ``module`` on device ``pid``."""
    xla_modules = TraceEventUtils.JaxSpecialThreads.XlaModules
    windows = []
    for event in tree.events:
        if event.get("pid") != pid or not event.get("name", "").startswith(
            module + "("
        ):
            continue
        thread_name = (event.get("thread") or {}).get("thread_name")
        if TraceEventUtils.matches_jax_derived_thread(thread_name, xla_modules):
            windows.append((event["ts"], event["ts"] + event["dur"]))
    return sorted(windows)


def pick_step(windows: list, step: Optional[int]) -> int:
    """Requested step, else the execution with the median duration."""
    if not windows:
        return 0
    if step is not None:
        if not 0 <= step < len(windows):
            raise ValueError(f"Step {step} out of range; the trace has {len(windows)}.")
        return step
    by_duration = sorted(
        range(len(windows)), key=lambda i: windows[i][1] - windows[i][0]
    )
    return by_duration[len(by_duration) // 2]


def _in_window(event: dict, window: Optional[Tuple[float, float]]) -> bool:
    if window is None:
        return True
    return window[0] <= event["ts"] < window[1]


def _execution_key(event: dict):
    """Kernels of one attributed HLO op run share (hlo_op, scope_range_id).

    Kernels without HLO metadata (for example inside a CUDA command buffer, where
    one opaque op launches many unrelated kernels) stay separate.
    """
    args = event.get("args") or {}
    if event.get("metadata") and args.get("hlo_op") and "scope_range_id" in args:
        return (args["hlo_op"], args["scope_range_id"])
    return ("kernel", event.get("UID", id(event)))


def _build_execution(
    index: int, kernels: list, scopes: Dict[str, str]
) -> JaxOpExecution:
    main = max(kernels, key=lambda e: e["dur"])
    op_class = op_class_of(main.get("gpu_kernel_op_cat"))
    hlo_op = (main.get("args") or {}).get("hlo_op") if main.get("metadata") else None
    shapes = shapes_of(main.get("metadata"))
    collective = None
    if op_class.startswith("Communication"):
        collective = collective_type(hlo_op, main["name"])
    return JaxOpExecution(
        index=index,
        op_class=op_class,
        time_us=JaxTreePerfAnalyzer._busy_time_us(kernels),
        start_us=min(e["ts"] for e in kernels),
        hlo_op=hlo_op,
        scope=main.get("resolved_scope") or (scopes.get(hlo_op) if hlo_op else None),
        shapes=shapes,
        collective=collective,
        kernel_names=[e["name"] for e in sorted(kernels, key=lambda e: e["ts"])],
        resolution=main.get("resolution"),
    )


def _load_scopes(analyzer, module: str, kernels: list):
    """``(program_id, scopes, schedule)``; scopes and schedule need the HLO proto."""
    program_ids = collections.Counter(
        (e.get("args") or {}).get("program_id") for e in kernels
    )
    program_id = next((p for p, _ in program_ids.most_common() if p is not None), None)
    pb_file = getattr(analyzer, "pb_file_name", None)
    proto = find_hlo_proto(pb_file, module, program_id) if pb_file else None
    if proto is None:
        logger.warning(
            "No HLO proto found for '%s'; matching by signature only.", module
        )
        return program_id, {}, None
    return (
        (None if program_id is None else str(program_id)),
        read_hlo_op_scopes(proto),
        read_hlo_schedule(proto),
    )


SHAPE_ONLY = "shape"
SCOPE_ONLY = "scope"


def _resolved_op(res, event: dict, schedule, ops: dict):
    """``(hlo_op, kind, scope, metadata)`` a resolution gives a kernel, or None.

    An instruction pinned by the resolution gives its op, metadata and scope. For an
    ambiguous collective the candidates are not told apart, but the scope the trace
    records is still right: if they share one shape, that shape is kept too (with the
    trace's tag, which identifies the op); otherwise only the scope is.
    """
    name = res.instruction
    if name is not None:
        if ("%" + name) not in ops:
            return None
        ins = schedule.instructions[name]
        scope = ins.scope or ins.body_scope or trace_scope(event)
        return name, res.kind, scope, ops["%" + name]
    if res.kind != AMBIGUOUS or not res.candidates:
        return None
    metas = [ops.get("%" + c) for c in res.candidates]
    if (
        all(m is not None for m in metas)
        and len({str(shapes_of(m)) for m in metas}) == 1
    ):
        return None, SHAPE_ONLY, trace_scope(event), metas[0]
    return None, SCOPE_ONLY, trace_scope(event), None


def _resolve_kernels(tree, schedule, pid: int, module: str) -> Dict[int, tuple]:
    """``UID -> (hlo_op or None, kind, scope, metadata)`` for recovered kernels.

    Command-buffer kernels and unattributed collectives, over every step of the
    module on the device: replays and collective launches in one step identify those
    of the other steps.
    """
    if schedule is None:
        return {}
    ops = (getattr(tree, "hlo_ops", None) or {}).get(module, {})
    events = [
        e
        for e in _kernels(tree)
        if e["pid"] == pid and e["args"]["hlo_module"] == module
    ]
    by_uid = {e.get("UID"): e for e in events}
    resolutions = dict(resolve_command_buffers(events, schedule, pid, module))
    resolutions.update(resolve_collectives(events, schedule, pid, module))
    resolved = {}
    for uid, res in resolutions.items():
        hit = _resolved_op(res, by_uid[uid], schedule, ops)
        if hit is not None:
            resolved[uid] = hit
    return resolved


def _with_resolution(event: dict, resolved: Dict[int, tuple]) -> dict:
    """The event, with the recovered HLO op (when there is one) and metadata."""
    hit = resolved.get(event.get("UID"))
    if hit is None:
        return event
    name, kind, scope, metadata = hit
    args = dict(event["args"], hlo_op=name) if name is not None else event["args"]
    return dict(
        event,
        args=args,
        metadata=metadata,
        resolution=kind,
        resolved_scope=scope,
    )


def collect_op_executions(
    analyzer,
    module: Optional[str] = None,
    device: Optional[int] = None,
    step: Optional[int] = None,
) -> Tuple[List[JaxOpExecution], TraceSelection]:
    """Op executions of one module execution on one device, in start order."""
    tree = analyzer.tree
    module = pick_module(tree, module)
    pid = pick_device(tree, module, device)
    windows = step_windows(tree, pid, module)
    step_idx = pick_step(windows, step)
    window = windows[step_idx] if windows else None
    kernels = [
        e
        for e in _kernels(tree)
        if e["pid"] == pid
        and e["args"]["hlo_module"] == module
        and _in_window(e, window)
    ]
    program_id, scopes, schedule = _load_scopes(analyzer, module, kernels)
    resolved = _resolve_kernels(tree, schedule, pid, module)
    if resolved:
        kernels = [_with_resolution(e, resolved) for e in kernels]

    groups = collections.defaultdict(list)
    for event in kernels:
        groups[_execution_key(event)].append(event)
    executions = [
        _build_execution(0, group, scopes)
        for group in sorted(groups.values(), key=lambda g: min(e["ts"] for e in g))
    ]
    for index, execution in enumerate(executions):
        execution.index = index
    selection = TraceSelection(
        module=module,
        device=pid,
        step=step_idx,
        n_steps=len(windows),
        program_id=program_id,
        scopes_available=bool(scopes),
        kernel_time_us=sum(x.time_us for x in executions),
        attributed_time_us=sum(x.time_us for x in executions if x.attributed),
        scoped_time_us=sum(x.time_us for x in executions if x.scope),
        resolved_time_us=sum(x.time_us for x in executions if x.resolution),
    )
    return executions, selection
