###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Recover the HLO op behind kernels that run inside a CUDA command buffer.

On CUDA, XLA can record a sequence of kernels into a command buffer and replay it
as one opaque op. The trace then records every kernel of the replay with
``hlo_op = command_buffer_<n>`` and no HLO metadata, so shapes and scopes are
lost. On the B300 trace used here these kernels are about 32% of the step's
kernel time.

The recovery uses only evidence that is in the trace and the scheduled HLO:

1. **Window.** Each replay sits between two ordinary kernels of the same stream
   whose HLO op is known. Both are scheduled in the same computation, so the
   replay's ops lie strictly between their schedule slots.
2. **Name.** Some kernels are named after their instruction (``fusion_7`` is
   ``fusion.7``). Those are exact.
3. **Kind.** Other kernels must be of a compatible kind (a GEMM kernel can only
   be a cuBLAS custom call, a collective only a collective). A fusion that wraps
   an attention custom call is attention, and its cuDNN helper kernels (traced as
   plain XLA kernels) are compatible with it. Kernel order within a replay is
   *not* used as a constraint: on the B300 trace, about 8% of replays run kernels
   out of schedule order, and an order constraint would discard the true
   instruction there.
4. **Outside.** An instruction whose kernel is recorded with its own ``hlo_op``
   elsewhere in the trace is not inside a command buffer.
5. **Repetition.** A command buffer replays the same kernel sequence every time,
   so the candidates of each kernel are intersected across all its replays.

A kernel is reported as ``exact`` (its name matches), ``inferred`` (exactly one
candidate remains), ``ambiguous`` (several remain, all listed), or
``unresolved``. Only exact and inferred results are used downstream.
"""

import bisect
import collections
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .jax_hlo_schedule import HloInstruction, HloSchedule

COMMAND_BUFFER_PREFIX = "command_buffer"
EXACT, INFERRED, AMBIGUOUS, UNRESOLVED = "exact", "inferred", "ambiguous", "unresolved"
USABLE_KINDS = (EXACT, INFERRED)

# The collectives we tell apart: the name an HLO op or an NCCL/RCCL kernel carries
# (lowercase, without separators) -> the HLO opcode of that collective.
COLLECTIVE_KEYS = {
    "allgather": "all-gather",
    "reducescatter": "reduce-scatter",
    "allreduce": "all-reduce",
    "alltoall": "all-to-all",
    "collectivepermute": "collective-permute",
    "collectivebroadcast": "collective-broadcast",
}
_COLLECTIVE_OPCODES = tuple(COLLECTIVE_KEYS.values())


@dataclass(frozen=True)
class KernelResolution:
    kind: str
    candidates: Tuple[str, ...] = ()

    @property
    def instruction(self) -> Optional[str]:
        """The HLO instruction, when the kernel's instruction is known."""
        if self.kind in USABLE_KINDS and len(self.candidates) == 1:
            return self.candidates[0]
        return None


UNRESOLVED_RESOLUTION = KernelResolution(UNRESOLVED)


def is_command_buffer_kernel(event: dict) -> bool:
    args = event.get("args") or {}
    return event.get("cat") == "kernel" and str(args.get("hlo_op", "")).startswith(
        COMMAND_BUFFER_PREFIX
    )


def kernel_kind(kernel_class: Optional[str]) -> str:
    """Coarse kind of a trace kernel category (see ``jax_op_executions``)."""
    if kernel_class == "GEMM":
        return "gemm"
    if kernel_class and (kernel_class.startswith("FA") or kernel_class == "TE"):
        return "attn"
    if kernel_class and kernel_class.startswith("Communication"):
        return "comm"
    return "xla"


def _target_kind(target: str) -> Optional[str]:
    if "te_fused_attn" in target:
        return "attn"
    if any(k in target for k in ("cublas", "matmul", "gemm")):
        return "gemm"
    return None


def instruction_kind(ins: HloInstruction) -> Optional[str]:
    """Kind of kernel an instruction launches, or None if it launches none we model."""
    if ins.opcode == "custom-call":
        return (
            None
            if ins.custom_call_target is None
            else _target_kind(ins.custom_call_target)
        )
    if ins.opcode == "fusion" and ins.body_target is not None:
        return _target_kind(ins.body_target)
    if ins.opcode.startswith(_COLLECTIVE_OPCODES):
        return None if ins.opcode.endswith("-done") else "comm"
    if not ins.launches_kernel or ins.opcode.endswith("-start"):
        return None
    return "xla"


def compatible(
    kernel_class: Optional[str], kernel_name: str, ins: HloInstruction
) -> bool:
    """Whether a trace kernel could be the kernel that instruction ``ins`` launches."""
    kind = instruction_kind(ins)
    if kind is None:
        return False
    got = kernel_kind(kernel_class)
    if kind == "comm":
        wanted = collective_named_by(kernel_name)
        return got == "comm" and (wanted is None or ins.opcode.startswith(wanted))
    if got == kind:
        return True
    # A fusion wrapping an attention kernel also launches helper kernels (cuDNN
    # reductions and casts) that the trace files as plain XLA kernels.
    return got == "xla" and ins.opcode == "fusion" and ins.body_target is not None


def collective_named_by(text: Optional[str]) -> Optional[str]:
    """The HLO collective opcode an op or kernel name says it is, if it says."""
    flat = re.sub(r"[-_.\s]", "", (text or "").lower())
    for key, opcode in COLLECTIVE_KEYS.items():
        if key in flat:
            return opcode
    return None


def _anchor_index(
    events, schedule: HloSchedule, pid, module
) -> Dict[object, Tuple[list, list]]:
    """Per thread: sorted start times and (instruction name) of ordinary kernels."""
    per_tid = collections.defaultdict(list)
    for event in events:
        args = event.get("args") or {}
        if event.get("cat") != "kernel" or event.get("pid") != pid:
            continue
        if args.get("hlo_module") != module or is_command_buffer_kernel(event):
            continue
        name = args.get("hlo_op")
        if name in schedule.instructions:
            per_tid[event.get("tid")].append((event["ts"], name))
    index = {}
    for tid, pairs in per_tid.items():
        pairs.sort()
        index[tid] = ([ts for ts, _ in pairs], [name for _, name in pairs])
    return index


def _bracket(index, tid, start: float, end: float, schedule: HloSchedule):
    """The window ``(computation, lo, hi)`` between the anchors around a replay."""
    if tid not in index:
        return None
    times, names = index[tid]
    i = bisect.bisect_right(times, start) - 1
    j = bisect.bisect_left(times, end)
    if i < 0 or j >= len(times):
        return None
    before, after = schedule.instructions[names[i]], schedule.instructions[names[j]]
    if before.computation != after.computation or before.slot >= after.slot:
        return None
    if not schedule.scheduled_computation(before.computation):
        return None
    return before.computation, before.slot, after.slot


def _candidates_in_window(schedule: HloSchedule, window) -> List[HloInstruction]:
    comp, lo, hi = window
    return schedule.slots_between(comp, lo, hi)


def _exact_matches(kernel_name: str, schedule: HloSchedule, window_names: Set[str]):
    return [n for n in schedule.lookup_kernel_name(kernel_name) if n in window_names]


def _outside_instructions(events, schedule: HloSchedule, pid, module) -> Set[str]:
    """Instructions whose kernels appear outside any command buffer.

    An instruction launches its kernels in one way, so if its kernel is recorded
    with its own ``hlo_op`` it cannot also be one of the command buffer's kernels.
    """
    return {
        e["args"]["hlo_op"]
        for e in events
        if e.get("cat") == "kernel"
        and e.get("pid") == pid
        and (e.get("args") or {}).get("hlo_module") == module
        and not is_command_buffer_kernel(e)
        and e["args"].get("hlo_op") in schedule.instructions
    }


def replay_candidates(
    kernels: Sequence[dict],
    schedule: HloSchedule,
    window,
    use_names: bool = True,
    outside: Set[str] = frozenset(),
) -> Tuple[List[Set[str]], List[Optional[str]]]:
    """Candidate instructions for each kernel of one replay (kernels in launch order).

    Returns ``(candidates, exact)``. ``exact[j]`` is the instruction named after
    kernel ``j`` when ``use_names`` is set and the name identifies one of the window's
    instructions, else None. Instructions in ``outside`` are never candidates.
    """
    slots = [
        ins
        for ins in _candidates_in_window(schedule, window)
        if ins.name not in outside
    ]
    window_names = {ins.name for ins in slots}
    exact = []
    for event in kernels:
        matches = (
            _exact_matches(event["name"], schedule, window_names) if use_names else []
        )
        exact.append(matches[0] if len(matches) == 1 else None)
    taken = {name for name in exact if name is not None}
    sets = []
    for event, name in zip(kernels, exact):
        if name is not None:
            sets.append({name})
            continue
        klass = event.get("gpu_kernel_op_cat") or ""
        sets.append(
            {
                ins.name
                for ins in slots
                if ins.name not in taken and compatible(klass, event["name"], ins)
            }
        )
    return sets, exact


def _sorted_replays(events: Sequence[dict]):
    """Replays of each command buffer, each as its kernels sorted by start time."""
    replays = collections.defaultdict(list)
    for event in events:
        if is_command_buffer_kernel(event):
            key = (event["args"]["hlo_op"], event["args"].get("scope_range_id"))
            replays[key].append(event)
    for key in replays:
        replays[key].sort(key=lambda e: e["ts"])
    return replays


def resolve_command_buffers(
    events: Sequence[dict],
    schedule: HloSchedule,
    pid,
    module: str,
    use_names: bool = True,
) -> Dict[int, KernelResolution]:
    """Resolution of every command-buffer kernel of ``module`` on device ``pid``."""
    index = _anchor_index(events, schedule, pid, module)
    own = [
        e
        for e in events
        if is_command_buffer_kernel(e)
        and e.get("pid") == pid
        and e["args"].get("hlo_module") == module
    ]
    groups = collections.defaultdict(list)  # (cb id, kernel names) -> replays
    for (cb_id, _scope), kernels in _sorted_replays(own).items():
        names = tuple(e["name"] for e in kernels)
        bracket = _bracket(
            index,
            kernels[0].get("tid"),
            kernels[0]["ts"],
            kernels[-1]["ts"] + kernels[-1]["dur"],
            schedule,
        )
        if bracket is None:
            continue
        groups[(cb_id, names)].append((kernels, bracket))

    outside = _outside_instructions(events, schedule, pid, module)
    results: Dict[int, KernelResolution] = {}
    for replays in groups.values():
        _resolve_group(replays, schedule, use_names, outside, results)
    for event in own:
        results.setdefault(event["UID"], UNRESOLVED_RESOLUTION)
    return results


def _resolve_group(
    replays, schedule: HloSchedule, use_names: bool, outside: Set[str], results
):
    """Intersect the candidates of one command buffer across its replays."""
    (first, first_window), *others = replays
    sets, exact_per_index = replay_candidates(
        first, schedule, first_window, use_names, outside
    )
    per_index: List[Set[str]] = [set(s) for s in sets]
    for kernels, window in others:
        sets, _ = replay_candidates(kernels, schedule, window, use_names, outside)
        per_index = [a & b for a, b in zip(per_index, sets)]
    for j, cands in enumerate(per_index):
        for kernels, _ in replays:
            event = kernels[j]
            if exact_per_index[j] is not None:
                results[event["UID"]] = KernelResolution(EXACT, (exact_per_index[j],))
                continue
            ordered = tuple(sorted(cands, key=lambda n: schedule.slot_of(n) or ("", 0)))
            if len(ordered) == 1:
                results[event["UID"]] = KernelResolution(INFERRED, ordered)
            elif ordered:
                results[event["UID"]] = KernelResolution(AMBIGUOUS, ordered)
            else:
                results[event["UID"]] = UNRESOLVED_RESOLUTION
