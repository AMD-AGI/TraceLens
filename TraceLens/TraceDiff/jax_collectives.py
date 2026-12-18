###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Recover the HLO op behind collective kernels that the trace does not attribute.

A collective runs on a communication stream and the trace records it under a
runtime tag such as ``all-gather.19.1``. That tag is not an HLO instruction name,
so the kernel has no shapes. Four pieces of evidence in the trace and the
scheduled HLO narrow down which collective start launched it:

1. **Scope.** The kernel's ``args.name`` is the JAX scope of the op that launched
   it. A collective start carries the same scope in the schedule.
2. **Kind.** The NCCL kernel name says which collective it is.
3. **Upper bound.** Collectives can start late (waiting for their peers), but never
   after the main stream has moved past their start: the main-stream kernel that
   begins after a collective ends is at or after the collective's start slot in
   its computation.
4. **Done.** The main stream waits at the ``-done`` of a collective, so every
   main-stream kernel after that point starts once the collective has finished.

Every tag must launch one collective per execution of its computation, so a tag's
starts form an injective assignment with the other tags of that computation. A tag
is reported with the starts it can take in some such assignment; one start means
``inferred``, several mean ``ambiguous``.

Checks 3 and 4 were checked on the B300 trace: no occurrence violated them for the
assignment they were derived from. Bracketing by the main stream on both sides is
*not* used, because a collective can start late, which breaks the lower bound.
"""

import bisect
import collections
from typing import Dict, List, Optional, Sequence

from .jax_command_buffers import (
    AMBIGUOUS,
    INFERRED,
    UNRESOLVED_RESOLUTION,
    KernelResolution,
    compatible,
    instruction_kind,
    is_command_buffer_kernel,
)
from .jax_hlo_schedule import HloInstruction, HloSchedule

COMMUNICATION_CLASS_PREFIX = "Communication"
# Assignments enumerated per computation before giving up on joint reasoning.
MAX_ASSIGNMENTS = 10000


def _is_unattributed_collective(
    event: dict, schedule: HloSchedule, pid, module
) -> bool:
    args = event.get("args") or {}
    return (
        event.get("cat") == "kernel"
        and event.get("pid") == pid
        and args.get("hlo_module") == module
        and str(event.get("gpu_kernel_op_cat") or "").startswith(
            COMMUNICATION_CLASS_PREFIX
        )
        and not is_command_buffer_kernel(event)
        and args.get("hlo_op") not in schedule.instructions
    )


def trace_scope(event: dict) -> Optional[str]:
    """The JAX scope the trace records for a kernel (``args.name``)."""
    return (event.get("args") or {}).get("name") or None


def scope_matches(trace: Optional[str], instruction_scope: Optional[str]) -> bool:
    """Whether a trace scope and an HLO op_name denote the same scope.

    The trace abbreviates long scopes, either with ``...`` or by stopping at a path
    segment, so a trace scope also matches when it is a whole-segment prefix of the
    op's scope. HLO escapes quotes in op names; the trace does not.
    """
    if not trace or not instruction_scope:
        return False
    wanted = instruction_scope.replace("\\'", "'")
    if "..." in trace:
        return wanted.startswith(trace.split("...")[0])
    return wanted == trace or wanted.startswith(trace + "/")


def _starts_of(schedule: HloSchedule) -> Dict[str, List[HloInstruction]]:
    """Collective starts of each scheduled computation, in schedule order."""
    starts = collections.defaultdict(list)
    for comp, names in schedule.order.items():
        if not schedule.scheduled_computation(comp):
            continue
        for name in names:
            ins = schedule.instructions[name]
            if instruction_kind(ins) == "comm":
                starts[comp].append(ins)
    return starts


class _Timeline:
    """Ordinary main-stream kernels of the module, by start time."""

    def __init__(self, events: Sequence[dict], schedule: HloSchedule, pid, module):
        pairs = []
        for event in events:
            args = event.get("args") or {}
            if (
                event.get("cat") == "kernel"
                and event.get("pid") == pid
                and args.get("hlo_module") == module
                and not is_command_buffer_kernel(event)
                and args.get("hlo_op") in schedule.instructions
            ):
                pairs.append((event["ts"], schedule.instructions[args["hlo_op"]]))
        pairs.sort(key=lambda p: p[0])
        self.times = [t for t, _ in pairs]
        self.instructions = [ins for _, ins in pairs]
        self.by_comp = collections.defaultdict(lambda: ([], []))
        for t, ins in pairs:
            self.by_comp[ins.computation][0].append(t)
            self.by_comp[ins.computation][1].append(ins.slot)

    def first_after(self, ts: float) -> Optional[HloInstruction]:
        i = bisect.bisect_left(self.times, ts)
        return self.instructions[i] if i < len(self.times) else None

    def first_after_slot(self, comp: str, ts: float, slot: int) -> Optional[float]:
        """Start time of the first kernel of ``comp`` after ``ts`` with a later slot."""
        times, slots = self.by_comp.get(comp, ([], []))
        for i in range(bisect.bisect_left(times, ts), len(times)):
            if slots[i] > slot:
                return times[i]
        return None


def _done_of(start: HloInstruction, schedule: HloSchedule) -> Optional[HloInstruction]:
    return schedule.instructions.get(start.name.replace("-start", "-done", 1))


def _admissible_for_event(event, start, timeline, schedule) -> bool:
    """Whether ``start`` can have launched this one occurrence of a collective."""
    end = event["ts"] + event["dur"]
    nxt = timeline.first_after(end)
    if nxt is not None and nxt.computation == start.computation:
        if not start.slot < nxt.slot:
            return False
    done = _done_of(start, schedule)
    if done is not None:
        resumed = timeline.first_after_slot(start.computation, event["ts"], done.slot)
        if resumed is not None and resumed < end:
            return False
    return True


class _Tag:
    """All occurrences of one unattributed collective tag."""

    def __init__(self, events: List[dict]):
        self.events = sorted(events, key=lambda e: e["ts"])
        self.name = self.events[0]["name"]
        self.klass = self.events[0].get("gpu_kernel_op_cat")
        self.scope = collections.Counter(
            trace_scope(e) for e in self.events
        ).most_common(1)[0][0]
        self.count = len(self.events)
        self.tag = self.events[0]["args"]["hlo_op"]

    def kind_and_scope_admit(self, ins: HloInstruction) -> bool:
        return compatible(self.klass, self.name, ins) and scope_matches(
            self.scope, ins.scope
        )

    def candidates(self, starts, timeline, schedule) -> List[HloInstruction]:
        return [
            s
            for s in starts
            if self.kind_and_scope_admit(s)
            and all(
                _admissible_for_event(e, s, timeline, schedule) for e in self.events
            )
        ]


def _group_by_computation(tags, starts_by_comp, entry: Optional[str]):
    """The tags of each computation.

    A tag whose admissible starts lie in one computation belongs to it. Otherwise
    its occurrence count decides: a computation that runs ``n`` times (a loop body,
    or the entry computation with ``n = 1``) takes the tags seen ``n`` times.
    """
    admissible = {
        id(tag): {
            comp
            for comp, starts in starts_by_comp.items()
            for ins in starts
            if tag.kind_and_scope_admit(ins)
        }
        for tag in tags
    }
    groups = collections.defaultdict(list)
    pending = []
    for tag in tags:
        if len(admissible[id(tag)]) == 1:
            groups[next(iter(admissible[id(tag)]))].append(tag)
        else:
            pending.append(tag)
    trips = {
        comp: collections.Counter(t.count for t in members).most_common(1)[0][0]
        for comp, members in groups.items()
    }
    if entry is not None:
        trips[entry] = 1
    for tag in pending:
        fits = [c for c in admissible[id(tag)] if trips.get(c) == tag.count]
        if len(fits) == 1:
            groups[fits[0]].append(tag)
    return groups


def _assignments(
    candidates: Dict[str, List[HloInstruction]],
) -> Optional[List[Dict[str, str]]]:
    """Every assignment of distinct starts to tags, or None if there are too many."""
    tags = sorted(candidates, key=lambda t: len(candidates[t]))
    solutions: List[Dict[str, str]] = []
    current: Dict[str, str] = {}
    used = set()

    def extend(i: int) -> bool:
        if i == len(tags):
            solutions.append(dict(current))
            return len(solutions) <= MAX_ASSIGNMENTS
        for ins in candidates[tags[i]]:
            if ins.name in used:
                continue
            used.add(ins.name)
            current[tags[i]] = ins.name
            ok = extend(i + 1)
            used.discard(ins.name)
            del current[tags[i]]
            if not ok:
                return False
        return True

    return solutions if extend(0) else None


def _resolve_group(group, starts, timeline, schedule, results) -> None:
    candidates = {tag.tag: tag.candidates(starts, timeline, schedule) for tag in group}
    if any(not cands for cands in candidates.values()):
        return  # some tag fits no start: leave the whole group unattributed
    solutions = _assignments(candidates)
    by_tag = {tag.tag: tag for tag in group}
    for tag_name, cands in candidates.items():
        if solutions is None:
            names = [ins.name for ins in cands]
        else:
            names = sorted({sol[tag_name] for sol in solutions})
        if not names:
            continue
        kind = INFERRED if len(names) == 1 else AMBIGUOUS
        for event in by_tag[tag_name].events:
            results[event["UID"]] = KernelResolution(kind, tuple(names))


def resolve_collectives(
    events: Sequence[dict], schedule: HloSchedule, pid, module: str
) -> Dict[int, KernelResolution]:
    """Resolution of every unattributed collective kernel of ``module`` on ``pid``."""
    own = [e for e in events if _is_unattributed_collective(e, schedule, pid, module)]
    by_tag = collections.defaultdict(list)
    for event in own:
        by_tag[event["args"]["hlo_op"]].append(event)
    tags = [_Tag(events) for events in by_tag.values()]

    timeline = _Timeline(events, schedule, pid, module)
    starts_by_comp = _starts_of(schedule)
    results: Dict[int, KernelResolution] = {}
    groups = _group_by_computation(tags, starts_by_comp, schedule.entry)
    for comp, group in groups.items():
        _resolve_group(group, starts_by_comp[comp], timeline, schedule, results)
    for event in own:
        results.setdefault(event["UID"], UNRESOLVED_RESOLUTION)
    return results
