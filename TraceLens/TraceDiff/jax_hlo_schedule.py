###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The scheduled HLO of a JAX program: which instructions exist, in what order.

The compiler emits the instructions of each computation in execution order, so
the position of an instruction in its computation is its schedule slot. Trace
events from the same program can be placed in that order, which is what lets
kernels that carry no HLO metadata (inside command buffers) be matched to the
instruction they came from.

Parsing needs ``jaxlib`` (the ``[jax]`` extra). Without it, :func:`read_hlo_schedule`
returns None and callers keep the trace's own metadata only.
"""

import functools
import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .jax_hlo_scopes import _hlo_text_with_metadata, hlo_module_bytes

logger = logging.getLogger(__name__)

_COMPUTATION = re.compile(r"(?:ENTRY\s+)?%?(?P<name>[\w.\-]+)\s*\(")
_INSTRUCTION = re.compile(
    r"\s*(?:ROOT\s+)?%(?P<name>\S+)\s+=\s+(?P<shape>.*?)\s(?P<opcode>[a-z][a-z\-]*)\((?P<rest>.*)$"
)
_OP_NAME = re.compile(r'op_name="(?P<scope>[^"]*)"')
_TARGET = re.compile(r'custom_call_target="(?P<target>[^"]+)"')
_CALLS = re.compile(r"calls=%?(?P<callee>[\w.\-]+)")

# Ops that never launch a kernel of their own: they only pass values around.
TRIVIAL_OPCODES = frozenset(
    {
        "parameter",
        "constant",
        "bitcast",
        "get-tuple-element",
        "tuple",
        "after-all",
        "partition-id",
        "replica-id",
        "opt-barrier",
        "while",
        "conditional",
        "call",
        "add-dependency",
    }
)
# Async halves; the start op owns the kernel.
ASYNC_DONE_SUFFIX = "-done"


@dataclass(frozen=True)
class HloInstruction:
    name: str
    opcode: str
    computation: str
    slot: int
    shape: str
    custom_call_target: Optional[str] = None
    scope: Optional[str] = None
    # For a fusion that wraps a kernel-launching custom call (e.g. cuDNN attention
    # inside a TE fusion), the target of that custom call; the fusion's kernel is it.
    body_target: Optional[str] = None
    # The scope of that custom call. A fusion carries no scope of its own in HLO.
    body_scope: Optional[str] = None

    @property
    def launches_kernel(self) -> bool:
        """Whether this instruction is a candidate for a kernel in a trace."""
        if self.opcode in TRIVIAL_OPCODES or self.opcode.endswith(ASYNC_DONE_SUFFIX):
            return False
        if self.opcode == "custom-call":
            return self.custom_call_target is not None and _is_kernel_target(
                self.custom_call_target
            )
        return True


_KERNEL_CALL_TARGETS = ("cublas", "matmul", "gemm", "te_fused_attn")


@dataclass
class HloSchedule:
    """Instructions of one program, indexed by name and by computation order."""

    instructions: Dict[str, HloInstruction] = field(default_factory=dict)
    # computation name -> instruction names in schedule order
    order: Dict[str, List[str]] = field(default_factory=dict)
    # computations that are bodies of fusions (their ops run inside one kernel)
    fusion_bodies: set = field(default_factory=set)
    # the entry computation, which runs once per execution of the program
    entry: Optional[str] = None

    def __post_init__(self):
        self._by_kernel_name: Dict[str, List[str]] = {}
        for name in self.instructions:
            self._by_kernel_name.setdefault(kernel_name_of(name), []).append(name)

    def lookup_kernel_name(self, kernel_name: str) -> List[str]:
        """Instructions whose XLA kernel name equals ``kernel_name``."""
        return self._by_kernel_name.get(kernel_name, [])

    def slots_between(self, computation: str, lo: int, hi: int) -> List[HloInstruction]:
        """Kernel-launching instructions strictly between slots ``lo`` and ``hi``."""
        names = self.order.get(computation, [])
        picked = (self.instructions[n] for n in names[lo + 1 : hi])
        return [ins for ins in picked if ins.launches_kernel]

    def slot_of(self, name: str) -> Optional[Tuple[str, int]]:
        ins = self.instructions.get(name)
        return None if ins is None else (ins.computation, ins.slot)

    def scheduled_computation(self, name: str) -> bool:
        return name in self.order and name not in self.fusion_bodies


def kernel_name_of(instruction_name: str) -> str:
    """How XLA names the kernel of an instruction: ``fusion.7`` -> ``fusion_7``."""
    return re.sub(r"[.\-]", "_", instruction_name)


def parse_schedule(hlo_text: str) -> HloSchedule:
    """Parse the text of a scheduled HLO module printed with metadata."""
    schedule = HloSchedule()
    computation = None
    pending = []  # one tuple per instruction, see _instruction_fields
    for line in hlo_text.splitlines():
        if line and not line.startswith(" ") and line.rstrip().endswith("{"):
            header = _COMPUTATION.match(line)
            computation = header.group("name") if header else None
            if computation is not None:
                schedule.order.setdefault(computation, [])
                if line.startswith("ENTRY"):
                    schedule.entry = computation
            continue
        if computation is None:
            continue
        match = _INSTRUCTION.match(line)
        if match is None:
            continue
        slots = schedule.order[computation]
        name = match.group("name")
        target = _TARGET.search(line)
        scope = _OP_NAME.search(line)
        callees = _CALLS.findall(line)
        schedule.fusion_bodies.update(callees)
        pending.append(
            (
                name,
                computation,
                len(slots),
                match.group("shape"),
                match.group("opcode"),
                target.group("target") if target else None,
                scope.group("scope") if scope else None,
                callees,
            )
        )
        slots.append(name)
    _store_instructions(schedule, pending)
    schedule.__post_init__()
    return schedule


def _store_instructions(schedule: HloSchedule, pending) -> None:
    """Record the instructions, and the kernel target of each fusion's body."""
    # computation -> (target, scope) of its first kernel-launching custom call
    body_kernels = {}
    for _name, comp, _slot, _shape, opcode, target, scope, _callees in pending:
        if opcode == "custom-call" and target and _is_kernel_target(target):
            body_kernels.setdefault(comp, (target, scope))
    for name, comp, slot, shape, opcode, target, scope, callees in pending:
        body_target, body_scope = None, None
        if opcode == "fusion":
            body_target, body_scope = next(
                (body_kernels[c] for c in callees if c in body_kernels), (None, None)
            )
        schedule.instructions[name] = HloInstruction(
            name=name,
            opcode=opcode,
            computation=comp,
            slot=slot,
            shape=shape,
            custom_call_target=target,
            scope=scope,
            body_target=body_target,
            body_scope=body_scope,
        )


def _is_kernel_target(target: str) -> bool:
    return any(key in target for key in _KERNEL_CALL_TARGETS)


@functools.lru_cache(maxsize=8)
def read_hlo_schedule(hlo_proto_path: str) -> Optional[HloSchedule]:
    """Schedule of the program in a dumped ``.hlo_proto.pb``; None without jaxlib."""
    try:
        with open(hlo_proto_path, "rb") as f:
            module_bytes = hlo_module_bytes(f.read())
        return parse_schedule(_hlo_text_with_metadata(module_bytes))
    except (ImportError, AttributeError, ValueError, OSError, RuntimeError) as e:
        logger.warning(
            "Could not read the HLO schedule from %s (%s).", hlo_proto_path, e
        )
        return None


def instructions_named(
    schedule: HloSchedule, names: Sequence[str]
) -> List[HloInstruction]:
    return [schedule.instructions[n] for n in names if n in schedule.instructions]
