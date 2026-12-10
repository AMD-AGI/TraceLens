###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""HLO ``op_name`` scope paths of a JAX program.

The scope path (for example ``jit(train_step)/jvp()/while/body/dot_general``) is
the JAX name stack of the op. It comes from the source program, not from the
backend, so it is the same on every vendor and is the most reliable key for
matching ops across two JAX traces.

xprof's text dump of the HLO drops this metadata, so it is read from the dumped
``<module>(<program_id>).hlo_proto.pb`` with ``jaxlib`` (the ``[jax]`` extra).
"""

import functools
import glob
import logging
import os
import re
from typing import Dict, Optional

logger = logging.getLogger(__name__)

_OP_LINE = re.compile(r"\s*(?:ROOT\s+)?%(?P<name>\S+)\s+=\s")
_OP_NAME = re.compile(r'op_name="(?P<scope>[^"]*)"')


def find_hlo_proto(
    xplane_path: str, module: str, program_id: Optional[str] = None
) -> Optional[str]:
    """Path of the HLO proto that xprof dumped next to ``xplane_path``."""
    dir_name = glob.escape(os.path.dirname(os.path.abspath(xplane_path)))
    suffix = f"({program_id})" if program_id else ""
    pattern = os.path.join(dir_name, f"{glob.escape(module)}{suffix}*hlo_proto.pb")
    matches = sorted(glob.glob(pattern))
    return matches[0] if matches else None


def _read_varint(buf: bytes, pos: int):
    value = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            return value, pos


def _skip_field(buf: bytes, pos: int, wire_type: int) -> int:
    if wire_type == 0:
        return _read_varint(buf, pos)[1]
    if wire_type == 1:
        return pos + 8
    if wire_type == 5:
        return pos + 4
    raise ValueError(f"unsupported protobuf wire type {wire_type}")


def hlo_module_bytes(hlo_proto: bytes) -> bytes:
    """Serialized ``HloModuleProto``: field 1 (``hlo_module``) of an ``HloProto``."""
    pos = 0
    while pos < len(hlo_proto):
        tag, pos = _read_varint(hlo_proto, pos)
        field, wire_type = tag >> 3, tag & 7
        if wire_type != 2:
            pos = _skip_field(hlo_proto, pos, wire_type)
            continue
        length, pos = _read_varint(hlo_proto, pos)
        if field == 1:
            return hlo_proto[pos : pos + length]
        pos += length
    raise ValueError("HloProto has no hlo_module field")


def _hlo_print_options_class():
    """``HloPrintOptions`` lives in a private jaxlib module that has moved."""
    import importlib

    for module_name in ("jaxlib._hlo", "jaxlib.xla_extension", "jaxlib._jax"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        if hasattr(module, "HloPrintOptions"):
            return module.HloPrintOptions
    raise ImportError("this jaxlib does not expose HloPrintOptions")


def _hlo_text_with_metadata(module_bytes: bytes) -> str:
    from jaxlib import xla_client

    options = _hlo_print_options_class()()
    options.print_metadata = True
    hlo_module = xla_client.XlaComputation(module_bytes).get_hlo_module()
    return hlo_module.to_string(options)


def parse_op_scopes(hlo_text: str) -> Dict[str, str]:
    """Map each instruction name (no ``%``) to its ``op_name`` scope."""
    scopes = {}
    for line in hlo_text.splitlines():
        op = _OP_LINE.match(line)
        scope = _OP_NAME.search(line)
        if op and scope:
            scopes[op.group("name")] = scope.group("scope")
    return scopes


@functools.lru_cache(maxsize=16)
def read_hlo_op_scopes(hlo_proto_path: str) -> Dict[str, str]:
    """Scope path of every HLO instruction in ``hlo_proto_path``.

    Returns an empty dict (and logs why) when ``jaxlib`` is unavailable or cannot
    decode the proto, so callers fall back to matching on op signatures only.
    """
    try:
        with open(hlo_proto_path, "rb") as f:
            module_bytes = hlo_module_bytes(f.read())
        return parse_op_scopes(_hlo_text_with_metadata(module_bytes))
    except (ImportError, AttributeError, ValueError, OSError, RuntimeError) as e:
        logger.warning(
            "Could not read HLO op scopes from %s (%s). Ops will be matched by "
            "signature only; install jaxlib via TraceLens[jax] for scope matching.",
            hlo_proto_path,
            e,
        )
        return {}
