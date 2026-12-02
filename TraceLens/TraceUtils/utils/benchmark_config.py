###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Read a Magpie / InferenceX benchmark config: the model and how it was served.

Two shapes carry the same facts. The config a user writes nests them under
``benchmark:``; the ``config.yaml`` Magpie writes next to ``torch_trace`` has
them at the top level, with what an AgentX recipe actually launched under
``agentx.resolved``. ``BenchmarkConfig`` reads either.
"""

import re
import shlex
from functools import cached_property
from pathlib import Path
from typing import Any, Optional

import yaml

# Constants
SPEC_OVERRIDE_RE = re.compile(r"SPEC_NUM_TOKENS_OVERRIDE:\s*['\"]?(\d+)")
SPEC_FLAG_RES = (
    re.compile(r"--speculative-algorithm\b", re.IGNORECASE),
    re.compile(r"--speculative-draft", re.IGNORECASE),
    re.compile(r"--spec-method\b", re.IGNORECASE),
    re.compile(r"--method\s+eagle", re.IGNORECASE),
    re.compile(r"--draft-model\b", re.IGNORECASE),
    re.compile(r"--num-speculative-tokens\s+([1-9]\d*)", re.IGNORECASE),
    re.compile(r"speculative-num-draft-tokens\s+([1-9]\d*)", re.IGNORECASE),
)
KV_CACHE_DTYPE_FLAGS = ("--kv-cache-dtype", "--kv_cache_dtype")


class BenchmarkConfig:
    """The facts of one benchmark config; ``None`` for anything it does not state."""

    def __init__(self, text: str = ""):
        self.text = text
        data = yaml.safe_load(text) if text else None
        self.data = data if isinstance(data, dict) else {}

    @classmethod
    def from_file(cls, path) -> "BenchmarkConfig":
        return cls(Path(path).read_text(encoding="utf-8", errors="replace"))

    @cached_property
    def _root(self) -> dict:
        nested = self.data.get("benchmark")
        return nested if isinstance(nested, dict) else self.data

    @cached_property
    def _resolved(self) -> dict:
        return (self._root.get("agentx") or {}).get("resolved") or {}

    @cached_property
    def envs(self) -> dict:
        """Launch environment, keys upper-cased."""
        return {str(k).upper(): v for k, v in (self._root.get("envs") or {}).items()}

    @property
    def framework(self) -> Optional[str]:
        framework = self._root.get("framework")
        return str(framework).lower() if framework else None

    @property
    def model(self) -> Optional[str]:
        return self._root.get("model") or self._resolved.get("model")

    @property
    def checkpoint(self) -> Optional[str]:
        """The local ``MODEL_PATH`` when it exists on this machine, else the model id."""
        model_path = self.envs.get("MODEL_PATH")
        if model_path and Path(model_path).is_dir():
            return model_path
        return self.model

    @property
    def agentx(self) -> bool:
        return bool((self._root.get("agentx") or {}).get("enabled"))

    @property
    def num_steps(self) -> Optional[int]:
        profiler = (self._root.get("profiler") or {}).get("torch_profiler") or {}
        return profiler.get("num_steps")

    @property
    def speculative(self) -> Optional[bool]:
        """True, False, or None for an empty config.

        A speculative flag anywhere in the config counts (launch args, appended
        overrides, env args), since a recipe's own ``spec-decoding`` field does
        not see flags appended to the launch.
        """
        if not self.text:
            return None
        override = SPEC_OVERRIDE_RE.search(self.text)
        if override is not None and int(override.group(1)) == 0:
            return False
        return any(pattern.search(self.text) for pattern in SPEC_FLAG_RES)

    @property
    def tp(self) -> Optional[int]:
        return _int(self._resolved.get("tp", self.envs.get("TP")))

    @property
    def launch_args(self) -> list[str]:
        """Server launch arguments: the resolved argv, appended overrides and env args."""
        launch_spec = self._resolved.get("server-launch-spec") or {}
        args = [str(a) for a in launch_spec.get("argv") or []]
        overrides = (self._root.get("agentx") or {}).get("launch_overrides") or {}
        args += [str(a) for a in overrides.get("append_args") or []]
        if self.framework:
            extra = self.envs.get(f"EXTRA_{self.framework.upper()}_ARGS")
            if extra:
                args += shlex.split(str(extra))
        return args

    @property
    def kv_cache_dtype(self) -> Optional[str]:
        """``--kv-cache-dtype`` from the launch arguments; the last one wins."""
        value = None
        args = self.launch_args
        for i, arg in enumerate(args):
            flag, _, inline = arg.partition("=")
            if flag not in KV_CACHE_DTYPE_FLAGS:
                continue
            if inline:
                value = inline
            elif i + 1 < len(args):
                value = args[i + 1]
        return value


def _int(value: Any) -> Optional[int]:
    return None if value in (None, "") else int(value)
