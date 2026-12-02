###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Model and runtime constants for perf models, read once per report.

A trace records the shapes each op ran with but not the model behind it or how
it was served, so an op whose own args lack such a value reads it from here.
Model constants (head dim, sliding window, ...) come from the model's Hugging
Face ``config.json``; runtime constants (tensor parallel size, KV cache dtype) come from the run's benchmark config (``--benchmark_config``). A perf
model asks for the classes it needs and abstains when any is missing.
"""

import logging
from typing import Any, Optional

from TraceLens.ModelUtils.config_resolve import load_checkpoint_config
from TraceLens.TraceUtils.utils.benchmark_config import BenchmarkConfig

logger = logging.getLogger(__name__)


class TraceConstant:
    """One constant a perf model can read; subclass ``ModelConstant`` or ``RuntimeConstant``."""

    @classmethod
    def label(cls) -> str:
        raise NotImplementedError

    @classmethod
    def read(cls, constants: "TraceConstants"):
        raise NotImplementedError


class ModelConstant(TraceConstant):
    """Read from ``CONFIG_KEY`` of the text model's ``config.json``."""

    CONFIG_KEY = ""

    @classmethod
    def label(cls) -> str:
        return cls.CONFIG_KEY

    @classmethod
    def read(cls, constants):
        value = constants.model_config.get(cls.CONFIG_KEY)
        return None if value is None else int(value)


class RuntimeConstant(TraceConstant):
    """Read from ``RUN_FIELD`` of the run's ``BenchmarkConfig``."""

    RUN_FIELD = ""

    @classmethod
    def label(cls) -> str:
        return cls.RUN_FIELD

    @classmethod
    def read(cls, constants):
        return getattr(constants.run, cls.RUN_FIELD)


class HeadDim(ModelConstant):
    CONFIG_KEY = "head_dim"


class QkRopeHeadDim(ModelConstant):
    CONFIG_KEY = "qk_rope_head_dim"


class KvLoraRank(ModelConstant):
    CONFIG_KEY = "kv_lora_rank"


class NumAttentionHeads(ModelConstant):
    CONFIG_KEY = "num_attention_heads"


class SlidingWindow(ModelConstant):
    CONFIG_KEY = "sliding_window"


class IndexTopK(ModelConstant):
    CONFIG_KEY = "index_topk"


class LinearNumKeyHeads(ModelConstant):
    CONFIG_KEY = "linear_num_key_heads"


class LinearNumValueHeads(ModelConstant):
    CONFIG_KEY = "linear_num_value_heads"


class TensorParallel(RuntimeConstant):
    RUN_FIELD = "tp"


class KVCacheDtype(RuntimeConstant):
    RUN_FIELD = "kv_cache_dtype"


class TraceConstants:
    """The constants of one run: a model config and a benchmark config, read on demand."""

    def __init__(
        self,
        model_config: Optional[dict[str, Any]] = None,
        source: str = "",
        run: Optional[BenchmarkConfig] = None,
        run_source: str = "",
    ):
        self.model_config = dict(model_config or {})
        self.source = source
        self.run = run or BenchmarkConfig()
        self.run_source = run_source

    @classmethod
    def load(cls, model=None, benchmark_config=None) -> "TraceConstants":
        """Constants for ``--model`` and ``--benchmark_config``; either may be None.

        ``model`` is a Hugging Face model id, checkpoint directory or ``config.json``.
        Without it the model the benchmark config names is used.
        """
        run = BenchmarkConfig.from_file(benchmark_config) if benchmark_config else None
        checkpoint = model or (run.checkpoint if run else None)
        model_config, source = (
            load_checkpoint_config(checkpoint) if checkpoint else ({}, "")
        )
        constants = cls(model_config, source, run, str(benchmark_config or ""))
        if checkpoint or run:
            logger.info(
                f"Trace constants from {source or '-'} and {benchmark_config or '-'}: "
                f"{constants.as_dict()}"
            )
        return constants

    def get(self, constant):
        """Value of ``constant``, or None when its config does not state it."""
        return constant.read(self)

    def as_dict(self):
        """Every defined constant the configs state, by class name."""
        return {
            c.__name__: value
            for c in _all_constants()
            if (value := self.get(c)) is not None
        }


def _all_constants():
    for base in (ModelConstant, RuntimeConstant):
        yield from base.__subclasses__()
