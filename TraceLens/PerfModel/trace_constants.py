###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Model constants for perf models, read once from the model's Hugging Face config.

A trace records the shapes each op ran with but not the model behind it, so an
op whose own args lack a model dimension (window, index top-k, head dim, ...)
reads it from here. Each constant is a ``TraceConstant`` subclass naming its
``config.json`` key; a perf model asks for the classes it needs and abstains
when any is missing.
"""

import logging
from typing import Any

from TraceLens.ModelUtils.config_resolve import load_checkpoint_config

logger = logging.getLogger(__name__)


class TraceConstant:
    """One model constant, read from ``CONFIG_KEY`` of the text model's config."""

    CONFIG_KEY = ""


class HeadDim(TraceConstant):
    CONFIG_KEY = "head_dim"


class QkRopeHeadDim(TraceConstant):
    CONFIG_KEY = "qk_rope_head_dim"


class KvLoraRank(TraceConstant):
    CONFIG_KEY = "kv_lora_rank"


class NumAttentionHeads(TraceConstant):
    CONFIG_KEY = "num_attention_heads"


class SlidingWindow(TraceConstant):
    CONFIG_KEY = "sliding_window"


class IndexTopK(TraceConstant):
    CONFIG_KEY = "index_topk"


class LinearNumKeyHeads(TraceConstant):
    CONFIG_KEY = "linear_num_key_heads"


class LinearNumValueHeads(TraceConstant):
    CONFIG_KEY = "linear_num_value_heads"


class TraceConstants:
    """The model constants of one run, read from a normalized config on demand."""

    def __init__(self, config: dict[str, Any] | None = None, source: str = ""):
        self._config = dict(config or {})
        self.source = source

    @classmethod
    def from_model(cls, model, revision=None) -> "TraceConstants":
        """Constants from a Hugging Face model id, checkpoint directory or ``config.json``."""
        config, source = load_checkpoint_config(model, revision=revision)
        constants = cls(config, source)
        logger.info(f"Model constants from {source}: {constants.as_dict()}")
        return constants

    def get(self, constant):
        """Value of ``constant`` in the config, or None when it does not state it."""
        value = self._config.get(constant.CONFIG_KEY)
        return None if value is None else int(value)

    def as_dict(self):
        """Every defined constant the config states, by class name."""
        return {
            c.__name__: value
            for c in TraceConstant.__subclasses__()
            if (value := self.get(c)) is not None
        }
