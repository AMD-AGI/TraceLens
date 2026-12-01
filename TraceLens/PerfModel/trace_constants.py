###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Model constants for perf models, read once from the model's Hugging Face config.

A trace records the shapes each op ran with but not the model behind it, so an
op whose own args lack a model dimension (window, index top-k, head dim, ...)
reads it from here. Each constant is a class naming its ``config.json`` key; a
perf model asks for the classes it needs and abstains when any is missing.
"""

import logging
from typing import Any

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


CONSTANTS = (
    HeadDim,
    QkRopeHeadDim,
    KvLoraRank,
    NumAttentionHeads,
    SlidingWindow,
    IndexTopK,
    LinearNumKeyHeads,
    LinearNumValueHeads,
)


class TraceConstants:
    """The model constants of one run, with the config they were read from."""

    def __init__(self, values=None, source=""):
        self._values = dict(values or {})
        self.source = source

    @classmethod
    def from_config(cls, config: dict[str, Any], source: str = "") -> "TraceConstants":
        """Constants from a normalized config (``text_config`` already flattened)."""
        values = {
            constant: int(config[constant.CONFIG_KEY])
            for constant in CONSTANTS
            if config.get(constant.CONFIG_KEY) is not None
        }
        return cls(values, source)

    @classmethod
    def from_model(cls, model, revision=None) -> "TraceConstants":
        """Constants from a Hugging Face model id, checkpoint directory or ``config.json``."""
        # Deferred: ModelUtils imports torch, which a perf report without a model never needs.
        from TraceLens.ModelUtils.config_resolve import load_checkpoint_config

        config, source = load_checkpoint_config(model, revision=revision)
        constants = cls.from_config(config, source)
        logger.info(f"Model constants from {source}: {constants.as_dict()}")
        return constants

    def get(self, constant):
        return self._values.get(constant)

    def require(self, *constants):
        """Values of ``constants`` in order, or None if any is missing."""
        values = tuple(self._values.get(c) for c in constants)
        return None if None in values else values

    def as_dict(self):
        return {c.__name__: v for c, v in self._values.items()}
