###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Whether a decoder layer builds ``self.<attr>``, and what splits its layers.

``_assignment_fate`` walks a constructor's statements for one attribute. It
answers ``present`` when a taken path builds it, ``absent`` when the config
rejects every arm that does, and ``unknown`` when a branch it cannot decide
(or a loop) might. ``_static_layer_variants`` groups layers by those answers.

A decoder can vary either which class one attribute gets (a dense or a MoE
``mlp``) or which of two attributes it builds at all (``linear_attn`` on some
layers and ``self_attn`` on the rest). Both split the layers into variants.
"""

from __future__ import annotations

import ast
from types import SimpleNamespace

from TraceLens.ModelUtils import ast_analyze, extract
from TraceLens.ModelUtils.ast_analyze import (
    INSTANCE_SUBMODULE_ABSENT,
    _assignment_fate,
    _body_assigns_self_attr,
    _compound_blocks,
    _stmt_assigns_self_attr,
    analyze_source,
    instance_submodule_class,
)
from TraceLens.ModelUtils.blocks import LayerVariant
from TraceLens.ModelUtils.extract import (
    _layer_signatures,
    _static_layer_variants,
    _swap_component_class,
    _varying_components,
)


def _body(source: str) -> list[ast.stmt]:
    return ast.parse(source).body


def _fate(source: str, config: dict | None = None) -> str:
    return _assignment_fate(_body(source), "mlp", config or {}, {}, None)


# Blocks that hold the assignment in a body or in an ``else``/``finally`` arm.
_BLOCKS_THE_WALKER_ENTERS = [
    "for _ in range(2):\n    self.mlp = MLP()",
    "with ctx():\n    self.mlp = MLP()",
    "try:\n    self.mlp = MLP()\nexcept Exception:\n    pass",
    "try:\n    pass\nexcept Exception:\n    pass\nelse:\n    self.mlp = MLP()",
    "try:\n    pass\nfinally:\n    self.mlp = MLP()",
    "if cond:\n    pass\nelse:\n    self.mlp = MLP()",
]

# Loops and ``try`` blocks that may or may not run the assignment.
_BLOCKS_THAT_LEAVE_THE_FATE_UNKNOWN = [
    "for _ in range(2):\n    self.mlp = MLP()",
    "for _ in range(2):\n    pass\nelse:\n    self.mlp = MLP()",
    "while go():\n    self.mlp = MLP()",
    "with ctx():\n    self.mlp = MLP()",
    "try:\n    self.mlp = MLP()\nexcept Exception:\n    pass",
    "try:\n    pass\nfinally:\n    self.mlp = MLP()",
]


# --- the statement and block walkers -----------------------------------------


def test_the_walkers_find_an_assignment_in_any_block():
    for source, expected in [
        ("self.mlp = MLP()", True),
        ("self.mlp: MLP = MLP()", True),
        ("self.other: MLP = MLP()", False),
        ("other.mlp: MLP = MLP()", False),
        ("self.mlp: MLP", False),
        ("print(1)", False),
    ]:
        assert _stmt_assigns_self_attr(_body(source)[0], "mlp") is expected, source

    for source in _BLOCKS_THE_WALKER_ENTERS:
        assert _body_assigns_self_attr(_body(source), "mlp"), source
    never = "for _ in range(2):\n    pass\ntry:\n    pass\nfinally:\n    pass"
    assert not _body_assigns_self_attr(_body(never), "mlp")


def test_compound_blocks_add_the_else_and_finally_arms():
    loop = _body("for _ in x:\n    a = 1\nelse:\n    b = 2")[0]
    assert len(_compound_blocks(loop)) == 2

    attempt = _body(
        "try:\n    a = 1\nexcept E:\n    pass\nelse:\n    b = 2\nfinally:\n    c = 3"
    )[0]
    assert len(_compound_blocks(attempt)) == 3

    guard = _body("with ctx():\n    a = 1")[0]
    assert len(_compound_blocks(guard)) == 1


# --- _assignment_fate --------------------------------------------------------


def test_the_fate_follows_the_arm_the_config_takes():
    assert _fate("self.mlp = MLP()") == "present"

    source = "if config.moe:\n    self.mlp = MoE()\nelse:\n    self.other = Dense()"
    assert _fate(source, {"moe": True}) == "present"
    assert _fate(source, {"moe": False}) == "absent"


def test_an_if_the_config_cannot_decide_matters_only_when_an_arm_builds_it():
    source = "if config.mystery:\n    self.mlp = MoE()"
    assert _fate(source) == "unknown"

    source = "if config.mystery:\n    self.other = MoE()\nself.mlp = MLP()"
    assert _fate(source) == "present"
    assert _fate("if config.mystery:\n    self.other = MoE()") == "absent"


def test_a_loop_or_try_that_builds_it_leaves_the_fate_unknown():
    for source in _BLOCKS_THAT_LEAVE_THE_FATE_UNKNOWN:
        assert _fate(source) == "unknown", source
    assert _fate("for _ in range(2):\n    pass") == "absent"


# --- layer variants ----------------------------------------------------------

_DENSE_FIRST_SOURCE = """
import torch.nn as nn


class Dense(nn.Module):
    def forward(self, x):
        return x


class MoE(nn.Module):
    def forward(self, x):
        return x


class Decoder(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.norm = RMSNorm()
        if layer_idx < config.first_k_dense:
            self.mlp = Dense()
        else:
            self.mlp = MoE()

    def forward(self, x):
        return self.mlp(x)
"""
_CONFIG = {"first_k_dense": 1}


def _registry():
    return analyze_source(_DENSE_FIRST_SOURCE, config=_CONFIG).class_registry


def _spec(registry, depth=4):
    return SimpleNamespace(
        class_registry=registry,
        decoder_class="Decoder",
        num_hidden_layers=depth,
        raw_config=_CONFIG,
        basic_ops=None,
        block_components=[SimpleNamespace(attr_name="mlp", role="ffn")],
    )


def test_a_decoder_that_picks_its_mlp_by_layer_becomes_two_variants():
    registry = _registry()
    variants = _static_layer_variants(_spec(registry))

    by_class = {variant.ffn_class: variant for variant in variants}
    assert set(by_class) == {"Dense", "MoE"}
    assert by_class["Dense"].count == 1
    assert by_class["MoE"].count == 3
    assert by_class["MoE"].ffn_attr == "mlp"
    assert by_class["MoE"].ffn_label == "MoE"

    varying = _varying_components(registry["Decoder"], registry, _CONFIG, 4)
    assert [(attr, nested) for attr, _owner, _path, nested in varying] == [("mlp", "")]


def test_a_component_class_outside_the_registry_is_skipped():
    # ``self.norm = RMSNorm()`` names a class the parse never saw.
    registry = _registry()
    decoder = registry["Decoder"]
    assert "norm" in decoder.init_assignments
    registry.pop(decoder.init_assignments["norm"], None)
    assert _varying_components(decoder, registry, _CONFIG, 4)


def test_unknown_or_uniform_layer_signatures_give_no_split(monkeypatch):
    # An unknown answer makes the whole split a guess.
    decoder = SimpleNamespace(init_assignment_options={}, init_assignments={"mlp": "X"})
    with monkeypatch.context() as patch:
        patch.setattr(
            ast_analyze, "instance_submodule_class", lambda *args, **kwargs: None
        )
        assert _varying_components(decoder, {}, {}, 3) == []
        varying = [("mlp", decoder, "mlp", "")]
        assert _layer_signatures(varying, {}, 3) is None

    spec = _spec(_registry())
    monkeypatch.setattr(
        extract, "_layer_signatures", lambda varying, config, depth: None
    )
    assert _static_layer_variants(spec) == []

    same = tuple([("mlp", "", "Dense")])
    monkeypatch.setattr(
        extract, "_layer_signatures", lambda varying, config, depth: [same, same]
    )
    assert _static_layer_variants(spec) == []


def test_swap_component_class_points_the_variant_by_role():
    for role, ffn_class, attention_class in [
        ("ffn", "MoE", None),
        ("moe", "MoE", None),
        ("attention", None, "MoE"),
        (None, None, None),
    ]:
        variant = LayerVariant(label="v", count=1, attention_label="Attention")

        _swap_component_class(variant, "mlp", "MoE", role)

        assert variant.ffn_class == ffn_class, role
        assert variant.attention_class == attention_class, role


# --- a decoder that builds one attention or the other ------------------------

_ATTENTION_BY_LAYER_SOURCE = """
import torch.nn as nn


class GatedDelta(nn.Module):
    def forward(self, x):
        return x


class FullAttention(nn.Module):
    def forward(self, x):
        return x


class MLP(nn.Module):
    def forward(self, x):
        return x


class Decoder(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.block_type = config.layer_types[layer_idx]
        if self.block_type == "linear_attention":
            self.linear_attn = GatedDelta()
        elif self.block_type == "full_attention":
            self.self_attn = FullAttention()
        self.mlp = MLP()

    def forward(self, x):
        return self.mlp(x)
"""
_LAYER_TYPES_CONFIG = {
    "layer_types": [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ]
}


def test_a_decoder_that_builds_one_of_two_attentions_per_layer_becomes_two_variants():
    """Each attribute has a single constructor, so counting options never sees
    the split, and a walk that ignores the arm taken lists both modules on
    every layer."""
    registry = analyze_source(
        _ATTENTION_BY_LAYER_SOURCE, config=_LAYER_TYPES_CONFIG
    ).class_registry
    decoder = registry["Decoder"]

    def built(attr, layer_idx):
        return instance_submodule_class(
            decoder, attr, _LAYER_TYPES_CONFIG, {"layer_idx": layer_idx}
        )

    assert built("linear_attn", 0) == "GatedDelta"
    assert built("self_attn", 0) is INSTANCE_SUBMODULE_ABSENT
    assert built("self_attn", 3) == "FullAttention"
    assert built("linear_attn", 3) is INSTANCE_SUBMODULE_ABSENT

    spec = SimpleNamespace(
        class_registry=registry,
        decoder_class="Decoder",
        num_hidden_layers=4,
        raw_config=_LAYER_TYPES_CONFIG,
        basic_ops=None,
        block_components=[
            SimpleNamespace(attr_name="linear_attn", role="attention"),
            SimpleNamespace(attr_name="self_attn", role="attention"),
            SimpleNamespace(attr_name="mlp", role="ffn"),
        ],
    )
    by_class = {v.attention_class: v for v in _static_layer_variants(spec)}
    assert set(by_class) == {"GatedDelta", "FullAttention"}
    assert by_class["GatedDelta"].count == 3
    assert by_class["GatedDelta"].omitted_components == frozenset({"self_attn"})
    assert by_class["FullAttention"].count == 1
    assert by_class["FullAttention"].omitted_components == frozenset({"linear_attn"})
