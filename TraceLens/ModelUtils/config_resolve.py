###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Discover and normalize Hugging Face configs in modular checkpoint repos."""

from __future__ import annotations

import argparse
import ast
import json
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from TraceLens.util import optional_int

logger = logging.getLogger(__name__)


class TraceConstants:
    """Model-architecture constants, and one model config to read them from.

    A trace records the shapes each op ran with but not the model behind it, so
    the model extractor, the roofline projection and the perf models read model
    dimensions (window, index top-k, head dim, ...) from the Hugging Face
    ``config.json`` through this class.

    Each constant is a class attribute naming the config key that holds its
    value, or a tuple of the keys checkpoints store it under, preferred first.
    An instance wraps one normalized config; :meth:`read` and :meth:`get` take
    the first of a constant's keys that config states.
    """

    HEAD_DIM = "head_dim"
    QK_ROPE_HEAD_DIM = "qk_rope_head_dim"
    KV_LORA_RANK = "kv_lora_rank"
    NUM_ATTENTION_HEADS = "num_attention_heads"
    SLIDING_WINDOW = ("sliding_window", "sliding_window_size")
    INDEX_TOPK = "index_topk"
    LINEAR_NUM_KEY_HEADS = "linear_num_key_heads"
    LINEAR_NUM_VALUE_HEADS = "linear_num_value_heads"

    # Attention widths
    NUM_KEY_VALUE_HEADS = "num_key_value_heads"
    Q_LORA_RANK = "q_lora_rank"
    QK_NOPE_HEAD_DIM = "qk_nope_head_dim"
    V_HEAD_DIM = "v_head_dim"
    INDEX_N_HEADS = ("index_n_heads", "index_head_number")
    INDEX_HEAD_DIM = "index_head_dim"
    D_REL = "d_rel"
    REL_EXTENT = "rel_extent"

    # Attention behavior and layer layout
    LOCAL_LAYER_IDS = "local_layer_ids"
    LAYER_TYPES = "layer_types"
    QK_NORM = ("qk_norm", "use_qk_norm")
    USE_SLIDING_WINDOW = "use_sliding_window"
    MAX_WINDOW_LAYERS = "max_window_layers"
    IS_CAUSAL = ("is_causal", "causal")

    # Biases
    ATTENTION_BIAS = "attention_bias"
    MLP_BIAS = "mlp_bias"
    LM_HEAD_BIAS = ("lm_head_bias", "head_bias")

    # Model size, vocabulary and dtype
    HIDDEN_SIZE = "hidden_size"
    NUM_HIDDEN_LAYERS = "num_hidden_layers"
    VOCAB_SIZE = "vocab_size"
    TIE_WORD_EMBEDDINGS = "tie_word_embeddings"
    IMAGE_TOKEN_ID = ("image_token_id", "image_token_index", "image_token")
    # transformers 4.56 renamed the config attribute ``torch_dtype`` to ``dtype``;
    # checkpoints saved by either version are in use.
    TORCH_DTYPE = ("torch_dtype", "dtype")

    # Positional encoding
    MAX_POSITION_EMBEDDINGS = "max_position_embeddings"
    POSITION_EMBEDDING_TYPE = "position_embedding_type"
    ROPE_PARAMETERS = "rope_parameters"
    ROPE_SCALING = "rope_scaling"
    ROPE_THETA = "rope_theta"
    ALIBI = "alibi"

    # Normalization
    RMS_NORM_EPS = "rms_norm_eps"
    LAYER_NORM_EPS = "layer_norm_eps"
    POST_NORM = "post_norm"

    # Mixture of experts
    NUM_EXPERTS = (
        "num_experts",
        "n_routed_experts",
        "moe_num_experts",
        "num_local_experts",
        "num_moe_experts",
    )
    NUM_EXPERTS_PER_TOK = (
        "num_experts_per_token",
        "num_experts_per_tok",
        "moe_k",
        "num_selected_experts",
        "top_k",
        "moe_top_k",
    )
    NUM_SHARED_EXPERTS = (
        "num_shared_experts",
        "moe_num_shared_experts",
        "n_shared_experts",
    )

    # MoE and dense layer layout
    FIRST_K_DENSE_REPLACE = "first_k_dense_replace"
    MOE_LAYER_FREQ = "moe_layer_freq"
    MOE_LAYER_START_INDEX = "moe_layer_start_index"
    MOE_LAYER_INTERVAL = "moe_layer_interval"
    MLP_ONLY_LAYERS = "mlp_only_layers"
    MLP_LAYER_TYPES = "mlp_layer_types"

    # MLP activation
    HIDDEN_ACT = ("hidden_act", "activation_function")
    GATED_FFN = "gated_ffn"

    # MLP / MoE widths
    INTERMEDIATE_SIZE = "intermediate_size"
    DENSE_INTERMEDIATE_SIZE = "dense_intermediate_size"
    MOE_INTERMEDIATE_SIZE = "moe_intermediate_size"

    # Short convolution kernel
    SHORT_CONV_KERNEL_SIZE = (
        "sconv_kernel_size",
        "conv_kernel_size",
        "short_conv_kernel_size",
        "linear_conv_kernel_dim",
    )

    # Multi-token prediction
    NUM_MTP_LAYERS = ("num_mtp_layers", "num_nextn_predict_layers")

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        source: str = "",
        overrides: dict[str | tuple[str, ...], Any] | None = None,
    ):
        # ``overrides`` (constant -> value, from :meth:`parse_overrides`) are
        # written over a copy of the config. Every key the constant may be stored
        # under is dropped first, so the override wins whichever key the config
        # uses; a None override leaves the constant unstated.
        self._config = dict(config or {})
        for constant, value in (overrides or {}).items():
            for key in self.keys(constant):
                self._config.pop(key, None)
            if value is not None:
                self._config[self.keys(constant)[0]] = value
        self.source = source

    @classmethod
    def from_model(cls, model, revision=None, overrides=None) -> TraceConstants:
        """Constants from a Hugging Face model id, checkpoint directory or ``config.json``.

        ``model`` None (no ``--model``) gives constants that state nothing but
        ``overrides``. ``overrides`` is what :meth:`parse_overrides` accepts --
        ``key=value`` strings or a mapping of config keys -- and wins over the
        model's config.
        """
        parsed = cls.parse_overrides(overrides)
        config, source = (
            load_checkpoint_config(model, revision=revision) if model else ({}, "")
        )
        if parsed:
            source = f"{source} with --model-constant" if source else "--model-constant"
        constants = cls(config, source, parsed)
        if model or parsed:
            logger.info(f"Model constants from {source}: {constants.as_dict()}")
        return constants

    @staticmethod
    def _split(item: str) -> tuple[str, Any]:
        """``"key=value"`` -> ``(key, value)``, the value read as JSON first, so
        ``true``, ``64`` and ``null`` mean what they do in ``config.json``; other
        text stays a string."""
        key, separator, raw = item.partition("=")
        if not separator:
            raise ValueError(f"expected key=value, got {item!r}")
        try:
            return key.strip(), json.loads(raw)
        except ValueError:
            return key.strip(), raw

    @classmethod
    def parse_overrides(cls, items) -> dict[str | tuple[str, ...], Any]:
        """User-supplied constants, by constant.

        ``items`` is a sequence of ``key=value`` strings (``--model-constant``,
        repeatable) or a mapping of key to value (a run YAML's
        ``model_constants``). A key is any config key a constant is stored
        under, so ``sliding_window_size=128`` sets ``SLIDING_WINDOW``; a value
        of None (``null``) makes the constant unstated. An unknown key raises
        ``ValueError`` naming the valid ones.
        """
        if not items:
            return {}
        if not isinstance(items, dict) and not (
            isinstance(items, (list, tuple))
            and all(isinstance(item, str) for item in items)
        ):
            raise ValueError(
                "model constants must be a mapping of config keys to values or a "
                f"list of key=value, got {items!r}"
            )
        # Every config key any constant is stored under -> that constant.
        known = {
            key: constant
            for constant in cls.all().values()
            for key in cls.keys(constant)
        }
        pairs = items.items() if isinstance(items, dict) else map(cls._split, items)
        parsed: dict[str | tuple[str, ...], Any] = {}
        for key, value in pairs:
            if key not in known:
                raise ValueError(
                    f"unknown model constant {key!r}; valid keys: "
                    + ", ".join(sorted(known))
                )
            parsed[known[key]] = value
        return parsed

    @staticmethod
    def keys(constant: str | tuple[str, ...]) -> tuple[str, ...]:
        """Every config key ``constant`` may be stored under, preferred first."""
        return (constant,) if isinstance(constant, str) else constant

    @classmethod
    def all(cls) -> dict[str, str | tuple[str, ...]]:
        """Every constant the class defines, by attribute name."""
        return {
            name: value
            for name, value in vars(cls).items()
            if name.isupper() and isinstance(value, (str, tuple))
        }

    def read(self, constant: str | tuple[str, ...]) -> Any:
        """Raw value of the first of ``constant``'s keys the config states, else None."""
        for key in self.keys(constant):
            value = self._config.get(key)
            if value is not None:
                return value
        return None

    def get(self, constant: str | tuple[str, ...]):
        """Value of ``constant``, or None when the config does not state one.

        A JSON ``true`` / ``false`` is returned as a boolean, a number with a
        fractional part (a norm epsilon) as a float and any other number as an
        integer; a list or any other value does not state the constant.
        """
        value = self.read(constant)
        if isinstance(value, bool):
            return value
        if isinstance(value, float) and not value.is_integer():
            return value
        return optional_int(value)

    def as_dict(self):
        """Every constant the config states, by preferred config key."""
        return {
            self.keys(constant)[0]: value
            for constant in self.all().values()
            if (value := self.get(constant)) is not None
        }


SKIP_CONFIG_PARTS = {
    "tokenizer",
    "processor",
    "scheduler",
    "preprocessor",
    "video_preprocessor",
    "audio_preprocessor",
}

PREFERRED_CONFIG_PARTS = (
    "text_encoder",
    "language_model",
    "llm",
    "transformer",
    "model",
)


def _score_config_path(path: str) -> int:
    lowered = path.lower()
    score = 0

    if not lowered.endswith("config.json"):
        return -100
    if any(part in lowered for part in SKIP_CONFIG_PARTS):
        score -= 20
    if lowered.endswith("/source/config.json"):
        score -= 10
    if lowered.count("/") <= 1:
        score += 4

    for idx, part in enumerate(PREFERRED_CONFIG_PARTS):
        if f"/{part}/" in lowered or lowered.startswith(f"{part}/"):
            score += 20 - idx

    return score


def _score_config_content(config: dict[str, Any], path: str) -> int:
    score = _score_config_path(path)

    if config.get("model_type"):
        score += 8
    if config.get("architectures"):
        score += 8
    if config.get("text_config"):
        score += 12
    if config.get("num_hidden_layers") is not None:
        score += 6
    if config.get("num_layers") is not None:
        score += 4
    if config.get("hidden_size") is not None:
        score += 4

    architectures = config.get("architectures") or []
    if any(
        "CausalLM" in str(item) or "ConditionalGeneration" in str(item)
        for item in architectures
    ):
        score += 6

    class_name = str(config.get("_class_name") or "")
    if "Pipeline" in class_name or "VAE" in class_name or "Scheduler" in class_name:
        score -= 15

    return score


def normalize_config(
    config: dict[str, Any], *, source_label: str = ""
) -> dict[str, Any]:
    """Flatten nested multimodal / diffusers configs into parser-friendly fields."""
    normalized = dict(config)

    text_config = config.get("text_config")
    if isinstance(text_config, dict):
        normalized.update(text_config)
        normalized["_wrapper_model_type"] = config.get("model_type")
        normalized["_wrapper_architectures"] = config.get("architectures")
        if config.get("vision_config"):
            normalized["_has_vision_tower"] = True

    if (
        normalized.get("num_hidden_layers") is None
        and normalized.get("num_layers") is not None
    ):
        normalized["num_hidden_layers"] = normalized["num_layers"]

    if normalized.get("intermediate_size") is None:
        normalized["intermediate_size"] = normalized.get("ffn_hidden_size")

    if not normalized.get("model_type") and normalized.get("_class_name"):
        normalized["model_type"] = str(normalized["_class_name"]).lower()

    if not normalized.get("architectures") and normalized.get("_class_name"):
        normalized["architectures"] = [str(normalized["_class_name"])]

    if source_label:
        normalized["_config_source"] = source_label

    return normalized


def declared_config_aliases(paths: Iterable[str | Path]) -> dict[str, str]:
    """Renames the model's own config classes declare: canonical name -> key.

    A config class states its aliases itself, which is what ``attribute_map``
    is for::

        class Glm5NextVisionConfig(PretrainedConfig):
            attribute_map = {"num_attention_heads": "num_heads"}

    so the config OBJECT answers ``config.num_attention_heads`` while storing
    only ``num_heads``. A plain dict does not, which is why a sub-config has to
    be given those names before it is overlaid on its parent.

    Reading the declaration beats listing names a config MIGHT store a value
    under, because such a list claims a name globally and a name is not global:
    GLM's vision tower renames ``num_attention_heads`` while its text tower does
    not, and ``n_heads`` is GLM's sparse indexer head count rather than another
    word for its attention heads.

    Parsed from source, never imported -- a checkpoint's configuration module is
    the checkpoint's own code, and analysis does not run model code. Scans the
    directories holding the model's source, since the configuration module sits
    beside the modeling one rather than being analysed itself.
    """
    declared: dict[str, str] = {}
    directories = {Path(path).parent for path in paths}
    for directory in sorted(directories):
        try:
            candidates = sorted(directory.glob("*.py"))
        except OSError:
            continue
        for candidate in candidates:
            try:
                tree = ast.parse(candidate.read_text(encoding="utf-8"))
            except (OSError, SyntaxError, ValueError):
                continue
            for node in ast.walk(tree):
                if not isinstance(node, ast.ClassDef):
                    continue
                for statement in node.body:
                    if not isinstance(statement, ast.Assign):
                        continue
                    if not any(
                        isinstance(target, ast.Name) and target.id == "attribute_map"
                        for target in statement.targets
                    ):
                        continue
                    if not isinstance(statement.value, ast.Dict):
                        continue
                    for key, value in zip(statement.value.keys, statement.value.values):
                        if isinstance(key, ast.Constant) and isinstance(
                            value, ast.Constant
                        ):
                            declared.setdefault(str(key.value), str(value.value))
    return declared


def declared_config_defaults(
    paths: Iterable[str | Path],
) -> dict[str, dict[str, Any]]:
    """Defaults the model's own config classes declare for keys a checkpoint omits.

    A checkpoint's ``config.json`` only records what differs from the defaults,
    and the defaults live in the configuration class::

        class GPT2Config(PreTrainedConfig):
            reorder_and_upcast_attn: bool = False
            add_cross_attention: bool = False

    Without them those keys read as ``None``, which is not ``False``: a branch
    the model CANNOT take looks merely unresolved, so it gets drawn. That is how
    GPT-2 came to render a whole cross-attention subtree it never builds, and an
    upcast attention path its config switches off.

    Returned per ``model_type``, because a default belongs to the config class
    that declares it and nowhere else. ``Glm5NextVisionConfig`` defaults
    ``num_heads`` to 16 and ``image_size`` to 336 while the text tower has 64
    heads and the checkpoint's vision section says 448; writing either into one
    flat namespace claims a name globally, which is the same mistake as a table
    of spellings. Each class states its ``model_type``, and so does each section
    of the checkpoint, so the two can simply be matched.

    Only scalar literals are taken -- a config VALUE, not the machinery around it
    (``attribute_map``, ``keys_to_ignore_at_inference``).
    """
    seen: dict[str, dict[str, Any]] = {}
    for directory in {Path(path).parent for path in paths}:
        try:
            candidates = sorted(directory.glob("*.py"))
        except OSError:
            continue
        for candidate in candidates:
            try:
                tree = ast.parse(candidate.read_text(encoding="utf-8"))
            except (OSError, SyntaxError, ValueError):
                continue
            for node in ast.walk(tree):
                if not isinstance(node, ast.ClassDef):
                    continue
                model_type: str | None = None
                defaults: dict[str, Any] = {}
                for statement in node.body:
                    if isinstance(statement, ast.Assign):
                        targets = [
                            t.id for t in statement.targets if isinstance(t, ast.Name)
                        ]
                        if "model_type" in targets:
                            try:
                                model_type = str(ast.literal_eval(statement.value))
                            except (ValueError, TypeError, SyntaxError):
                                model_type = None
                        continue
                    if not isinstance(statement, ast.AnnAssign):
                        continue
                    target = statement.target
                    if not isinstance(target, ast.Name) or statement.value is None:
                        continue
                    try:
                        value = ast.literal_eval(statement.value)
                    except (ValueError, TypeError, SyntaxError):
                        continue
                    if not isinstance(value, (bool, int, float, str, type(None))):
                        continue
                    defaults[target.id] = value
                # A class that does not say which config it is cannot be placed.
                if model_type and defaults:
                    seen.setdefault(model_type, {}).update(defaults)
    return seen


def declared_config_overrides(paths: Iterable[str | Path]) -> dict[str, Any]:
    """Values the model's own code writes BACK onto the config it is given.

    A checkpoint records what the model was ASKED for; the model's ``__init__``
    can overrule it, and then the value in ``config.json`` is not the value the
    forwards read. Kimi-K3 overwrites whatever attention implementation it is
    handed -- logging that it is ignoring the request -- and leaves nothing in
    the checkpoint to say so, so every branch keyed on that attribute resolved
    against a value the model had already discarded.

    This is the counterpart of :func:`declared_config_defaults`: that one fills
    a key the checkpoint states NOWHERE, this one replaces a key the model
    states for itself. So unlike a default, an override is MEANT to shadow --
    including a value a sub-config stores, which is exactly what the model
    overwrote.

    Taken only when every assignment to the attribute agrees on one literal. A
    model that sets an attribute conditionally has not forced it, and picking an
    arm would resolve branches against a value the model may never hold. An
    attribute written once in each arm of an if/else with the SAME literal is
    forced, which is how this is usually spelled.
    """
    assigned: dict[str, set[Any]] = {}
    for directory in {Path(path).parent for path in paths}:
        try:
            candidates = sorted(directory.glob("*.py"))
        except OSError:
            continue
        for candidate in candidates:
            try:
                tree = ast.parse(candidate.read_text(encoding="utf-8"))
            except (OSError, SyntaxError, ValueError):
                continue
            for node in ast.walk(tree):
                if not isinstance(node, ast.Assign):
                    continue
                try:
                    value = ast.literal_eval(node.value)
                except (ValueError, TypeError, SyntaxError):
                    continue
                if not isinstance(value, (bool, int, float, str)):
                    continue
                for target in node.targets:
                    attribute = _config_attribute_target(target)
                    if attribute is not None:
                        assigned.setdefault(attribute, set()).add(value)
    return {
        attribute: next(iter(values))
        for attribute, values in assigned.items()
        if len(values) == 1
    }


def _config_attribute_target(target: ast.AST) -> str | None:
    """The config attribute an assignment target writes, if it writes one.

    Recognised structurally: an attribute of the name the model holds its config
    under -- the ``config`` the constructor is handed, or ``self.config`` once it
    has been kept. Anything else assigns to some other object.
    """
    if not isinstance(target, ast.Attribute):
        return None
    owner = target.value
    if isinstance(owner, ast.Name) and owner.id == "config":
        return target.attr
    if (
        isinstance(owner, ast.Attribute)
        and owner.attr == "config"
        and isinstance(owner.value, ast.Name)
        and owner.value.id == "self"
    ):
        return target.attr
    return None


def apply_config_attribute_aliases(
    overlay: dict[str, Any], declared: dict[str, str] | None = None
) -> dict[str, Any]:
    """Backfill the canonical names a sub-config answers to but does not store.

    *declared* is what the model's own config classes say
    (:func:`declared_config_aliases`). Each canonical name absent (or falsy)
    from *overlay* is populated from the key the model says holds it, so that
    merging a nested sub-config (a ``vision_config`` storing ``num_heads``) onto
    a parent defining the canonical name (text ``num_attention_heads``) lets the
    overlay shadow the parent instead of the parent leaking through.

    The input is left unchanged. With nothing declared this is a copy: a model
    that renames nothing needs no backfill.
    """
    resolved = dict(overlay)
    for canonical, key in (declared or {}).items():
        if resolved.get(canonical):
            continue
        value = resolved.get(key)
        if value:
            resolved[canonical] = value
    return resolved


def _paths_from_model_index(config: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    for key, value in config.items():
        if not key.startswith("_") and isinstance(value, list) and len(value) >= 3:
            subfolder = (
                value[2].get("subfolder") if isinstance(value[2], dict) else None
            )
            if subfolder:
                paths.append(f"{subfolder.rstrip('/')}/config.json")

    for entry in config.values():
        if isinstance(entry, str) and entry.endswith("model_index.json"):
            paths.append(entry.replace("model_index.json", "config.json"))
        if isinstance(entry, dict):
            for sub in entry.values():
                if isinstance(sub, str) and sub.endswith("model_index.json"):
                    paths.append(sub.replace("model_index.json", "config.json"))
    return paths


def _list_repo_config_paths(model_id: str, revision: str | None = None) -> list[str]:
    from huggingface_hub import list_repo_files

    return [
        path
        for path in list_repo_files(model_id, revision=revision)
        if path.endswith("config.json")
    ]


def _download_config(
    model_id: str, config_path: str, revision: str | None = None
) -> Path:
    from TraceLens.ModelUtils.source import is_weight_file

    if is_weight_file(config_path):
        raise ValueError(f"Refusing to download weight file {config_path}")
    from huggingface_hub import hf_hub_download

    # When a revision is given the config must come from it, not from the head:
    # a config read at ``main`` can name dimensions that revision's modeling
    # code does not have.
    return Path(hf_hub_download(model_id, config_path, revision=revision))


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _local_config_candidates(root: Path) -> list[Path]:
    return sorted(root.glob("**/config.json"))


def discover_remote_config(
    model_id: str, revision: str | None = None
) -> tuple[dict[str, Any], str]:
    """Find and load the best config.json for a remote HF checkpoint."""
    candidates: list[str] = []

    try:
        candidates.append("config.json")
        root_index = _download_config(model_id, "model_index.json", revision)
        index_config = _load_json(root_index)
        candidates.extend(_paths_from_model_index(index_config))
    except Exception:
        pass

    try:
        repo_configs = _list_repo_config_paths(model_id, revision)
    except Exception as exc:
        raise FileNotFoundError(
            f"Could not list files for Hugging Face checkpoint `{model_id}`: {exc}"
        ) from exc

    for path in repo_configs:
        if path not in candidates:
            candidates.append(path)

    if not candidates:
        raise FileNotFoundError(f"No config.json files found in `{model_id}`")

    ranked: list[tuple[int, str, dict[str, Any]]] = []
    errors: list[str] = []

    for path in candidates:
        try:
            local_path = _download_config(model_id, path, revision)
            config = _load_json(local_path)
            score = _score_config_content(config, path)
            ranked.append((score, path, config))
        except Exception as exc:
            errors.append(f"{path}: {exc}")

    if not ranked:
        detail = "; ".join(errors[:3])
        raise FileNotFoundError(
            f"Could not load any config.json from `{model_id}`. {detail}"
        )

    ranked.sort(key=lambda item: item[0], reverse=True)
    _, best_path, best_config = ranked[0]
    label = f"hf://{model_id}/{best_path}"
    return normalize_config(best_config, source_label=label), label


def discover_local_config(root: Path) -> tuple[dict[str, Any], str]:
    """Find and load the best config.json under a local checkpoint directory."""
    if root.is_file():
        config = _load_json(root)
        label = str(root.resolve())
        return normalize_config(config, source_label=label), label

    direct = root / "config.json"
    if direct.is_file():
        config = _load_json(direct)
        label = str(direct.resolve())
        return normalize_config(config, source_label=label), label

    candidates = _local_config_candidates(root)
    if not candidates:
        raise FileNotFoundError(f"No config.json files found under {root}")

    ranked: list[tuple[int, Path, dict[str, Any]]] = []
    for path in candidates:
        rel = str(path.relative_to(root))
        config = _load_json(path)
        score = _score_config_content(config, rel)
        ranked.append((score, path, config))

    ranked.sort(key=lambda item: item[0], reverse=True)
    _, best_path, best_config = ranked[0]
    label = str(best_path.resolve())
    return normalize_config(best_config, source_label=label), label


def load_checkpoint_config(
    checkpoint: str | Path,
    *,
    config_path: str | None = None,
    revision: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Load config for a HF checkpoint id, optional subpath, or local directory.

    ``revision`` reads a hub checkpoint at one fixed commit; unset, it reads the
    head, which is what an export wants.
    """
    if config_path:
        path = Path(config_path)
        checkpoint_path = Path(checkpoint)

        if path.is_file():
            config = _load_json(path)
            return normalize_config(config, source_label=str(path.resolve())), str(
                path.resolve()
            )

        if checkpoint_path.is_dir():
            resolved = checkpoint_path / config_path
        else:
            resolved = _download_config(str(checkpoint), config_path, revision)

        if not resolved.is_file():
            raise FileNotFoundError(f"Config path not found: {config_path}")
        config = _load_json(resolved)
        label = (
            str(resolved.resolve())
            if resolved.exists()
            else f"hf://{checkpoint}/{config_path}"
        )
        return normalize_config(config, source_label=label), label

    path = Path(checkpoint).expanduser()
    if path.is_dir():
        return discover_local_config(path)

    if path.is_file():
        return discover_local_config(path)

    try:
        downloaded = _download_config(str(checkpoint), "config.json", revision)
        config = _load_json(downloaded)
        label = f"hf://{checkpoint}/config.json"
        return normalize_config(config, source_label=label), label
    except Exception:
        return discover_remote_config(str(checkpoint), revision)


# The constants of a run without ``--model``: every lookup is None.
NO_TRACE_CONSTANTS = TraceConstants()


def model_constant_arg(item: str) -> str:
    """argparse ``type`` for ``--model-constant``: rejects a malformed item or an
    unknown key as a usage error, before any trace is loaded."""
    try:
        TraceConstants.parse_overrides([item])
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    return item
