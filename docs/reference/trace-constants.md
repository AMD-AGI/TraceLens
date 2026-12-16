<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

See LICENSE for license information.
-->

# TraceLens model constants for performance models
```{meta}
:description: Reference for the model architecture constants TraceLens performance models read from a model's Hugging Face config, including the --model and --model-constant arguments, the available constants, lookup order, and the missing-constants trace check.
:keywords: TraceLens, model constants, TraceConstants, --model, --model-constant, Hugging Face config, config.json, performance model, roofline, head_dim, sliding_window, index_topk, kv_lora_rank, DeepSeek-V4, Qwen3-Next, ROCm, AMD Instinct
```

Some performance models need values that describe the model rather than the operation: head
dimension, rope dimension, sliding-window size, etc.. Trace events often don't record these and without them those operations lack roofline information.

TraceLens reads these model architecture constants from the traced model's Hugging Face `config.json`. This topic describes how to supply the model, which constants are available, how performance models use them, and how TraceLens reports operations whose constants are missing.

## Supply the model

Pass the traced model with `--model`. It accepts a Hugging Face model id, a local checkpoint directory, or a path to a `config.json`.

```bash
TraceLens_generate_perf_report_pytorch_inference \
    --profile_json_path trace.json.gz \
    --model <hf-model-id>
```

TraceLens loads the config once per report, with the same loader as the Model Explorer and roofline projection tools. Only `config.json` is read: no weights and no modeling code. For a multimodal model, the language model's `text_config` is used.

## Supply constants directly

Pass individual constants with `--model-constant KEY=VALUE`, where `KEY` is the constant's `config.json` key (see [Available constants](#available-constants)). Repeat the flag for each constant.

```bash
TraceLens_generate_perf_report_pytorch_inference \
    --profile_json_path trace.json.gz \
    --model <hf-model-id> \
    --model-constant qk_rope_head_dim=64 \
    --model-constant is_causal=true
```

- With `--model`, a constant passed with `--model-constant` overrides the same constant from the config. Constants you don't pass still come from the config.
- Without `--model`, the run has only the constants you pass.
- `KEY` can be any of a constant's config keys. `sliding_window_size=256` and `sliding_window=256` both set `TraceConstants.SLIDING_WINDOW`, whichever key the config stores it under.
- `VALUE` is read as JSON, so `64`, `true` and `false` mean what they do in `config.json`. Any other text is kept as a string (`torch_dtype=bfloat16`).

In a `TraceLens_generate_perf_report_from_config` run YAML, set `model_constants` to a mapping of config keys to values, at the top level for every job or on a job:

```yaml
model: <hf-model-id>
model_constants:
  qk_rope_head_dim: 64
  is_causal: true
```

The following tools accept the model:

| Tool | How to pass it |
|------|----------------|
| `TraceLens_generate_perf_report_pytorch` | `--model`, `--model-constant` |
| `TraceLens_generate_perf_report_pytorch_inference` | `--model`, `--model-constant` |
| `TraceLens_generate_perf_report_from_config` | `model` and `model_constants` keys in the run YAML, at the top level or on a job. |
| `TraceLens_trace_index` | `--model` and `--model-constant` on `append` and `build`, for the reports it generates. |
| TraceLens analysis agent | Asked for in its setup step; a run YAML sets the `model` and `model_constants` keys. With a model given, the agent's model identification uses it as the model name. |
| Performance model validator (`validate_perf_model/validator.py`) | `--model`, `--model-constant`. Pass the same values the report used, since `--cases` runs compare against the report's numbers. |

## Available constants

All constants live in the `TraceConstants` class in `TraceLens/ModelUtils/config_resolve.py`.
Each constant is a class attribute naming the `config.json` key that holds the value. When
checkpoints store one value under different names, the attribute is a tuple of them, preferred
first (`SLIDING_WINDOW` reads `sliding_window`, then `sliding_window_size`), and every read takes
the first key the config states. An instance of `TraceConstants` wraps one model config: the
performance models get one built from `--model`, and the model extractor and the roofline
projection wrap the config they already hold, so every module reads the same keys the same way.

Performance models currently read `HEAD_DIM`, `QK_ROPE_HEAD_DIM`, `KV_LORA_RANK`,
`NUM_ATTENTION_HEADS`, `SLIDING_WINDOW`, `INDEX_TOPK`, `LINEAR_NUM_KEY_HEADS`,
`LINEAR_NUM_VALUE_HEADS` and `MOE_INTERMEDIATE_SIZE`. The model extractor and the roofline
projection read the rest. The table follows the grouping in the class.

| Config key | Constant | Description |
|------------|----------|-------------|
| **Attention (performance models)** | | |
| `head_dim` | `TraceConstants.HEAD_DIM` | Attention head dimension. |
| `qk_rope_head_dim` | `TraceConstants.QK_ROPE_HEAD_DIM` | Rotary part of the query and key head dimension. |
| `kv_lora_rank` | `TraceConstants.KV_LORA_RANK` | MLA latent (compressed KV) dimension. |
| `num_attention_heads` | `TraceConstants.NUM_ATTENTION_HEADS` | Number of query heads in the whole model. |
| `sliding_window`, else `sliding_window_size` | `TraceConstants.SLIDING_WINDOW` | Sliding-window attention size. |
| `index_topk` | `TraceConstants.INDEX_TOPK` | Sparse-attention index budget (top-k selected slots). |
| `linear_num_key_heads` | `TraceConstants.LINEAR_NUM_KEY_HEADS` | Key heads of a gated delta network layer. |
| `linear_num_value_heads` | `TraceConstants.LINEAR_NUM_VALUE_HEADS` | Value heads of a gated delta network layer. |
| **Attention widths** | | |
| `num_key_value_heads` | `TraceConstants.NUM_KEY_VALUE_HEADS` | Number of key and value heads (grouped-query attention). |
| `q_lora_rank` | `TraceConstants.Q_LORA_RANK` | MLA query latent (compressed query) dimension. |
| `qk_nope_head_dim` | `TraceConstants.QK_NOPE_HEAD_DIM` | Non-rotary part of the MLA query and key head dimension. |
| `v_head_dim` | `TraceConstants.V_HEAD_DIM` | Value head dimension. |
| `index_n_heads`, else `index_head_number` | `TraceConstants.INDEX_N_HEADS` | Heads of the sparse-attention indexer. |
| `index_head_dim` | `TraceConstants.INDEX_HEAD_DIM` | Head dimension of the sparse-attention indexer. |
| `d_rel` | `TraceConstants.D_REL` | Width of the relative-position attention term. |
| `rel_extent` | `TraceConstants.REL_EXTENT` | Number of relative positions the relative-position term covers. |
| **Attention behavior and layer layout** | | |
| `local_layer_ids` | `TraceConstants.LOCAL_LAYER_IDS` | Indices of the layers that use local (sliding-window) attention. |
| `layer_types` | `TraceConstants.LAYER_TYPES` | Per-layer attention type (for example `full_attention` or `sliding_attention`). |
| `qk_norm`, else `use_qk_norm` | `TraceConstants.QK_NORM` | Whether queries and keys are normalized before attention. |
| `use_sliding_window` | `TraceConstants.USE_SLIDING_WINDOW` | Whether sliding-window attention is enabled. |
| `max_window_layers` | `TraceConstants.MAX_WINDOW_LAYERS` | Number of layers that use sliding-window attention when it is enabled. |
| `is_causal`, else `causal` | `TraceConstants.IS_CAUSAL` | Whether attention is causal. |
| **Biases** | | |
| `attention_bias` | `TraceConstants.ATTENTION_BIAS` | Whether the attention projections have a bias. |
| `mlp_bias` | `TraceConstants.MLP_BIAS` | Whether the MLP projections have a bias. |
| `lm_head_bias`, else `head_bias` | `TraceConstants.LM_HEAD_BIAS` | Whether the language-model head has a bias. |
| **Model size, vocabulary and dtype** | | |
| `hidden_size` | `TraceConstants.HIDDEN_SIZE` | Hidden (model) dimension. |
| `num_hidden_layers` | `TraceConstants.NUM_HIDDEN_LAYERS` | Number of decoder layers. |
| `vocab_size` | `TraceConstants.VOCAB_SIZE` | Vocabulary size. |
| `tie_word_embeddings` | `TraceConstants.TIE_WORD_EMBEDDINGS` | Whether the language-model head shares the input embedding weights. |
| `image_token_id`, else `image_token_index`, else `image_token` | `TraceConstants.IMAGE_TOKEN_ID` | Token id of the image placeholder in a multimodal model. |
| `torch_dtype`, else `dtype` | `TraceConstants.TORCH_DTYPE` | Checkpoint dtype. transformers 4.56 and later save it as `dtype`. |
| **Positional encoding** | | |
| `max_position_embeddings` | `TraceConstants.MAX_POSITION_EMBEDDINGS` | Maximum sequence length the position encoding supports. |
| `position_embedding_type` | `TraceConstants.POSITION_EMBEDDING_TYPE` | Position encoding type (for example `absolute` or `nope`). |
| `rope_parameters` | `TraceConstants.ROPE_PARAMETERS` | Rotary embedding parameters. |
| `rope_scaling` | `TraceConstants.ROPE_SCALING` | Rotary embedding scaling settings. |
| `rope_theta` | `TraceConstants.ROPE_THETA` | Rotary embedding base frequency. |
| `alibi` | `TraceConstants.ALIBI` | Whether the model uses ALiBi position biases. |
| **Normalization** | | |
| `rms_norm_eps` | `TraceConstants.RMS_NORM_EPS` | RMSNorm epsilon. Its presence marks the model as using RMSNorm. |
| `layer_norm_eps` | `TraceConstants.LAYER_NORM_EPS` | LayerNorm epsilon. Its presence marks the model as using LayerNorm. |
| `post_norm` | `TraceConstants.POST_NORM` | Whether normalization follows each sublayer rather than preceding it. |
| **Mixture of experts** | | |
| `num_experts`, else `n_routed_experts`, else `moe_num_experts`, else `num_local_experts`, else `num_moe_experts` | `TraceConstants.NUM_EXPERTS` | Number of routed experts. |
| `num_experts_per_token`, else `num_experts_per_tok`, else `moe_k`, else `num_selected_experts`, else `top_k`, else `moe_top_k` | `TraceConstants.NUM_EXPERTS_PER_TOK` | Routed experts each token is sent to. |
| `num_shared_experts`, else `moe_num_shared_experts`, else `n_shared_experts` | `TraceConstants.NUM_SHARED_EXPERTS` | Number of shared (always active) experts. |
| **MoE and dense layer layout** | | |
| `first_k_dense_replace` | `TraceConstants.FIRST_K_DENSE_REPLACE` | Number of leading layers that use a dense MLP instead of MoE. |
| `moe_layer_freq` | `TraceConstants.MOE_LAYER_FREQ` | How often a layer is MoE: an interval, or a per-layer pattern. |
| `moe_layer_start_index` | `TraceConstants.MOE_LAYER_START_INDEX` | Index of the first MoE layer. |
| `moe_layer_interval` | `TraceConstants.MOE_LAYER_INTERVAL` | Interval between MoE layers. |
| `mlp_only_layers` | `TraceConstants.MLP_ONLY_LAYERS` | Indices of the layers that use a dense MLP instead of MoE. |
| `mlp_layer_types` | `TraceConstants.MLP_LAYER_TYPES` | Per-layer MLP type (dense or MoE). |
| **MLP activation** | | |
| `hidden_act`, else `activation_function` | `TraceConstants.HIDDEN_ACT` | MLP activation function. |
| `gated_ffn` | `TraceConstants.GATED_FFN` | Whether a GELU MLP is gated (GeGLU). |
| **MLP and MoE widths** | | |
| `intermediate_size` | `TraceConstants.INTERMEDIATE_SIZE` | MLP intermediate (hidden) dimension. |
| `dense_intermediate_size` | `TraceConstants.DENSE_INTERMEDIATE_SIZE` | Intermediate dimension of the dense MLP layers in a MoE model. |
| `moe_intermediate_size` | `TraceConstants.MOE_INTERMEDIATE_SIZE` | Intermediate dimension of each expert. Read by performance models. |
| **Short convolution** | | |
| `sconv_kernel_size`, else `conv_kernel_size`, else `short_conv_kernel_size`, else `linear_conv_kernel_dim` | `TraceConstants.SHORT_CONV_KERNEL_SIZE` | Kernel size of the short convolution in linear-attention and convolution layers. |
| **Multi-token prediction** | | |
| `num_mtp_layers`, else `num_nextn_predict_layers` | `TraceConstants.NUM_MTP_LAYERS` | Number of multi-token prediction layers. |

A constant counts as stated when the config, or a `--model-constant` value, holds a number or a boolean for its key. `TraceConstants.get` returns a number as an integer (a numeric string is accepted) and `true` / `false` as a boolean. A missing key, a list or any other value returns `None`. `TraceConstants.read` returns the raw value, lists included.

## How performance models use the constants

A performance model that reads constants declares them in a `TRACE_CONSTANTS` class attribute. TraceLens passes the constants to every performance model whose constructor accepts a `trace_constants` argument. For each value, the model looks in this order:

1. The operation's own event arguments: its `Input Dims`, `Concrete Inputs`, or an argument a pseudo-op injector added.
2. A value passed with `--model-constant`.
3. The model config.
4. Otherwise, the operation reports no performance numbers.

No performance model falls back to a hardcoded model value.

To add a constant, add a class attribute to `TraceConstants` (unless one already names the key), list it in the performance model's `TRACE_CONSTANTS`, and read it with `self.trace_constants.get(TraceConstants...)`.

## Missing-constants check

After the report is built, the `_check_trace_constants_available` trace check finds the performance model of every operation in the trace and compares the constants it needs with the constants the run has. If any are missing, the report prints a warning:

- Without `--model` or `--model-constant`, the warning asks you to pass the model or the constants.
- Otherwise, the warning names where the run's constants came from (the config, `--model-constant`, or both) and that they lack the keys.

The check's entry in `trace_checks.json` also has a `details` field that lists each affected operation and the config keys it is missing. For more information, see [TraceLens trace quality checks](trace-quality.md).

## Related topics

- [Generate a PyTorch performance report](../how-to/generate-perf-report-pytorch.md)
- [Generate a PyTorch inference performance report](../how-to/generate-perf-report-pytorch-inference.md)
- [TraceLens trace quality checks](trace-quality.md)
- [API reference](api-reference.md)
