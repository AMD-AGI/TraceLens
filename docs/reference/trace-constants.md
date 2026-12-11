<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

See LICENSE for license information.
-->

# TraceLens model constants for performance models
```{meta}
:description: Reference for the model architecture constants TraceLens performance models read from a model's Hugging Face config, including the --model argument, the available constants, lookup order, and the missing-constants trace check.
:keywords: TraceLens, model constants, TraceConstants, --model, Hugging Face config, config.json, performance model, roofline, head_dim, sliding_window, index_topk, kv_lora_rank, DeepSeek-V4, Qwen3-Next, ROCm, AMD Instinct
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

The following tools accept the model:

| Tool | How to pass it |
|------|----------------|
| `TraceLens_generate_perf_report_pytorch` | `--model` |
| `TraceLens_generate_perf_report_pytorch_inference` | `--model` |
| `TraceLens_generate_perf_report_from_config` | Top-level `model` key in the run YAML. |
| `TraceLens_trace_index` | `--model` on `append` and `build`, for the reports it generates. |
| TraceLens analysis agent | Asked for in its setup step; a run YAML sets the top-level `model` key. With a model given, the agent's model identification uses it as the model name. |
| Performance model validator (`validate_perf_model/validator.py`) | `--model`. Pass the same value the report used, since `--cases` runs compare against the report's numbers. |

## Available constants

All constants live in the `TraceConstants` class in `TraceLens/ModelUtils/config_resolve.py`.
Each constant is a class attribute naming the `config.json` key that holds the value. When
checkpoints store one value under different names, the attribute is a tuple of them, preferred
first (`SLIDING_WINDOW` reads `sliding_window`, then `sliding_window_size`), and every read takes
the first key the config states. An instance of `TraceConstants` wraps one model config: the
performance models get one built from `--model`, and the model extractor and the roofline
projection wrap the config they already hold, so every module reads the same keys the same way.
The class also holds the other model-architecture keys the extractor and the projection read (MLA
and indexer widths, biases, layer types, MoE and MTP sizes). The table lists the constants
performance models read.

| Constant | Config key | Description |
|----------|------------|-------------|
| `TraceConstants.HEAD_DIM` | `head_dim` | Attention head dimension. |
| `TraceConstants.QK_ROPE_HEAD_DIM` | `qk_rope_head_dim` | Rotary part of the query and key head dimension. |
| `TraceConstants.KV_LORA_RANK` | `kv_lora_rank` | MLA latent (compressed KV) dimension. |
| `TraceConstants.NUM_ATTENTION_HEADS` | `num_attention_heads` | Number of query heads in the whole model. |
| `TraceConstants.SLIDING_WINDOW` | `sliding_window`, else `sliding_window_size` | Sliding-window attention size. |
| `TraceConstants.INDEX_TOPK` | `index_topk` | Sparse-attention index budget (top-k selected slots). |
| `TraceConstants.LINEAR_NUM_KEY_HEADS` | `linear_num_key_heads` | Key heads of a gated delta network layer. |
| `TraceConstants.LINEAR_NUM_VALUE_HEADS` | `linear_num_value_heads` | Value heads of a gated delta network layer. |

A constant counts as stated when the config holds a number or a boolean for its key. `TraceConstants.get` returns a number as an integer (a numeric string is accepted) and `true` / `false` as a boolean. A missing key, a list or any other value returns `None`. `TraceConstants.read` returns the raw value, lists included.

## How performance models use the constants

A performance model that reads constants declares them in a `TRACE_CONSTANTS` class attribute. TraceLens passes the constants to every performance model whose constructor accepts a `trace_constants` argument. For each value, the model looks in this order:

1. The operation's own event arguments: its `Input Dims`, `Concrete Inputs`, or an argument a pseudo-op injector added.
2. The model config.
3. Otherwise, the operation reports no performance numbers.

No performance model falls back to a hardcoded model value.

To add a constant, add a class attribute to `TraceConstants` (unless one already names the key), list it in the performance model's `TRACE_CONSTANTS`, and read it with `self.trace_constants.get(TraceConstants...)`.

## Missing-constants check

After the report is built, the `_check_trace_constants_available` trace check finds the performance model of every operation in the trace and compares the constants it needs with the constants the run has. If any are missing, the report prints a warning:

- Without `--model`, the warning asks you to pass it.
- With `--model`, the warning names the config that lacks the keys.

The check's entry in `trace_checks.json` also has a `details` field that lists each affected operation and the config keys it is missing. For more information, see [TraceLens trace quality checks](trace-quality.md).

## Related topics

- [Generate a PyTorch performance report](../how-to/generate-perf-report-pytorch.md)
- [Generate a PyTorch inference performance report](../how-to/generate-perf-report-pytorch-inference.md)
- [TraceLens trace quality checks](trace-quality.md)
- [API reference](api-reference.md)
