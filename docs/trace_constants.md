# Model and Runtime Constants for Perf Models (`TraceConstants`)

Perf models for synthetic ops, and for ops missing input arguments, need values the op itself does
not carry: properties of the model (head dim, sliding window, ...) and of how it was served (tensor
parallel size, KV cache dtype). `TraceConstants` reads them from the model's Hugging Face config and
the run's benchmark config instead of hardcoding them in the perf model.

## The problem

Perf models require the op's problem dimensions (M/N/K, heads, head_dim, experts, top_k, dtypes, …). Today most perf
models read those from the **op's own** `args["Input Dims"]` / `Input type` as well as other secondary options:

| Mechanism | Where | What it carries |
|---|---|---|
| **Op args** | `get_param_details(event)` reads `event["args"]` | the op's own shapes/dtypes |
| **Annotation back-fill** | `_propagate_annotation_to_synthetic_ops` | per-step token aggregates |
| **Pseudo-op injection** | `Trace2Tree/extensions/*`, wired in `pseudo_ops_registry` | parent shapes / perf-meta copied to children |
| **Matcher registry** | `register_perf_model_matcher` in `torch_op_mapping` | which class models a generated kernel name |

## The gap

These mechanisms cover the op itself and its enclosing annotation. A value that is a property of
the model (sliding window, sparse-attention index budget, head dim, rope dim, ...) or of the launch
(tensor parallel size, KV cache dtype) is not in any of them, so perf models hardcoded it, often as
one model's value, a table keyed by a model name, or an environment variable.

## `TraceConstants`

`TraceLens/PerfModel/trace_constants.py` defines one class per constant. A `ModelConstant` names
the `config.json` key it reads; a `RuntimeConstant` names the `BenchmarkConfig` field it reads.

| Class | Kind | Read from |
|---|---|---|
| `HeadDim` | model | `head_dim` |
| `QkRopeHeadDim` | model | `qk_rope_head_dim` |
| `KvLoraRank` | model | `kv_lora_rank` |
| `NumAttentionHeads` | model | `num_attention_heads` |
| `SlidingWindow` | model | `sliding_window` |
| `IndexTopK` | model | `index_topk` |
| `LinearNumKeyHeads` | model | `linear_num_key_heads` |
| `LinearNumValueHeads` | model | `linear_num_value_heads` |
| `TensorParallel` | runtime | `tp`: `agentx.resolved.tp`, else `envs.TP` |
| `KVCacheDtype` | runtime | `kv_cache_dtype`: `--kv-cache-dtype` in the server launch arguments |

### Sources

- **Model constants** come from the model's `config.json`, loaded through
  `TraceLens.ModelUtils.config_resolve.load_checkpoint_config`, the loader the Model Explorer and
  roofline projection use. Only `config.json` is read: no weights and no modeling code; a
  multimodal wrapper's `text_config` is flattened first.
- **Runtime constants** come from the run's Magpie / InferenceX benchmark config, read by
  `TraceLens.TraceUtils.utils.benchmark_config.BenchmarkConfig`. It accepts both the config a user
  writes (everything under `benchmark:`) and the `config.yaml` Magpie writes next to `torch_trace`
  (flat, with what an AgentX recipe launched under `agentx.resolved`). The triage and model
  bring-up agents read benchmark configs through the same class.

The perf reports take both:

```bash
TraceLens_generate_perf_report_pytorch_inference \
  --profile_json_path trace.json.gz \
  --benchmark_config <run>/config.yaml \   # runtime constants, and the model it names
  --model <hf-model-id>                    # optional: overrides the model; or a checkpoint dir / config.json
```

`--benchmark_config` alone also supplies the model constants: the config names the model (its local
`MODEL_PATH` when that exists, else the Hugging Face id), and that model's `config.json` is loaded.
`--model` alone supplies model constants only. Runtime constants come only from a benchmark config;
there are no per-constant flags and nothing is read from the trace. In the YAML report runner
(`TraceLens_generate_perf_report_from_config`) both are top-level keys, `model` and
`benchmark_config`.

`TraceConstants.load(model, benchmark_config)` builds the constants once per report;
`TreePerfAnalyzer(trace_constants=...)` passes them to every perf model whose `__init__` declares a
`trace_constants` argument (`InferenceAttention` and its subclasses do).

### Perf models read constants and abstain without them

A perf model lists the classes it reads in `TRACE_CONSTANTS` and reads each with `get`, which
returns `None` when the config does not state it; the model then reports no perf:

```python
from TraceLens.PerfModel.trace_constants import IndexTopK, SlidingWindow

TRACE_CONSTANTS = (SlidingWindow, IndexTopK)

def get_param_details(self, event):
    ...
    window = args.get("v4_window") or self.trace_constants.get(SlidingWindow)
    index_topk = args.get("v4_index_topk") or self.trace_constants.get(IndexTopK)
    if window is None or index_topk is None:
        return InferenceAttention.no_perf_param_details()
```

A value the op itself carries (its `Input Dims`, an event arg an injector stamped, a dimension
parsed from the kernel name) comes first; a constant fills in only what the op cannot. No perf
model falls back to a hardcoded model or runtime value. One documented engine default remains:
an unset or `auto` KV cache dtype is the model's bf16 activation dtype.

`TRACE_CONSTANTS` also feeds the report's trace check, which warns when a trace's ops use perf
models whose constants the run does not have, and names the flag that supplies them (`--model`
for model constants, `--benchmark_config` for runtime constants).

### Adding a constant

Add a `ModelConstant` subclass with its `CONFIG_KEY`, or a `RuntimeConstant` subclass with its
`RUN_FIELD` (adding the field to `BenchmarkConfig` if it is new), then list it in the perf model's
`TRACE_CONSTANTS` and read it with `get`. Nothing else needs registering.

## Out of scope

- **Expert parallel size.** The MoE perf models count `topk` experts per token. Whether that
  over-counts under EP depends on whether the framework dispatches tokens before the op, which
  differs between engines; it needs EP > 1 traces to model and verify.
- **Pseudo-op injectors.** Injectors run while the tree is built, before perf models exist, and
  do not read `TraceConstants`.
- **Values neither config states**, such as the DeepSeek-V4 CSA / HCA compression strides and the
  FP8 KV record size, which depend on the kernel's cache layout.
