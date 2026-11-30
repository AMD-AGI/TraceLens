<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

See LICENSE for license information.
-->

# PR description contract for perf-model PRs

Rule P13 checks the PR description against this contract. Each section must be present and agree with
the diff at head.

1. **Target.** The PR opens with:
   - the model or models, for example "DeepSeek-V4-Flash";
   - the workload: its type (LLM inference, training, world model, diffusion, ...), the phase or
     step where it applies (prefill / decode, forward / backward / optimizer, denoising step), and
     the sizes that set the shapes (batch, sequence or frame lengths, resolution, parallelism);
   - the environment: container image and tag, or the framework, PyTorch and ROCm/CUDA versions
     with commits; and the GPU arch.

   A model built to be generic says so and names the models it was checked on.
2. **Mapping table.** One row per op key in the diff:
   - the tree event name, as in the trace;
   - the implementation the event calls: the path, in the framework or vendor library at the
     stated version, of the function behind the op, for example the aiter Python file that
     registers the custom op, and the kernel source it launches;
   - the class;
   - whether the key is a real op, a pseudo op, a synthetic op or category-only;
   - the `Input Dims` slots the model reads;
   - the `Concrete Inputs` the model reads;
   - the shapes used in tests and validation.

   The rows match `models.txt` exactly: no missing keys and no extra ones.
3. **Per operation:**
   - **Pseudo op:** when the key is a pseudo op, say why the profiler event is the wrong unit to
     model and why a direct mapping, a category-only mapping or shape-profiler instrumentation does
     not work. Also name the report rows or analysis that read it, and include the result of the
     authoring skill's stability and cost check.
   - **Shape assumptions:** any value the model does not read from the event's `Input Dims`,
     `Input type` or `Concrete Inputs`. That covers a default, a constant, model geometry, a count
     derived from the annotation, or a value taken from a kernel name. For each, say why it is
     needed and what the model does when it does not hold.
   - **Hardware correlation:** one row per validated shape with the FLOPs ratio and the bytes
     ratio from hardware counters (measured over predicted), the validator's `match_status`, and
     the cause of each deviation. A missing validation is a gap the reviewer reports, not a
     section to skip.
4. **No absolute performance numbers.** No runtimes, time shares, TB/s or TFLOP/s anywhere in the
   description. Ratios and predicted or measured FLOPs and bytes are allowed.
5. **Current at head.** The description describes the head commit. Sections about code a revision
   removed, numbers from an earlier revision, and files the diff does not contain are removed.

Example of one operation's entry:

```markdown
### `sgl_kernel::fast_topk` -> `sgl_kernel_fast_topk` (real op)

Shape assumptions: the valid-score count comes from the step annotation (Σ lengths is not in
`Input Dims`). Used only when Σ sq equals the score rows, capped at rows × L; otherwise no-perf.

Hardware correlation:

| Shape | FLOPs ratio | Bytes ratio | match_status | Cause |
|---|---|---|---|---|
| score (32, 8192) fp32, topk 2048 | — | 1.06 | match | |
| score (32, 65536) fp32, topk 2048 | — | 2.64 | deviation-explained | multi-block path: two histogram passes and a workspace (topk.hip:141-159) |
```

## Template

Copy this into the PR and fill every section. Write "none" rather than deleting a section.

````markdown
## Target

Model: <model(s)>. <If the models are generic: "Generic; checked on <models>".>
Workload: <inference / training / world model / ...>; <phase or step: prefill, decode, forward,
backward, denoising, ...>; <sizes that set the shapes: batch, sequence or frame lengths,
resolution, parallelism>.
Environment: <container image:tag> or <framework version + commit>, PyTorch <version>,
<ROCm/CUDA version>, <GPU arch>.

## Mapping

| Tree event name (as in the trace) | Implementation | Class | Kind | Input Dims read | Concrete Inputs read | Shapes tested |
|---|---|---|---|---|---|---|
| `<cpu_op or kernel_shapes::/launcher_shapes:: name>` | `aiter/ops/<file>.py:<func>` -> `<kernel source>` | `<module>.<Class>` | real / pseudo / synthetic / category-only | `0 q [T,H,D]`, `1 kv [...]` | `topk=2048`, `scale` | `T=32,8192; H=64; bf16` |

Mapped in: <file>.

Why this level: <framework op / launcher_shapes:: / kernel_shapes:: / synthetic, and why no
higher-level name carries the shapes>.
Wrapper ops above these events, and whether their children are modeled: <none / list>.
Core files changed (`tree_perf.py`, `perf_model.py`, `torch_op_mapping.py`, `utils.py`): <none / why>.

## Per operation

### `<event name>` -> `<Class>` (<kind>)

**Source.** <framework binding path> -> <kernel name and source path>.

**Signature and Input Dims.** Slots in the binding's argument order:

```
0  <name>  [<shape>]  <dtype>   <input/output, meaning>
1  ...
```

Values not read from the event (defaults, constants, kernel template parameters, annotation
fields, shape-copy extensions): <none / one line each: value, source, why needed, behaviour when it
does not hold>.

**FLOPs.** `<equation>` <one line on what is counted, e.g. QK and PV per selected key>.

**Bytes.** One term per tensor, stored shape × stored dtype:

```
read  <tensor> = <expression>
write <tensor> = <expression>
```

**Pseudo op only.** Why the profiler event is the wrong unit; why a direct mapping, a category-only
mapping or the shape profiler does not work; the report rows that read it; the stability and cost
check result.

**Synthetic-op or kernel-name key only.** Why no framework or shape-profiler op carries the shapes;
where the row's `Input Dims` come from; which parts of the kernel name can change (template,
autotune suffix); that the parent CPU op is not also modeled; what replaces the mapping once an op
is registered.

**Hardware validation.** validate-perf-model, hardware counters, same environment as Target. Ratios
are measured / predicted. No runtimes.

| Shape | FLOPs ratio | Bytes ratio | match_status | Deviation cause |
|---|---|---|---|---|
| <decode / prefill / each dtype / both sides of each kernel-path switch> | | | | |

## Tests

<test file>: <N> tests. <What they check: expected values derived from the equations, not copied
from the model's output.>

## Limitations

<Variants not modeled and what the model returns for them (no-perf / approximate, with the error).>
````
