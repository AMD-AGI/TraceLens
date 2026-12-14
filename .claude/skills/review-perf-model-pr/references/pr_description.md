<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

See LICENSE for license information.
-->

# PR description contract for perf-model PRs

Rule P13 checks the PR description against this contract. Fill every section of the
[template](#template) and write "none" rather than deleting one. Beyond the template:

- **Target** covers any workload type (inference, training, world model, diffusion, ...), its phase
  or step, and the sizes that set the shapes. A model built to be generic says so and names the
  models it was checked on.
- **Mapping** has one row per op key in the diff, matching `models.txt` exactly. Implementation is
  the path, at the stated version, of the function behind the op (for example the aiter Python
  file that registers the custom op) and the kernel source it launches.
- **Hardware validation** covers every variant rule P11 requires. A missing validation is a gap the
  reviewer reports, not a section to skip.
- **No absolute performance numbers:** no runtimes, time shares, TB/s or TFLOP/s. Ratios and
  predicted or measured FLOPs and bytes are allowed.
- **Current at head:** no sections about removed code, numbers from earlier revisions, or files the
  diff does not contain.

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
