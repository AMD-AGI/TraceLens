<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

See LICENSE for license information.
-->

# Perf-model review rules

Rules for the `review-perf-model-pr` skill. They apply per op key and per class in `models.txt`, and
only to lines the PR adds or changes.

The authoring skill (`TraceLens/Agent/PerfModel/skills/perf-model-generate`) and the validation skill
(`TraceLens/Agent/PerfModel/skills/validate-perf-model`) are the source of truth for how a perf model is
written and validated. Where a rule names an **Owner** section, that section decides what is correct;
the rule only says how the review checks it. When an owner section and a rule disagree, the owner wins
and the disagreement goes on the card as a note for the skill maintainers, not as a finding against
the PR.

Every rule cites the PR it was learned from. Each rule also says when it must stay silent.

## Index

| The diff... | Read |
|---|---|
| adds or changes a mapping key, matcher or category pattern | P1 P2 P9 P14 P22 |
| maps a `(Synthetic Op)`, kernel-name or `kernel_shapes::` key to a class | P1 P22 P23 |
| adds or changes `flops()`, `bytes()`, `get_param_details` or a precision method | P3 P5 P6 P7 P8 P15 P16 P18 P19 |
| adds a backward model or a `*_bwd` category | P17 |
| adds class-level state (a cache, a registry, a counter) | P20 |
| adds a class or changes a docstring | P4 P16 |
| adds an injector, a `pseudo_*` key, or edits `TraceLens/Trace2Tree/extensions/` | P10 P12 |
| adds a model for a mixed or large fused op (MoE megakernels, multi-stage ops) | P10 P22 |
| edits core files (`tree_perf.py`, `perf_model.py`, `torch_op_mapping.py`, `utils.py`) | P9 P10 |
| any perf-model change | P11 P13 P21 |

---

### P1 -- The key is a CPU op name
**Owner:** perf-model-generate reference.md, Register ("Key the mapping on the CPU op name").
The key appears as a `cpu_op` `name` in a trace, or is a registered pseudo op with an injector. It is
not a kernel name, not a `hip*Launch*->` or `hipGraphLaunch->` name, and not a `(Synthetic Op)` name
mapped to a class.
- A `<launcher>-><kernel> (Synthetic Op)` row copies the args of its parent (`_create_synthetic_op`
  in `tree_perf.py`). A `hipModuleLaunchKernel->` prefix means no CPU op encloses the launch, so the
  row has no `Input Dims` and the model never fires. Check for a Trace2Tree extension that copies
  shapes onto the launcher (for example `mla_v4_stage2_shapes.py`). If there is none, the fix is the
  generic shape profiler's `kernel_shapes::<kernel>` or `launcher_shapes::<launcher>` CPU op. Check
  its operand order with a profiler probe, not the PR's assumed layout.
- A shape-profiler CPU op is a real op. A class or docstring that calls it "synthetic" or
  "backfilled" is a P4 finding.
- A substring or `.*name` matcher must not match unrelated names. Test it with a made-up name that
  contains the substring.

**Silent when:** `class_of_key` in `models.txt` is `real` or `pseudo` and the name is greppable in a
trace or in the injector that creates it. A `(Synthetic Op)` key mapped to a category string is
allowed. A `(Synthetic Op)` key mapped to a class is allowed when a shape-copy extension gives it
`Input Dims`, and the docstring names that extension.
**Source:** #1143 ("Are these kernel names or CPU op names?"), #1207 (`hipModuleLaunchKernel->`
prefixes), #1292 ("`hipModuleLaunchKernel->*` (Synthetic Op) do not get any shapes"; use the
generic shape profiler), #1228 (shape-profiler ops named `*_synthetic`; `.*_dense_partial` matches
any name containing it), #1284 (stage-2 synthetic op is shaped by `mla_v4_stage2_shapes`).
**Report:** `P1 <file>:<line> -- key <key> is a <kernel/launch/synthetic> name, not a CPU op` or
`P1 <file>:<line> -- synthetic key <key> has no Input Dims; use <kernel_shapes::...>`

### P2 -- The model holds for every caller
**Owner:** perf-model-generate reference.md, EP3 (shared kernels) and Register (generic keys).
For a generic or shared key (`aten::*`, or a kernel several models or modes call), list the callers
in SGLang, vLLM, aiter and ATOM (grep the installed sources). The model must hold for each, or guard
the ones it does not cover with no-perf. A name and mode that disagree (a "prefill" op modeled as
decode) must be explained in the docstring.
**Silent when:** grep finds a single caller, and the docstring's Options name the modes it covers.
**Source:** #1176 (`aten::topk` mapped to a DSv4 indexer class), #1206 (`mla_sparse_prefill` modeled
with decode fields), #1207 (indexer heads assumed from one model).
**Report:** `P2 <file>:<line> -- <key> has callers <list> the model does not hold for`

### P3 -- Model the operation, not the kernel
**Owner:** perf-model-generate SKILL.md, Rules; reference.md Step 5 ("kernel artifact").
No tile, block, padding, matrix-instruction size or split-K terms in `flops()` or `bytes()`.
For memory-bound ops (routing, sorting, scatter/gather, copies), keep FLOPs minimal. Bytes are what
the roofline uses, so assumptions that only feed the FLOPs count are findings.
**Silent when:** the padded tensor is part of the op's contract (a padded output the caller
receives), and the docstring says so.
**Source:** #1203 ("Tiling is an artifact of the kernel, not the operation"; `_pad_mfma_m`), #767
("we do not want to make too many assumptions for counting FLOPs" for memory-bound routing ops).
**Report:** `P3 <file>:<line> -- <tile/padding term> models the kernel, not the operation`

### P4 -- Docstring contract
**Owner:** perf-model-generate reference.md, "Perf model class docstring template (required)".
Check each registered class against that template: the first line names the profiler op, then the
reference implementation path, what the operation does, an annotated signature (index, input or
output, shape, dtype, scalar meaning), Options (shape variants, allowed values, dtypes, and which ones
are covered), the FLOPs equation, and the bytes equation with one term per tensor. Compare the
signature with the framework's schema and `TORCH_CHECK`s, not with the PR's own description.
- The slot list follows the binding's real argument order. Read the custom-op definition; a comment
  that names slot 2 K when the binding passes Q is a finding even if the numbers come out right.
- The docstring says where each value comes from: an `Input Dims` slot, a kernel template, the
  annotation, or a shape-copy extension.
- A change to the model's inputs (a new layout, a new slot) updates the docstring in the same
  change. Stale paragraphs and comments are findings.
- Statements in the docstring match the code (a docstring that says one norm while `flops()` counts
  two).

**Silent when:** the class uses the template's minimal variant and inherits the roofline unchanged.
**Source:** #1147, #1176 (×4), #1203 (×2), #1262 (no docstring), #1286 (`attn_bwd_split` slot order;
split described as a mask), #1143 (docstring not updated for the new layout), #1228 (stale
docstrings; one-norm docstring on a two-norm `flops()`).
**Report:** `P4 <file>:<line> -- docstring missing/incorrect <section>`

### P5 -- Values come from the event
**Owner:** perf-model-generate reference.md, Step 3 and "Model-specific configuration".
Each dtype is read from the argument it describes, sizes come from `Input Dims` or `Concrete Inputs`,
not from the op name. No hardcoded model geometry, and no env var read inside `flops()` or `bytes()`.
A value parsed from a kernel name (a template parameter, a fused-op list from an Inductor name)
is checked against the kernel source for every variant the callers launch. Kernel names do not
always list everything the kernel does.
**Silent when:** the value is stamped on the event at injection time, shown in `param_details`, and
documented as an assumption in the docstring and the PR description.
**Source:** #1145 (`q_out` written at the bf16 width while it is fp8), #1176 (topk taken from the op
name; `_FLASH_DEFAULTS`; `TL_MODEL`), #1207 (head count hardcoded instead of re-profiling with the
shape profiler), #1228 (`NUM_EXPERTS = 32`, `INTER_DIM = 4096`, `E = num_experts * 8` marked
"TEMPORARY HARDCODE"), #621 ("kernel names may not always fully represent the actual fused ops"),
#1262 (group size from the kernel template).
**Report:** `P5 <file>:<line> -- <value> taken from <name/constant/env/other arg>; read it from <arg>`

### P6 -- Guarded annotation use
**Owner:** perf-model-generate reference.md, "Annotation use for other inference ops".
An annotation-derived count is used only when its guards hold: rows match (Σ sq equals the op's
rows), it is capped at the buffer dimension, and compressed inputs are scaled by the compression
ratio or return no-perf.
- A per-query count is derived per query, not from a batch average. For causal attention, query i
  of a request with prefix P sees `min(topk, P + i + 1)` keys. `ceil(sk / sq)` is right for decode
  only.
- Context (`c_*`) and generation (`g_*`) groups are handled separately, with request counts from
  `context_requests` and `generation_requests`. VERIFY steps put draft tokens in `c_*` but count the
  requests as generation.
- Equal-length requests are the only case where group aggregates are exact. The docstring states
  the error for varied lengths.

**Silent when:** the op is `InferenceAttention` whose base class already consumes the annotation, and
its inputs are raw-token sized.
**Source:** #1176 (`topk_transform_512` decode bytes 3.4× over the measurement with 4× compression),
#1292 (`min(topk, ceil(sk/sq))` under-counts prefill FLOPs 128× to 3080×).
**Report:** `P6 <file>:<line> -- annotation <field> used without <guard>`

### P7 -- Symmetric no-perf handling
`flops()`, `bytes()` and the precision method handle missing parameters the same way. One returning
`None` while another raises or computes on defaults is a finding.
**Silent when:** all three check the same condition.
**Source:** #1143 ("guard if `super().flops()` is None, same as the bytes function").
**Report:** `P7 <file>:<line> -- <method> handles no-perf differently from <method>`

### P8 -- Constants explained
Every literal in a perf model (a head count, a default topk, a fudge factor, a block size) says what it
is and where its value comes from, in the docstring or next to it.
**Silent when:** the value is fixed by the op's schema and the docstring signature shows it.
**Source:** #1239 ("What is this parameter? and how is the value determined?").
**Report:** `P8 <file>:<line> -- <literal> has no stated meaning or source`

### P9 -- Mapping placement and overlap
**Owner:** perf-model-generate reference.md, "Output modes" (do not edit `torch_op_mapping.py` for
perf-model authoring).
Inference perf models are mapped in `pseudo_ops_perf_utils.py`, not `torch_op_mapping.py`. A key is
mapped once: check `main` and every PR in `openprs.txt` that touches the same mapping file. Stale or
commented-out mapping lines are findings.
- Inference category mappings also go in the extensions, not `OP_CATEGORY_PATTERNS`.
- A mapping is a dict entry (`"<key>": <module>.<class>`). A new `register_perf_model_matcher`
  function per op, or model-specific code in `torch_op_mapping.py`, is a finding.
- Classes go in the extension file for their family (`rmsnorm_perf_model_extensions.py`,
  `attention_perf_model_extensions.py`, ...), not in core `perf_model.py`. New classes in a core
  module are listed in `__all__`, and imports stay at the top of the file.
- Core helpers the PR adds are used (an unused `_CXX_DTYPE_TO_TORCH` is a finding).
- An extension mapping does not silently override a core mapping for the same key, and a key is
  not both mapped to a class and listed as category-only.
- Perf-model-specific logic (which kernels a model claims, name-prefix checks) stays in the perf
  model or its mapping, not in `tree_perf.py`.

**Silent when:** the key is new in the whole tree and in every open PR, and every new line is in an
extension file.
**Source:** #1207 (mapping in `torch_op_mapping.py`), #1147 vs #1203 and #1147 vs #1206 (same op
mapped in two PRs), #1206 (stale comment), #1228 (six per-op matcher functions and inference
category patterns in `torch_op_mapping.py`; unused `_CXX_DTYPE_TO_TORCH`), #1262 (SGLang class in
`perf_model.py`, mapping in `torch_op_mapping.py`), #1240 (op in `perf_model.py` while the rest of
the family is in an extension; mid-file imports), #1288 (classes appended after `__all__`), #651
(extension mapping overrode the core `aiter::fmha_v3_varlen_fwd` mapping), #630 (model code left
for a category-only op), #621 (Triton prefix checks in `tree_perf.py`).
**Report:** `P9 <file>:<line> -- <key> also mapped in <main/#PR> / placed in <file>`

### P10 -- PR scope
One op family per PR. Pseudo ops and their injectors go in their own PR, separate from models for real
ops. A model for a large fused op (MoE megakernels and similar) needs a scoping issue first that covers
downstream analysis, the other variants of the op, and the kernel tuner interface.
- A change to a core pass (`tree_perf.py` annotation propagation, a `resolve_perf_model_class`
  guard) or to an existing model outside the PR's op family is out of scope. Review it with
  `review-pr`, and also check that it is safe on the formats the PR does not target.

**Silent when:** the PR adds models for one op family and no injector, or links the scoping issue.
**Source:** #1176 ("move all pseudo ops to a different PR"), #1205 (MegaMoE converted to draft for
scoping), #1228 (`_propagate_annotation_to_synthetic_ops`, O(events × annotations), duplicates the
annotation pass), #1286 and #1288 (an unrelated `gemm_fp4_impl` `has_bias` edit raises IndexError
on 7-slot events).
**Report:** `P10 -- PR mixes <families / pseudo ops with real ops> / large fused op with no scoping issue`

### P11 -- Hardware evidence
**Owner:** validate-perf-model SKILL.md (Outputs, Rules) and reference.md ("What to validate",
"Investigating a deviation").
Every modeled op is validated by the review's own validator run (SKILL.md Step 6). Findings:
- a row whose `match_status` is `over-predicted`, `no prediction` or `deviation-suspect` after the
  investigation;
- a required variant from "What to validate" that was not run;
- the harness ran a different kernel than the trace.

Before calling a deviation explained or unexplained:
- For VALU-only ops (norms, elementwise), `TOTAL_32_OPS` is `(2·FMA + INT32 + ADD + MUL +
  TRANS)·64`. It counts all 64 lanes of a partly filled wave and includes integer instructions, so
  the ratio moves with block size. Collect the raw `SQ_INSTS_VALU_*` and `SQ_WAVES`, and divide by
  the wave fill before comparing.
- When the kernel's launch config depends on batch size, validate on both sides of the switch. A
  ratio that changes only with the config is a kernel effect, not a model error.
- For annotation-driven ops, validate one request and at least 8, with equal and varied lengths,
  and a prefill+decode mix.
- A ratio the PR computes with its own counter formula does not count. Only the validator's ratio
  does.
- A ratio that matches only because two effects cancel is not a `match`.

**Silent when:** every row is `match` or `deviation-explained`, and the variants are covered.
**Source:** #1145 (~2× over the measurement), #1176 (3.4× over the measurement), #1239 (bytes ratio
explained by per-XCD L2 re-reads), #1262 (FLOPs 1.62 / 1.03 / 0.87 across group sizes from partial
waves and INT32; PR's 64 × `SQ_INSTS_VALU_FLOPS_FP32` gave 1.43), #1292 (decode 4.5× under the
8-warp config only; batches of 8 found the uniform-request error).
**Report:** `P11 <op> -- <shape>: <ratio> <match_status>; <cause or "unexplained">`

### P12 -- A pseudo op is necessary
**Owner:** perf-model-generate reference.md, "Pseudo ops" (candidate conditions, and the stability and
cost check).
The default is no pseudo op. Fire unless the PR shows all of these:
- **Motivation:** which candidate condition the event fails, and why a direct mapping, a
  category-only mapping or shape-profiler instrumentation does not solve it;
- **Application:** the report rows or analysis that read it, and a before/after report diff on a real
  trace with the report's default flags;
- **Stability and cost:** the owner's check table, with verdict `stable`;
- **Tree correctness, checked by the review:**
  - the injector is reachable with default report flags;
  - it does not wrap rows that were already modeled;
  - each kernel is attached once;
  - each call's geometry comes from that call, not from a trace-wide fallback.

Models built on a pseudo op that fails this rule are not reviewed further.
**Silent when:** the diff adds no injector and no pseudo-op key.
**Source:** #1176 (10 of 12 pseudo-op models unreachable by default; `pseudo_mxfp8_gemv` wraps 12
modeled `aten::mm` rows; every call gets 1 token).
**Report:** `P12 <pseudo op> -- <missing motivation/application/check> or <failed tree check>`

### P13 -- PR description contract
**Owner:** [`references/pr_description.md`](references/pr_description.md).
The description opens with the model, the workload and the environment (container image, or the
framework and toolkit versions). It has a mapping table: tree event, the path of the implementation it calls
(for example the aiter Python file and the kernel source), class, Input Dims and Concrete Inputs
read, and the shapes tested. The workload is any type (inference, training, world model, ...). For each op it gives the pseudo-op or synthetic-op reason, the
shape assumptions, and the FLOPs and bytes ratios from hardware counters with every deviation
explained. It carries no absolute runtimes. Where the review ran the same shape, the reported ratios must reproduce within the
validator's band.
On a re-review, check the description again against the new head. A section about code the
revision removed, or a number from an earlier revision, is a finding. So is a description that
lists files or harnesses the diff does not contain.
**Silent when:** every section is present and the ratios reproduce.
**Source:** #1176, #1205, #1207, #1240 (description kept the removed wrappers and the old bytes
formula), #1288 (606 MiB quoted where the model gives 459 MiB), #1228 (harness files listed but
absent), #1256 and #1262 (runtimes and time shares instead of ratios).
**Report:** `P13 -- description <missing section / no workload or environment / mapping table incomplete / no hardware validation / has runtimes / ratio <x> does not reproduce (measured <y>)>`

### P14 -- Model the leaf CPU op, not a wrapper
**Owner:** perf-model-generate reference.md, "Pseudo ops" (wrapping rows that are already modeled).
TreePerf stops at the first event with a perf model. A mapped autograd Function
(`*Function`, `*Backward`), module wrapper or launcher therefore hides the modeled CPU ops below it.
Its row then carries the children's time, quantize kernels included, against the wrapper's FLOPs
and bytes. Walk the tree under each new key in a trace or a probe, and list the descendant CPU ops
that already have models.
- A wrapper is mapped only when its children have no shapes (for example Megatron `_LinearBackward`,
  whose GEMM shapes exist only on the wrapper).
- A wrapper whose bytes use one dtype (BF16) over children that run another (FP4 plus quantize) is
  wrong even when its children are unmodeled.
- The same holds for an op that delegates to a modeled op: `aten::clone` calls `aten::copy_`, so a
  clone model only renames the copy row, and the time is listed twice in the category sheets.

**Silent when:** no descendant CPU op of the key has a model or `Input Dims`.
**Source:** #1288 (`FP4GemmMXFunction`, `FP4GroupedMLPMXFunc` and
`LinearWithGradAccumulationAndAsyncCommunication` over modeled `gemm_fp4_impl` / `aten::mm`), #1240
(pseudo ops that only renamed modeled `gemm_fp4_impl` rows), #1224 (`aten::clone` over
`aten::copy_`).
**Report:** `P14 <file>:<line> -- <key> wraps modeled <child ops>; map the leaf ops instead`

### P15 -- Bytes per tensor from the stored shape
Each tensor's bytes are `prod(Input Dims[i]) * bpe(Input type[i])` for the shape and dtype as
stored. For packed types (FP4 packed in `uint8`, `Float4_e2m1fn_x2`), the stored dim is already the
packed one: multiplying the logical K by the byte-wide bpe doubles the term. Every tensor in the
docstring's bytes equation is summed: scales, LSEs, partials and second weights included. A unit
test whose expected value encodes the same mistake does not clear the finding: recompute the
expectation from the stored shapes.
**Silent when:** every term in `bytes()` maps to one docstring term and one `Input Dims` slot.
**Source:** #1240 (`gemm_fp4_impl` drops the A scales; `a6w4_mm_qa_prequant_w` counts the packed
weight at `N * K * 1`, with tests expecting both), #1228 (`fused_norm_residual_triton` counts one
weight; the kernel reads two), #1224 (`Float4_e2m1fn_x2` set to 0.5 bytes would halve every packed
FP4 tensor read at its stored shape).
**Report:** `P15 <file>:<line> -- <tensor> bytes <missing / at logical shape>; expected <value> at <shape>`

### P16 -- The base-class contract holds
`get_param_details` returns every key the base class's `__init__`, `flops()`, `bytes()`,
precision method and simulation path read. Examples: `shape_in1` / `shape_in2` for
`BinaryElementwise`, and `dtype_A_B` for `SDPA.get_simulation_time` and the Origami projection.
Check by constructing each class from a minimal hand-written event (no trace) and calling
`flops()`, `bytes()`, `get_compute_precision()` and the simulation method. The PR's tests include
such a constructor test with independently computed FLOPs and bytes.
**Silent when:** the class overrides every base method that reads a key it does not return.
**Source:** #870 (`KeyError: 'shape_in1'` from a subclass returning `M`/`N`; "add similar no-trace
constructor tests"), #651 (varlen attention models missing `dtype_A_B` for Origami).
**Report:** `P16 <file>:<line> -- <Class> lacks <key> read by <base method>`

### P17 -- Backward ops are counted once, as backward
A backward model calls the backward formulas (`flops_bwd` / `bytes_bwd`), its key is in the `*_bwd`
category, and its work is not also attributed through forward–backward linking (eager mode links
the backward to the forward model). A fused backward does not add a read the kernel does not do.
**Silent when:** the PR adds no backward key and changes no backward method.
**Source:** #870 (`bytes_bwd` replaced by `bytes`, 121 to 60 bytes), #467 (conv backward counted
directly and through the forward link), #519 and #651 (`aiter::mha_bwd` and varlen bwd routed to
`SDPA_bwd`), #1280 (bias gradient adds a second full read of `grad_output`).
**Report:** `P17 <file>:<line> -- <key> <uses forward formula / not in *_bwd / counted twice via fwd link>`

### P18 -- Compute precision resolves to a peak
For every dtype variant the op supports, `get_compute_precision()` returns a precision that
`torch_dtype_map` knows and the arch spec has a peak for (`matrix_fp8`, `matrix_fp4`, ...). The
model's precision follows the math the kernel does (an fp8 MoE that dequantizes to bf16 rooflines
at the dtype it computes in). A precision that resolves to `None`, or to a peak the arch does not
list, drops the roofline silently.
**Silent when:** the op supports one dtype and the precision method is inherited unchanged.
**Source:** #1058 (fp8 and fp4 missing from the dtype map), #1097 (MX formats on GPUs without native
FP4/FP6 use the 16-bit peak), #1207 (`matrix_fp4` missing from the arch spec), #737 (fp8 MoE
precision).
**Report:** `P18 <file>:<line> -- <dtype> resolves to <None / precision with no arch peak>`

### P19 -- Scalar arguments are parsed safely
`Concrete Inputs` and flags are parsed with `ast.literal_eval`, `parse_bool` or the existing
`TraceLens/PerfModel/utils.py` helpers, never with `eval`. A presence test yields a bool, not a
truthy list. Optional slots are indexed only after a length check, since the arg count differs
across framework versions.
**Silent when:** the PR adds no parsing of `Concrete Inputs` or optional slots.
**Source:** #467 (`eval(concrete_inputs[7])`; `input_dims[3] and ...` returns a list), #1286 and
#1288 (`len(dims[11])` on a 7-slot event raises IndexError).
**Report:** `P19 <file>:<line> -- <eval / truthy list / unguarded index>`

### P20 -- No state carried across traces
A class-level mutable attribute (a forward-shape cache, a registry filled at runtime) survives
between traces analysed in one process, so a later trace can read an earlier trace's shapes. It
needs a per-trace key or a reset in the report entry point.
**Silent when:** the PR adds no class-level mutable attribute.
**Source:** #472 (`fwd_pass_cache` shared across instances and trace files).
**Report:** `P20 <file>:<line> -- <attribute> persists across traces`

### P21 -- Patch coverage
The changed lines meet the Codecov patch target before approval. Record the Codecov comment in
`ci.txt`; with no comment, run `pytest --cov` on the changed tests and report the uncovered lines.
**Silent when:** Codecov reports the patch target met.
**Source:** #1132 ("codecov fix required"), #1150 ("Can you get it to 95%?"), #1240 ("fix codecov").
**Report:** `P21 -- patch coverage <x>% (<file>: <lines> uncovered)`

### P22 -- The model is at the right level
**Owner:** perf-model-generate reference.md, Locate ("Pick the level to model") and Register.
Model the operation the framework calls, at the most stable name that carries its shapes. The
order of preference: a framework or custom op (`aten::*`, `sglang::*`, `aiter::*`), then a
shape-profiler launcher (`launcher_shapes::`), then a shape-profiler kernel (`kernel_shapes::`), and
a synthetic op last (P23).

**Too fine-grained:**
- the key or class is a kernel name, a template instantiation (`..._NUM_HEADS_32_HEAD_SIZE_128`,
  `<2560l, ...>`), an autotune suffix (`_t_0`, `_t_1`) or a backend variant of one operation;
- one class per kernel when the kernels are stages of one op: list the kernels the op launches, and
  model them together or each stage once;
- a class named after one model (`muse_*`, `glm_*`) for a generic kernel. Check P2 for other
  callers.

**Too coarse:** the key wraps modeled ops (P14), or one model covers kernels with different work.

For each finding, state what a kernel-name change, a new template value or a new model would break.
**Silent when:** the key is a framework op or `launcher_shapes::` name and no descendant op is
modeled.
**Source:** #1143 ("Are these kernel names or CPU op names?"), #1207 (per-kernel MQA logits keys with
the head count in the name), #1228 (six per-kernel `*_synthetic` matchers), #1256 (`triton_tem_*`
autotune variants), #1292 (kernel-name keys "change much more frequently").
**Report:** `P22 <key> -- <too fine: kernel/template/variant name | too coarse: wraps <ops>>; model at <name>`

### P23 -- A synthetic-op model is justified
**Owner:** perf-model-generate reference.md, Per-op choices (a `(Synthetic Op)` name is
categorize-only).
A class mapped to a `(Synthetic Op)` or a bare kernel name is blocking. The one exception is a
Trace2Tree shape-copy extension in the tree that gives the row its shapes (for example
`mla_v4_stage2_shapes`). Then the class meets the same bar as a pseudo op (P12), and the PR
description shows:
- **Why:** no framework op or shape-profiler op carries the shapes. Verified by the review with a
  shape-profiler probe (SKILL.md Step 5).
- **Shapes:** where the row's `Input Dims` come from (a parent CPU op, or a Trace2Tree shape-copy
  extension named in the docstring). A `hipModuleLaunchKernel->` row with no copier has none (P1).
- **Stability:** the kernel name is stable across the framework versions and configs the callers
  use. Name every template or autotune part that can change.
- **No double count:** the parent CPU op has no model of its own that already covers this kernel,
  and every kernel under the launcher is either modeled or left category-only on purpose.
- **Exit plan:** what replaces the mapping once the shape profiler or the framework registers an
  op.

**Silent when:** the synthetic key is mapped to a category string only.
**Source:** #1207 ("Are the synthetic op models required even with shape profiler? We need to be
careful while adding those mappings."), #1292 (no shapes; use the generic shape profiler), #1284
(`mla_v4_stage2_shapes` copies the shapes), #1228 (shape-profiler ops named synthetic).
**Report:** `P23 <key> -- synthetic-op model <without a shape-copy extension | missing why/shapes/stability/double-count/exit plan>`
