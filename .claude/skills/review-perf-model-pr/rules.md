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

Each rule states a general failure, says when it stays silent, and cites the PRs it was learned from.
A Source line is evidence, not a pattern: fire a rule because its condition holds in this diff, never
because the diff resembles a Source case.

## Index

| The diff... | Read |
|---|---|
| adds or changes a mapping key, matcher or category pattern | P1 P2 P9 P14 P22 |
| maps a `(Synthetic Op)`, kernel-name or shape-profiler key to a class | P22 P23 |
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
The key appears as a `cpu_op` `name` in a trace, or is a pseudo op with an injector. It is not a
kernel name or a `hip*Launch*->` name; a `(Synthetic Op)` key mapped to a class goes to P23.
- A shape-profiler op (`kernel_shapes::`, `launcher_shapes::`) is a real op. Calling it "synthetic"
  in a class name or docstring is a P4 finding.
- A substring or regex matcher must not match unrelated names. Test it with a made-up name that
  contains the substring.

**Silent when:** `class_of_key` is `real` or `pseudo` and the name is greppable in a trace or in its
injector.
**Source:** #1143, #1207, #1228 (`.*_dense_partial` matches any name containing it).
**Report:** `P1 <file>:<line> -- key <key> is a <kernel/launch> name, not a CPU op`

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
**Source:** #1147, #1176, #1203, #1262 (no docstring), #1286 (wrong slot order), #1143 and #1228
(stale docstrings).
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
**Source:** #1145 (dtype of the wrong argument), #1176 (topk from the op name; env var), #1207 and
#1228 (hardcoded geometry), #621 and #1262 (values from kernel names).
**Report:** `P5 <file>:<line> -- <value> taken from <name/constant/env/other arg>; read it from <arg>`

### P6 -- Guarded annotation use
**Owner:** perf-model-generate reference.md, "Annotation use for other inference ops".
An annotation-derived count is used only under the owner's guards (rows match, capped at the buffer
dimension, compressed inputs scaled or no-perf).
- A per-query count (selected keys, causal pairs, visible keys under a mask) is derived per query
  from the kernel's own bound, not from a batch average.
- Annotation groups are handled as the owner section defines them. Where aggregates are exact only
  for equal lengths, the docstring states the error for varied lengths.

**Silent when:** the base class already consumes the annotation and the inputs are raw-token sized.
**Source:** #1176 (compressed inputs counted raw), #1292 (a decode-only per-query formula applied to
prefill).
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
Classes and mappings go where the owner section puts them, next to the rest of their op family.
- A key is mapped once: check `main` and every PR in `openprs.txt` that touches the same mapping
  file. An extension mapping does not silently override a core one, and a key is not both mapped to
  a class and category-only.
- A mapping is a dict entry (`"<key>": <module>.<class>`), not a per-op matcher function.
- Perf-model logic (which kernels a model claims, name-prefix checks) stays in the model or its
  mapping, not in `tree_perf.py`.

**Silent when:** the key is new in the tree and in every open PR, and its class and mapping sit with
their family.
**Source:** #1147 vs #1203 and #1206 (one op mapped in two PRs), #1207 and #1262 (placement), #1228
(per-op matchers), #651 (override of a core mapping), #621 (prefix checks in `tree_perf.py`).
**Report:** `P9 <file>:<line> -- <key> also mapped in <main/#PR> / placed in <file>`

### P10 -- PR scope
One op family per PR. Pseudo ops and their injectors go in their own PR, separate from models for real
ops. A model for a large fused op (MoE megakernels and similar) needs a scoping issue first that covers
downstream analysis, the other variants of the op, and the kernel tuner interface.
- A change to a core pass (`tree_perf.py` annotation propagation, a `resolve_perf_model_class`
  guard) or to an existing model outside the PR's op family is out of scope. Review it with
  `review-pr`, and also check that it is safe on the formats the PR does not target.

**Silent when:** the PR adds models for one op family and no injector, or links the scoping issue.
**Source:** #1176 ("move all pseudo ops to a different PR"), #1205 (fused op without scoping),
#1228 (a second annotation pass in core), #1286 and #1288 (an unrelated model edit).
**Report:** `P10 -- PR mixes <families / pseudo ops with real ops> / large fused op with no scoping issue`

### P11 -- Hardware evidence
**Owner:** validate-perf-model SKILL.md (Outputs, Rules) and reference.md ("What to validate",
"Investigating a deviation").
Every modeled op has validator ratios, from the description or from the review's run (SKILL.md
Step 6). Findings:
- a row whose `match_status` is `over-predicted`, `no prediction` or `deviation-suspect` after the
  owner's investigation;
- a required variant not run. Required: the owner's "What to validate", both sides of every launch
  config switch the callers reach (batch, dtype, head dim, template value), and for annotation-driven
  ops several requests of varied lengths in one step;
- the harness ran a different kernel than the trace.

A ratio from the PR's own counter formula does not count, and a ratio that matches only because two
effects cancel is not a `match`. A deviation is explained only by a measurement (a raw counter, a
second shape), not by argument.

**Silent when:** every row is `match` or `deviation-explained`, and the variants are covered.
**Source:** #1145, #1176 (over-predicted), #1239 and #1324 (bytes from per-XCD re-reads), #1262 and
#1317 (VALU ratios moved by INT32 and partial waves), #1292 (error only under one launch config and
only with varied request lengths).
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
Check the description against the contract and the diff at head. Beyond a missing section, a
finding is: a mapping table that differs from `models.txt`; a claim the diff or the named
environment does not bear out (a file, a harness, an argument "newer releases pass"); a ratio that
does not reproduce within the validator's band where the review ran the same shape and environment;
or an absolute runtime.
**Silent when:** every section is present, matches the diff, and the ratios reproduce.
**Source:** #1240 and #1288 (stale sections and numbers), #1228 (harness listed but absent), #1256
and #1262 (runtimes), #1316–#1318 (no environment, so ratios could not be tied to a version),
#1324 (an argument no release passes).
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
**Source:** #1288 (autograd Functions over modeled GEMMs), #1240 (pseudo ops renaming modeled
rows), #1224 (`aten::clone` over `aten::copy_`).
**Report:** `P14 <file>:<line> -- <key> wraps modeled <child ops>; map the leaf ops instead`

### P15 -- Bytes per tensor from the stored shape
Each tensor's bytes are `prod(Input Dims[i]) * bpe(Input type[i])` for the shape and dtype as
stored. For packed types (FP4 packed in `uint8`, `Float4_e2m1fn_x2`), the stored dim is already the
packed one: multiplying the logical K by the byte-wide bpe doubles the term. Every tensor in the
docstring's bytes equation is summed: scales, LSEs, partials and second weights included. A unit
test whose expected value encodes the same mistake does not clear the finding: recompute the
expectation from the stored shapes.
**Silent when:** every term in `bytes()` maps to one docstring term and one `Input Dims` slot.
**Source:** #1240 (scales dropped; packed weight at the logical shape, with tests expecting both),
#1228 (one of two weights counted), #1224 (a packed-type width change).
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
**Source:** #1143, #1207 (head count in the key), #1228 (per-kernel matchers), #1256 (autotune
variants), #1292 (kernel names "change much more frequently"), #1303 (a shape-profiler name with an
arity suffix that depends on what else the trace holds).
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
- **Shapes:** where the row's `Input Dims` come from. A synthetic row copies its parent's args
  (`_create_synthetic_op` in `tree_perf.py`); under a bare `hip*Launch*` parent it has none unless an
  extension named in the docstring copies them.
- **Stability:** the kernel name is stable across the framework versions and configs the callers
  use. Name every template or autotune part that can change.
- **No double count:** the parent CPU op has no model of its own that already covers this kernel,
  and every kernel under the launcher is either modeled or left category-only on purpose.
- **Exit plan:** what replaces the mapping once the shape profiler or the framework registers an
  op.

**Silent when:** the synthetic key is mapped to a category string only.
**Source:** #1207 ("Are the synthetic op models required even with shape profiler?"), #1292 (no
shapes; use the shape profiler), #1284 (a shape-copy extension).
**Report:** `P23 <key> -- synthetic-op model <without a shape-copy extension | missing why/shapes/stability/double-count/exit plan>`
