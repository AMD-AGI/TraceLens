---
name: review-perf-model-pr
description: >-
  Review a TraceLens pull request that adds or changes perf models (FLOPs, bytes, compute precision),
  op mappings or pseudo-op injectors. Invoke with a PR number when asked to review, re-review or
  validate a perf-model PR. Reads the perf-model-generate and validate-perf-model skills on every run
  and checks the PR against them, gates pseudo ops, checks each op's docstring and the PR description,
  runs the validate-perf-model skill on every modeled op the description does not validate, and writes a card with the blocking issues
  and the validation ratios.
license: MIT
---

<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

See LICENSE for license information.
-->

# Perf-model PR review

Every step writes an artifact into `$WORK` (default `/tmp/tl-review-<PR>`). A step that leaves
nothing behind cannot be checked, so a skipped step is written as
`SKIPPED: <step> -- <why, and what is therefore unchecked>` and carried onto the card.

This skill covers perf-model files: `TraceLens/PerfModel/**`, `TraceLens/Trace2Tree/extensions/**`,
the validator under `TraceLens/Agent/PerfModel/validate_perf_model/**`, and their tests. When the PR
also changes other files, run the `review-pr` skill for those and merge its blocking issues into this
card. When `review-pr` invokes this skill, it owns the card: return the blocking issues and leave the
card and the validation table in your `$WORK`, without publishing.

## Inputs

| Input | Required | Default |
|---|---|---|
| PR number | yes | — |
| Where to run the validator: a Python environment, Docker image or running container that meets the validate-perf-model prerequisites | yes | — (ask; never pick one) |
| GPU index and `--arch` | yes | — (ask; a "use a free GPU" instruction means the least-used GPU by `rocm-smi`) |
| A trace for the target model, for traced cases and the pseudo-op tree check | no | none: validate from CLI dimensions, and record the tree check as `SKIPPED` |

Never stop, restart or remove a container, and never kill a process this review did not start.

## Output contract

The card has three parts:
1. **What it does.**
2. **Blocking issues.**
3. **Validation results:** one row per validated shape with the FLOPs ratio, the bytes ratio, the
   validator's `run_status` and `match_status`, and the deviation cause. No runtimes.

Blocking means the current behaviour is wrong if it is not changed: a wrong FLOPs or bytes value, a
model that fires where it does not hold, a P-rule or skill rule broken by a changed line, or a
description that does not match the diff. Taste is not blocking and is deleted, as in `review-pr`.

Do not post to GitHub unless the user explicitly asks. When asked, publish as `review-pr` does
(request changes when there are blocking issues; never approve or merge).

---

## Step 1 -- Read the authoring and validation skills

Read all four files in full from the local checkout this skill runs in, which holds the maintained
version. If the PR head changes any of them, also read the head version:

- `TraceLens/Agent/PerfModel/skills/perf-model-generate/SKILL.md` and `reference.md`
- `TraceLens/Agent/PerfModel/skills/validate-perf-model/SKILL.md` and `reference.md`

Write `$WORK/skill_rules.txt`: every do and don't the four files state, one per line, as

```
<GEN|VAL>-<n> <do|dont> <rule in one line> -- <file> § <section>
```

They include the Rules and Stop rules, the Pitfalls table when the skill has one, the docstring template rules, the
annotation guards, the pseudo-op conditions and checks, the validation bands, `match_status`
meanings and "What to validate". At the top, add the last commit of each file
(`git log -1 --format=%h -- <file>`) and note whether the file is on `origin/main`. A head change to
these files is reviewed as part of the PR.

These rules, together with [`rules.md`](rules.md), define a correct perf model for this review. When a
P-rule and a skill rule disagree, the skill wins. Record the disagreement under `skill notes:` on the
card.

## Step 2 -- Fetch

```bash
bash .claude/skills/review-pr/fetch.sh <PR> "$WORK"
```

Without an authenticated `gh`, collect the same artifacts another way:
- `meta.txt`, `body.txt` and `comments.txt` from `curl https://api.github.com/repos/<owner>/<repo>/...`;
- the head with `git fetch origin refs/pull/<PR>/head:refs/review/pr<PR>`;
- `base.txt` from `git merge-base origin/main refs/review/pr<PR>`;
- `diff.txt` from `git diff <base> refs/review/pr<PR>`.

Write `SKIPPED` for any artifact you cannot collect (`ci.txt`, `openprs.txt`).

Extract the head and base trees without checking anything out:

```bash
mkdir -p "$WORK/tree" "$WORK/base_tree"
git archive refs/review/pr<PR> | tar -x -C "$WORK/tree"
git archive "$(cat "$WORK/base.txt")" | tar -x -C "$WORK/base_tree"
```

Every command that imports TraceLens runs from outside the repo checkout, with
`PYTHONPATH=$WORK/tree` (or `base_tree`). Otherwise the main checkout can shadow the PR's code.

## Step 3 -- Inventory

```bash
python3 .claude/skills/review-perf-model-pr/scripts/list_perf_model_changes.py "$WORK"
```

This writes `models.txt`: added classes, mapping keys with `class_of_key` (`real`, `pseudo`,
`category-only`, `synthetic`, `kernel-launch`, `unknown`), injectors and injected names.
- Resolve every `unknown` by reading the injector or a trace.
- Compare the list with the description's "Operations added" section (P13).
- Run the PR's changed tests from `$WORK/tree` and record the result in `tests.txt`. A changed test
  that fails at head is blocking. A passing test does not clear a FLOPs or bytes finding: recompute
  its expected value from the source.
- On a re-review, diff the new head against the head of the last review, and recheck every earlier
  finding and the description (P13).
- Record the Codecov patch coverage in `ci.txt` (P21).
- For each key, write its level in `models.txt`: framework op, `launcher_shapes::`,
  `kernel_shapes::`, synthetic or kernel name (P22).

## Step 4 -- Pseudo-op gate

Each `synthetic` or kernel-name key mapped to a class goes through this gate too, against P23
instead of P12.

For each `pseudo` key and each injector, write `$WORK/pseudo/<name>.md`. It holds the motivation and
the application from the description, the owner's stability and cost table, and the tree checks from
P12.

With a trace:
- build the report from `base_tree` and from `tree`, with the report's default flags;
- record which rows changed, whether any row that was modeled before is no longer modeled, how many
  kernels are attached, and each call's geometry.

Without a trace, write `SKIPPED` for the tree checks. A pseudo op that fails P12 stops here: its
model is not reviewed or validated, and the card says so.

## Step 5 -- Per-op review

For every `real` key and every pseudo op that passed Step 4, write `$WORK/ops/<key>.md`:

1. **Source:** the framework binding and the kernel that runs, read in the validation environment,
   with paths.
2. **Signature:** the schema, the `TORCH_CHECK`s and the wrapper's asserts, as an annotated Python
   signature. Use it to check the docstring (P4).
3. **Callers:** grep SGLang, vLLM, aiter and ATOM for the op (P2).
4. **Values:** every value `flops()` and `bytes()` use, and where it comes from: an `Input Dims`
   index, `Input type`, `Concrete Inputs`, the annotation, a constant or an env var (P5, P6, P8).
   Confirm that the key's event carries those args in a real trace (P1). A `(Synthetic Op)`
   inherits its parent's args, which are a runtime launcher's (no shapes) unless a Trace2Tree
   extension copies them. Where the PR relies on a synthetic op, probe main's generic shape
   profiler (`TraceLens/TraceUtils/generic_shape_profiler`, `TRACELENS_SHAPE_DISCOVERY=1`), and
   record the `kernel_shapes::` / `launcher_shapes::` name and operand order.
5. **Tree position and level:** the CPU ops under the key, which of them already have models
   (P14), and the kernels the op launches. Decide whether the key is at the right level: not a
   kernel, template or autotune variant of one operation, and not a wrapper over modeled ops (P22).
   For a backward key, check its category and the forward–backward link (P17).
6. **Equations:** the FLOPs and bytes the operation does, derived from the source, compared with the
   model's (P3, P7, P15). For a per-query quantity (selected keys, causal pairs), take it from the
   kernel's own loop bound, not from the PR's average (P6).
7. **Contract run:** construct the class from a minimal hand-written event and call `flops()`,
   `bytes()`, `get_compute_precision()` and the simulation method, for every dtype variant (P16,
   P18).

## Step 6 -- Hardware validation

An op is covered when the description gives FLOPs and bytes ratios from hardware counters for every
variant in the validation skill's "What to validate", with each deviation explained (P13). If every
op is covered, write `COVERED BY PR` in `$WORK/validation/summary.md` and go to Step 7.

Otherwise run the validate-perf-model skill on each uncovered op and variant, in the environment and
on the GPU from Inputs, from `$WORK/tree`, with `--output-dir $WORK/validation`. Its harness, cases,
kernel-check and deviation procedures apply as written. On top of them, the review adds the
following:

- **Old base:** if `$WORK/tree` predates `validate_perf_model`, copy the local checkout's
  `TraceLens/Agent/PerfModel` into it.
- **Harness:** use the PR's harness. Otherwise add a reviewer harness in `$WORK/tree` only, and say
  on the card that the PR's ratios cannot be reproduced from the PR.
- **Extra variants:** cover both sides of a batch-dependent launch config, every template value the
  callers use, and, for annotation-driven ops, at least 8 requests and a prefill+decode mix (P11).
- **Wrong model:** validate the corrected equation with a reviewer copy of the class, so the card
  can quote the ratios the fix gives.
- **Compare:** where your run and the description share a shape, the ratios agree (P13).

Write the per-shape table to `$WORK/validation/summary.md`, or `SKIPPED` with the unvalidated ops.

## Step 7 -- Adjudicate

Write `$WORK/verdicts.txt`:
- one line per (op, P-rule) for the rules on the index rows the diff triggers;
- one line per (op, skill rule from `skill_rules.txt`) that the changed lines can break.

```
<op> <RULE-ID> FIRE|CLEAR|N/A -- <file:line, symbol or measured value>
```

A `FIRE` cites a line this PR changes, or a validation row. `CLEAR` names what you checked.

## Step 8 -- Refute

Use the same format as `review-pr` Step 7, in `$WORK/refutations.txt`: one block per `FIRE`, with an
`ATTEMPT` that names a file, symbol or command, and `SURVIVES` or `DROPPED`. Check whether the line
is pre-existing (against `base_tree`), whether the trigger is reachable in a real configuration, and
whether `comments.txt` already raised it. A measured ratio can only be refuted by another
measurement.

## Step 9 -- Card

```
## PR #NNN -- <title>

What it does: <target model and framework, the ops added (real / pseudo / category-only), and the
route. For someone who has not read the diff.>

Blocking issues: <N | none>

1. [<RULE-ID|GEN-n|VAL-n|free:slug>] <op>: <one-line summary> [verified|inferred]
   Problem: <what is wrong> path/to/file.py:123
   Impact: <what the report shows wrong, with the measured ratio where there is one>
   Action: <verb> <what to change>

Validation results (rocprofv3, measured / predicted; <arch>):

| Op | Shape | FLOPs ratio | Bytes ratio | run_status | match_status | Cause |
|---|---|---|---|---|---|---|

skill notes: <disagreements between rules.md and the skills, or none>
Checked: <files and symbols read> | Ran: <commands> | Base: <sha> | Head: <sha> | Skills: <commits>
```

- Rank findings by severity: a wrong number first, then a model that fires where it does not hold,
  then contract findings.
- At most 8 findings; the rest go on `deferred:` lines.
- `[inferred]` findings are verified or deleted, never published.
- Use only measured or predicted FLOPs and bytes, and ratios. No runtimes or throughput.

## Adding a rule

When a human reviewer catches something this skill missed:
- add it to `rules.md` with the PR it came from and a "Silent when" line;
- if the authoring or validation skill should own it, change that skill instead, and point the rule
  at the section that owns it.
