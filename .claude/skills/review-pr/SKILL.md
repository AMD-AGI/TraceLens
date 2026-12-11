---
name: review-pr
description: "Review a TraceLens pull request. Invoke with a PR number whenever asked to review, re-review, or sanity-check a PR in this repository. Collects the PR into a scratch directory, selects from rules.md only the rules this diff can trigger, forces a semantic and core-file risk assessment before any finding is written, refutes every finding twice, and publishes an English conclusion to the PR. The output has two parts only: what the PR does, and blocking issues."
---

<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

See LICENSE for license information.
-->

# TraceLens PR review

Written for an agent to execute top to bottom. Every step writes an artifact into `$WORK`; a step
that leaves nothing behind is one a review can skip without the skip being visible. `$WORK` defaults
to `/tmp/tl-review-<PR>` and is printed by `fetch.sh`.

## Output contract

The published review has exactly two parts: what the PR does, and blocking issues. Nothing else.

Non-blocking observations are deleted, not softened. Not "note", not "FYI", not "non-blocking
but", not "for reference", not a postscript under the conclusion. If the only way to keep an
observation is to relabel it, it fails the bar and goes.

The bar is one question: **if this is not changed, is the current behaviour wrong?**

Blocking means one of three things, and the repo treats them as equal:

| Kind | What counts |
|---|---|
| Wrong behaviour | correctness, crash, data or precision error, compatibility break, security, performance regression |
| Desync | an operator-observable change the PR description never states; PR title or description does not match the diff at the current head |
| Contract violation | the diff breaks a canonical rule in `rules.md` (`S`/`L`/`Q`/`D`), and the finding names both the rule it breaks and the owning layer in `references/tiers.md` that already owns the concern |

The third kind is the narrow one. "This could be simpler", "I would have put it elsewhere" and
"consider extracting a helper" are reviewer taste and are deleted like anything else. What
survives is the case where a rule has already decided — a detour around a path that exists, or
a concern implemented outside the layer that owns it — and the rule and the owner are both named.
A finding that cannot name the rule and the owner is taste wearing a citation, and it goes.

If there are no blocking issues, say so explicitly. Do not manufacture small ones to fill space.

## Links out, not restatement

The authoring contract lives in the repo and is not copied here. Read and cite, do not restate:
[`AGENTS.md`](../../../AGENTS.md), [`CONTRIBUTING.md`](../../../CONTRIBUTING.md), the module guides
in [`README.md`](../../../README.md) § Documentation and [`docs/`](../../../docs/), and
[`.github/PULL_REQUEST_TEMPLATE.md`](../../../.github/PULL_REQUEST_TEMPLATE.md). Anything already
gated by a static tool is out of scope: re-flagging a gated rule is a defect in the review, not a
finding. The gates in this repo are `black` (format), `ruff` restricted to `F401,F841,RET502,RET503`,
`import-linter` (no circular dependencies, via `.importlinter`), CodeQL, the `--cov-fail-under=95`
coverage floor with Codecov, the copyright-header test, and the lychee/skillgauge checks on
`TraceLens/Agent/**/skills/**`. The ruff selection is deliberately narrow: an unused import or an
inconsistent return is caught, but import ordering and most style are not gated, so those are the
author's call and never a finding. A set of further `ruff`/`import-linter` checks is *proposed* but
not yet gating (`rules.md` names them); until one lands, the review flags exactly that check on
changed lines, and once it lands it leaves the review for CI.

---

## Step 0 — Scope

Before fetching anything, answer two questions from the title and body and hold them open:

1. What is this change for — what wrong behaviour or missing capability does it address?
2. By what route — which layer does it change, and is that the layer that owns the concern?

No artifact. A body that answers neither is already a signal: a description naming no mechanism
usually accompanies a diff nobody traced end to end.

## Step 1 — Fetch

```bash
bash .claude/skills/review-pr/fetch.sh <PR>
```

Keep the `$WORK` it prints. Read `diff.txt` and `body.txt` before going on.

| file | what it is for |
|---|---|
| `meta.txt` | number, title, author, state, head sha, base ref, url, mergeable |
| `title.txt` | the title, one line — rule D5 checks it against the diff |
| `body.txt` | the description, checked the same way |
| `diff.txt` | the full diff against the merge base |
| `files.txt` | changed paths, one per line — the input to rule selection |
| `numstat.txt` | added, deleted, path — size and shape of the change |
| `commits.txt` | commit subjects, oldest first; a late commit is where a description goes stale |
| `base.txt` | merge-base sha — every "is this pre-existing" question is answered against it |
| `ci.txt` | check runs at the current head: name, conclusion, url |
| `comments.txt` | existing review and issue comments — do not repeat a point already made (Step 7) |
| `testfiles.txt` | changed paths under a `tests/` directory |
| `docfiles.txt` | changed docs and `.md`/`.rst` paths — empty beside a `TraceLens/` change is D1's shape |
| `openprs.txt` | other open PRs touching the same files — conflicting in-flight work |

## Step 1b — Select the rules

Open the index at the top of [`rules.md`](rules.md) and take every row whose trigger matches
`files.txt` and a skim of `diff.txt`. Write the union of their rule ids into `$WORK/rules.txt`, one
per line, then read only those bodies. **Never read `rules.md` whole** — it holds 24 rules across 4
families (S structure, L logic, Q quality, D docs), and a reviewer told to attend to all of them
attends to none. Match rows generously: a row you are unsure about is taken, never dropped. D5 is on
every list; the review method itself lives in Steps 0–8, not in a rule.

**Perf-model files.** If `files.txt` has a path in the scope of
[`review-perf-model-pr`](../review-perf-model-pr/SKILL.md) (its opening paragraph lists the paths),
also run that skill on the same PR with `$WORK/perf` as its work directory. It reviews those files
only. Its surviving blocking issues join this card under their own keys (`P<n>`, `GEN-<n>`,
`VAL-<n>`), ranked with the rest; its validation table stays in `$WORK/perf`, and a finding that
rests on a ratio quotes it in `Impact`. This skill alone writes and publishes the card.

## Step 2 — Semantic understanding

Answer all five from the diff, not the description. One line each into `$WORK/answers.txt`,
prefixed `Q1:` … `Q5:`. An answer that anchors in nothing — no path, symbol or condition — is not
an answer; rewrite it before going on.

- **Q1 — State the root cause in one sentence.** Not the symptom, not a list of mitigations. A body
  listing three improvements instead of one causal change is the tell that nobody found the cause.
- **Q2 — Name the route.** Which module, which function, which call path now behaves differently,
  and why there rather than at the layer above or below.
- **Q3 — What does this make observable to an operator?** A behaviour, an interface, a default, a
  flag, an artifact path, a metric, a log line. If the answer is "nothing", say what makes that
  true — that claim is what the exemption in `AGENTS.md` rests on.
- **Q4 — Name every consumer of a changed value.** For each new or changed status string, enum
  member, field, keyword argument or return shape: the membership tests, the call sites, the
  readers of the persisted document, the report that names it. Grep, do not guess.
- **Q5 — What would it take for this change to be wrong?** Name the input, trace shape, format or
  configuration that would make it produce a wrong answer. "Nothing" is not an answer.

## Step 3 — Core-file risk

Write one line per backbone file the diff touches into `$WORK/core_files.txt`:

```
<path> TIER1|TIER2|TIER3 COVERED|GAP|N/A -- <reason naming what THIS PR changed>
```

Every changed non-test file under `TraceLens/` gets a line, Tier 3 included — check the list against
`files.txt`. Writing a tier lower than `references/tiers.md` gives it is not a route past the checks
the real tier requires.

`COVERED` = the blast radius is exercised by this PR's tests or is unreachable from the change.
`GAP` = it is not, and that goes on the card. `N/A` = the change cannot reach it. A reason that
names no file or symbol this PR changes is worthless — "core file, large blast radius" is equally
true of every PR ever opened against that file.

Tiers come from [`references/tiers.md`](references/tiers.md): a table of the backbone files, and
Q1–Q4 for anything not in it, including new files. Q1b is the one that bites — the `console_scripts`
in `setup.py` and the skill-name routing under `TraceLens/Agent/**/skills/**` resolve a
`module:main` or a skill name by string, so a renamed `main`, a moved module or a renamed skill
passes every import check, passes lint, passes collection, and fails only when someone invokes the
installed command or the skill. Grep the string, not the symbol.

## Step 4 — Rule checklist

Adjudicate every rule id in `$WORK/rules.txt`. One line each into `$WORK/verdicts.txt`:

```
<RULE-ID> FIRE|CLEAR|N/A -- <reason naming file:line, symbol, or the condition>
```

`CLEAR` is a claim that you looked and it does not apply *to this diff*; the reason is what makes
it checkable. "ok", "n/a", "fine" are not reasons. Step 1b already cut the list to what this diff
can trigger, so there is no rule here you may pass over because the list looked long. A `FIRE`
must cite a file this PR changes; everything else — the header stating the contract, the doc
naming the flag, the doc that did not move — is evidence and welcome beside it.

## Step 5 — AI-code diagnostic

A clean, well-written description is something AI produces easily; these are the structural places
a diff that reads well hides its defects. One line per check into `$WORK/ai_diagnostic.txt`:

```
<check>: CLEAN|HIT -- <what you looked at and what you found>
```

"clean" alone is not an answer; a reason that names nothing in the diff is not one either.

1. `wiring` — **both directions.** Every first-party import the diff adds resolves against the merge
   base. Every name-resolved entry (a `console_scripts` `module:main`, a skill name, a registry key)
   has a module and symbol that exist. Then the inverse: an added identifier whose head-tree
   occurrence count is 1 is a writer with no reader; a removed caller whose helper survives is a
   reader with no writer. Both are blocking.
2. `twins` — **Twin divergence.** Mirrored code half-adapted: the sibling report generators
   (`generate_perf_report_jax` / `_pytorch` / `_rocprof` / the pftrace variants), a persisted schema
   and the readers that mirror its shape (`candidate_schema.py`, `kernel_source/contract.py`), or any
   two copies of the same parser. The defect is the asymmetry, not the copy.
3. `claims` — **Claim against code.** Does the code enforce what the description, the docstring, the
   comment and the doc assert? Every number, flag name, path and default in the description must
   be greppable in the head tree. A number you cannot trace to an output is `[unverified]` and is
   never repeated as fact.
4. `silent-failure` — **Safety theater and silent failure.** For each new guard, `try`, `except` or
   default: is it reachable, will it ever fire, does it convert a failed load, a failed parse or a
   failed write into a plausible-looking value? A gate that coalesces a missing input to a passing
   default is the blocking shape.
5. `test-falsifies` — **Test calibrated to pass, not to falsify.** Does the test drive the production
   entry point or a mock of it? Does it assert behaviour or restate the implementation? Would it fail
   on the merge base? A regression test that passes on base pins nothing.
6. `constants` — **Unjustified constants and unbounded lifetimes.** A new timeout, budget, size or
   threshold literal: finite, positive, single-sourced, and derived from somewhere. A subprocess with
   no timeout and no kill path.

## Step 6 — Free-form pass, then the build-it-again and blind-spot lines

Read the diff as someone who knows this system. Does the approach belong at this layer? Any
correctness risk the rules missed — a trace parsed twice into two trees, a reader landing on a
persisted shape the new code cannot read, a destructive sweep scoped by pattern rather than by what
this run owns, a number compared against one another measurement produced?

Then two questions, both answered in full rather than assented to.

Append a `BUILD:` line to `$WORK/answers.txt`: **"If none of this code existed, what would you
build — and does every mechanism this diff adds need to exist?"** Name what you would build, then
say which of the diff's parts it does not contain. A part that survives that comparison only
because it is already written is the answer this question exists to catch. Anything found here is
a `Contract violation` candidate and carries the `AGENTS.md` bullet and the owner module with it,
or it is taste and stops here.

Append a `BLIND:` line: **"Is there any correctness risk, resource hazard, or behavioural edge
case in this diff that none of Steps 1-5 caught?"** A bare "no" is not an answer — say what you looked for and did not find. Anything found
after this point goes on the card marked `-- late finding` rather than back into a finished
artifact, so that the order the review ran in stays legible.

## Step 7 — Refutation

Try to kill each candidate finding before it reaches the card. One block per finding in
`$WORK/refutations.txt`:

```
FINDING: <RULE-ID|free:slug>
ATTEMPT: <what you opened, ran or compared to kill it -- must name a file, symbol or command>
OUTCOME: SURVIVES|DROPPED -- <what that showed>
```

The key is the same one the card will use, and every `FIRE` in `verdicts.txt` needs a block. An
`ATTEMPT` that names nothing openable is not a refutation: nobody can repeat it. With nothing to
refute, write a single `FINDING: none -- <reason>` line; an empty file reads the same as a skipped
step.

Attack in this order: is the line added by this PR or pre-existing context around an added line
(compare against `base.txt`); does the symbol resolve somewhere the diff did not show; is the
trigger reachable in a real configuration; is the point already made in `comments.txt` by anything
other than an earlier review-pr card. A finding on an earlier card is not "already made": re-verify
it at the current head, keep it if it still holds, drop it if it was fixed.

Then hand `card.md`, the diff and `base.txt` to a reader who has not seen your reasoning — a second
agent or a person — with every finding false until defended. `$WORK/independent.txt` takes the same
`FINDING` / `ATTEMPT` / `OUTCOME` blocks, one per finding that survived above. With no such reader,
write `FINDING: none -- no independent reader available` and say so on the card.

## Step 8 — Verdict

Before writing the card, walk `verdicts.txt` in both directions: nothing goes on the card that is
anchored in no changed file, and nothing marked `FIRE` quietly vanishes from it — report it, change
the verdict, or write `-- not reported: <reason>`.

### Card contract

The bracketed key joins the finding back to its `FIRE` line in `verdicts.txt` and to its surviving
blocks in `refutations.txt` and `independent.txt`. A finding with no key cannot be cross-checked.

```
## PR #NNN -- <title>

What it does: <one or two sentences: the wrong behaviour or missing capability, and the route
taken. Written for someone who has not read the diff.>

Blocking issues: <N | none>

1. [<RULE-ID|free:slug>] <one-line summary> [verified|inferred]
   Problem: <what is wrong> path/to/file.py:123
   Impact: <what it costs at runtime>
   Action: <verb> <what to change>
2. ...

deferred: <key> -- <reason>

Checked: <paths and symbols read> | Ran: <commands> | Base: <merge-base sha> | Head: <head sha>
```

At most 5 findings, ranked most-severe first by (severity, then blast radius). A sixth that
survived both refutation passes is not dropped in silence — it goes on a `deferred:` line, which is
the only thing that may stand in place of reporting it.

Use `free:<slug>` as the key for a Step 6 free-form finding; it is held to the same two refutation
passes as a rule finding.

A clean review writes `Blocking issues: none` and no numbered findings — but the
surviving-but-unreported scan still runs, so `none` cannot be used to bury a `FIRE` that survived
refutation.

### Evidence threshold

- `[verified]` — you opened the code, followed the chain, and can name the input, configuration or
  trace shape that triggers it.
- `[inferred]` — plausible, not confirmed. An inferred finding is not blocking: verify it or delete
  it, do not ship it as a question at the bottom of the card.

A finding with no `path:line` does not go on the card, and one that stops at "likely the root
cause" with no chain is not shippable.

### CI failure classification

Read `ci.txt` before blaming the PR:

- Which sha did each check run against? A success attached to an older head does not cover commits
  pushed afterwards. A narrow subset of workflows reporting while the diff touches library logic
  means the full matrix has not run.
- Does the same job fail the same way on `main` in the same window? Then it is baseline, not a
  regression introduced here.
- Infra shapes — runner acquisition, artifact upload, dependency resolution, expired logs — are
  flakes: ask for a rerun rather than quoting them as failures.
- `mergeable: CONFLICTING` in `meta.txt` is blocking on its own; ask for the rebase.

### SKIPPED protocol

When a step genuinely cannot run — no network for `openprs.txt`, no second reader for Step 7, a
diff too large to read — write `SKIPPED: <step> -- <why, and what is therefore unchecked>` into
that step's artifact and carry the same line onto the card. A `SKIPPED` artifact means that axis
was **not checked**; silence there is never read as clean. Skipping a step without recording it is
itself a review defect.

## Publishing

Post the conclusion to the PR in English. No emoji, no signature.

```bash
# blocking issues
gh pr review <n> --request-changes --body "<conclusion>"
# no blocking issues: first dismiss your own earlier CHANGES_REQUESTED review, then
gh pr comment <n> --body "<conclusion>"$'\n\nLGTM'
```

Never approve and never merge: both belong to the human reviewer the author brings in after LGTM.
The clean comment still carries the `Checked:` / `Ran:` line so the author sees the review's depth,
not a bare LGTM; it has two parts and the `LGTM` line, and stops there.

## Verifying a sub-agent's finding

A finding produced by a sub-agent is a hypothesis. Before publishing it: open the cited code and
confirm the logic is there; reproduce with the smallest run (the changed function or its one test,
never the full suite); diff against `base.txt` to confirm this PR introduced it; and judge whether
the trigger is reachable in a real configuration. A finding that fails any of these is deleted, not
downgraded. Nothing in the output says "a sub-agent found" — you own every line.

## Adding a new rule

When a human reviewer catches something this skill missed:

1. Add the rule body to `rules.md` under its family, with the real PR it was learned from quoted as
   evidence. A rule with no PR behind it is a hypothetical and does not go in.
2. Put its id on an index row whose trigger a reviewer can match against `files.txt` and the diff,
   or add a row. A rule on no row is never read.
3. Write the false-positive self-check into the body: the condition under which the shape is
   correct and the rule must stay silent.
4. Commit as `review-pr: add <ID> from #<NNN> -- <one line>`.

**Nothing new goes in this file.** SKILL.md is budgeted at 350 lines and holds only what every
review needs — past that length a skill stops being read in full, and an unread instruction looks
like coverage without being it. Conditional content goes in `rules.md` and reaches the reviewer
through the index; lookup tables go in `references/`; executable content goes in a script. Raising
the budget makes this file less likely to be read — do it in a commit that says why.
