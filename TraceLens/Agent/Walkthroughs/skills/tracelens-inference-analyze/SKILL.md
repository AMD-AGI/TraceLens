---
name: tracelens-inference-analyze
description: >-
  Profiles Qwen3-8B bf16 serving on vLLM or SGLang with the Magpie profiling skill on this
  machine, checks the trace, and runs the TraceLens analysis orchestrator in inference mode
  without asking anything, then prints analysis.md and analysis.json. Use when the user asks to
  follow the tracelens-inference-analyze skill or to try TraceLens inference analysis end to end.
license: MIT
---

<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

See LICENSE for license information.
-->

# TraceLens inference profile and analyze

## Full procedure

Read [reference.md](reference.md) before Step 0 and run every step from it.

## Workflow index

| Step | Name | Gate |
|---|---|---|
| 0 | Environment | every command succeeds, `platform` is set and Magpie imports |
| 1 | Profile and split (Magpie sub-agent) | `result.json` outcome `profiled` |
| 2 | Check the profile | the triage runner exits 0; findings rerun Step 1 |
| 3 | Analyze (orchestrator sub-agent) | `result.json` outcome `analyzed` and `analysis.json` rendered; a failure is relaunched once |
| 4 | Summary | always runs |

## Rules

- Never ask the user; the prompt may override any Placeholder.
- Stop means: print `[DIAG:walkthrough:STEP<N>_<CODE>]` and the reason, run Step 4, end.
- Read only the files each step names, never the instruction file of a sub-agent a step launches.
- Never analyze the trace by hand to work around a failed step.

## Primary outputs

`<out>/analysis/analysis.md`, `<out>/analysis/analysis.json`, `<bench_dir>/summary.txt`.
