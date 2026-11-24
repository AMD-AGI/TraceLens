---
name: tracelens-profile-analyze
description: >-
  Profiles a bundled bf16 MLP training step in a ROCm PyTorch container on this machine and runs
  the TraceLens analysis orchestrator on the trace without asking anything, then prints
  analysis.md and analysis.json. Use when the user asks to follow the tracelens-profile-analyze
  skill or to try TraceLens profiling and analysis end to end.
license: MIT
---

<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

See LICENSE for license information.
-->

# TraceLens profile and analyze

## Full procedure

Read [reference.md](reference.md) before Step 0 and run every step from it.

## Workflow index

| Step | Name | Gate |
|---|---|---|
| 0 | Environment | every command succeeds and `platform` is set |
| 1 | Profile | the trace file exists |
| 2 | Analyze (orchestrator sub-agent) | `result.json` outcome `analyzed` and `analysis.json` rendered; a failure is relaunched once |
| 3 | Summary | always runs |

## Rules

- Never ask the user; the prompt may override any Placeholder.
- Stop means: print `[DIAG:walkthrough:STEP<N>_<CODE>]` and the reason, run Step 3, end.
- Read only the files each step names, never the instruction file of a sub-agent a step launches.
- Never analyze the trace by hand to work around a failed step.

## Primary outputs

`<out>/analysis/analysis.md`, `<out>/analysis/analysis.json`, `<out>/cache/analysis_run.yaml`.
