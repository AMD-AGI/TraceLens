---
name: tracelens-eager-analysis
description: >-
  Profiles a bundled bf16 MLP training step in a ROCm PyTorch container on this machine and runs
  the TraceLens analysis orchestrator on the trace without asking anything, then summarizes the
  findings and lists the report files. Use when the user asks to follow the tracelens-eager-analysis
  skill or to try TraceLens eager analysis end to end.
license: MIT
---

<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

See LICENSE for license information.
-->

# TraceLens eager analysis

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
- Never poll a command or sub-agent with sleeps or status reads; wait for it to finish. Run a
  command that can outlast your longest tool timeout in the background and wait for its
  completion notice.

## Primary outputs

`<out>/analysis/analysis.md`, `<out>/analysis/analysis.json`, `<out>/cache/analysis_run.yaml`.
