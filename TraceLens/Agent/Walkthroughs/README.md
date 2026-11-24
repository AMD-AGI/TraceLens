<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

See LICENSE for license information.
-->

# TraceLens Walkthroughs

Two skills that each collect a trace on this machine and run the TraceLens Agent on it from one prompt:

- `tracelens-profile-analyze` profiles a toy model training step.
- `tracelens-inference-analyze` profiles Qwen3-8B serving on vLLM or SGLang with [Magpie](https://github.com/AMD-AGI/Magpie).

## Prerequisites

- An AMD GPU whose platform has an arch file in `TraceLens/Agent/Analysis/utils/arch/`
- Docker, usable without sudo
- TraceLens installed editable from a git checkout: `pip install -e <checkout>`
- `tracelens-inference-analyze` only: a Magpie checkout in `MAGPIE_DIR` (otherwise the skill clones one), and about 16 GB free in the HuggingFace cache

## Quick Start - How to Use

In an agent chat that supports skill discovery, invoke one of:

```
"Follow the tracelens-profile-analyze skill installed with TraceLens"
```

```
"Follow the tracelens-inference-analyze skill installed with TraceLens"
```

Add "with SGLang", "in container <name>" or "output to <dir>" to override a default. The defaults are under Placeholders in [tracelens-profile-analyze](skills/tracelens-profile-analyze/reference.md#placeholders) and [tracelens-inference-analyze](skills/tracelens-inference-analyze/reference.md#placeholders).

## Results

In reading order, under the output directory:

- `analysis/analysis.md` and `analysis/analysis.json`
- the perf report `.xlsx` and `perf_report_csvs/` in `analysis/`
- `cache/analysis_run.yaml`, the config to rerun the Agent
- `tracelens-inference-analyze` only: `profile/attempt_<n>/benchmark_<framework>_<timestamp>/summary.txt` of the benchmark run

## Workflow

```mermaid
flowchart LR
  E[Environment] --> T[Profile toy_mlp] --> A[Analyze] --> S[Summary]
  E --> M[Magpie profile and split] --> C[Check profile] --> A
  C -- findings --> M
```
