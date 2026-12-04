<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

See LICENSE for license information.
-->

# TraceLens Walkthroughs

Two skills that each collect a trace on this machine and run the TraceLens Agent on it from one prompt:

- `tracelens-eager-analysis` profiles a toy model training step.
- `tracelens-inference-analysis` profiles Qwen3-8B serving on vLLM or SGLang with [Magpie](https://github.com/AMD-AGI/Magpie).

## Prerequisites

- An AMD GPU. One without an arch file in [`TraceLens/Agent/Analysis/utils/arch/`](../Analysis/utils/arch/) is measured once at Step 0, which adds a few minutes.
- Docker
- TraceLens installed editable from a git checkout: `git clone https://github.com/AMD-AGI/TraceLens && pip install -e TraceLens`
- `tracelens-inference-analysis` only: a Magpie checkout in `MAGPIE_DIR` (otherwise the skill clones one), and about 16 GB free in the HuggingFace cache

## Quick Start - How to Use

In an agent harness that discovers skill files, send one of:

```
"Follow the tracelens-eager-analysis skill installed with TraceLens"
```

```
"Follow the tracelens-inference-analysis skill installed with TraceLens"
```

Add any of these to the prompt:

| Add | Effect |
|---|---|
| `on GPU <n>` | use GPU `<n>` (default 0) |
| `in container <name>` | eager: run in that existing container, on the GPUs it exposes; inference: serve with that container's image |
| `output to <dir>` | write results under `<dir>` |
| `with SGLang` | inference only: serve with SGLang instead of vLLM |

For example:

```
"Follow the tracelens-inference-analysis skill installed with TraceLens with SGLang on GPU 4"
```

The defaults are under Placeholders in [tracelens-eager-analysis](skills/tracelens-eager-analysis/reference.md#placeholders) and [tracelens-inference-analysis](skills/tracelens-inference-analysis/reference.md#placeholders).

## Results

Under the output directory, by default `<checkout>/walkthrough_runs/eager_<timestamp>` or `inference_<timestamp>`:

- `analysis/analysis.md`, the Agent's report. Read this first.
- the perf report `.xlsx` and `perf_report_csvs/` in `analysis/`
- `tracelens-inference-analysis` only: `profile/attempt_<n>/benchmark_<framework>_<timestamp>/summary.txt` of the benchmark run
