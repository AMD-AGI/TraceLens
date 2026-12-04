<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

See LICENSE for license information.
-->

# TraceLens Walkthroughs

Two skills that each collect a trace on this machine and run the TraceLens Agent on it from one prompt:

- `tracelens-eager-analysis` profiles a toy model training step.
- `tracelens-inference-analysis` profiles Qwen3-8B serving on vLLM or SGLang with [Magpie](https://github.com/AMD-AGI/Magpie).

## Prerequisites

- An AMD GPU whose platform has an arch file in `TraceLens/Agent/Analysis/utils/arch/`
- Docker, usable without sudo
- TraceLens installed editable from a git checkout: `pip install -e <checkout>`
- `tracelens-inference-analysis` only: a Magpie checkout in `MAGPIE_DIR` (otherwise the skill clones one), and about 16 GB free in the HuggingFace cache

## Quick Start - How to Use

In an agent chat that supports skill discovery, invoke one of:

```
"Follow the tracelens-eager-analysis skill installed with TraceLens"
```

```
"Follow the tracelens-inference-analysis skill installed with TraceLens"
```

A run takes about 15 min for eager and about 45 min for inference, mostly the image pull, plus the benchmark for inference.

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

In reading order, under the output directory:

- `analysis/analysis.md` and `analysis/analysis.json`
- the perf report `.xlsx` and `perf_report_csvs/` in `analysis/`
- `cache/analysis_run.yaml`, the config to rerun the Agent
- `tracelens-inference-analysis` only: `profile/attempt_<n>/benchmark_<framework>_<timestamp>/summary.txt` of the benchmark run
