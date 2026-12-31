---
name: magpie-benchmark-profiling
description: >-
  Runs Magpie LLM inference benchmarks (vLLM, SGLang, or ATOM), applies TraceLens profiling
  patches and profiler tuning, collects PyTorch profiler traces on the local or a remote GPU node,
  verifies trace quality, and splits traces for TraceLens inference analysis. Use when
  the user asks to follow the Magpie Benchmark + Profiling skill, profile LLM inference,
  collect vLLM, SGLang, or ATOM traces, or prepare traces for the analysis orchestrator.
license: MIT
---

<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

See LICENSE for license information.
-->

# Magpie benchmark + profiling

Drive end-to-end **Magpie** benchmark runs with **PyTorch profiler** traces suitable for **`TraceLens_generate_perf_report_pytorch_inference`** and the [Analysis orchestrator](../../../Analysis/README.md): patched Docker images when needed, YAML and InferenceX script edits, targeted vs full profiling modes, local or remote execution, trace QA, and steady-state trace splitting.

## Full procedure

Follow **[reference.md](reference.md)** for every step (node and environment prompts, `build_docker_*.sh` usage, `EXTRA_VLLM_ARGS` / SGLang / `EXTRA_ATOM_ARGS` flags, `benchmark_lib.sh` / `benchmark_serving.py` patches, cleanup, split command, and pitfalls).

## Workflow index

```
0. Gather execution environment (node: `local` or an SSH host; conda or virtual environments with Magpie and TraceLens; TraceLens root) and workload (fixed_seq or agentx)
1. Use the named YAML, a matching one from Magpie examples/benchmarks, or a template; optionally build TraceLens-patched Docker image (vLLM, SGLang, or ATOM)
2. Ensure torch profiler enabled; apply common graph/capture flags (SGLang: generic shape profiler, not shape discovery); fixed_seq: targeted vs full profiling; agentx: capture settings, plus profiler.tracelens checkout and capabilities
3. Run: python -m Magpie benchmark --benchmark-config <yaml> (long-running; monitor via docker)
4. Monitor container / logs on the target node
5. After Step 6: triage.runner --bench-dir profile checks (skipped in unattended mode)
6. split_trace.main on rank-0 trace; print (do not run) generate_perf_report_pytorch_inference.py command
```

## Rules

- Do **not** guess node names, environments or repo paths — ask the user (see reference Step 0). In unattended mode, ask nothing (see reference **Unattended mode**).
- Discover supported versions at runtime from the patch folders under `examples/custom_workflows/inference_analysis/` (each name carries the version it covers) and the base images from `build_docker_vllm.sh` / `build_docker_sglang.sh` / `build_docker_atom.sh`; do not hardcode version matrices in chat.
- After Step 6, **print only** the suggested `generate_perf_report_pytorch_inference.py` invocation for the user; the skill does not substitute for their analysis run unless they ask.

## Primary outputs

- **`results/benchmark_{framework}_{timestamp}/`**: `torch_trace/`, logs, `benchmark_report.json`, etc. (see reference **Output Structure**).

## Skill layout

Bundled as: `TraceLens/Agent/Profiling/skills/magpie-benchmark-profiling/` (`SKILL.md`, `reference.md`, `templates/`). Cursor’s default project skill discovery uses `.cursor/skills/`; symlink or copy this folder there if you rely on automatic skill pickup.
