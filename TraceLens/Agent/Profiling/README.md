<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

See LICENSE for license information.
-->

# TraceLens Agent: Magpie Benchmark + Profiling

The TraceLens Agentic Profiling module drives LLM inference benchmarking and PyTorch profiler trace collection using the [Magpie](https://github.com/AMD-AGI/Magpie) framework. A skill coordinates environment setup, Docker image patching, profiler-window tuning, benchmark execution, trace verification, and trace splitting — producing traces that are ready for the [TraceLens Analysis Orchestrator](../Analysis/README.md). Supports vLLM, SGLang, and ATOM, in eager or graph-replay + capture mode.

---

## Prerequisites

### 1. Install TraceLens

The skill ships inside the TraceLens package.

**Local (no container):**

```bash
pip install git+https://github.com/AMD-AGI/TraceLens.git
```

**Cluster with container:**

```bash
ssh <node>
docker exec -it <container> bash
pip install git+https://github.com/AMD-AGI/TraceLens.git
```

### 2. Set up the benchmark host

- SSH access to a GPU node with Docker and AMD/NVIDIA GPUs
- A conda environment with [Magpie](https://github.com/AMD-AGI/Magpie) installed
- HuggingFace weights cached locally or an `HF_TOKEN` for gated models
- A Magpie benchmark YAML config (typically under `Magpie/examples/`)

---

## Quick Start - How to Use

> **Note**: The instructions below use the Cursor IDE and CLI (`agent`), but the skill is portable. It also works with Claude Code CLI (`claude`) and other agentic runners that support skill file discovery.

> **Skill paths in the package:** The profiling skill lives under `TraceLens/Agent/Profiling/skills/magpie-benchmark-profiling/` (`SKILL.md` + `reference.md`). Cursor’s default project skill discovery uses `.cursor/skills/`; symlink or copy `skills/magpie-benchmark-profiling` there if your workflow relies on automatic skill pickup.

The [inference walkthrough](../Walkthroughs/README.md) runs this skill unattended on a fixed Qwen3-8B workload and analyzes the trace.

### To run via Cursor chat:

1. **In a Cursor chat with Claude Opus 4.7 High with context length 1M, invoke:**
   ```
   "Follow the Magpie Benchmark + Profiling skill installed with TraceLens and run the benchmark + trace collection workflow on <path_to_config.yaml>"
   ```

2. **Provide if prompted:**
   - Target node, conda env name, conda install path
   - Whether the Docker image is already patched, or a vLLM version tag / SGLang GPU type / ATOM version tag to build a patched image (nothing to build on vLLM v0.26.0+, or on ATOM nightlies from 2026-07-22 onward)
   - Profiling mode: targeted steady-state window (recommended) vs full benchmark

3. **Results:**
   - **Primary output**: per-rank PyTorch profiler traces in `results/benchmark_{framework}_{timestamp}/torch_trace/`, ready for the [Analysis Orchestrator](../Analysis/README.md).
   - **Trace splits** (after Step 6): `torch_trace/trace_split/` with `mixed_steady_state_*.json.gz` (recommended), `prefilldecode_steady_state_*.json.gz`, `decode_only_steady_state_*.json.gz`, and `execution_details.json` / `.csv`.
   - **Benchmark artifacts**: `benchmark_report.json`, `summary.txt`, `config.yaml`, container/server logs.

### To run via CLI (headless):

Use the Cursor `agent` CLI to run the skill non-interactively. Install with:

```bash
curl https://cursor.com/install -fsS | bash
```

Then pass all parameters inline so no prompts are needed:

```bash
agent --model claude-opus-4-7-high --print --force --trust \
    "Follow the Magpie Benchmark + Profiling skill installed with the TraceLens pip package (look under TraceLens/Agent/Profiling/skills/magpie-benchmark-profiling/ in the package installation directory) and run the benchmark + trace collection workflow on <path_to_config.yaml>, node <node>, conda env <env>, Docker image patched <yes|no, vllm_version=vXX or sglang gpu_type=<gpu_type> if no>, profiling mode <targeted|full>, output to <workspace_dir>"
```

If you only plan to run profiling interactively through the Cursor IDE chat, you can skip installing the CLI.

---

### Output Files

```
results/benchmark_{framework}_{timestamp}/
├── benchmark_report.json           # Parsed benchmark metrics
├── summary.txt                     # Human-readable summary
├── config.yaml                     # Snapshot of run configuration
├── benchmark_stdout.log            # Container stdout
├── benchmark_stderr.log            # Container stderr
├── server.log                      # Inference server log
└── torch_trace/                    # PyTorch profiler traces
    ├── *-TP-{N}-{DECODE,EXTEND}.trace.json.gz   # SGLang per-rank traces
    ├── merged-*.trace.json.gz                   # SGLang merged trace
    ├── *-rank-{N}.*.pt.trace.json.gz            # vLLM per-rank traces
    ├── *async_llm.*.pt.trace.json.gz            # vLLM CPU-side AsyncLLM trace
    ├── rank_{N}/*.pt.trace.json.gz              # ATOM per-rank traces (one subdir per rank)
    ├── capture_traces/                          # Graph-capture traces (graph mode)
    └── trace_split/                             # Step 6 output (ready for analysis)
```

---

## Architecture

### Workflow Overview

The skill walks through a fixed sequence of steps that prepare the host, run the benchmark, and split traces into analysis-ready windows.

```mermaid
flowchart TD
    Step0["Step 0: Gather Environment (node, conda env)"]
    Step1["Step 1: Read Benchmark Config"]
    Step1b["Step 1b: Check / Build Patched Docker Image"]
    Step2["Step 2-2b: Enable Profiler + Apply Common Flags + Choose Profiling Mode"]
    Step3["Step 3-4: Run Benchmark over SSH + Monitor"]
    Step5["Step 5: Verify Trace Quality"]
    Step6["Step 6: Split Traces (steady-state windows)"]
    Analysis["Hand off to Analysis Orchestrator"]

    Step0 --> Step1 --> Step1b --> Step2 --> Step3 --> Step5 --> Step6 --> Analysis
```

### Orchestrator

The **Magpie Benchmark + Profiling** skill coordinates the entire trace-collection workflow. It optionally builds a patched Docker image, mutates the benchmark YAML and Magpie scripts (`benchmark_lib.sh`, `benchmark_serving.py`) to enable profiling, runs the benchmark on a remote node, verifies that the traces contain GPU kernels, and splits the rank-0 trace into steady-state windows ready for `TraceLens_generate_perf_report_pytorch_inference`.

### Supported Frameworks

| Framework | Build Script (patched image) | Targeted-Window Mechanism |
|-----------|------------------------------|---------------------------|
| **vLLM** (`framework: vllm`) | `examples/custom_workflows/inference_analysis/build_docker_vllm.sh <version_tag>` | `EXTRA_VLLM_ARGS` profiler-config flags + `benchmark_lib.sh` `num_prompts` patch |
| **SGLang** (`framework: sglang`) | `examples/custom_workflows/inference_analysis/build_docker_sglang.sh` (`--sglang-version`, `--gpu-type`) | `benchmark_serving.py` `start_step`/`num_steps` patch + `benchmark_lib.sh` `num_prompts` patch |
| **ATOM** (`framework: atom`) | `examples/custom_workflows/inference_analysis/build_docker_atom.sh <version_tag>` | `benchmark_serving --profile` window via the `start_profile`/`stop_profile` endpoints (no `num_prompts` patch needed) |

The skill parses the `case` blocks of these scripts at runtime to discover currently supported tags.

For vLLM, the two profiler options the workflow relies on — `--profiler-config.capture_torch_profiler` (graph-capture traces) and `--profiler-config.detailed_trace_annotation` (roofline annotations) — come from a TraceLens patch on **v0.14-v0.25** and from upstream vLLM on **v0.26.0 and later** ([vllm-project/vllm#37524](https://github.com/vllm-project/vllm/pull/37524)). A patched image is therefore only needed for **v0.14-v0.25**; on **v0.26.0 and later** a stock upstream image works unchanged, since this workflow never needs TraceLens inside the container — the server only writes traces, and all analysis runs on the host against the mounted output directory. The server flags are identical either way. `capture_torch_profiler` is a boolean, and traces always land in `<torch_profiler_dir>/capture_traces`.

For ATOM, the equivalent knobs are the `ATOM_ENABLE_DETAILED_ANNOTATION` environment variable (roofline annotations) and the `--mark-trace` server flag (graph-capture traces). These come from a TraceLens patch on **0.1.3 through 0.1.6rc** and from upstream ATOM on **nightly builds from 2026-07-22 onward** ([ROCm/ATOM#477](https://github.com/ROCm/ATOM/pull/477), merged 2026-07-21 — after `release/v0.1.6` was branched, so no tagged release contains it). Magpie treats ATOM as a first-class framework: it sets `ATOM_TORCH_PROFILER_DIR` automatically when `torch_profiler.enabled: true`, and forwards `EXTRA_ATOM_ARGS` to the server launch. Two ATOM-specific constraints: it is **single-node only**, and the `benchmark_lib.sh` `num_prompts` patch is **not** needed because the built-in runner script already defaults `NUM_PROMPTS` to `CONC * 10`.

### Profiling Modes

| Mode | When to use | What happens |
|------|-------------|--------------|
| **Targeted steady-state window** | Recommended; smaller, focused traces of steady-state decode | Computes `delay_iters` / `max_iters` from `OSL`, `CONC`, `RANDOM_RANGE_RATIO`; framework-specific edits applied; `num_prompts` multiplier raised so the window is reached |
| **Full benchmark** | When you need the entire run (warmup + steady state + ramp-down) | No targeted-window edits; common profiler flags still required; traces can be several GB per rank |

### Execution Environments

| Environment | What happens |
|-------------|--------------|
| **Cluster + container** (default) | Commands wrapped with `ssh <node>`; Magpie launches a `--rm` container and bind-mounts the workspace at `/workspace` |
| **Local** (`--run-mode local`) | Commands run directly; profiler-config paths use the host trace directory |

## Trace Quality Check

`python -m TraceLens.Agent.Analysis.triage.runner --bench-dir <benchmark-dir> [--out-dir <dir>]` checks a Magpie run before analysis. It verifies that the traces exist and include GPU kernels, CPU call stacks, inference annotations, the expected step count (AgentX: `num_steps`) and, when there are captures, graph launches. It checks the trace split through `split_manifest.json`, and reports the `benchmark_report.json` result, including the root-cause line when the benchmark failed. See the [triage README](../Analysis/triage/README.md).

## Trace Splitting and Handoff to Analysis

Step 6 produces split traces in `torch_trace/trace_split/` via `TraceLens.TraceUtils.split_trace.main`. The skill then prints (but does **not** run) a `generate_perf_report_pytorch_inference.py` command that the user can launch to feed the split traces into the [TraceLens Agent](../Analysis/README.md). See [Generate a PyTorch inference performance report](../../../docs/how-to/generate-perf-report-pytorch-inference.md) for splitting heuristics and prefill/decode mix selection.

## Bug Reporting

Please include the following details when reporting an issue. Please use direct or internal channels to share sensitive data.

- Description
- Software Version (TraceLens, Magpie, vLLM/SGLang, Docker image tag)
- Hardware (GPU model, GPU count / TP)
- Benchmark YAML Config Used
- Profiling Mode (targeted vs full; computed `delay_iters` / `max_iters` if applicable)
- Issue Observed / Expected Behavior
- Scripts/Commands Used
- Error/Unexpected Behavior
- Trace Files Collected (sizes, naming, event category counts from Step 5)
