<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

See LICENSE for license information.
-->

# TraceLens Agent

The TraceLens Agent is an agentic performance analysis tool that generates actionable optimization recommendations for training and inference workloads. The system supports automated analysis of training and inference traces supported by TraceLens. Skills have been employed to define a structured workflow and interpret analysis results, combined with codified analysis to offer repeatability and reliability. The output is a single stakeholder-facing report (`analysis.md`) organized as a prioritized bottleneck list. Findings are ranked and grouped into three tiers (Compute Kernel Optimizations, Kernel Fusion Opportunities, and System-Level Optimizations), and each finding carries the supporting evidence, the reasoning behind the call-out and a possible concrete resolution.

## Analysis Modes

**Standalone**: Single-trace roofline analysis. Suitable when a single trace is available and the goal is to identify where performance falls short of hardware limits. Recommended default for performance analysis.

**Comparative**: Two-trace gap analysis. The agent compares a primary trace against a reference trace (e.g. a different platform, a tuned config) and identifies inefficiencies in the primary trace relative to the reference. Suitable when the goal is to understand where the primary trace is slower than the reference. Comparative analysis works best when both traces are collected from the same framework (e.g. both from vLLM, both from SGLang, or both from ATOM). Cross-framework comparisons may produce misleading gap estimates due to structural differences in operation call stacks.

**Multi-trace standalone**: Several traces of one workload on one platform, such as the prefill and decode phases of an inference server, analyzed together into a single report. Kernel fusion and system-level analysis focus on the first job you list. Suitable when no single trace represents the workload. Set it up with a [YAML config](../../../docs/how-to/agent.md).

### Supported Analyses

| | Standalone | Comparative | Multi-trace |
|---|---|---|---|
| **Eager** | ✅ | ✅ | ✅ |
| **Graph + Capture** | ✅ | ✅ | ✅ |
| **Graph** | ⚠️ ¹ | ✅ ² | ⚠️ ¹ |

¹ Deterministic fallback report only.
² Semantic comparison, inference mode.

---

## Prerequisites

### 1. Install TraceLens

**Local (no container):**

```bash
pip install git+https://github.com/AMD-AGI/TraceLens.git
```

**Cluster with container:**

SSH into your node, exec into the container, and install.

Option 1: pip install

```bash
ssh <node>
docker exec -it <container> bash
pip install git+https://github.com/AMD-AGI/TraceLens.git
```

Option 2: pip install from source

```bash
ssh <node>
docker exec -it <container> bash
git clone https://github.com/AMD-AGI/TraceLens.git
cd TraceLens
pip install -e .
```

### 2. Collect a trace

The orchestrator runs against a PyTorch profiler trace. Collection is workload-specific:

- **Generic Eager Traces**: Instrument your loop with `torch.profiler.profile(...)`, enabling CPU-side call-stack and shape capture (`with_stack=True`, `record_shapes=True`). Profile a representative steady-state window (a handful of steps, post-warmup) and log the trace with `prof.export_chrome_trace(...)`. A single rank's trace is enough for per-rank analysis. See [Collect a trace](../../../docs/how-to/generate-perf-report-pytorch.md#collect-a-trace).
- **Inference Traces with Graph Capture**: Collection has framework-specific requirements. Follow guidelines in [Generate a PyTorch inference report](../../../docs/how-to/generate-perf-report-pytorch-inference.md). The [Profiling skill](../Profiling/README.md) automates vLLM/SGLang/ATOM benchmarking and PyTorch profiler trace collection via [Magpie](https://github.com/AMD-AGI/Magpie), producing analysis-ready traces. For graph-mode workloads you produce two artifacts: a graph-replay trace and a graph-capture folder. In inference mode with execution mode `graph replay + capture`, TraceLens merges call-stack and shape information from the capture folder into the replay tree before analysis.

### 3. Establish a hardware performance baseline

Roofline analysis compares each measured kernel against your GPU's max-achievable TFLOPS and memory bandwidth, so the analysis needs a `<platform>.json` arch file for your hardware. Bundled arch files live in [`utils/arch/`](utils/arch/); if your platform is not already there (or you want stack-specific measured values instead of published specs), generate benchmark-derived peak TFLOPS and memory bandwidth with the GPU microbenchmarking suite. It measures matrix/vector TFLOPS and memory bandwidth and writes the arch JSON in the exact shape the roofline expects. See the [Benchmarking README](../../PerfModel/benchmarking/README.md).

---

## Quick Start - How to Use

No trace yet? The [walkthroughs](../Walkthroughs/README.md) collect one and run this workflow on it.

> **Note**: The orchestrator skills are portable and work with agentic runners that support skill-file discovery (for example, Claude Code, Cursor, or Codex). The orchestrator and its subagent prompts live under `TraceLens/Agent/Analysis/skills/analysis-orchestrator/` (`SKILL.md`, `reference.md`, and `agents/*.md`).

### To run manually:

1. **In an agent chat with a capable frontier model that has a context length of 1M, invoke one of:**
   - Standalone (single eager trace):
    ```
    "Follow the analysis orchestrator installed with TraceLens and run the full agentic analysis workflow on <path_to_trace.json>"
    ```
   - Standalone (single graph replay trace with capture trace directory):
    ```
    "Follow the analysis orchestrator installed with TraceLens and run the full agentic analysis workflow on <path_to_trace.json> with capture folder <path_to_capture_folder>"
    ```
   - Comparative (two eager traces):
    ```
    "Follow the analysis orchestrator installed with TraceLens and run the full agentic analysis workflow on <path_to_trace1.json> and <path_to_trace2.json>"
    ```
   - Comparative (two graph replay traces with capture trace directories):
    ```
    "Follow the analysis orchestrator installed with TraceLens and run the full agentic analysis workflow on <path_to_trace1.json> with capture folder <path_to_capture1.json> and <path_to_trace2.json> with capture folder <path_to_capture2.json>"
    ```
    **NOTE**: Always pass **baseline** trace as trace1
   - Multi-trace standalone (one trace per job, e.g. prefill and decode):
    ```
    "Follow the analysis orchestrator installed with TraceLens and run a multi-trace standalone analysis on jobs decode (phase decode) <path_to_decode.json> and prefill (phase prefill) <path_to_prefill.json>"
    ```


2. **Provide if prompted:**
   - Trace file path
   - Platform (of first trace)
   - Analysis mode: default (training and non-vLLM/SGLang/ATOM eager inference) vs inference (vLLM/SGLang/ATOM)
   - If inference: execution mode (eager or graph replay + capture) and capture folder path if applicable
   - Node name / container name / venv name
   - Output directory (optional)


3. **Results:**
   - **User-facing output**: `analysis.md` is the only artifact intended for end-user review - a stakeholder report with prioritized recommendations organized into three sections: Compute Kernel Optimizations, Kernel Fusion Opportunities (experimental), and System-Level Optimizations. The Detailed Analysis section mirrors this order with detailed Compute Kernel Insights, Kernel Fusion Insights and System-Level Insights.
   - **Agent internals** (agent intermediates; review not recommended): `system_findings/`, `category_findings/`, `category_data/`, `cache/`, `perf_report_csvs/`, `perf_report.xlsx`. See [Output Files](#output-files) for the full layout.

### To run headless (non-interactive):

Any agentic CLI runner that supports skill-file discovery and headless (print/non-interactive) execution can drive the orchestrator without prompts. Consult your runner's docs for its command, its non-interactive/auto-approve flags, and its model-selection flag, then pass every parameter inline in the prompt:

```bash
<agent-cli> <headless-flags> --model <model> \
    "Follow the analysis orchestrator installed with the TraceLens pip package (look under TraceLens/Agent/Analysis/skills/analysis-orchestrator/ in the package installation directory) and run the full agentic analysis workflow on <path_to_trace.json> with platform <platform>, analysis mode <default|inference>, [execution mode <eager|graph replay + capture>, capture folder <path_to_capture_folder>,] node <node>, container <container>, output to <output_dir>"
```

Set `analysis mode inference` for vLLM/SGLang/ATOM traces (and include the `execution mode` / `capture folder` fields when using graph replay + capture); use `analysis mode default` for training and non-vLLM/SGLang eager inference. Passing all parameters inline avoids interactive prompts, which is useful for batch runs and CI pipelines (see `skills/analysis-orchestrator/evals/eval_scripts/generate_ref.sh` for an example).

The agent can also run from a run YAML instead of prompts; see [Run the agent from a YAML config](../../../docs/how-to/agent.md#run-the-agent-from-a-yaml-config).

---

## Integrating with Model Optimization Flows

`analysis.md` is designed to be consumed by both readers and optimization systems to iteratively resolve bottlenecks (kernel tuning, kernel fusion, model codebase updates, etc.).

### Anatomy of `analysis.md`

Every report has the same top-level structure, in this order:

1. **Executive Summary**: Narrative one-paragraph workload characterization, a metrics table (Total Time, Compute %, Idle %, Exposed Communication %, Top Bottleneck Category), and an embedded performance-improvement chart.
2. **Compute Kernel Optimizations**: Top Operations table followed by per-category P-items (P1, P2, …) sorted by `impact_score` (Score highlighting the impact of an optimization). Each P-item has an summarizing Insight / Action / Impact triplet.
3. **Kernel Fusion Opportunities (Experimental)**: Kernel fusion candidates 
4. **System-Level Optimizations (Experimental)**: System-level P-items (idle, memcpy, compute/comm overlap)
5. **Detailed Analysis**: Per-P-item drill-down (`Compute Kernel Insights`, `Kernel Fusion Insights`, `System-Level Insights`) with identification rationale, data tables, and reasoning.

### Reference snippets

The snippets below are illustrative excerpts showing the format of the agent's analysis report in the standalone mode. The performance data in them are example outputs that illustrate the agent's capabilities, not official performance benchmarks.

#### Compute Analysis

> <a id="detailed-analysis-compute-p1"></a>
> <!-- reasoning-candidate tier=compute rank=1 -->
> #### 🔴 P1: Compute-bound BF16 GEMMs underrunning roofline (Tensile)
>
> **Identification:** 18 BF16 `aten::mm` shapes were flagged as the dominant GEMM cluster in the trace, accounting for 45.7 s of GPU kernel time (~80.6% of compute time). All flagged operations dispatch through the **Tensile** backend with `bound_type = compute`. The cluster spans the large MLP shapes (M=24576, K=8192, N=28672), the gate/up shapes (N=10240), the QKV/output shapes (N=8192), and the LM-head shapes (N=128256). (source: `gemm_metrics.json` → `category_findings[0].members[]`, `operations[].library`, `operations[].efficiency.bound_type`)
>
> **Data:**
>
> | Operation | Args | Kernel Path | Kernel Name | Time (ms) | %E2E | Count | FLOPS/Byte | Efficiency | Bound |
> |-----------|------|-------------|-------------|-----------|------|-------|------------|------------|-------|
> | aten::mm | (24576,8192) × (8192,28672) bf16 | ... | ... | 7607.463 | 13.42 | 320 | 5059.76 | 68.74% of 708 TFLOPS | compute-bound |
> | aten::mm | (24576,8192) × (8192,28672) bf16 | ... | ... | 6636.191 | 11.70 | 320 | 5059.76 | 79.04% of 708 TFLOPS | compute-bound |
> | aten::mm | (28672,24576) × (24576,8192) bf16 | ... | ... | 6313.337 | 11.13 | 320 | 5059.76 | 82.70% of 708 TFLOPS | compute-bound |
> | aten::mm | (24576,28672) × (28672,8192) bf16 | ... | ... | 6071.557 | 10.71 | 320 | 5059.76 | 85.99% of 708 TFLOPS | compute-bound |
>
> **Reasoning for Slowdown:** Every flagged shape has very high arithmetic intensity (FLOPS/Byte 3510–5863), so each GEMM is correctly compute-bound against the BF16 matrix-FP roofline (708 TFLOPS) rather than HBM-bound. The achieved TFLOPS/s sit between 486.7 and 613.5, which is 68.7%–86.7% of peak — the heaviest shape (`(24576,8192) × (8192,28672)`, 7.6 s of kernel time, count = 320) lands at only 68.7%, and a second 6.6 s instance of the same shape only reaches 79.0%, indicating the same logical GEMM is hitting more than one Tensile kernel and at least one is sub-optimal.
>
> **Resolution:** Tile / wave-occupancy tuning targets the specific Tensile kernels selected for these shapes so the same FLOPs are issued under a better-utilized MFMA pipeline, raising achieved TFLOPS/s without changing the algorithm. Narrowing precision (BF16 → FP8/FP4 where the model tolerates it) doubles or quadruples the matrix roofline (708 → 1273 TFLOPS at FP8, higher at FP4), directly lowering the compute floor for these compute-bound shapes. Generate reproducers for the kernel team for the lowest-efficiency shapes (68.7%, 69.7%, 74.0%) so the Tensile selector can be revisited for those tile/M-N-K combinations.
>
> **Impact estimate:**
> <!-- impact-begin kind=detail_estimate low=12.97 mid=15.12 high=17.27 -->
> - Low end impact_score: 12.97
> - High end impact_score: 17.27
> <!-- impact-end -->

#### Kernel Fusion Analysis

> <a id="detailed-analysis-fusion-P1"></a>
> <!-- reasoning-candidate tier=fusion rank=1 -->
> #### 🔴 P1: Unfused Attention
>
> **Identification:** Attention runs as separate bmm, softmax and bmm kernels, so the 5185x5185 score matrix round-trips through HBM between launches (source: `fusion_candidates.json`).
>
> **Data:**
>
> | Operation | Args | Kernel Path | Kernel Name | Time (ms) | %E2E | Count | FLOPS/Byte | Efficiency | Bound |
> |---|---|---|---|---|---|---|---|---|---|
> | aten::bmm | (16,5185,64) bf16<br>(16,64,5185) bf16 | ... | ... | 40.460 | 4.45 | 120 | 62.46 | 49.39% of 5.3 TB/s | memory-bound |
> | aten::_softmax | (16,5185,5185) bf16 | ... | ... | 153.698 | 16.92 | 120 | — | — | — |
> | aten::bmm | (16,5185,5185) bf16<br>(16,5185,64) bf16 | ... | ... | 55.056 | 6.06 | 120 | 62.46 | 36.51% of 5.3 TB/s | memory-bound |
> | aten::bmm | (12,5,64) bf16<br>(12,64,5) bf16 | ... | ... | 0.356 | 0.04 | 60 | 2.41 | 0.05% of 5.3 TB/s | memory-bound |
> | aten::_softmax | (12,5,5) bf16 | ... | ... | 0.295 | 0.03 | 60 | — | — | — |
> | aten::bmm | (12,5,5) bf16<br>(12,5,64) bf16 | ... | ... | 0.385 | 0.04 | 60 | 2.41 | 0.05% of 5.3 TB/s | memory-bound |
>
> **Resolution:** Call a vendor library's fused attention if one exists; otherwise write a fused kernel.
>
> **Impact estimate:**
> <!-- impact-begin kind=detail_estimate low=11.5 mid=13.5 high=15.5 -->
> - Low end impact_score: 11.50
> - High end impact_score: 15.50
> <!-- impact-end -->

#### System-Level Analysis

> <a id="detailed-analysis-system-p1"></a>
> <!-- reasoning-candidate tier=system rank=1 -->
> #### 🔴 P1: Exposed Collective Communication
>
> **Identification:** The compute/communication overlap threshold tripped. Overlap is 0.0%, below the 70% target. The exposed-communication threshold did not trip, at 4.87% of GPU time against a 5% gate. The trace has 8064 collective all-reduce kernels (two ranks, bf16 payload). That is about 63 all-reduces per decode step over 128 steps. (source: `multi_kernel_metrics.json` → `overlap_assessment.overlap_percent` < 70, `nccl_blocking_assessment.exposed_percent_of_total`, `nccl_summary.total_count`, `nccl_summary.top_ops[].name`)
>
> **Data:**
>
> | Metric | Value |
> |--------|-------|
> | Exposed Communication Time | 188.72 ms |
> | Exposed Communication % | 4.87% |
> | Compute/Comm Overlap % | 0.0% |
> | Total Communication Time | 188.72 ms |
>
> **Reasoning for Slowdown:** Exposed communication time equals total communication time (188.72 ms). No collective kernel ran concurrently with any compute kernel. Each tensor-parallel all-reduce is therefore a serial step between layers, and the GPU does no useful compute while it runs. The individual kernels are short (23.4 us on average, 49.36 us at most). The cost comes from the count: roughly 63 serialized all-reduces in every decode step. Exposed communication sits just under the 5% gate. Even so, it is the single largest overlappable block of time this analysis can see.
>
> **Resolution:** Splitting the batch into two micro-batches gives the GPU independent work during each all-reduce. While micro-batch A runs its all-reduce on the communication stream, micro-batch B can run its attention or MoE compute on the compute stream. This converts serialized collective time into overlapped time without changing the collective payload or algorithm. The expected movement is a higher compute/communication overlap ratio, up from 0.0%, and lower exposed communication time, down from 188.72 ms. Payload compression is not recommended here because the problem is scheduling (zero overlap), not the size of each transfer.
>
> **Impact estimate:** Impact estimate is not quantifiable from trace data.


### Programmatic Interface

Every report embeds HTML comment markers that a downstream system can leverage without parsing prose:

- `<!-- impact-begin kind=p_item category=<cat> low=<x> mid=<y> high=<z> -->` … `<!-- impact-end -->` wraps every P-item's Impact line. `mid` is the canonical `impact_score`. `<cat>` is the analyzer category (`gemm`, `sdpa_fwd`, `elementwise`, `norm_fwd`, etc.). On multi-trace runs the marker also carries `phase=<name>`.
- `<!-- impact-begin kind=top_ops -->` … `<!-- impact-end -->` wraps the Top Operations table at the start of the Compute Kernel Optimizations section.
- Per-P-item anchors `#detailed-analysis-compute-pN`, `#detailed-analysis-fusion-PN`, and `#detailed-analysis-system-pN` link each summary card to its detailed reasoning section.

### Potential Consumption Loop

1. Run the orchestrator on a baseline trace (see [Quick Start](#quick-start---how-to-use)).
2. Study `analysis.md`, focusing on the `## Detailed Analysis` section. Within each tier subsection (`### Compute Kernel Insights`, `### Kernel Fusion Insights`, `### System-Level Insights`), follow the per-P-item anchors (`detailed-analysis-compute-pN`, `detailed-analysis-fusion-PN`, `detailed-analysis-system-pN`) and extract each P-item's Identification, Data, Reasoning, Resolution, and `impact-begin kind=detail_estimate` low/mid/high bounds. The detailed cards carry the evidence and guidance an optimization agent needs to act on.
3. Use the prioritization (P-item ordering, `impact_score`) to drive your model optimization workflow.

---

## Architecture

### Analysis Overview

The analysis is split into three independent tiers that can be composed separately:

- **System-Level Optimizations** (Step 7): Issues that affect the GPU pipeline as a whole -- idle time, memcpy overhead, NCCL blocking, compute/comm overlap. These are not about individual kernel efficiency.
- **Kernel Fusion Opportunities** (Steps 3-6 + 7, Experimental): Identifies multi-kernel modules that could be fused and estimates savings.
- **Compute Kernel Optimizations** (Step 8): Per-category kernel analysis (GEMM, SDPA, elementwise, etc.) focused on individual operation efficiency.

Each tier writes to a separate findings directory and produces an independently composable report section.

```mermaid
flowchart TD
    Prep["Steps 0-6: Trace Processing, TraceLens Pre-Processing, Additional Pre-Computation"]
    Prep --> Step7["Step 7: System-Level Analysis"]
    Prep --> Step8["Step 8: Compute Kernel Analysis"]

    Step7 --> CpuIdle["cpu-idle-analyzer"]
    Step7 --> MultiKernel["multi-kernel-analyzer"]
    Step7 --> KernelFusion["kernel-fusion-analyzer"]
    CpuIdle --> SysFindings["system_findings/"]
    MultiKernel --> SysFindings
    KernelFusion --> SysFindings

    Step8 --> Gemm["gemm-analyzer"]
    Step8 --> Sdpa["sdpa-analyzer"]
    Step8 --> Others["other analyzers..."]
    Gemm --> CatFindings["category_findings/"]
    Sdpa --> CatFindings
    Others --> CatFindings

    SysFindings --> Agg["Step 8.5: Aggregate"]
    CatFindings --> Agg
    Agg --> Step9["Step 9: Validate"]
    Step9 --> Step10["Step 10: Report Prep + Model ID"]
    Step10 --> Step102["Step 10.2: Roofline augment (optional)"]
    Step102 --> Step11["Step 11: Render PNG"]
    Step11 --> Step12["Step 12: Final Report"]
```

### Orchestrator

The **Analysis Orchestrator** skill coordinates the entire analysis workflow.
It queries user inputs, runs TraceLens to pre-compute trace data, and invokes system-level and compute kernel sub-agents in parallel. Finally, it aggregates and validates findings, identifies the model, and generates a prioritized stakeholder report.

### Workflow Steps

```
0.   Query User Inputs (interactive answers or a run YAML, Environment Setup) → cache/run_config.yaml
1.   Generate Performance Report (one wrapper call on cache/run_config.yaml; semantic pre-processing first)
2.   Trace-Quality Gate (deterministic fallback branch for graph-under-recorded traces)
3-6. Prepare Category Data (GPU Util, Top Ops, Multi-Kernel Data, Category Filtering) + Fusion Candidate Extraction → category_data/fusion_candidates.json
7.   System-Level Analysis (CPU/Idle + Multi-Kernel + Kernel Fusion, PARALLEL) → system_findings/
8.   Compute Kernel Subagents (PARALLEL) → category_findings/
8.5. Aggregate per-category Compute Kernel findings → priority_data.json (globally ranked)
9.   Validate Subagent Outputs (time sanity, efficiency anomalies, coverage)
10.  Prepare Report Data + Model Identification (subagent) → cache/model_info.json
10.2 Analytical Roofline Augmentation (optional; only when <augment_analytical_roofline> is set)
11.  Render performance PNG if agent_extension.py is absent
12.  Generate Final Report (analysis.md): compose System-Level + Kernel Fusion + Compute Kernel sections
```

### Sub-Agents

**System-Level (Step 7):**

| Agent | Purpose |
|-------|---------|
| `cpu-idle-analyzer` | Analyzes GPU idle time and CPU bottlenecks |
| `multi-kernel-analyzer` | Analyzes memcpy D2H/H2D patterns, NCCL blocking, compute/comm overlap |
| `kernel-fusion-analyzer` | Identifies multi-kernel fusion opportunities and estimates savings via roofline model |

**Compute Kernel (Step 8):**

| Agent | Purpose |
|-------|---------|
| `gemm-analyzer` | Analyzes matrix multiplication operations (mm, bmm, addmm) |
| `sdpa-analyzer` | Analyzes scaled dot-product attention (training Flash, inference attention) |
| `elementwise-analyzer` | Analyzes elementwise, group quantization, RoPE and multi-tensor apply operations |
| `reduce-analyzer` | Analyzes reduction and cross-entropy operations |
| `triton-analyzer` | Analyzes Triton-compiled kernels |
| `moe-analyzer` | Analyzes Mixture-of-Experts fused and routing operations |
| `norm-analyzer` | Analyzes normalization operations (BatchNorm, LayerNorm, GroupNorm, etc.) |
| `convolution-analyzer` | Analyzes convolution operations |
| `generic-op-analyzer` | Analyzes uncategorized operations or operations without dedicated sub-agent |

### Sub-agent model

The orchestrator and all 14 sub-agents run on a capable frontier reasoning model, declared in each agent file's front matter under `skills/analysis-orchestrator/agents/`. The full set: `cpu-idle-analyzer`, `multi-kernel-analyzer`, `kernel-fusion-analyzer`, `model-identification-agent`, `roofline-augment-agent`, `gemm-analyzer`, `sdpa-analyzer`, `elementwise-analyzer`, `reduce-analyzer`, `triton-analyzer`, `moe-analyzer`, `norm-analyzer`, `convolution-analyzer`, `generic-op-analyzer`.

### Supported Analysis Modes

The orchestrator supports two analysis modes, selected during Step 0. Step 1 runs these scripts through `TraceLens_generate_perf_report_from_config`:

| Mode | Script | Use Case |
|------|--------|----------|
| **Default (training and non-vLLM/SGLang/ATOM eager inference)** | `TraceLens_generate_perf_report_pytorch` | Training and non-vLLM/SGLang/ATOM eager inference traces |
| **Inference (vLLM/SGLang/ATOM)** | `TraceLens_generate_perf_report_pytorch_inference` | vLLM/SGLang/ATOM traces in eager mode or graph replay + capture mode |

For inference mode, the orchestrator also asks for the execution mode:
- **Eager mode** — only the trace file is needed
- **Graph replay + capture** — requires a capture folder path; the script automatically classifies graph capture traces and merges call-stack/shape information into the graph replay tree

### Execution Environments

The orchestrator supports these execution environments. During Step 0, you are asked whether you are running locally or on a cluster, and the orchestrator builds the appropriate command prefixes automatically.

| Environment | When to use | What happens |
|-------------|-------------|--------------|
| **Local** | TraceLens is installed on the local machine | Commands run directly (no SSH, no Docker) |
| **Local + venv** | TraceLens is installed in a virtual environment on the local machine | Commands are prefixed with `source <venv>/bin/activate` |
| **Local + container** | TraceLens is installed inside a Docker container on the local machine | Commands are wrapped with `docker exec -i <container> ...` |
| **Cluster (no container)** | TraceLens is installed natively on a remote node | Commands are wrapped with `ssh <node>` |
| **Cluster + venv** | TraceLens is installed in a venv on a remote node | Commands are wrapped with `ssh <node> "source <venv>/bin/activate && ..."` |
| **Cluster + container** | TraceLens is installed inside a Docker container on a remote node | Commands are wrapped with `ssh <node> "docker exec -i <container> ..."` 

### Output Files

> **Only `analysis.md` is intended for end-user review.** Everything else under `analysis_output/` are agent internals: intermediates the orchestrator and sub-agents pass between steps.

**Standalone** layout:

```
analysis_output/
├── analysis.md                     # Stakeholder report (only user-facing output)
├── perf_improvement.png            # Kernel tuning potential plot (Internal)
├── perf_improvement_base64.txt     # Base64 of the plot, embedded in analysis.md (Internal)
├── priority_data.json              # Step 8.5 global ranking; report and plot input (Internal)
├── perf_report.xlsx                # Excel export of TraceLens perf report (Internal)
├── perf_report_csvs/               # CSV exports: gpu_timeline, ops_summary, ... (Internal)
├── run_config.resolved.yaml        # Run config with every report option spelled out (Internal)
├── cache/                          # Orchestrator inputs and scratch (Internal)
│   ├── cmd_prefix.txt                  # Command prefix for the execution environment
│   ├── run_config.yaml                 # The completed run config
│   ├── model_info.json                 # Model identification (model, architecture, scale, precision)
│   ├── condensed_op_info.csv           # Op names and shapes read by model identification
│   ├── nn_modules.txt                  # nn.Module class names from the trace
│   └── roofline_augment*.json          # Roofline augmentation only
├── category_data/                  # Per-category CSVs, metrics JSONs, fusion inputs (Internal)
│   ├── category_manifest.json          # Categories, GPU utilization, tier info, platform specs
│   ├── multi_kernel_data.json          # Pre-computed memcpy/comm./overlap data
│   ├── fusion_candidates.json          # Kernel fusion candidate modules
│   ├── kernel_fusion_metrics.json      # Roofline savings estimates for fusion candidates
│   ├── <category>_ops.csv              # Filtered operations table for one compute-kernel category
│   └── <category>_metrics.json         # Per-op metrics consumed by sub-agents
├── system_findings/                # Sub-agent outputs: CPU/idle, multi-kernel, fusion (Internal)
│   ├── cpu_idle_findings.md            # CPU/idle (host-bound, GPU-idle) analysis output
│   ├── multi_kernel_findings.md        # Memcpy / collective-comm / overlap analysis output
│   └── kernel_fusion_findings.md       # Kernel fusion analysis output
└── category_findings/              # Sub-agent outputs: per compute-kernel category (Internal)
    └── <category>_findings.md          # One file per compute-kernel category (gemm, sdpa, norm, ...)
```

**Comparative** layout differs from standalone only in the perf reports and, for semantic comparison, one extra folder:

```
analysis_output/
├── perf_report_trace1.xlsx         # Replaces perf_report.xlsx, one per trace (Internal)
├── perf_report_trace1_csvs/        # Replaces perf_report_csvs/, one per trace (Internal)
├── perf_report_trace2.xlsx
├── perf_report_trace2_csvs/
├── semantic/                       # Semantic comparison only: work/ and tracediff_output/ (Internal)
└── ...                             # As standalone
```

**Multi-trace** runs write `perf_report_<job>.xlsx` and `perf_report_<job>_csvs/` per job, plus `perf_report_aggregated_csvs/`, in place of the standalone perf report; everything else is as standalone.

---

## Triage

Once an `analysis_output/` directory has been produced, the triage toolkit
verifies that the run is complete and well-formed. It runs a catalog of checks
against one or more analysis output folders, records the findings per run, and
can aggregate a batch into a summary report with reproducer packages. It is
useful both for validating a single run and for auditing a large batch of runs
for common failure modes.

See the [Triage Toolkit README](triage/README.md) for the check catalog, the
command-line and library interfaces, and the batch workflow.

---
