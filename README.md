<!--
Copyright (c) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

See LICENSE for license information.
-->

# TraceLens

[![Tests](https://github.com/AMD-AGI/TraceLens/actions/workflows/unit-tests.yml/badge.svg)](https://github.com/AMD-AGI/TraceLens/actions/workflows/unit-tests.yml)
[![Lint](https://github.com/AMD-AGI/TraceLens/actions/workflows/lint.yml/badge.svg)](https://github.com/AMD-AGI/TraceLens/actions/workflows/lint.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](setup.py)

TraceLens is a Python library for **automated performance analysis of training and inference workloads** from trace files. It reads profiler traces (PyTorch, JAX, rocprofv3) and shows you where GPU time actually goes: which kernels are slow, whether they are compute or memory bound, and where communication or idle gaps are costing you, so you can find and fix bottlenecks without hand-reading traces.

---

## Key Features

**Hierarchical Performance Breakdowns**: Pinpoint bottlenecks with a top-down view, moving from the overall GPU timeline (idle/busy) to operator categories, individual operators, and right down to unique argument shapes.

**Compute & Roofline Modeling**: Automatically translate raw timings into efficiency metrics like TFLOP/s and TB/s for popular operations. Determine if an op is compute or memory bound and see how effectively your workload utilizes the hardware. Compare each op with predicted times from Origami or your own model; see [Add an op projection](docs/how-to/generate-perf-report-pytorch.md#add-an-op-projection).

**Multi-GPU Communication Analysis**: Accurately diagnose scaling issues by dissecting collective operations. TraceLens separates pure communication time from synchronization skew and calculates effective bandwidth on your workload.

**Trace Comparison**: Quantify the impact of your changes with powerful trace diffing. By analyzing performance at the CPU dispatch level, TraceLens enables meaningful side-by-side comparisons across different hardware and software versions.

**Event Replay**: Isolate any operation for focused debugging. TraceLens generates minimal, self-contained replay scripts directly from trace metadata, making it simple to share IP-safe test cases with kernel developers.

**Extensible SDK**: Get started instantly with ready-to-use scripts, then build your own custom workflows using a flexible and hackable Python API.

**TraceLens Agent**: Receive a prioritized human-readable optimization report, derived through an agentic workflow, covering compute kernels, system bottlenecks, and kernel fusion opportunities with root-cause reasoning and concrete resolutions.

**Trace corpus indexing**: Build a searchable SQLite catalog of TraceLens reports so you can find traces by op, category, or kernel name without reopening every raw file. Scanner and importer sit behind a storage interface; SQLite is the first backend.

---

## Quick Start

### 1. Install

To work on TraceLens, clone the repository:

```bash
git clone --filter=blob:none https://github.com/AMD-AGI/TraceLens
```

If you are not developing TraceLens, install it with pip:

```bash
pip install git+https://github.com/AMD-AGI/TraceLens.git
```

Optional extras use the same URL. Name one or more inside the brackets:

```bash
pip install 'TraceLens[jax] @ git+https://github.com/AMD-AGI/TraceLens.git'
```

To install every extra at once:

```bash
pip install 'TraceLens[all] @ git+https://github.com/AMD-AGI/TraceLens.git'
```

| Extra | What it adds |
| ----- | ------------ |
| `jax` | [JAX XPlane (`.pb`) traces](docs/how-to/generate-perf-report-jax.md#before-you-begin) (`xprof`, `protobuf`) |
| `kernel_source` | [Kernel source mapping](docs/how-to/map-kernel-source.md) (`itanium-demangler`) |
| `comparative` | LLM clients for comparative analysis (`slodels` with OpenAI, Anthropic, and Google) |
| `dev` | Test and format tools (`pytest`, `setuptools`, `black`) |
| `Visualizer` | [Model architecture visualizer](docs/install/install.md#optional-visualizer-model-explorer-export) (CPU PyTorch wheel, `transformers`, `huggingface_hub`, `visualize_model_in_explorer`, `TraceLens_model_roofline_projection`, `TraceLens_e2e_roofline_plot`) |
| `all` | Every extra in this table |

### 2. Analyze a Workload

#### TraceLens Performance Analysis Flow Walkthrough

The recommended starting point is the [walkthrough skills](TraceLens/Agent/Walkthroughs/README.md). Each one collects a trace of a sample workload and analyzes it with the TraceLens Agent from a single prompt in an agent harness:

- [Eager Workloads](TraceLens/Agent/Walkthroughs/skills/tracelens-eager-analysis/SKILL.md)
- [Inference Workloads](TraceLens/Agent/Walkthroughs/skills/tracelens-inference-analysis/SKILL.md)

The following sections describe each component in detail:

- [Collect Traces](#collect-traces)
- [Analyze Traces](#analyze-traces)

#### Collect Traces

TraceLens analyses profiler traces from PyTorch, JAX, and AMD rocprofv3; see [Supported Profile Formats](#supported-profile-formats) for the full list. The instructions below cover collecting a PyTorch trace:
- **Generic Eager Traces**: Instrument your loop with `torch.profiler.profile(...)`, enabling CPU-side call-stack and shape capture (`with_stack=True`, `record_shapes=True`). Profile a representative steady-state window (a handful of steps, post-warmup) and log the trace with `prof.export_chrome_trace(...)`. A single rank's trace is enough for per-rank analysis. The [PyTorch profiling walkthrough](notebooks/torch-profiling.ipynb) walks through this end to end.
- **Traces with Graph Capture**: Collection has framework-specific requirements. Follow guidelines in [Generate a PyTorch inference report](docs/how-to/generate-perf-report-pytorch-inference.md). The [Profiling skill](TraceLens/Agent/Profiling/README.md) automates vLLM/SGLang/ATOM benchmarking and PyTorch profiler trace collection via [Magpie](https://github.com/AMD-AGI/Magpie), producing analysis-ready traces.

To try out TraceLens without collecting your own trace, use the [demo traces](tests/traces) bundled in the repository.

#### Analyze Traces

Generate a performance analysis report from an eager execution PyTorch trace with a single command:

```bash
TraceLens_generate_perf_report_pytorch --profile_json_path path/to/your/trace.json
```

This produces an Excel workbook with GPU timeline breakdown, ops summary, roofline metrics and more. For additional details, see [Generate a PyTorch performance report](docs/how-to/generate-perf-report-pytorch.md) and [Performance report column reference](docs/reference/perf-report-columns.md). For other input formats, see [Supported Profile Formats](#supported-profile-formats).

Compare two reports to quantify the impact of a change (see [Compare performance reports](docs/how-to/compare-perf-reports.md)):

```bash
TraceLens_compare_perf_reports_pytorch \
    baseline.xlsx candidate.xlsx \
    --names baseline candidate \
    --sheets all \
    -o comparison.xlsx
```

Index traces and existing TraceLens CSV reports (see [Index a corpus of traces](docs/how-to/trace-index.md)):

```bash
TraceLens_trace_index --db trace_index.sqlite append \
    --trace-path /path/to/rank0_trace.json.gz \
    --report-dir path/to/perf_report_csvs
TraceLens_trace_index --db trace_index.sqlite build --traces-file traces.txt
TraceLens_trace_index --db trace_index.sqlite search Cijk
```

For multi-rank runs, generate a collective-communication report across ranks (see [Generate a collective-communication report](docs/how-to/collective-report.md)):

```bash
TraceLens_generate_multi_rank_collective_report_pytorch \
    --trace_dir /path/to/traces \
    --world_size 8
```

To dig deeper, call TraceLens modules directly and build your own analysis. These hands-on notebooks walk through the core features:

| Example                                                       | What it covers                                                                            |
| ------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| [Trace2Tree](examples/trace2tree_example.ipynb)               | Navigate the hierarchical event tree, linking Python ops, CPU dispatches, and GPU kernels |
| [TreePerf](examples/tree_perf_example.ipynb)                  | GPU timeline breakdown, per-op performance, and roofline metrics via the SDK              |
| [NN Module View](examples/nn_module_view.ipynb)               | See GPU time broken down by `nn.Module`, useful for model developers                      |
| [NCCL Analyser](examples/nccl_analyser_example.ipynb)         | Multi-rank collective analysis: latency, bandwidth, skew                                  |
| [Trace Diff](examples/trace_diff_example.ipynb)               | Morphological comparison of two trace trees to pinpoint structural divergences            |
| [Event Replay](examples/event_replayer_example.ipynb)         | Extract and replay operations for isolated debugging                                      |
| [Trace Fusion](examples/trace_fusion_example.py)              | Merge multi-rank PyTorch traces into a single file for Perfetto visualization             |
| [Roofline Plots](examples/roofline_plots_example.ipynb)       | Build roofline-style visualizations for specific operators                                |
| [JAX NCCL Analyser](examples/jax_nccl_analyser_example.ipynb) | Bandwidth analysis for JAX collective operations from XPlane traces                       |

For community-contributed utilities, including interactive trace dashboards (traceMap), roofline analysis tooling, and a Streamlit UI, see [examples/custom_workflows/](examples/custom_workflows/).

##### TraceLens Agent

Analyze a workload autonomously using an agentic system that automates performance analysis and bottleneck prioritization for PyTorch traces. The agent orchestrates the entire analysis workflow to pinpoint underperforming kernels, highlight kernel fusion opportunities, and flag system-level bottlenecks, each backed by root-cause reasoning and a concrete resolution. The result is a prioritized, human-readable markdown report that turns a raw trace into a ranked action list. This report can also be plugged directly into automated performance optimization platforms to drive kernel tuning, system configuration, kernel fusion, and model-code changes. Refer to [TraceLens Agent](TraceLens/Agent/Analysis/README.md) for more details.

---

## Supported Profile Formats

| Format                | Tool                     | Documentation                                                                                                  |
| --------------------- | ------------------------ | -------------------------------------------------------------------------------------------------------------- |
| **PyTorch**           | `torch.profiler`         | [docs/how-to/generate-perf-report-pytorch.md](docs/how-to/generate-perf-report-pytorch.md)                     |
| **JAX**               | XPlane protobuf          | [docs/how-to/generate-perf-report-jax.md](docs/how-to/generate-perf-report-jax.md)                             |
| **rocprofv3 JSON**    | AMD ROCm rocprofiler-sdk | [docs/how-to/generate-perf-report-rocprof.md](docs/how-to/generate-perf-report-rocprof.md)                     |
| **rocprofv3 pftrace** | Perfetto-style           | [docs/how-to/generate-perf-report-rocprof.md](docs/how-to/generate-perf-report-rocprof.md)                     |
| **Genesis / Taichi**  | rocprofv3 + pftrace      | [docs/how-to/generate-perf-report-genesis.md](docs/how-to/generate-perf-report-genesis.md)                     |

Each format's linked doc covers its full CLI reference. For PyTorch report comparison and multi-rank collective analysis, see the corresponding docs in the [Documentation](#documentation) table.

---

## Project Structure

```text
TraceLens/
├── TraceLens/
│   ├── Reporting/        # CLI tools for quick start utils
│   ├── Trace2Tree/       # Trace2Tree parses trace into tree data structure
│   ├── PerfModel/        # Op meta data parsing and performance modelling code (roofline, FLOPs/Byte, etc.)
│   ├── TreePerf/         # TreePerf uses Trace Tree and PerfModel to generate perf breakdowns and perf metrics TFLOPS/s, etc.
│   ├── NcclAnalyser/     # Analysis of collective communications
│   ├── TraceFusion/      # Merging of multi-rank traces into a global view
│   ├── TraceDiff/        # TraceDiff uses the Trace Tree format and does morphological comparison across traces
│   ├── EventReplay/      # Extracts meta data and replays almost arbitrary operations
│   ├── TraceIndex/       # Build a searchable SQLite catalog of TraceLens reports
│   ├── TraceUtils/       # Shared trace loaders and annotation helpers
│   └── Agent/            # Agentic analysis, profiling, and model visualization
├── docs/               # tool-specific guides
├── examples/           # example traces, notebooks, scripts, custom-workflows
├── notebooks/          # end-to-end profiling and analysis walkthroughs
├── scripts/            # helper scripts
├── tests/              # unit & integration tests
└── setup.py
```

---

## Documentation

| Module                       | Doc                                                                                                                              |
| ---------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| Trace2Tree                   | [docs/conceptual/trace2tree.md](docs/conceptual/trace2tree.md)                                                                   |
| TreePerf                     | [docs/how-to/sdk-analysis.md](docs/how-to/sdk-analysis.md)                                                                       |
| NCCL Analyser                | [docs/how-to/nccl-analysis.md](docs/how-to/nccl-analysis.md)                                                                     |
| TraceDiff                    | [docs/how-to/compare-traces.md](docs/how-to/compare-traces.md)                                                                   |
| Event Replay                 | [docs/how-to/event-replay.md](docs/how-to/event-replay.md)                                                                       |
| TraceFusion                  | [docs/how-to/trace-fusion.md](docs/how-to/trace-fusion.md)                                                                       |
| GPU Event Analyser           | [docs/how-to/sdk-analysis.md](docs/how-to/sdk-analysis.md)                                                                       |
| JAX Analyses                 | [docs/how-to/generate-perf-report-jax.md](docs/how-to/generate-perf-report-jax.md)                                               |
| pftrace Reports              | [docs/how-to/generate-perf-report-rocprof.md](docs/how-to/generate-perf-report-rocprof.md)                                       |
| Compare PyTorch Reports      | [docs/how-to/compare-perf-reports.md](docs/how-to/compare-perf-reports.md)                                                       |
| Multi-Rank Collective Report | [docs/how-to/collective-report.md](docs/how-to/collective-report.md)                                                             |
| Performance Report Columns   | [docs/reference/perf-report-columns.md](docs/reference/perf-report-columns.md)                                                   |
| TraceLens Agent              | [docs/how-to/agent.md](docs/how-to/agent.md)                                                                                     |
| Model visualizer agent       | [docs/how-to/visualize-model.md](docs/how-to/visualize-model.md)                                                                 |
| TraceIndex                   | [docs/how-to/trace-index.md](docs/how-to/trace-index.md)                                                                         |
| Model Roofline Projection    | [docs/how-to/generate-model-roofline-projection.md](docs/how-to/generate-model-roofline-projection.md)                           |

---

## Contributing

Contributions are welcome across the entire project, including new analysis modules, performance models, documentation, examples, and bug fixes.

Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on branching, commit style, and project structure.

---

## Additional Resources

- [GEMM analysis in TraceLens](docs/conceptual/gemm-analysis.md)
- [The Trace2Tree data model](docs/conceptual/trace2tree.md)
- [PyTorch profiling walkthrough](notebooks/torch-profiling.ipynb)
