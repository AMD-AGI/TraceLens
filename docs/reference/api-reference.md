<!--
Copyright (c) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

See LICENSE for license information.
-->


# TraceLens API reference
```{meta}
:description: Complete reference for TraceLens command-line tools and Python SDK modules, including arguments and output descriptions for all report generators.
:keywords: TraceLens, API reference, command-line tools, Python SDK, ROCm, GPU trace, performance report, PyTorch, JAX, rocprofv3, roofline, CLI
```


TraceLens exposes two complementary interfaces:

- A set of command-line tools (installed as `console_scripts`) for
  generating and comparing reports.
- A Python SDK for building custom analysis workflows.

This topic documents the command-line tools and their main arguments, and
summarizes the SDK modules. Run any tool with `--help` for the complete,
version-specific argument list.

## Command-line tools

The following sections document each tool's main arguments and expected output.

### TraceLens_generate_perf_report_pytorch

Generate a multi-sheet Excel report from a PyTorch (`torch.profiler`) trace.

| Argument | Default | Description |
|----------|---------|-------------|
| `--profile_json_path` | required | Path to the `profile.json` or `.json.gz` trace. |
| `--output_xlsx_path` | auto | Path to the output Excel file. |
| `--output_csvs_dir` | None | Directory to write per-sheet CSV files instead of or with Excel. |
| `--enable_kernel_summary` | off | Add a kernel-summary sheet. |
| `--short_kernel_study` | off | Add a short-kernel study; tune with `--short_kernel_threshold_us`, `--short_kernel_histogram_bins`, `--topk_short_kernels`. |
| `--disable_coll_analysis` | on | Disable the collective-analysis section (enabled by default). |
| `--include_unlinked_kernels` | off | Include kernels with no linked CPU op in the GPU-timeline analysis. |
| `--micro_idle_thresh_us` | None | Threshold (µs) to classify an idle interval as micro-idle. |
| `--comparison_json_path` | None | Second trace to compare against; runs TraceDiff and adds speedup/delta/LCA columns plus a `diff_stats` sheet. |
| `--precomputed_diff_stats` | None | Precomputed TraceDiff-schema `diff_stats.csv` to use instead of running TraceDiff. Mutually exclusive with `--comparison_json_path`. |
| `--gpu_arch_json_path` / `--gpu_arch_platform` | None | GPU architecture JSON file, or a bundled platform name such as `MI300X`. Mutually exclusive. |
| `--enable-origami-gemm` | off | Add `Origami` GEMM times when a GPU arch is given. |
| `--enable-origami-sdpa-tile` | off | Add `SDPA Tile Origami` attention times from TraceLens's tile model, with Origami timing each tile GEMM. |
| `--enable_pseudo_ops` | off | Add pseudo-ops to the tree to isolate specific kernels, for example FusedMoE. |
| `--group_by_num_kernels` | off | Group by number of kernels in summary tables. |
| `--inductor_cache_dir` | auto | TorchInductor cache directory for Triton kernel metadata. Defaults to `$TORCHINDUCTOR_CACHE_DIR`, `~/.cache/torchinductor`, or `/tmp/torchinductor_<user>`. |
| `--model` | None | Hugging Face model id, local checkpoint directory, or `config.json` of the traced model. Used to populate model architecture constants in performance models. See [TraceLens model constants for performance models](trace-constants.md). |
| `--detect_recompute` | off | Detect activation recomputation and add an `is_recompute` column. |
| `--include_overlap_info` | off | Add kernel-overlap sheets. |
| `--include_first_occurrence_time` | off | Add `first_occurrence_time` to `ops_unique_args`: earliest launcher timestamp per group, relative to the minimum in the table. |
| `--include_call_stack` | off | Add `call_stack_trimmed` and `call_stack_full` columns to `unified_perf_summary`. |
| `--topk_ops`, `--topk_roofline_ops` | None | Limit rows in the unique-args and roofline tables. |
| `--extension_file` | None | Python file with custom hooks: tree post-processing, perf models, op categories, op projections (your own predicted times and columns), and kernel filters. See [Extend the report](../how-to/generate-perf-report-pytorch.md#extend-the-report-custom-hooks). |

**Output:** an `.xlsx` workbook with the GPU-timeline, operator-category,
operator, unique-argument, and roofline sheets.

### TraceLens_generate_perf_report_pytorch_inference

Inference-oriented variant of the PyTorch report.

| Argument | Default | Description |
|----------|---------|-------------|
| `--profile_json_path` | required | Path to the trace. |
| `--group_by_parent_module` | off | Group kernel-launcher summaries by parent `nn.Module`. |
| `--capture_folder` | None | Path to the capture-trace folder. |
| `--comparison_capture_folder` | None | Path to the capture-trace folder for the comparison trace. |
| `--include_overlap_info` | off | Add `*_kl_overlap` sheets when data exists. |
| `--model` | None | Hugging Face model id, local checkpoint directory, or `config.json` of the traced model; supplies model constants to perf models, as in `TraceLens_generate_perf_report_pytorch`. |
| `--model-constant KEY=VALUE` | None | A model constant for performance models. See list of config keys in [docs/reference/trace-constants.md](trace-constants.md#available-constants). Example: `qk_rope_head_dim=64` or `is_causal=true`. Repeatable. Overrides the same constant from `--model`; also works without `--model`. |

Shares most options with `TraceLens_generate_perf_report_pytorch` (output
paths, short-kernel study, roofline/Origami, comparison, call stack). Run with
`--help` for the full list.

### TraceLens_generate_perf_report_from_config

Generate one report per job from a YAML file. The same entry point is
`python -m TraceLens.Reporting.generate_perf_report_from_config`.

| Argument | Default | Description |
|----------|---------|-------------|
| `--config` | required | Path to the run YAML. |

| Key | Required | Description |
|-----|----------|-------------|
| `analysis_mode` | yes | `default` (calls the `TraceLens_generate_perf_report_pytorch` report) or `inference` (calls the `TraceLens_generate_perf_report_pytorch_inference` report). |
| `output_dir` | yes | Directory for the reports and `run_config.resolved.yaml`. |
| `jobs[].name` | more than one job, unless `combine_by_node` | Output names become `perf_report_<name>.xlsx` and `perf_report_<name>_csvs/`. |
| `jobs[].trace_path` | yes | Trace to analyze. |
| `jobs[].platform`, `jobs[].gpu_arch_json_path` | exactly one | Architecture name, or path to an architecture JSON file. |
| `jobs[].capture_folder` | no | Graph-capture folder. `inference` only. |
| `jobs[].compare_to` | no | `trace_path` and, in `inference`, `capture_folder` of a trace to compare against. |
| `jobs[].precomputed_diff_stats` | no | `diff_stats.csv` to use instead of TraceDiff. |
| `jobs[].phase` | when `aggregation` is set | Phase label, for example `prefill` or `decode`. |
| `jobs[].node` | when `aggregation.policy` is `combine_by_node` | Index of the node within its phase, a non-negative integer. The node id is `<phase>_<index>`, for example `prefill_0`. Jobs with the same phase and index combine. |
| `aggregation.policy` | no | `combine_by_node`. Combines every job's CSVs into `perf_report_aggregated_csvs/`. `combine`, `combine_by_phase`, and `combine_stack` are reserved and not supported yet. |
| any report parameter | no | Top-level, by Python name. Applies to every job. |

**Output:** one report per job, plus the aggregated CSVs when `aggregation` is
set. Aggregation is experimental. It is also available from Python as
`TraceLens.Reporting.aggregate_perf_reports.aggregate_perf_report_csvs`. See
[Generate performance reports from a YAML config](../how-to/generate-perf-report-from-config.md)
for defaults and examples.

### TraceLens_generate_perf_report_jax

Generate a report from a JAX XPlane protobuf trace (also accepts a PyTorch
trace).

| Argument | Default | Description |
|----------|---------|-------------|
| `--profile_path` | required | Path to the trace (`trace.json` or JAX `xplane.pb`). |
| `--output_xlsx_path` | auto | Output Excel file. |
| `--output_csvs_dir` | None | Directory for CSV output. |
| `--kernel_metadata_keyword_filters` | None | Only analyze events whose metadata contains the given keyword(s), for example `remat checkpoint`. |
| `--gpu_arch_json_path` / `--gpu_arch_platform` | None | GPU architecture JSON file, or a bundled platform name such as `MI300X`. Mutually exclusive. |
| `--enable-origami-gemm` | off | Add `Origami` GEMM times when a GPU arch is given. |

### TraceLens_generate_trace_diff_jax

Compare two JAX XPlane traces op by op, on the same or on different hardware
vendors. Requires the `[jax]` extra (`pip install 'TraceLens[jax]'`); without it
the command exits with an install hint. See
[Compare two JAX traces](../how-to/compare-traces.md#compare-two-jax-traces).

| Argument | Default | Description |
|----------|---------|-------------|
| `--baseline_xplane_path` | required | Baseline JAX `xplane.pb`. |
| `--variant_xplane_path` | required | Variant JAX `xplane.pb`. |
| `--output_dir` | `jax_trace_diff` | Directory for the diff files. |
| `--module` | busiest module | HLO module to compare, for example `jit_train_step`. |
| `--device` | first device | Device (trace pid) to compare. |
| `--step` | median duration | Index of the module execution to compare. |

### TraceLens_generate_perf_report_rocprof

Generate a report from a rocprofv3 `*_results.json` trace.

| Argument | Default | Description |
|----------|---------|-------------|
| `--profile_json_path` | required | Path to the rocprofv3 `*_results.json` trace. |
| `--output_xlsx_path` / `--output_csvs_dir` | auto / None | Output destinations. |
| `--kernel_details` | off | Include per-kernel detail with grid/block dimensions. |
| `--disable_kernel_summary` | on | Disable kernel-summary sheets (enabled by default). |
| `--short_kernel_study` | off | Add short-kernel analysis; tune with `--short_kernel_threshold_us`, `--short_kernel_histogram_bins`. |
| `--topk_kernels` | all | Limit kernel details to the top K kernels by time. |

### TraceLens_compare_perf_reports_pytorch

Compare two or more previously generated reports.

| Argument | Default | Description |
|----------|---------|-------------|
| `reports` | required | One or more TraceLens reports: `.xlsx` files or directories of per-sheet `.csv` files. |
| `--names` | None | Optional display tags for each report (count must match). |
| `--sheets` | `all` | Sheet groups to compare: `gpu_timeline`, `ops_summary`, `ops_summary_by_category`, `kernel_summary`, `ops_all`, `roofline`, or `all`. |
| `-o`, `--output` | `comparison.xlsx` | Output Excel file. |
| `--output_csvs_dir` | None | Also write each comparison sheet as a CSV here. |

### TraceLens_generate_multi_rank_collective_report_pytorch

Generate a collective-communication report across ranks.

| Argument | Default | Description |
|----------|---------|-------------|
| `--trace_dir` | — | Directory containing per-rank trace files. |
| `--trace_pattern` | — | Template path with a single `*` placeholder for rank. |
| `--trace_glob` | — | Glob for arbitrarily named trace files (requires `--world_size`, uses `--rank_regex`). |
| `--world_size` | required | Number of ranks. |
| `--rank_regex` | `rank[\[\-_/]?(?P<rank>\d+)` | Regex used with `--trace_glob` to extract the rank id from file names. Must contain a named group `rank` or a single capture group. |
| `--output_xlsx_path` / `--output_csvs_dir` | auto / None | Output destinations. |
| `--detailed_analysis` | on | Include detailed information. Always on. |
| `--agg_metrics` | `mean median min max` | Aggregation metrics in the summary. |
| `--gpus_per_node` | auto | Adds `node_id`/`node_span` columns and labels each process group `intra_node` or `inter_node`. |
| `--all2allv_heatmap` | off | Add an `nccl_all2allv_heatmap` sheet with per rank-pair send volumes. |
| `--use_multiprocessing` / `--max_workers` | off / `cpu_count` | Parallel trace loading. |

`--trace_dir`, `--trace_pattern`, and `--trace_glob` are mutually exclusive
ways to locate the per-rank traces.

### TraceLens_generate_perf_report_pftrace_hip_activity

Per-GPU category and kernel/HIP/XLA activity report from a Perfetto-style
trace.

| Argument | Default | Description |
|----------|---------|-------------|
| `--trace_path` | required | Path to `.json`, `.json.gz`, or `.pftrace`. |
| `--write_md` / `--output_md_path` | off / None | Write a Markdown report. |
| `--merge_kernels` | off | Merge kernel names by stripping digits. |
| `--min_event_ns` | 5000 | Drop events shorter than this (ns). |
| `--kernel_summary_baseline` | `total` | Baseline for the kernel summary. |
| `--kernel_summary_group` | `config` | Grouping key for the kernel summary. |
| `--kernel_summary_include_rccl` | off | Include RCCL kernels in the kernel summary. |
| `--traceconv` | auto | Path to `traceconv` (auto-resolved or downloaded for `.pftrace`). |

### TraceLens_generate_perf_report_pftrace_hip_api

HIP API ↔ kernel correlation with the latency breakdown `T = A + Q + K` (API
duration, queue delay, kernel duration).

| Argument | Default | Description |
|----------|---------|-------------|
| `--trace_path` | required | Path to `.json`, `.json.gz`, or `.pftrace`. |
| `--output_xlsx_path` / `--output_csvs_dir` | auto / None | Output destinations. |
| `--exclude_kernel_regex` | redzone checker | Regex of kernel names to exclude. |
| `--allow_multi_kernel_per_api` | off | Allow multiple kernels per API correlation ID. |
| `--include_nonlaunch_apis` | off | Include API rows that have no linked kernel. |
| `--traceconv` | auto | Path to `traceconv`. |

### TraceLens_generate_perf_report_pftrace_memory_copy

Memory-copy report grouped by `copy_bytes` with direction and the GPUs
involved.

| Argument | Default | Description |
|----------|---------|-------------|
| `--trace_path` | required | Path to `.json`, `.json.gz`, or `.pftrace`. |
| `--output_xlsx_path` | auto | Custom Excel output path. |
| `--output_csvs_dir` | None | Directory for CSV output. |
| `--traceconv` | auto | Path to `traceconv`. |

### TraceLens_generate_perf_report_genesis

Generate rocprof and pftrace reports for a Genesis physics-simulation run. See
[Generate a Genesis or Taichi performance report](../how-to/generate-perf-report-genesis.md)
for the full option list.

| Argument | Default | Description |
|----------|---------|-------------|
| `--capture-dir`, `--combined-run-dir` | required | `profile_output/<timestamp>/` from `run_combined_trace.sh` or `run_profile.sh`. |
| `--output-dir` | `analysis_output` | Where to write the report. |

### TraceLens_split_trace

Split an inference trace into per-iteration or per-phase sub-traces.

| Argument | Default | Description |
|----------|---------|-------------|
| `trace_path` | required | Path to the trace (`.json` or `.json.gz`). |
| `-o`, `--output-dir` | required | Output directory. |
| `-i`, `--iterations` | `all` | Iteration range: `all`, a single index (`50`), or a range (`10:20`). |
| `--store-single-iteration` | off | Write each iteration as a separate trace file. |
| `--find-steady-state` / `--num-steps` | off / 32 | Extract a steady-state region of N iterations. |
| `--divide-phases` | off | Store steady-state steps into `prefilldecodemix/` and `decode_only/` sub-folders. |
| `--CONC`, `--OSL`, `--R` | None | Expected concurrency and output-sequence-length window parameters. |

### TraceLens_trace_index

Catalog profiler traces and TraceLens CSV reports into a searchable index.
SQLite is the first backend; the tables are the shared catalog schema. See
[Index a corpus of traces](../how-to/trace-index.md) for the full workflow.

Global options: `--backend` (default `sqlite`) and `--db` (default
`trace_index.sqlite`).

| Command | Description |
|---------|-------------|
| `append --trace-path PATH` | Append one trace. Pass `--report-dir` to load an existing CSV report; otherwise generate a training PyTorch report. |
| `build --traces-file FILE` | Create or open the catalog and append a batch of traces (one path per line). Repeatable `--trace-path` is also accepted. |
| `search TERMS` | Full-text search over indexed traces, ops, kernels, and categories. |
| `sqlite-sql SQL` | Run one read-only SQL statement. |

### TraceLens_resolve_kernel_source

Resolve a GPU kernel to its editable source, or explain why it has none. Prints
the result as JSON. See [Map a GPU kernel to its source](../how-to/map-kernel-source.md).

| Argument | Default | Description |
|----------|---------|-------------|
| `--kernel` | None | Device kernel name/symbol (native or plain). |
| `--search-path` | auto | A directory to search for native sources. Repeatable. When omitted, defaults are auto-discovered. |
| `--op-name` | None | Launching op name (used by the gate, for example MIOpen). |
| `--triton-kernel-file` | None | Resolve a Triton `.py` kernel from this trace `kernel_file` instead of a native symbol. |

### TraceLens_visualize_model_in_explorer

Build a Model Explorer graph from a Hugging Face checkpoint, then serve it or
write a standalone viewer page. Also installed as `visualize_model_in_explorer`.
Requires the `Visualizer` extra. See
[Visualize a model with the TraceLens Agent](../how-to/visualize-model.md).

| Argument | Default | Description |
|----------|---------|-------------|
| `source` / `--checkpoint`, `-c` | required | Hugging Face model id or local checkpoint directory. |
| `-o`, `--output` | `<model>.html` | Write a standalone `.html` viewer page, or an explicit `.html` / `.json` path. |
| `--serve` / `--port` | off / 8765 | Start a local HTTP server with the graph embedded in the viewer page. |
| `--tp`, `--pp`, `--ep` | 1 | Tensor-, pipeline-, and expert-parallel partitions. |

### TraceLens_model_roofline_projection

Project a kernel-by-kernel roofline for a model checkpoint from its config and
modeling source alone, with no trace or GPU run. Requires the `Visualizer`
extra. See
[Project a model's roofline from its checkpoint](../how-to/generate-model-roofline-projection.md).

| Argument | Default | Description |
|----------|---------|-------------|
| `source` / `--checkpoint`, `-c` | required | Hugging Face model id or local checkpoint directory. |
| `--batch-size` / `--seq-len` | 1 / 2048 | Batch size and sequence length to project at. |
| `--gpu-arch-name` / `--gpu-arch-json-path` | None | GPU architecture to bound against. Without one, FLOPs and bytes are reported but no roofline time is computed. |
| `--output-csv` / `--output-json` | None | Write the per-op table as CSV, or the table and rollup as JSON. |
| `--tp`, `--pp`, `--ep` | 1 | Tensor-, pipeline-, and expert-parallel partitions. |

## Python SDK

The SDK modules live under the `TraceLens` package and can be imported to build
custom workflows. Each module has a dedicated topic in the documentation and an
example notebook under `examples/`.

| Module | Purpose | Reference |
|--------|---------|-----------|
| `Trace2Tree` | Build and navigate the hierarchical event tree (Python ops → CPU dispatch → GPU kernels). | [Trace2Tree data model](../conceptual/trace2tree.md), [`trace2tree_example.ipynb`](https://github.com/AMD-AGI/TraceLens/blob/main/examples/trace2tree_example.ipynb) |
| `TreePerf` | GPU-timeline breakdown, per-op performance, and roofline metrics. | [Analyze traces with the TraceLens SDK](../how-to/sdk-analysis.md), [`tree_perf_example.ipynb`](https://github.com/AMD-AGI/TraceLens/blob/main/examples/tree_perf_example.ipynb) |
| `PerfModel` | Perf models (each operator's parameters, FLOPs, and bytes) and op projections (per-op values computed from that work, usually a predicted time: roofline, Origami, or your own). | [GEMM analysis](../conceptual/gemm-analysis.md), [Triton kernel performance model](../conceptual/triton-perf-model-walkthrough.md), [Add an op projection](../how-to/generate-perf-report-pytorch.md#add-an-op-projection) |
| `NcclAnalyser` | Multi-rank collective latency/bandwidth/skew analysis. | [Analyze collectives with NcclAnalyser](../how-to/nccl-analysis.md), [`nccl_analyser_example.ipynb`](https://github.com/AMD-AGI/TraceLens/blob/main/examples/nccl_analyser_example.ipynb) |
| `IdleTimeAnalyser` | Break down GPU idle gaps by cause (CPU ops, runtime calls, launch overhead, sync drain). | [Analyze GPU idle time](../how-to/analyze-idle-time.md), [Idle time sheet reference](./idle-time-columns.md) |
| `TraceDiff` | Morphological comparison of two trace trees. | [Compare two traces](../how-to/compare-traces.md), [`trace_diff_example.ipynb`](https://github.com/AMD-AGI/TraceLens/blob/main/examples/trace_diff_example.ipynb) |
| `JaxTraceDiff` | Op-level comparison of two JAX traces, including across hardware vendors. | [Compare two JAX traces](../how-to/compare-traces.md#compare-two-jax-traces) |
| `EventReplay` | Extract and replay isolated operations. | [Replay a single operation](../how-to/event-replay.md), [`event_replayer_example.ipynb`](https://github.com/AMD-AGI/TraceLens/blob/main/examples/event_replayer_example.ipynb) |
| `TraceFusion` | Merge multi-rank traces for Perfetto visualization. | [Fuse multi-rank traces](../how-to/trace-fusion.md), [`trace_fusion_example.py`](https://github.com/AMD-AGI/TraceLens/blob/main/examples/trace_fusion_example.py) |
| `Reporting` | The report generators behind the CLI tools; importable to return pandas data frames. | [Generate a PyTorch performance report](../how-to/generate-perf-report-pytorch.md) |
| `TraceIndex` | Catalog traces into a searchable index (SQLite first backend). | [Index a corpus of traces](../how-to/trace-index.md) |
| `TraceUtils` | Trace utilities, including inference-trace splitting. | — |

For report-column definitions across all sheets, see the
[Performance report column reference](./perf-report-columns.md).

```{note}
For a class- and function-level SDK reference generated directly from
docstrings, build the documentation against the TraceLens source with a Sphinx
autodoc/autosummary extension.
```

## Related topics

- [What is TraceLens?](../what-is-tracelens.md)
- [Install TraceLens](../install/install.md)
- [Compatibility matrix](../reference/compatibility.md)
- [Release notes](../about/release-notes.md)
