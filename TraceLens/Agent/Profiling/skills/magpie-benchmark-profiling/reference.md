<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

See LICENSE for license information.
-->

# Magpie benchmark + profiling — reference

This file is the detailed specification for the TraceLens **magpie-benchmark-profiling** skill ([SKILL.md](SKILL.md)). Use it for every operational step: environment gathering, Docker patch builds, YAML and Magpie script edits, benchmark execution, trace verification, splitting, and pitfalls.

## Workflow overview

Steps **0–6**: collect node and environment details, read the Magpie YAML, optionally build a TraceLens-patched inference Docker image, enable and tune the PyTorch profiler (targeted steady-state vs full run), run `python -m Magpie benchmark` on the target node (local or remote), verify trace quality, then split rank-0 traces with `split_trace.main` and print the suggested `generate_perf_report_pytorch_inference.py` command for downstream analysis.

---

## Prerequisites

- A GPU node with Docker and AMD/NVIDIA GPUs: the current machine, or one reachable over SSH
- A conda or virtual environment with Magpie installed (`pip install -e .` from the Magpie repo root)
- A TraceLens checkout, and a conda or virtual environment with it installed (`pip install -e .` from the checkout). This is always required: the image patches, build scripts and shape profiler come from the checkout, and the trace split runs from it. It can be the same environment as Magpie's
- HuggingFace model weights cached or an `HF_TOKEN` for gated models

## Workflow

### Step 0: Gather Execution Environment Details

Before doing anything else, check whether the user has provided all of these:

1. **Target node** — `local` for the current machine, or the hostname or IP to SSH into (e.g., `gpu-node-3`)
2. **Magpie environment** — a conda env name, or the path of a virtual environment, with Magpie installed. For conda, the install path defaults to `~/miniconda3`; ask only if activation fails
3. **TraceLens root** — the path of the TraceLens checkout (`<TraceLens_repo>`)
4. **TraceLens environment** — a conda env name or virtual environment path with TraceLens installed. Often the same as the Magpie environment

If any are missing, ask the user before proceeding. Example:

> "To run the benchmark I need a few details about your execution environment:
> 1. Should I run on this machine, or which node should I SSH into?
> 2. Which conda env or virtual environment has Magpie installed?
> 3. Where is your TraceLens checkout?
> 4. Which conda env or virtual environment has TraceLens installed, or is it the same one as Magpie's?"

Do not guess node names or environment names — these are site-specific and getting them wrong wastes time on SSH failures or missing-package errors.

Commands below activate an environment with `<magpie_activate>` or `<tracelens_activate>`. Each is one of:
- conda: `source <conda_prefix>/etc/profile.d/conda.sh && conda activate <env>`, with `<conda_prefix>` defaulting to `~/miniconda3`;
- virtual environment: `source <venv>/bin/activate`.

Commands in this file are written for a remote node as `ssh <node> "<command>"`. When the target is `local` (or the hostname matches `hostname` on the current machine), run `<command>` directly in the current shell, without `ssh` and without the outer quotes. Everything else, including paths, is the same: the node is simply the machine you are on. This is unrelated to Magpie's `--run-mode local`, which runs the benchmark outside Docker.

Also settle the **workload**: `fixed_seq` (random prompts at a fixed ISL/OSL) or `agentx` (InferenceX agentic replay through AIPerf). AgentX needs a Magpie build with bounded AgentX capture; check it before anything else:

```bash
ssh <node> "<magpie_activate> && \
  python -c 'import inspect, Magpie.modes.benchmark.agentx_profiling as m; assert \"start_seconds\" in inspect.getsource(m)'"
```

If it fails, stop: this Magpie cannot run the AgentX capture below.

### Unattended mode

When the caller (for example the model-bringup skill) asks for unattended mode:

- Ask nothing. Where a step would ask, stop with that question as the reason.
- Use the computed window values without confirmation.
- Run Step 1b with the rule below.
- Edit only the copy of the YAML the caller names.
- Keep the cleanup's script restores but skip the YAML restore.
- Run Magpie and the AgentX check through the caller's Magpie command instead of `<magpie_activate>` in Steps 0 and 3 (no Magpie environment is needed), under `set -o pipefail` piped through `tee <output_dir>/magpie.log | tail -n 40`.
- Pass `--output-dir <output_dir>` to `python3 -m Magpie benchmark`, so the bench directory is `<output_dir>/benchmark_<framework>_<timestamp>/`.
- Skip Step 5.
- Stop after the Step 6 split, which runs through the caller's container command prefix.
- Do not print the TraceLens command.
- Set `inferencex_path` to `<output_dir>/InferenceX` and create it as described under **Common SGLang flags**, so parallel runs never share patched InferenceX scripts.
- If the caller names an output file, write it in the caller's format, also when you stop.

Step 1b without asking:

1. Read the framework version from the image without a GPU: `docker run --rm --network=host --entrypoint python3 <image> -c "import importlib.metadata as m; print(m.version('<framework>'))"`. If that fails, stop.
2. Decide from the TraceLens checkout, not from a fixed version list (see **Which versions get a patch** under Step 1b). If the build script has an entry for the version and its patch file or folder exists, the image is patched. If the version is newer than every entry, the image is used as is. If it is older than the newest entry but has no entry, stop: that version is unsupported.
3. To patch, build with the script's entry for that version (for SGLang, with the `--gpu-type` from the node's GPU: `gfx942` is `mi300`, `gfx950` is `mi355`). Tag it `tracelens-<framework>:<version>`, and skip the build if `docker image inspect` finds that tag. If the build fails, stop.
4. Set `docker_image` in the YAML copy to the image used.

### Step 1: Read the Benchmark Config

Use the YAML the user names. Otherwise look in `<magpie_repo>/examples/benchmarks/` for one whose `benchmark.model` and `benchmark.framework` match and whose `benchmark.agentx` matches the workload (AgentX when it is `enable`, `true`, or a mapping without `enabled: false`); take the newest by modification time and mention the others. If none matches, fill [templates/benchmark_fixed_seq.yaml](templates/benchmark_fixed_seq.yaml) or [templates/benchmark_agentx.yaml](templates/benchmark_agentx.yaml). Work on a copy; never edit the original.

Read it to understand the run parameters.

Key fields:

```yaml
benchmark:
  framework: vllm | sglang | atom
  model: <HuggingFace model name>
  precision: fp8 | fp16 | bf16 | fp4

  envs:
    TP: 8              # tensor parallelism (GPU count)
    CONC: 32           # request concurrency
    ISL: 1024          # input sequence length
    OSL: 1024          # output sequence length

  profiler:
    torch_profiler:
      enabled: true    # MUST be true to collect traces
    system_profiler:
      enabled: false

  benchmark_script: "dsr1_fp8_mi300x.sh"  # optional override
  timeout_seconds: 3600
  hf_cache_path: "/path/to/hf/cache"
```

### Step 1b: Check Docker Image for Profiling Patches

After reading the config, work out whether the image needs profiling patches at all. The patches only exist to expose the profiler options used in Step 2b; TraceLens itself does **not** need to be installed inside the container, because the server only writes traces and every analysis step in this workflow runs on the host against the mounted output directory.

#### Which versions get a patch

The TraceLens checkout is the only source of truth: patches keep landing for newer framework versions, so never decide from a remembered cutoff. Read the framework version from the image (step 1 of the unattended rule above), then look it up in `<TraceLens_repo>/examples/custom_workflows/inference_analysis/`:

| Framework | Patch set, named by the version it covers |
|---|---|
| vLLM `0.X.Y` | `vllm_patches/config_vllm_v0.X.0.patch` (any `0.X.*`), or a file carrying the exact dev version such as `config_vllm_v0.29.1rc1.dev47+gdc36fcce9.patch` |
| SGLang `0.5.N` | `sglang_roofline_patches/sglang_0_5_N/`, plus `sglang_0_5_N_sgldev/` for `rocm/sgl-dev` images; 0.5.19 and later need none (`upstream_from` in `tracelens_patch/manifests/sglang.json`) |
| ATOM `0.1.N` release | `atom_roofline_patches/atom_0_1_N/` |

The quickest check runs TraceLens's own selection against the image:

```bash
docker run --rm -v <TraceLens_repo>:/tl:ro -w /tl <image> \
  python3 -m tracelens_patch detect --framework <vllm|sglang|atom>
```

`patch.status` is `not_applied` (a patch set exists; build an image), `already_applied`, `not_needed`, or `unavailable` (no patch set for this version), and `matching_entries` names the candidate sets.

- **Entry exists and its patch is present:** build a patched image. This includes recent versions: for example, the vLLM v26+ patches still add graph-capture tracing that upstream lacks.
- **Version newer than every entry:** use the image as is. The script's fallback message explains why (for example, ATOM nightlies from 2026-07-22 have the options upstream). The trace checks (Step 5, or the caller's own check in unattended mode) catch anything still missing.
- **Version older than the newest entry but without one:** unsupported. Tell the user; do not look for a workaround.

If the version cannot be read from the image, ask:

> "Does the Docker image in your config (or the default image Magpie will select) already have the profiling patches applied? If you're unsure, I can build a patched image for you."

#### If the user's image is already patched

Proceed to Step 2. No changes needed.

#### If the user needs a patched image

Present the supported inference server and version options based on the `framework` field in the YAML config. **Do not hardcode the list of supported versions/GPU types here** — they change as new patches land. Instead, read the relevant docker build script and parse its `case` statement to discover the currently supported options, then present those to the user.

**For vLLM (`framework: vllm`):**

List `examples/custom_workflows/inference_analysis/vllm_patches/config_vllm_v0.N.0.patch`; each file gives the version tag `vN`. Read the base image for each tag from the `case "${MINOR}" in` block of `build_docker_vllm.sh` (tags without an arm use `vllm/vllm-openai-rocm:v0.N.0`). Present the result as a table and ask the user to pick one, for example:

> "Which vLLM version would you like to build a patched image for?
>
> | Option | Version Tag | Base Image |
> |--------|-------------|------------|
> | 1 | `vXX` | `<base image from script>` |
> | ... | ... | ... |"

Once the user selects a version, build the patched image on the target node:

```bash
ssh <node> "cd <TraceLens_repo> && \
  bash examples/custom_workflows/inference_analysis/build_docker_vllm.sh \
    <version_tag> \
    <TraceLens_repo> \
    -t tracelens-vllm"
```

Where `<version_tag>` is one of the `vN` tags from the patch files.

The script rejects a tag with no patch file. If the user asks for a version it does not list, do not look for a workaround — tell them to run the stock upstream image for that version. The profiler flags in Step 2b are identical for patched and upstream images, so nothing else in this workflow changes.

**For SGLang (`framework: sglang`):**

Read `examples/custom_workflows/inference_analysis/build_docker_sglang.sh`. The script supports two dimensions selected via flags: `--sglang-version` and `--gpu-type`. Discover the currently supported combinations from the checkout (do **not** hardcode the lists in this skill — they change as new versions land):

- The versions with a patch set are the `sglang_roofline_patches/sglang_0_5_N/` folders (ignore the `_sgldev` ones; they are tried automatically on `rocm/sgl-dev` bases).
- The base image comes from the script: `lmsysorg/sglang:v<version>-rocm720-mi30x` for MI300 and `-mi35x` for MI350/MI355, with `rocm700` for 0.5.9.

Present the discovered matrix to the user as a table and ask them to pick one row:

> "Which SGLang version + GPU combination should I build a patched image for?
>
> | Option | SGLang Version | GPU Type | Base Image |
> |--------|----------------|----------|------------|
> | 1 | `<version>` | `<gpu_type>` | `<base image from script>` |
> | ... | ... | ... | ... |"

Once the user selects, build the patched image on the target node using the explicit flag form:

```bash
ssh <node> "cd <TraceLens_repo> && \
  bash examples/custom_workflows/inference_analysis/build_docker_sglang.sh \
    <TraceLens_repo> \
    --sglang-version <version> \
    --gpu-type <gpu_type> \
    -t tracelens-sglang"
```

The script starts from the resolved base image, runs `tracelens_patch apply` inside it (which reads the installed SGLang version and applies the matching patch set), and installs TraceLens. The build fails if no patch set applies.

**For ATOM (`framework: atom`):**

Read `examples/custom_workflows/inference_analysis/build_docker_atom.sh` and extract each arm of the `case "${ATOM_VERSION}" in` block along with its `BASE_IMAGE`. Every supported image runs on both MI300 and MI350, so there is no GPU-type dimension. Present the result as a table and ask the user to pick one:

> "Which ATOM version would you like to build a patched image for?
>
> | Option | Version Tag | Base Image |
> |--------|-------------|------------|
> | 1 | `<tag>` | `<base image from script>` |
> | ... | ... | ... |"

Once the user selects a version, build the patched image on the target node:

```bash
ssh <node> "cd <TraceLens_repo> && \
  bash examples/custom_workflows/inference_analysis/build_docker_atom.sh \
    <version_tag> \
    <TraceLens_repo> \
    -t tracelens-atom"
```

The script runs `tracelens_patch apply` inside the image, which applies the `atom_roofline_patches/atom_0_1_N/` set matching the installed ATOM version. As with vLLM, it only carries arms for versions that still need a patch; if the user asks for a newer nightly, tell them to run the stock image instead.

**After building:** Update the `docker_image` field in the benchmark YAML config to use the newly built image:

```yaml
benchmark:
  framework: vllm  # or sglang, or atom
  docker_image: tracelens-vllm  # or the sglang / atom container name
  ...
```

This overrides the default auto-selected image from `benchmark_images.yaml`.

#### If the user declines

Proceed with the user's chosen image. Warn that traces may lack kernel-level detail for graph-replayed operations, and roofline analysis may not be available.

### Step 2: Ensure Profiling Is Enabled

If the user wants a profiler trace, verify `profiler.torch_profiler.enabled` is `true` in the YAML. If it is `false`, edit it to `true` before running.

Set `profiler.tracelens.enabled: false`. Magpie's built-in TraceLens pipeline would otherwise patch the image, rewrite the profiler flags, split the trace and run its own report; this workflow does those steps itself and hands the split to the TraceLens analysis agent.

When enabled, the benchmarker automatically sets these env vars inside the container:
- `PROFILE=1`
- `VLLM_TORCH_PROFILER_DIR=/workspace/torch_trace`
- `SGLANG_TORCH_PROFILER_DIR=/workspace/torch_trace`

No manual env var configuration is needed.

### Step 2b: Ask About Profiler Tuning

Before running the benchmark, ask the user whether they want to profile a targeted steady-state window or the entire benchmark run. This applies to **vLLM, SGLang, and ATOM** (the mechanism differs but the formulas are the same).

#### Common profiler flags (apply for both Option A and Option B)

The flags below must be applied **regardless** of whether the user chooses targeted-window or full-benchmark profiling. They enable graph-capture tracing, detailed annotations, and kernel shape recording that are required for downstream TraceLens analysis.

##### Common vLLM flags

> **Before setting `EXTRA_VLLM_ARGS` or `EXTRA_SGLANG_ARGS`:** check which script will run. If `benchmark_script` is not set in the YAML, Magpie looks for an InferenceX native script named `gptoss_{precision}_{runner}.sh` (for vLLM) or `dsr1_{precision}_{runner}.sh` (for SGLang) and selects it if found. SSH to the node and check:
> ```bash
> ssh <node> "find <ifx>/benchmarks -name 'gptoss_*' -o -name 'dsr1_*' | head -5"
> ```
> If a native script is found (or if `benchmark_script` is explicitly set to an InferenceX native script), `EXTRA_VLLM_ARGS`/`EXTRA_SGLANG_ARGS` will be silently ignored. In that case, **stop and ask the user to set `benchmark_script` in their YAML to the appropriate Magpie generic script** (e.g. `vllm_mi300x.sh`) before proceeding. In unattended mode, stop with that instruction as the reason.

Add these flags to `EXTRA_VLLM_ARGS` in the user's YAML config (append to any existing value):

```yaml
benchmark:
  envs:
    EXTRA_VLLM_ARGS: "... --profiler-config.capture_torch_profiler True --profiler-config.detailed_trace_annotation True"
```

- `--profiler-config.capture_torch_profiler True` — enables graph-capture tracing. vLLM writes separate traces for the CUDA graph capture phases into `<torch_profiler_dir>/capture_traces` (i.e. `/workspace/torch_trace/capture_traces` under Magpie's container mount), which are needed for downstream TraceLens analysis of graph-replayed operations.
- `--profiler-config.detailed_trace_annotation True` — enables detailed annotations in the trace (iteration boundaries, phase labels, scheduling metadata). These annotations are required by `split_trace.main` for accurate trace splitting.

Both flags take the same form on every supported version: they come from the TraceLens patch on vLLM **v0.14-v0.25** and from upstream vLLM on **v0.26.0 and later**.

##### Common SGLang flags

Apply **four** edits regardless of profiling mode. Kernel shapes come from TraceLens's **generic shape profiler** (`TraceLens/TraceUtils/generic_shape_profiler/`), not from SGLang's patch-based shape discovery, so do **not** add `--enable-shape-discovery-for-cuda-graph-profile` or the `shape_discovery` request field.

**1. Make the shape profiler visible inside the container.**

Magpie only bind-mounts the HF cache, the workspace, the model directory and the InferenceX project (at `/opt/InferenceX`), so copy the profiler into it. `<ifx>` is that project: the InferenceX checkout (`<magpie_repo>/InferenceX` unless the YAML sets `inferencex_path`), or its `inferencex-e2e/` subdirectory when that is where `benchmarks/benchmark_lib.sh` lives, as in the InferenceX commit Magpie pins. `<bench_serving>` is `<ifx>/infx/bench_serving/benchmark_serving.py` when it exists, else `<ifx>/utils/bench_serving/benchmark_serving.py`. If the checkout does not exist yet, create it at Magpie's pinned commit before patching, with Magpie importable: `python3 -c "from Magpie.modes.benchmark.inferencex import ensure_inferencex_available as e; print(e('<path>'))"` clones it and prints `<ifx>`.

```bash
ssh <node> "cp -r <TraceLens_repo>/TraceLens/TraceUtils/generic_shape_profiler \
  <ifx>/generic_shape_profiler"
```

The profiler hooks the JIT launch paths (Triton, FlyDSL, TileLang, tvm-ffi, aiter `cpp_itfs`) while the torch profiler is running and records each launch as `kernel_shapes::<kernel>` and `launcher_shapes::<calling function>` ops, so those kernels carry `Input Dims` / `Input type` / `Input Strides` in the trace. It knows nothing about SGLang, patches no source and works on stock and TraceLens-patched images alike.

**2. Add profiling env vars to the user's YAML config.**

```yaml
benchmark:
  envs:
    SGLANG_PROFILE_WITH_STACK: "True"
    SGLANG_PROFILE_RECORD_SHAPES: "True"
    SGLANG_GRAPH_BATCH_CAPTURE: "True"
    TRACELENS_SHAPE_DISCOVERY: "1"
    PYTHONPATH: "/opt/InferenceX/generic_shape_profiler"
```

`PYTHONPATH` and `TRACELENS_SHAPE_DISCOVERY` activate the shape profiler: CPython auto-imports its `sitecustomize.py` in the server and every TP worker, and the flag turns its hooks on. Two things to check:

- Magpie passes `envs` with `docker run -e`, which **replaces** any `PYTHONPATH` the image sets. Check with `ssh <node> "docker image inspect --format '{{json .Config.Env}}' <image>"`; if the image already has `PYTHONPATH`, keep its entries after the profiler, e.g. `"/opt/InferenceX/generic_shape_profiler:<image PYTHONPATH>"`.
- The profiler directory must come **first**: CPython imports only the first `sitecustomize` it finds on `sys.path`.

These enable call-stack capture and tensor shape recording in the profiler trace, which are required for TraceLens roofline analysis and kernel attribution.

`SGLANG_GRAPH_BATCH_CAPTURE` writes one graph-capture trace per captured batch size to `capture_traces/bs_{bs}_rank{N}.json.gz`, the SGLang equivalent of vLLM's `--profiler-config.capture_torch_profiler`. It only takes effect together with `--enable-profile-cuda-graph` below.

- On **0.5.13 and later** the patches gate per-batch capture behind this variable, so omitting it leaves `capture_traces/` empty even with the CLI flags set.
- On **0.5.9 through 0.5.12** capture traces are written unconditionally by `--enable-profile-cuda-graph`, and the variable does not exist. Setting it there is harmless.

Note the plural in `SGLANG_PROFILE_RECORD_SHAPES` — the singular form is silently ignored, and since upstream defaults the real variable to `True`, a misspelling is easy to miss.

**3. Add the graph-capture profiling flag as `EXTRA_SGLANG_ARGS` in the user's YAML config.**

```yaml
benchmark:
  envs:
    EXTRA_SGLANG_ARGS: "--enable-profile-cuda-graph"
```

If the YAML already has an `EXTRA_SGLANG_ARGS` field with existing flags, **append** this flag to the existing value rather than replacing it.

- `--enable-profile-cuda-graph` — makes CUDA graph-replayed operations individually traced rather than appearing as a single opaque graph-launch kernel. Without this flag, the profiler cannot see inside replayed graphs and roofline analysis is incomplete.

The graph-capture traces are also where graph-replayed kernels get their shapes: those kernels run no Python during replay, so the shape profiler can only record them while the graphs are captured.

**4. Patch `benchmark_serving.py` to enable roofline annotations in the profile request body.**

The file is `<bench_serving>`. The existing code has `"num_steps": 1` hardcoded in the `extra_body` dict (one key per line in newer InferenceX). Add the `detailed_annotations` flag:

```bash
ssh <node> "sed -i 's/\"num_steps\": 1,/\"detailed_annotations\": True, \"num_steps\": 1,/' <bench_serving>"
```

- `detailed_annotations: True` — adds FLOPs and memory bandwidth annotations needed for roofline analysis.

##### Common ATOM flags

Apply **two** edits regardless of profiling mode.

**1. Add the profiling env vars to the user's YAML config.**

```yaml
benchmark:
  envs:
    ATOM_PROFILER_MORE: "1"
    ATOM_ENABLE_DETAILED_ANNOTATION: "1"
```

- `ATOM_PROFILER_MORE: "1"` — records call stacks and tensor shapes, required for roofline analysis and kernel attribution.
- `ATOM_ENABLE_DETAILED_ANNOTATION: "1"` — appends the roofline aggregates (`sqsq`, `sqsk`, `sk`) to the `prefill[]` / `decode[]` step annotations that `split_trace.main` consumes. The aggregates are computed only while the profiler is running.

**2. Add the graph-capture flag as `EXTRA_ATOM_ARGS` in the user's YAML config.**

```yaml
benchmark:
  envs:
    EXTRA_ATOM_ARGS: "--mark-trace"
```

`--mark-trace` enables the graph-capture profiler, writing one trace per captured batch size to `capture_traces/`. Append to any existing `EXTRA_ATOM_ARGS` value rather than replacing it.

```{note}
Do **not** add `--torch-profiler-dir` to `EXTRA_ATOM_ARGS`. Magpie sets `ATOM_TORCH_PROFILER_DIR` automatically when `torch_profiler.enabled: true`, and the built-in runner script already appends the flag when `PROFILE=1`; passing it twice duplicates the argument.
```

ATOM is **single-node only** in Magpie — the cross-node Ray branch logs and skips it, so do not propose a multi-node ATOM run.

#### AgentX workload

AgentX has no targeted window or full-run choice: Magpie starts each capture after AIPerf's measured phase begins, so skip **Profiling mode** below and the `num_prompts` patch. Magpie also owns the AgentX profiler configuration: with `detailed_annotations: true` it asks TraceLens's `tracelens_patch` which profiler options the server supports, turns on the annotation, shape, stack and graph-capture ones itself, and rejects `--profiler-config` in `EXTRA_<FRAMEWORK>_ARGS`, so skip the **Common profiler flags** too, except the shape profiler. Magpie does not pass `envs` to the AgentX server, so copy the profiler to `<ifx>/generic_shape_profiler` (as in **Common SGLang flags**, step 1; this applies to vLLM too) and enable it through the AgentX launch overrides; the server container mounts `<ifx>` at the same path:

```yaml
agentx:
  launch_overrides:
    version: 1
    env:
      TRACELENS_SHAPE_DISCOVERY: "1"
      PYTHONPATH: "<ifx>/generic_shape_profiler"
```

Without it, kernels launched outside a torch op (for example Triton kernels and paged attention) show up as `(Synthetic Op)` rows with no shapes. Set these under `benchmark.profiler.torch_profiler` (the template has them). Traces land in `torch_trace/<capture_id>/`:

```yaml
num_steps: 256
num_profiles: 1
interval_seconds: 900     # only between captures
start_seconds: 300        # wait this long after the measured phase starts
detailed_annotations: true  # required: TraceLens needs the detailed annotations
```

Magpie verifies that the serving framework supports `detailed_annotations` before the run and fails if it does not, which usually means the image needs the Step 1b patch. It runs `tracelens_patch` from a TraceLens checkout for this even with `tracelens.enabled: false`, so set these under `benchmark.profiler.tracelens` (the template has them):

```yaml
tracelens:
  enabled: false
  tracelens_repo_path: <TraceLens_repo>
  capabilities: [detailed_annotations, graph_capture_trace, record_shapes, with_stack, trace_markers]
```

- Without `tracelens_repo_path`, Magpie uses `$TRACELENS_REPO_PATH` or clones TraceLens `main` into its cache, which needs network access and may not match the checkout that built the image.
- `capabilities` is Magpie's default list without `kernel_shapes`. With `kernel_shapes`, Magpie loads a second copy of the profiler from `/opt/tracelens/tools` when the image has one (images from `build_docker_*.sh` do), next to the copy in `<ifx>`. Stock images have none, so the copy in `<ifx>` is what makes shapes work on any image. Leaving out the other entries drops their profiler options from the capture.

With `agentx.mode: fast` the measured phase lasts 1200 s, so `start_seconds` plus the capture must fit inside it.

#### Profiling mode

Ask:

> "Would you like to profile a **targeted steady-state window** (recommended — smaller traces, captures steady-state decode) or the **entire benchmark** run?"

##### Option A: Targeted steady-state window (delay + max iterations)

Compute recommended `delay_iterations` and `max_iterations` from the YAML config values. Read `OSL`, `CONC`, and `RANDOM_RANGE_RATIO` from the `envs` section (default `RANDOM_RANGE_RATIO` to `1.0` if absent).

**Formulas:**

```
max_iters = min(1024, max(256,OSL * 16 / CONC))

delay_iters = ( ( OSL * (RANDOM_RANGE_RATIO + 1 ) * 3 ) - (max_iters/2) ) / tokens_per_step

```

`tokens_per_step` is 1 without speculative decoding. With it, each engine step emits up to `tokens_per_step` tokens, so the run reaches steady state in fewer steps; divide only the delay, not `max_iters`. Read it in this order:

1. `SPEC_NUM_TOKENS_OVERRIDE` in the YAML `envs`: 0 means no speculative decoding (`tokens_per_step` = 1).
2. `EXTRA_VLLM_ARGS` / `EXTRA_SGLANG_ARGS` in the YAML: vLLM `--spec-tokens N` or `--num-speculative-tokens N` (or `num_speculative_tokens` inside `--speculative-config`) gives `1 + N`; SGLang `--speculative-num-draft-tokens D` gives `D`.
3. The InferenceX `benchmark_script`: the same flags, or its default `NUM_SPEC_TOKENS` / `SPEC_NUM_TOKENS`, read the same way (for example `*_mtp.sh` passes `--speculative-num-draft-tokens 4`, so `tokens_per_step` = 4).

Compute the values, round to integers, then present them to the user for confirmation:

> "Based on your config (OSL=X, CONC=Y, RANDOM_RANGE_RATIO=Z, tokens per step T), I'd suggest:
> - **delay_iterations** = A  (skip A engine iterations before profiling)
> - **max_iterations** = B  (profile B iterations then stop)
>
> This targets steady-state decode after warmup. Does this look good, or would you like different values?"

Once the user confirms (or provides overrides), apply the framework-specific edits below.

---

###### vLLM targeted window

Apply **two** temporary edits:

**1. Add profiler iteration args as `EXTRA_VLLM_ARGS` and raise `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` in the user's YAML config.**

Instead of patching the benchmark shell script, add the profiler arguments to the `EXTRA_VLLM_ARGS` environment variable in the YAML config's `envs` section. The benchmark script already passes `$EXTRA_VLLM_ARGS` to the `vllm serve` command, so no script edits are needed.

Edit the user's YAML config file to add (or append to) the `EXTRA_VLLM_ARGS` field under `benchmark.envs`, and set `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` to `1200`:

```yaml
benchmark:
  envs:
    EXTRA_VLLM_ARGS: "--profiler-config.delay_iterations <DELAY> --profiler-config.max_iterations <MAX> --profiler-config.ignore_frontend True"
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS: "1200"
```

If the YAML already has an `EXTRA_VLLM_ARGS` field with existing flags, **append** the profiler flags to the existing value rather than replacing it.

`ignore_frontend` must be `True` when using delay/max iterations, otherwise the AsyncLLM front-end profiler captures the entire range and adds significant overhead.

`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS: "1200"` is required because the torch profiler adds substantial per-iteration overhead during the targeted window. The default `execute_model` watchdog timeout is too short and will abort the engine mid-profile; raising it to 1200s gives the profiled iterations enough headroom to complete.

**2. MANDATORY: Increase `num_prompts` in `benchmark_lib.sh` so the benchmark runs long enough for the profiling window.**

**This patch is always required when using delay + max iterations.** The `run_benchmark_serving` function in `benchmark_lib.sh` **unconditionally overrides** `num_prompts` when `PROFILE=1` — this happens *after* parsing the `--num-prompts` argument, so it stomps whatever value the calling script (e.g. `vllm_mi300x.sh`) passes. Do NOT skip this patch even if the calling script already sets a larger `--num-prompts`. Without this fix, the benchmark finishes before the delay window is reached, and no steady-state trace is captured.

```bash
ssh <node> "sed -i 's/num_prompts=\"\$max_concurrency\"/num_prompts=\"\$((max_concurrency * 10))\"/' \
  <ifx>/benchmarks/benchmark_lib.sh"
```

Replace `10` with a different multiplier if the user requests it.

---

###### SGLang targeted window

SGLang profiling is controlled **client-side** via the `/start_profile` HTTP endpoint, not via server CLI args. The benchmark client (`benchmark_serving.py`) sends a POST to `/start_profile` with an `extra_body` dict. The common SGLang flags (shape profiler, env vars, `EXTRA_SGLANG_ARGS`, `detailed_annotations`) were already applied in the shared section above. Apply **two** additional edits for targeted windowing:

**1. Patch `benchmark_serving.py` to set `start_step` and `num_steps`.**

The common section already patched `benchmark_serving.py` to add `detailed_annotations`. Now apply a second sed to set the targeted window parameters:

```bash
ssh <node> "sed -i -e 's/\"num_steps\": 1,/\"start_step\": <DELAY>, \"num_steps\": <MAX>,/' \
  -e 's/\"merge_profiles\": True,/\"merge_profiles\": False,/' \
  -e 's/\"profile_by_stage\": True,/\"profile_by_stage\": False,/' <bench_serving>"
```

Where `<DELAY>` is the computed `delay_iters` and `<MAX>` is the computed `max_iters`. This maps to SGLang's `/start_profile` API:
- `start_step` = step number at which profiling begins (equivalent to vLLM's `delay_iterations`)
- `num_steps` = number of steps to profile (equivalent to vLLM's `max_iterations`)

SGLang will skip `start_step` engine iterations (warmup), then profile for `num_steps` iterations before auto-stopping.

**2. MANDATORY: Increase `num_prompts` in `benchmark_lib.sh` so the benchmark runs long enough for the profiling window.**

This is the same patch as for vLLM — `benchmark_lib.sh` is shared between both frameworks:

```bash
ssh <node> "sed -i 's/num_prompts=\"\$max_concurrency\"/num_prompts=\"\$((max_concurrency * 10))\"/' \
  <ifx>/benchmarks/benchmark_lib.sh"
```

Replace `10` with a different multiplier if the user requests it. Without this fix, the benchmark finishes before the `start_step` window is reached, and no steady-state trace is captured.

---

###### ATOM targeted window

ATOM has **no server-side equivalent** to vLLM's `delay_iterations` / `max_iterations` or SGLang's `start_step` / `num_steps`. The profiling window is bounded entirely by the client, which posts to the `start_profile` and `stop_profile` endpoints around the region of interest — this is what `benchmark_serving --profile` already does. The common ATOM flags from the shared section above are what make the resulting trace analysable; there is no extra windowing edit to apply.

Two consequences worth stating to the user before the run:

- **The `benchmark_lib.sh` `num_prompts` patch is not needed.** The built-in ATOM runner script already defaults `NUM_PROMPTS` to `CONC * 10`, so the benchmark is long enough to reach steady state without patching. Do not apply the sed used for vLLM and SGLang.
- **The window cannot be narrowed to a fixed iteration count.** The trace covers the whole profiled request phase, so it will be larger than a comparable vLLM or SGLang targeted window. Use Step 6's `split_trace.main --find-steady-state` to extract the steady-state region on the host afterwards.

---

##### Option B: Profile the entire benchmark

Do **not** add `start_step`/`delay_iterations` args or increase `num_prompts`. The common flags from the shared section above **still apply** and must be present:
- **vLLM:** No `delay_iterations` / `max_iterations` — the profiler captures everything from start to finish. The common vLLM flags (`capture_torch_profiler`, `detailed_trace_annotation`) must be in `EXTRA_VLLM_ARGS`.
- **SGLang:** `num_steps` stays at `1` (or user can manually increase it without setting `start_step`). The common SGLang flags (the shape profiler copy plus `TRACELENS_SHAPE_DISCOVERY`/`PYTHONPATH`, env vars `SGLANG_PROFILE_WITH_STACK`/`SGLANG_PROFILE_RECORD_SHAPES`/`SGLANG_GRAPH_BATCH_CAPTURE`, `EXTRA_SGLANG_ARGS` with `--enable-profile-cuda-graph`, and the `detailed_annotations` patch to `benchmark_serving.py`) must all be applied.
- **ATOM:** No change from Option A — ATOM has no targeted-window mechanism either way. The common ATOM flags (`ATOM_PROFILER_MORE`, `ATOM_ENABLE_DETAILED_ANNOTATION`, and `EXTRA_ATOM_ARGS` with `--mark-trace`) must be applied.
- `num_prompts` stays at `CONC` — keeps the trace to a manageable size since every iteration is profiled.

Warn the user that full-benchmark traces will be very large (potentially several GB per rank for large models).

#### Cleanup

All edits in Step 2b are temporary.

**For vLLM:** The YAML config was modified (to add/update `EXTRA_VLLM_ARGS`). If using targeted window (Option A), `benchmark_lib.sh` was also patched. Back up `benchmark_lib.sh` before patching:

```bash
ssh <node> "cd <ifx> && \
  cp benchmarks/benchmark_lib.sh benchmarks/benchmark_lib.sh.bak"
```

After the benchmark completes, restore `benchmark_lib.sh` and remove the `EXTRA_VLLM_ARGS` profiler flags from the YAML config (or revert to the original YAML):

```bash
ssh <node> "cd <ifx> && \
  mv benchmarks/benchmark_lib.sh.bak benchmarks/benchmark_lib.sh"
```

Then edit the user's YAML config to remove the profiler flags from `EXTRA_VLLM_ARGS` (or restore the original value if it had pre-existing flags).

**For SGLang:** The YAML config was modified (to add profiling env vars and `EXTRA_SGLANG_ARGS`), the shape profiler was copied into the InferenceX checkout, and `benchmark_serving.py` was patched (common flags). If using targeted window (Option A), `benchmark_lib.sh` was also patched. Back up the files before patching:

```bash
ssh <node> "cd <ifx> && \
  cp benchmarks/benchmark_lib.sh benchmarks/benchmark_lib.sh.bak && \
  cp <bench_serving> <bench_serving>.bak"
```

After the benchmark completes, restore the patched files:

```bash
ssh <node> "cd <ifx> && \
  mv benchmarks/benchmark_lib.sh.bak benchmarks/benchmark_lib.sh && \
  mv <bench_serving>.bak <bench_serving> && \
  rm -rf generic_shape_profiler"
```

Then edit the user's YAML config to remove the profiling env vars (`SGLANG_PROFILE_WITH_STACK`, `SGLANG_PROFILE_RECORD_SHAPES`, `SGLANG_GRAPH_BATCH_CAPTURE`, `TRACELENS_SHAPE_DISCOVERY`, `PYTHONPATH`) and the `EXTRA_SGLANG_ARGS` profiler flags (or restore the original values if they had pre-existing content).

**For ATOM:** Only the YAML config was modified (to add `ATOM_PROFILER_MORE`, `ATOM_ENABLE_DETAILED_ANNOTATION`, and `EXTRA_ATOM_ARGS`). No script is patched in either profiling mode, so there is nothing to back up or restore — just remove those entries from the YAML (or restore the original values if they had pre-existing content).

Alternatively, if InferenceX is a git checkout, use `git checkout -- <file>` to discard changes. Or delete the entire `InferenceX` directory — Magpie re-clones it on the next run.

### Step 3: Run the Benchmark

On the target node (over SSH, or directly when it is `local`), activate the Magpie environment and run:

```bash
ssh <node> "cd <magpie_repo_root> && \
  <magpie_activate> && \
  python -m Magpie benchmark --benchmark-config <path/to/config.yaml> 2>&1"
```

Run this as a background command (`block_until_ms: 0`) since benchmarks take 5-30+ minutes depending on model size.

### Step 4: Monitor Progress

The main process logs are sparse during container execution. To see detailed progress:

1. **Check container status:**
   ```bash
   ssh <node> "docker ps --filter 'name=magpie' --format '{{.Names}}\t{{.Status}}'"
   ```

2. **Check container logs for model loading and benchmark progress:**
   ```bash
   ssh <node> "docker logs <container_name> 2>&1 | tail -40"
   ```

3. **Key milestones in container logs:**
   - `"The server is fired up and ready to roll!"` — model loaded, server ready
   - `"Warming up with N requests..."` — warmup phase (pre-profiling)
   - `"Starting profiler..."` — profiling active, benchmark running
   - Progress bars for warmup and benchmark requests

4. **Container disappears when done** (it runs with `--rm`). Once the container is gone, check the main process terminal for the final summary.

### Step 5: Verify Trace Quality

Run this after Step 6, so the split is checked too. It runs the TraceLens profile checks (captures, rank-0 trace, annotations, step count, shapes, call stacks, GPU kernels, graph launches, split quality, benchmark report) without loading the trace into memory:

```bash
python -m TraceLens.Agent.Analysis.triage.runner --bench-dir <workspace> --out-dir <workspace>/profile_check
```

It prints one DIAG line per finding and writes `triage_details.csv`. Exit 0 means no findings.

**Quality checklist:**

| Check | Expected | If it fails |
|-------|----------|-------------|
| Trace files exist in `torch_trace/` | At least one `.trace.json.gz` per rank | Profiler not enabled; check config |
| Each file > 100KB | SGLang: EXTEND ~4-5MB, DECODE ~150KB. vLLM: ~100-150MB per rank for large models with graph replay | Profiling window too short or no GPU ops |
| `kernel` category present | Hundreds to thousands of kernel events | `ProfilerActivity.CUDA` not captured |
| Multiple event categories | `cpu_op`, `kernel`, `cuda_runtime`, `python_function` | Partial trace; re-run |
| SGLang: `kernel_shapes::*` / `launcher_shapes::*` `cpu_op` events with `Input Dims` | Present in the per-rank traces and in `capture_traces/` | Shape profiler inactive: check it was copied under the InferenceX checkout, `TRACELENS_SHAPE_DISCOVERY=1` is set, and it is first on `PYTHONPATH` |

**SGLang trace naming convention:**
- `<id>-TP-{rank}-DECODE.trace.json.gz` — decode phase per rank
- `<id>-TP-{rank}-EXTEND.trace.json.gz` — prefill/extend phase per rank
- `merged-<id>.trace.json.gz` — combined view across all ranks
- `capture_traces/bs_{bs}_rank{N}.json.gz` — one graph-capture trace per captured batch size (needs `SGLANG_GRAPH_BATCH_CAPTURE` on 0.5.13+)
- Expect `2 * TP` per-rank files + 1 merged file

**vLLM trace naming convention:**
- `*-rank-{N}.*.pt.trace.json.gz` — one GPU trace per rank
- `*async_llm.*.pt.trace.json.gz` — CPU-side AsyncLLM trace
- `profiler_out_{N}.txt` — profiler summary text per rank
- Expect `TP` rank files + 1 async_llm file + `TP` profiler_out files

**ATOM trace naming convention:**
- `rank_{N}/*.pt.trace.json.gz` — one GPU trace per rank, each in its own subdirectory
- `capture_traces/bs_{bs}_rank{N}.json.gz` — target graph, one per captured request batch (only with `--mark-trace`). Current nightlies add a query-length field and name these `bs_{bs}_q_{q}_rank{N}.json.gz`. Drafter decode graphs are `draft_step_forward_bs_{bs}_rank{N}.json.gz`. TraceLens keys both by the request batch size in the file name.
- Expect `TP` rank subdirectories. Magpie collects these with `rglob`, so the nesting is handled automatically.

### Step 6: Split Traces for Analysis

All vLLM, sglang, and ATOM traces — regardless of whether they were collected in eager mode or graph-replay mode — must be split before running TraceLens analysis. The raw per-rank traces are large (vLLM: ~100-150MB, 5-9M events; sglang: smaller but still benefit from splitting) and `TraceLens_generate_perf_report_pytorch` cannot handle them efficiently without preprocessing (it will hang or run for 10+ minutes with no output).

Run trace preprocessing on the rank-0 trace file:

```bash
ssh <node> "<tracelens_activate> && \
  cd <TraceLens_repo> && \
  python -m TraceLens.TraceUtils.split_trace.main \
    <workspace>/torch_trace/<rank-0-trace>.pt.trace.json.gz \
    -o <workspace>/torch_trace/trace_split \
    --find-steady-state --num-steps 32 \
    --CONC <conc> --OSL <osl> --R <r>"
```

For AgentX, keep `--num-steps 32` (the analysis window, not the capture length) and use `--OSL 1024 --R 0.2`. AgentX has no fixed output length, so these are representative values for choosing the mixed window. The AgentX trace is under `torch_trace/<capture_id>/`, so write the split next to it.

Replace `<conc>`, `<osl>`, and `<r>` with the benchmark parameters (e.g. `--CONC 32 --OSL 1024 --R 0.5`). These are used to derive the ideal prefill-decode ratio for mixed-window selection; see [inference-analysis.md](../../../../../docs/conceptual/inference-analysis.md#steady-state-region) for details.

This produces up to 3 trace files plus metadata in `trace_split/` (a window may be skipped if no matching run exists in the largest steady-state region):
- `mixed_steady_state_*.json.gz` — representative DO:PD mix (closest to the reference or `--CONC/--OSL/--R`-derived ideal ratio). **Use this for analysis.**
- `prefilldecode_steady_state_*.json.gz` — longest pure prefill-decode-mix run (capped at `--num-steps`)
- `decode_only_steady_state_*.json.gz` — longest pure decode-only run (capped at `--num-steps`)
- `execution_details.json` / `execution_details.csv` — per-window metadata (event counts, GPU duration/busy, phase breakdown)

Then construct and print the following command for the user to run manually (do **not** execute it). Fill in the absolute paths based on the workspace and split output:

```
python <TraceLens_repo>/TraceLens/Reporting/generate_perf_report_pytorch_inference.py \
    --capture_folder <workspace>/torch_trace/capture_traces \
    --profile_json_path <workspace>/torch_trace/trace_split/<split_trace>.json.gz \
    --output_csvs_dir <workspace>/torch_trace/analysis_output \
    --group_by_parent_module --enable_pseudo_ops --group_by_num_kernels
```

Use absolute paths for all three arguments. The `--profile_json_path` should point to the `*_annotation_iteration_0_*.json.gz` file from the split output.

## Output Structure

```
results/benchmark_{framework}_{timestamp}/
├── benchmark_report.json      # parsed benchmark metrics
├── summary.txt                # human-readable summary
├── config.yaml                # snapshot of run configuration
├── benchmark_stdout.log       # container stdout
├── benchmark_stderr.log       # container stderr
├── server.log                 # inference server log
├── inferencex_result.json   # raw InferenceX output
└── torch_trace/               # PyTorch profiler traces
    ├── *-TP-0-DECODE.trace.json.gz
    ├── *-TP-0-EXTEND.trace.json.gz
    ├── ...
    └── merged-*.trace.json.gz
```

## CLI Reference

```
python -m Magpie benchmark --benchmark-config <config.yaml>
python -m Magpie benchmark --benchmark-config <config.yaml> --run-mode local
python -m Magpie benchmark gap-analysis --trace-dir <results_dir>
```

CLI args can override YAML fields: `--torch-profiler`, `--tp N`, `--model <name>`, `--timeout N`, `--docker-image <img>`, `--output-dir <dir>`.

## Pitfalls

### 1. `--log-level` is not a valid CLI argument

The benchmark subcommand does not accept `--log-level`. Passing it causes an argparse error because it gets parsed as a positional argument for the `benchmark_action` sub-subparser (which only accepts `gap-analysis`). Omit it entirely.

### 2. No output during Docker container startup

The main Magpie process emits a "Running benchmark in container with image: ..." log line and then goes silent for several minutes while Docker starts the container, loads the model, and runs warmup. This is normal. Monitor progress by checking `docker logs` on the target node rather than waiting for the main process.

### 3. Large models need long timeouts

DeepSeek-R1 and similarly large models can take 3-5 minutes just to load weights. Use `timeout_seconds: 3600` (1 hour) or more. The default is usually sufficient but do not reduce it for large models.

### 4. Traces are bind-mounted, not copied

The workspace directory is mounted into the container at `/workspace`. Trace files written inside the container appear directly on the host. There is no `docker cp` step. If the workspace path is wrong, traces will be missing.

### 5. Container is auto-removed

The container runs with `--rm`, so it disappears after completion. If you need to inspect container state after a failure, look at `benchmark_stdout.log` and `benchmark_stderr.log` in the workspace, or `server.log` for server-side issues.

### 6. SSH command quoting

When running the benchmark over SSH via the Shell tool, quote the entire remote command as a single string (on a `local` node, run the inner command directly). A conda environment needs its init script sourced explicitly (a virtual environment just needs `source <venv>/bin/activate`):

```bash
ssh <node> "cd <repo> && source ~/miniconda3/etc/profile.d/conda.sh && conda activate <env> && python -m Magpie benchmark ... 2>&1"
```

### 7. Config field: `torch_profiler.enabled` defaults to `true`

In the Python config dataclass, `TorchProfilerConfig.enabled` defaults to `True`. But many example YAML files explicitly set it to `false`. Always check the actual YAML the user points to.

### 8. `benchmark_lib.sh` unconditionally overrides `num_prompts` when profiling

When `PROFILE=1`, the `run_benchmark_serving` function in `benchmark_lib.sh` **unconditionally** sets `num_prompts="$max_concurrency"` *after* parsing all `--num-prompts` arguments. This means even if the calling benchmark script (e.g. `vllm_mi300x.sh`) explicitly passes `--num-prompts $(( $CONC * 10 ))`, that value gets overwritten. When using `delay_iterations` + `max_iterations` for steady-state profiling, you **must** patch `benchmark_lib.sh` to increase this multiplier, otherwise the benchmark ends before the profiling window starts and no trace is captured.

### 9. `EXTRA_VLLM_ARGS` / `EXTRA_SGLANG_ARGS` are silently ignored by InferenceX native scripts

InferenceX native scripts (`gptoss_fp4_mi300x.sh`, `dsr1_fp8_mi300x.sh`, etc.) hardcode their own `vllm serve` invocation and do not reference `$EXTRA_VLLM_ARGS`/`EXTRA_SGLANG_ARGS`. Magpie selects these over its own generic scripts for named models, so flags set in `EXTRA_VLLM_ARGS`/`EXTRA_SGLANG_ARGS` silently have no effect. Set `benchmark_script` in the YAML to the appropriate Magpie generic script (e.g. `vllm_mi300x.sh`) to ensure `EXTRA_VLLM_ARGS`/`EXTRA_SGLANG_ARGS` is passed through.

### 10. The `hf_cache_path` field avoids re-downloading models

If the node has a shared HuggingFace cache, set `hf_cache_path` in the config to avoid multi-hour model downloads. This path is mounted into the container.


## Optional: Post-Benchmark Analysis

After collecting traces, you can run additional analysis:

**Gap analysis** (kernel bottleneck report):
```bash
python -m Magpie benchmark gap-analysis --trace-dir <results_dir> \
    --start-pct 50 --end-pct 80 --top-k 20
```

**TraceLens analysis** (enable in YAML):
```yaml
  profiler:
    tracelens:
      enabled: true
      tracelens_repo_path: <TraceLens_repo>
      export_format: csv
      perf_report_enabled: true
      multi_rank_report_enabled: true
```

TraceLens requires the `TraceLens` package installed on the host (not inside the container). Magpie patches the image with `tracelens_patch` from `tracelens_repo_path` (default: `$TRACELENS_REPO_PATH`, then a cached clone of TraceLens `main`).

