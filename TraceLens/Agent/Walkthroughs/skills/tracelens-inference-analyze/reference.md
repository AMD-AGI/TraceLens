<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

See LICENSE for license information.
-->

# TraceLens inference profile and analyze: full procedure

## Placeholders

The Placeholders, Derived values, command prefix and stop rule of
[tracelens-profile-analyze](../tracelens-profile-analyze/reference.md#placeholders) apply, with
these changes:

| Placeholder | Default |
|---|---|
| `<out>` | `<tracelens_dir>/tracelens_runs/inference_<timestamp>` |
| `<framework>` | `vllm`; `sglang` when the prompt says SGLang |
| `<named_container>` | none; the skill uses only its image |
| `<magpie_dir>` | `$MAGPIE_DIR`, else `<tracelens_dir>/tracelens_runs/Magpie` |
| `<hf_home>` | `$HF_HOME`, else `$HOME/.cache/huggingface` |

Derived:

| Placeholder | Value | Set in |
|---|---|---|
| `<image>` | `docker inspect -f '{{.Config.Image}}' <named_container>` when the prompt names one, else key `<framework>.<gfx_arch>` in `images.yaml` | 0 |
| `<container>` | `walkthrough_<basename of <out>>` | 0 |
| `<magpie_prefix>` | `cd <magpie_dir> && PYTHONPATH=<magpie_dir> {CMD}` | 0 |
| `<profile_dir>` | `<out>/profile/attempt_<n>`, `<n>` from 1 | 1 |
| `<bench_dir>` | the one `<profile_dir>/benchmark_<framework>_*/` | 2 |
| `<mixed_split>` | the one `<bench_dir>/torch_trace/trace_split/mixed_steady_state*.json.gz` | 2 |
| `<capture_folder>` | `<bench_dir>/torch_trace/capture_traces` | 2 |

## Step 0: Environment

Run [Step 0](../tracelens-profile-analyze/reference.md#step-0-environment) with the `<image>` and
`<container>` above. Then:

    [ -d <magpie_dir> ] || git clone https://github.com/AMD-AGI/Magpie <magpie_dir>
    <magpie_prefix> python3 -c "import yaml, numpy, Magpie"

**Gate:** as that Step 0, and both commands succeed. Otherwise stop with `STEP0_ENV_CHECK_FAILED`.

## Step 1: Profile and split

    mkdir -p <profile_dir>
    cp <tracelens_dir>/TraceLens/Agent/Walkthroughs/skills/tracelens-inference-analyze/templates/benchmark.yaml <profile_dir>/benchmark.yaml

Fill `<framework>`, `<image>` and `<hf_home>` in the copy, then launch one sub-agent:

    Read and follow the FULL instructions in:
      <tracelens_dir>/TraceLens/Agent/Profiling/skills/magpie-benchmark-profiling/reference.md

    **Execution Context:**
    - Mode: unattended
    - Workload: fixed_seq; benchmark YAML: <profile_dir>/benchmark.yaml, already a copy
    - Node: local; Magpie command: <magpie_prefix> with {CMD} set to python3 -m Magpie benchmark ... --output-dir <profile_dir>
    - Container: <container>; command prefix: Read <out>/cache/cmd_prefix.txt and substitute {CMD}
    - TraceLens repo: <tracelens_dir>
    - Output directory: <profile_dir>
    - Output file: <profile_dir>/result.json, written also on a stop:
      {"outcome": "profiled | retry | stop", "reason": "<required unless profiled>"}
      - profiled: the benchmark ran and the split wrote its windows.
      - retry: the benchmark or the split failed; reason has the failing command and the tail of its output.
      - stop: any other stop, including a question you would have asked and a failed image build.

    Execute every step in the skill. Return "DONE" when complete.

On a rerun from Step 2, add to the Execution Context:

    - Previous attempt's trace check findings: <out>/profile_check/triage_diags.txt

**Gate:** `<profile_dir>/result.json` has `outcome` `profiled`.

**Retry:** a `retry`, a missing or unparsable file or an unknown outcome reruns Step 1 with
`<n>` + 1 while `<n>` is at most 2. After that, stop with `STEP<N>_PROFILE_RETRIES_EXHAUSTED`,
where `<N>` is the step that failed last. On `stop`, stop with `STEP1_PROFILE_STOPPED`.

## Step 2: Check the profile

    ls -d <profile_dir>/benchmark_<framework>_*/
    <prefix> python3 -m TraceLens.Agent.Analysis.triage.runner --bench-dir <bench_dir> --out-dir <out>/profile_check

**Gate:** the runner exits 0. Exit 1 is a Step 1 retry.

## Step 3: Analyze

Run [Step 2](../tracelens-profile-analyze/reference.md#step-2-analyze) with `--analysis_mode
inference` and `--job trace_path=<mixed_split>,platform=<platform>,capture_folder=<capture_folder>`.
A failure stops with `STEP3_ANALYSIS_FAILED`.

## Step 4: Summary

Run [Step 3](../tracelens-profile-analyze/reference.md#step-3-summary), with `<mixed_split>` in
place of `<trace>`, and `<bench_dir>/summary.txt` printed in full after `analysis.json`.
