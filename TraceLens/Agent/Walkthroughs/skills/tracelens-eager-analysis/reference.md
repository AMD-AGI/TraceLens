<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

See LICENSE for license information.
-->

# TraceLens eager analysis: full procedure

## Placeholders

| Placeholder | Default |
|---|---|
| `<out>` | `<tracelens_dir>/tracelens_runs/eager_<YYYYmmdd_HHMMSS>` |
| `<gpu_index>` | `0`; `<n>` when the prompt says "on GPU <n>"; unused with `<named_container>` |
| `<named_container>` | none; a container the prompt names |

Derived:

| Placeholder | Value | Set in |
|---|---|---|
| `<tracelens_dir>`, `<gfx_arch>` | printed by Step 0.1 | 0 |
| `<image>` | key `pytorch.<gfx_arch>` in `<tracelens_dir>/TraceLens/Agent/Walkthroughs/skills/images.yaml` | 0 |
| `<container>` | `<named_container>`, else `walkthrough_<basename of <out>>` | 0 |
| `<image_path>`, `<user>`, `<uid_gid>`, `<device_gids>` | printed by Step 0.2 | 0 |
| `<prefix>` | `docker exec -i <container> bash -c 'cd <tracelens_dir> && {CMD}'` | 0 |
| `<platform>` | the prompt, else printed by Step 0.5 | 0 |
| `<trace>` | `<out>/toy_mlp.json.gz` | 1 |
| `<analysis_dir>` | `<out>/analysis` | 2 |

`<prefix> <command>` below means `<prefix>` with the command substituted for `{CMD}`, its quotes
escaped for the `bash -c` layer.

A stop's reason is the failing command and the last 40 lines of its output.

## Step 0: Environment

1. **Host.**

   ```bash
   python3 -c "import TraceLens, pathlib; print(pathlib.Path(TraceLens.__file__).parents[1])"
   cat /sys/class/kfd/kfd/topology/nodes/*/properties 2>/dev/null | awk '/^gfx_target_version [1-9]/{v=$2; printf "gfx_arch=gfx%d%x%x\n", int(v/10000), int(v/100)%100, v%100}' | sort -u
   ```

   `<tracelens_dir>` must hold `setup.py`. Then `mkdir -p <out>/cache`.

2. **Image.** Skip this when `<container>` is `<named_container>`. If `<image>` has no value, stop
   with `STEP0_NO_IMAGE` and the keys of `images.yaml`. If `docker image inspect <image>` fails,
   say that the pull is large, then `docker pull <image>`.

   ```bash
   docker image inspect -f '{{range .Config.Env}}{{println .}}{{end}}' <image> | sed -n 's/^PATH=/image_path=/p'
   echo user=$(id -un) uid_gid=$(id -u):$(id -g); stat -c device_gid=%g /dev/kfd /dev/dri/renderD* | sort -u
   ```

3. **Container.** When `<container>` is `<named_container>`, `docker start` it if it is stopped
   and use it as is. Otherwise run:

   ```bash
   docker inspect -f '{{.Config.Image}} {{.State.Running}} user={{.Config.User}} {{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}' <container> 2>/dev/null
   ```

   - No output: start it as below, with one `--group-add <gid>` per `<device_gids>` entry.
   - Image `<image>`, user `<uid_gid>`, devices `/dev/kfd /dev/dri`:
     `docker start` it if it is stopped, else reuse it.
   - Anything else: stop with `STEP0_CONTAINER_MISMATCH` and the inspect output.

   ```bash
   docker run -d --name <container> --device=/dev/kfd --device=/dev/dri -e HIP_VISIBLE_DEVICES=<gpu_index> --user <uid_gid> --group-add <gid> \
     --ipc=host --network=host --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
     -v <tracelens_dir>:<tracelens_dir> -v <out>:<out> -e HOME=/tmp -e PATH=/tmp/.local/bin:<image_path> \
     -e USER=<user> -e PYTHONDONTWRITEBYTECODE=1 --entrypoint tail <image> -f /dev/null
   ```

   Write `<prefix>` to `<out>/cache/cmd_prefix.txt`. Run `<prefix> test -w <out> -a -f setup.py`.
   If it fails, stop with `STEP0_CONTAINER_MOUNT`: the container must see `<tracelens_dir>` and
   `<out>` at the same paths.

4. **TraceLens.** `<prefix> pip install -e '<tracelens_dir>[kernel_source]'`.

5. **Platform.** Skip this when the prompt names the platform.

   ```bash
   <prefix> python3 -c "import torch; from TraceLens.Agent.Analysis.utils.arch_utils import list_platforms; n = torch.cuda.get_device_properties(0).name; print(dict(device=n, platform=next((x for x in list_platforms() if x in n), None)))"
   ```

   If `platform` is `None` and `device` is empty, stop with `STEP0_UNKNOWN_PLATFORM`. Otherwise, if
   `platform` is `None`, say that this GPU is measured once, for a few minutes, run the command
   below with `<name>` set to the last word of `device`, then run the probe again.

   ```bash
   <prefix> python3 -m TraceLens.PerfModel.benchmarking.microbench --output <tracelens_dir>/TraceLens/Agent/Analysis/utils/arch/<name>.json
   ```

   If the benchmark fails, stop with `STEP0_UNKNOWN_PLATFORM`.

**Gate:** every command succeeds, `<gfx_arch>` is one value and `<platform>` is set. Otherwise
stop with `STEP0_ENV_CHECK_FAILED` (or the code a substep names).

## Step 1: Profile

    <prefix> python3 <tracelens_dir>/TraceLens/Agent/Walkthroughs/skills/tracelens-eager-analysis/model.py --out <trace>

**Gate:** it exits 0 and its last line is `<trace>`. Otherwise stop with `STEP1_PROFILE_FAILED`.

## Step 2: Analyze

    <prefix> python3 -m TraceLens.Agent.Analysis.utils.config_utils build --scope standalone --analysis_mode default \
      --output_dir <analysis_dir> --job trace_path=<trace>,platform=<platform>
    <prefix> cp <analysis_dir>/cache/run_config.yaml <out>/cache/analysis_run.yaml

Then launch one sub-agent:

    Read and follow the FULL instructions in:
      <tracelens_dir>/TraceLens/Agent/Analysis/skills/analysis-orchestrator/reference.md

    **Execution Context:**
    - Mode: YAML, from config <out>/cache/analysis_run.yaml, scope standalone
    - Environment: local; container <container>; TraceLens repo <tracelens_dir>
    - Never ask or wait for user input. Where a step would ask, stop.
    - If a sub-agent tool is not available, run the sub-agent steps in order.
    - Step 1 perf report: run it through the prefix with `{CMD}` set to
      `set -o pipefail; <command> 2>&1 | tee <analysis_dir>/perf_report.log | tail -n 40`
    - Output file: <analysis_dir>/result.json, written also on a stop:
      {"outcome": "analyzed | stop", "reason": "<required for stop: the question or the failing command and the tail of its output>"}
      - analyzed: analysis.md is written.

    Execute every step in the skill. Return "DONE" when complete.

When `result.json` has `outcome` `analyzed`, render the structured report:

    <prefix> python3 -c "import sys; from TraceLens.Agent.Analysis.post_processing import render_analysis_json; print(render_analysis_json(sys.argv[1]))" <analysis_dir>/analysis.md

**Gate:** `outcome` is `analyzed` and the render exits 0. Otherwise relaunch the sub-agent once.
If it fails again, stop with `STEP2_ANALYSIS_FAILED` and the `reason` or the render error.

## Step 3: Summary

Reply in this order:

1. If `report_info.trace_quality` in `analysis.json` is `poor`, one line with its `mode` and
   `warnings`.
2. The Executive Summary metrics table from `<analysis_dir>/analysis.md`, verbatim, without the
   image.
3. **Findings:** one bullet per P-item heading in `analysis.md`, verbatim.
4. The kernel source. Take the distinct names in
   `compute_optimizations[].members[].kernel_name` of `analysis.json`, in order, and run
   `<prefix> TraceLens_resolve_kernel_source --kernel <name>` on each until a result has
   `patchable` true and a `source_file`. Show `<kernel name> → <source_file>:<line>`. Skip Triton
   kernels and cite no P id. If none resolves, show only a link to
   `<tracelens_dir>/docs/how-to/map-kernel-source.md`.
5. **Files**, as absolute paths:
   - `<analysis_dir>/analysis.md`, `<analysis_dir>/analysis.json`, the `.xlsx` in `<analysis_dir>`
     and `<analysis_dir>/perf_report_csvs/`
   - `<trace>`
   - `<out>/cache/analysis_run.yaml`
   - when Step 0 measured the GPU, `<tracelens_dir>/TraceLens/Agent/Analysis/utils/arch/<platform>.json`
   - when `<container>` is `<named_container>`, that TraceLens was installed editable in it.
6. **Next:** the prompt to rerun the Agent, "Follow the analysis orchestrator installed with
   TraceLens and run it from config <out>/cache/analysis_run.yaml", then `docker rm -f <container>`
   for a container this skill started.

After a stop: the DIAG line and its reason, then item 6. Leave out the rerun prompt when
`analysis_run.yaml` does not exist.
