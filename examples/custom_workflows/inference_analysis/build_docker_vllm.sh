#!/usr/bin/env bash
###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# v14, v15, ... for every vllm_patches/config_vllm_v0.<minor>.0.patch
supported_versions() {
    local patch
    for patch in "${SCRIPT_DIR}"/vllm_patches/config_vllm_v0.*.0.patch; do
        patch="${patch##*/config_vllm_v0.}"
        echo "v${patch%.0.patch}"
    done | sort -V | paste -sd' '
}

usage() {
    echo "Usage: $0 <vllm-version> <path-to-TraceLens> [--base-image <image>] [docker build args...]"
    echo ""
    echo "  vllm-version    One of: $(supported_versions)"
    echo "                  (shorthand for v0.14.0 ...)"
    echo "  --base-image    Override the default base Docker image for the selected vllm version"
    echo ""
    echo "  Inside the image, tracelens_patch detects the installed vLLM version and applies"
    echo "  the matching vllm_patches/config_vllm_*.patch, then pip installs TraceLens. The"
    echo "  receipt is written to /opt/tracelens/receipt.json, and the build fails if no patch"
    echo "  applies."
    echo ""
    echo "  v14-v25 patches add the profiler_config.capture_torch_profiler and"
    echo "  profiler_config.detailed_trace_annotation options, plus graph-capture tracing"
    echo "  for the V1 model runner."
    echo ""
    echo "  v26+ ship both config options upstream, so those patches instead add the"
    echo "  graph-capture tracing that upstream still lacks: the V2 model runner (decoder"
    echo "  and speculator, plus the encoder from v0.28.0) and the V1 encoder. Traces are"
    echo "  written per subsystem as graph_capture_rank_0[_encoder|_speculator].*."
    echo "  The v31 and later patches also add one detailed sample_* span around"
    echo "  the complete speculative-drafter serving step."
    echo ""
    echo "  Base images default to vllm/vllm-openai-rocm:v0.<minor>.0; v14-v16 and v20 use"
    echo "  rocm/vllm-dev preview images and v33-v35 the -rocm100 tags. Pass --base-image to"
    echo "  override any of them."
    echo ""
    echo "Examples:"
    echo "  $0 v14 /home/user/TraceLens -t tracelens-vllm"
    echo "  $0 v16 . -t tracelens-vllm:v16 --no-cache"
    echo "  $0 v18 . --base-image my-custom/vllm:latest -t tracelens-vllm:custom"
    exit 1
}

if [ -z "$1" ] || [ -z "$2" ]; then
    usage
fi

VLLM_VERSION="$1"
shift

MINOR="${VLLM_VERSION#v}"
if [[ ! "${MINOR}" =~ ^[0-9]+$ ]] || \
        [ ! -f "${SCRIPT_DIR}/vllm_patches/config_vllm_v0.${MINOR}.0.patch" ]; then
    echo "Error: unsupported vllm version '${VLLM_VERSION}'"
    echo "Supported versions: $(supported_versions)"
    exit 1
fi

case "${MINOR}" in
    14) BASE_IMAGE="rocm/vllm-dev:preview_releases_rocm_v0.14.0_20260120" ;;
    15) BASE_IMAGE="rocm/vllm-dev:preview_releases_rocm_v0.15.0_20260130" ;;
    16) BASE_IMAGE="rocm/vllm-dev:preview_rocm70_releases_rocm_v0.16.0_20260223" ;;
    20) BASE_IMAGE="rocm/vllm-dev:preview_v0.20.0_20260429" ;;
    33|34|35) BASE_IMAGE="vllm/vllm-openai-rocm:v0.${MINOR}.0-rocm100" ;;
    *) BASE_IMAGE="vllm/vllm-openai-rocm:v0.${MINOR}.0" ;;
esac

TRACELENS_REPO="$(cd "$1" && pwd)"
shift

REMAINING_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --base-image)
            BASE_IMAGE="$2"
            shift 2
            ;;
        *)
            REMAINING_ARGS+=("$1")
            shift
            ;;
    esac
done

echo "Building TraceLens vLLM docker image"
echo "  Base image : ${BASE_IMAGE}"
echo "  TraceLens  : ${TRACELENS_REPO}"

docker build "${REMAINING_ARGS[@]}" -f - "${TRACELENS_REPO}" <<DOCKERFILE
FROM ${BASE_IMAGE}

COPY . /tmp/TraceLens

RUN cd /tmp/TraceLens && python3 -m tracelens_patch apply --framework vllm --require-patch \\
        --receipt /opt/tracelens/receipt.json && \\
    pip install --upgrade /tmp/TraceLens && \\
    rm -rf /tmp/TraceLens

WORKDIR /workspace
DOCKERFILE
