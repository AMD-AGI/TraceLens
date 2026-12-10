#!/usr/bin/env bash
###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

set -e

usage() {
    cat <<EOF
Usage: $0 <tracelens_path> [options] [docker build args...]

Build a TraceLens + SGLang inference-analysis image on AMD ROCm base images.

Positional:
  tracelens_path   Path to the TraceLens repository

Options:
  --sglang-version <ver>   SGLang release whose image to start from (default: 0.5.9).
                           Accepts 0.5.11, v0.5.11 or the older v0511 form.
  --gpu-type <type>        mi300 | mi350 | mi355 (default: mi350)
  --base-image <image>     Start from this image instead
  -h, --help               Show this help

Legacy positional (still supported):
  $0 <tracelens_path> [mi300|mi350|mi355] [docker build args...]

Base images:
  0.5.9           lmsysorg/sglang:v0.5.9-rocm700-mi30x | -mi35x
  0.5.11 onward   lmsysorg/sglang:v<version>-rocm720-mi30x | -mi35x

Inside the image, tracelens_patch detects the installed SGLang version and
applies the matching set from sglang_roofline_patches/ (and sglang_gc_patch/
where one exists), then pip installs TraceLens. The receipt is written to
/opt/tracelens/receipt.json. The build fails if no patch set applies, unless
the version needs none: SGLang 0.5.19 and later carry the profiling work
upstream and only get the optional graph-capture naming patch.

Note:
  Patch folders whose name ends in _sgldev (e.g. sglang_0_5_18_sgldev) target
  the rocm/sgl-dev images that track main. They are tried automatically when
  the release set does not apply, so pass --base-image rocm/sgl-dev:<tag> and
  no other option is needed.

Note:
  On SGLang 0.5.13 and 0.5.14 the kernel-shape wrapping is incompatible with the
  EAGLE/MTP speculative *overlap* decode, so the speculative patches disable
  capture profiling on the speculative graph runners (and, on 0.5.14, the
  target-verify graph) to keep MTP fault-free. Non-MTP shape profiling is
  unaffected. Full MTP shape profiling (capture + execution) works on 0.5.15+.

Examples:
  $0 /path/to/TraceLens --sglang-version 0.5.11 --gpu-type mi300 -t tracelens-sglang:0.5.11-mi300
  $0 /path/to/TraceLens --sglang-version 0.5.16 --gpu-type mi355 -t tracelens-sglang:0.5.16-mi355
  $0 /path/to/TraceLens mi350 -t tracelens-sglang:0.5.9-mi350
EOF
    exit 1
}

SGLANG_VERSION="0.5.9"
GPU_TYPE="mi350"
CUSTOM_BASE_IMAGE=""
TRACELENS_PATH=""
DOCKER_ARGS=()

if [ -z "$1" ]; then
    usage
fi

# Legacy: second positional arg may be gpu type before flags/docker args.
if [[ $# -ge 2 && "$2" != --* ]]; then
    case "$2" in
        mi300|mi350|mi355)
            GPU_TYPE="$2"
            set -- "$1" "${@:3}"
            ;;
    esac
fi

while [[ $# -gt 0 ]]; do
    case "$1" in
        --sglang-version)
            SGLANG_VERSION="$2"
            shift 2
            ;;
        --gpu-type|--gpu)
            GPU_TYPE="$2"
            shift 2
            ;;
        --base-image)
            CUSTOM_BASE_IMAGE="$2"
            shift 2
            ;;
        -h|--help)
            usage
            ;;
        --)
            shift
            DOCKER_ARGS+=("$@")
            break
            ;;
        *)
            if [ -z "${TRACELENS_PATH}" ]; then
                TRACELENS_PATH="$(realpath "$1")"
            else
                DOCKER_ARGS+=("$1")
            fi
            shift
            ;;
    esac
done

if [ -z "${TRACELENS_PATH}" ]; then
    echo "Error: tracelens_path is required."
    usage
fi

if [ ! -d "${TRACELENS_PATH}" ]; then
    echo "Error: TraceLens path does not exist: ${TRACELENS_PATH}"
    exit 1
fi

# 0.5.11, v0.5.11, 5.11, v0511 and 0511 all mean 0.5.11.
normalize_version() {
    local version="${1#v}"
    if [[ "${version}" =~ ^0([0-9])([0-9]+)$ ]]; then
        version="0.${BASH_REMATCH[1]}.${BASH_REMATCH[2]}"
    elif [[ "${version}" =~ ^[0-9]+\.[0-9]+$ ]]; then
        version="0.${version}"
    fi
    if [[ "${version}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        echo "${version}"
    fi
}

case "${GPU_TYPE}" in
    mi300) ARCH="mi30x" ;;
    mi350|mi355) ARCH="mi35x" ;;
    *)
        echo "Error: invalid --gpu-type '${GPU_TYPE}'. Must be mi300, mi350, or mi355."
        exit 1
        ;;
esac

if [ -n "${CUSTOM_BASE_IMAGE}" ]; then
    BASE_IMAGE="${CUSTOM_BASE_IMAGE}"
else
    VERSION="$(normalize_version "${SGLANG_VERSION}")"
    if [ -z "${VERSION}" ]; then
        echo "Error: cannot read --sglang-version '${SGLANG_VERSION}'; use e.g. 0.5.16."
        exit 1
    fi
    ROCM="rocm720"
    if [ "${VERSION}" = "0.5.9" ]; then
        ROCM="rocm700"
    fi
    BASE_IMAGE="lmsysorg/sglang:v${VERSION}-${ROCM}-${ARCH}"
fi

echo "Building SGLang docker image"
echo "  Base image : ${BASE_IMAGE}"
echo "  TraceLens  : ${TRACELENS_PATH}"

docker build "${DOCKER_ARGS[@]}" -f - "${TRACELENS_PATH}" <<DOCKERFILE
FROM ${BASE_IMAGE}

COPY . /tmp/TraceLens

RUN cd /tmp/TraceLens && python3 -m tracelens_patch apply --framework sglang --require-patch \\
        --receipt /opt/tracelens/receipt.json && \\
    pip install --upgrade /tmp/TraceLens && \\
    rm -rf /tmp/TraceLens

WORKDIR /workspace
DOCKERFILE
