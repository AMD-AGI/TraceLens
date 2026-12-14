#!/usr/bin/env bash
###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

set -e

usage() {
    echo "Usage: $0 <atom-version> <path-to-TraceLens> [--base-image <image>] [--atom-dir <dir>] [docker build args...]"
    echo ""
    echo "  atom-version    One of: v13, v14, v15, v16 (v16rc also accepted)"
    echo "                  (shorthand for ATOM 0.1.3, 0.1.4, 0.1.5, 0.1.6)"
    echo "  --base-image    Override the default base Docker image for the selected atom version"
    echo "  --atom-dir      Directory containing the atom package"
    echo "                  (default: wherever 'import atom' finds it)"
    echo ""
    echo "  Inside the image, tracelens_patch detects the installed ATOM version and applies"
    echo "  the matching atom_roofline_patches/atom_0_1_*/ set, which adds the"
    echo "  ATOM_ENABLE_DETAILED_ANNOTATION environment variable, the detailed prefill/decode"
    echo "  annotations, and the graph-capture profiler. The receipt is written to"
    echo "  /opt/tracelens/receipt.json, and the build fails if no patch set applies. TraceLens"
    echo "  itself is not installed: the image is used to collect traces."
    echo ""
    echo "  ATOM merged these upstream on 2026-07-21 (ROCm/ATOM#477), so nightly builds from"
    echo "  2026-07-22 onward need no image from this script - run a stock"
    echo "  rocm/atom-dev:nightly_* image and analyse the traces on the host."
    echo ""
    echo "Examples:"
    echo "  $0 v15 /home/user/TraceLens -t tracelens-atom"
    echo "  $0 v16 . -t tracelens-atom:v16 --no-cache"
    echo "  $0 v13 . --base-image my-custom/atom:latest -t tracelens-atom:custom"
    exit 1
}

if [ -z "$1" ] || [ -z "$2" ]; then
    usage
fi

ATOM_VERSION="$1"
shift

case "${ATOM_VERSION}" in
    v13) BASE_IMAGE="rocm/atom-dev:nightly_202605301523" ;;
    v14) BASE_IMAGE="rocm/atom-dev:atom0.1.4-aiter0.1.15" ;;
    v15) BASE_IMAGE="rocm/atom-dev:atom0.1.5-aiter0.1.16" ;;
    v16|v16rc)
        # No image is published for release/v0.1.6, so this uses the closest
        # nightly built from main after that branch point.
        BASE_IMAGE="rocm/atom-dev:nightly_202607091539"
        ;;
    *)
        echo "Error: unsupported atom version '${ATOM_VERSION}'"
        echo "Supported versions: v13, v14, v15, v16"
        echo ""
        echo "ATOM merged the detailed annotations and the graph-capture profiler upstream on"
        echo "2026-07-21 (ROCm/ATOM#477), after release/v0.1.6 was branched. Nightly builds from"
        echo "2026-07-22 onward therefore need no patched image: run a stock"
        echo "rocm/atom-dev:nightly_* image instead."
        exit 1
        ;;
esac

TRACELENS_REPO="$(cd "$1" && pwd)"
shift

ATOM_DIR=""
REMAINING_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --base-image)
            BASE_IMAGE="$2"
            shift 2
            ;;
        --atom-dir)
            ATOM_DIR="$2"
            shift 2
            ;;
        *)
            REMAINING_ARGS+=("$1")
            shift
            ;;
    esac
done

PYTHONPATH_PREFIX=""
if [ -n "${ATOM_DIR}" ]; then
    PYTHONPATH_PREFIX="PYTHONPATH=${ATOM_DIR}\${PYTHONPATH:+:\${PYTHONPATH}} "
fi

echo "Building TraceLens Atom docker image"
echo "  Base image : ${BASE_IMAGE}"
echo "  TraceLens  : ${TRACELENS_REPO}"

docker build "${REMAINING_ARGS[@]}" -f - "${TRACELENS_REPO}" <<DOCKERFILE
FROM ${BASE_IMAGE}

COPY . /tmp/TraceLens

RUN cd /tmp/TraceLens && ${PYTHONPATH_PREFIX}python3 -m tracelens_patch apply --framework atom \\
        --require-patch --receipt /opt/tracelens/receipt.json && \\
    rm -rf /tmp/TraceLens

WORKDIR /workspace
DOCKERFILE
