###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Prepare an inference server for TraceLens profiling.

TraceLens decides, for the installed framework and version, whether a patch
set, a tool or an image fix-up is needed, applies it, and tells the caller
which server arguments, environment variables, profiler-config fields and
profile-request fields give the trace the detail TraceLens needs.

Run from a TraceLens checkout with the interpreter that runs the server::

    python3 <TraceLens>/tracelens_patch prepare --framework sglang \\
        --mode in-place --receipt /opt/tracelens/receipt.json
    python3 <TraceLens>/tracelens_patch launch --framework sglang \\
        --receipt /opt/tracelens/receipt.json -- <server args>

The package uses only the standard library and never imports ``TraceLens``
or the serving framework, so it runs in a serving image without GPUs.
"""

SCHEMA = 1
