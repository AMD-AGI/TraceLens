###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""SGLang collective harnesses for ``validate_perf_model``.

``sglang::outplace_all_reduce`` only runs on a real tensor-parallel group: the
aiter custom all-reduce needs peer-mapped buffers from every rank, and its
decode kernel spins until the other ranks write. So these harnesses run one
process per GPU under ``torchrun`` (the validator passes ``--world_size``),
build the TP group the way the SGLang server does, and time the call on every
rank. The validator reads the rocprofv3 output of the fastest rank.
"""

from ._dtypes import resolve_dtype as _resolve_dtype

# The TP group is built from the parallel widths alone; the model is never
# loaded, so this path only has to be a valid name for ``ServerArgs``.
_PLACEHOLDER_MODEL_PATH = "Qwen/Qwen4-35B-A3B"

_tp_group = None


def _init_tp_group(world_size):
    """Build the TP group of ``world_size`` ranks, once per process."""
    global _tp_group
    if _tp_group is not None:
        return _tp_group

    import os

    import torch
    from sglang.srt import runtime_context as rc
    from sglang.srt.distributed.parallel_state import (
        get_tp_group,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from sglang.srt.server_args import ServerArgs

    rank = int(os.environ["RANK"])
    env_world = int(os.environ["WORLD_SIZE"])
    if env_world != world_size:
        raise RuntimeError(
            f"torchrun started {env_world} ranks but --world_size is {world_size}"
        )
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    rc.publish(
        ServerArgs(model_path=_PLACEHOLDER_MODEL_PATH, tp_size=world_size),
        role="scheduler",
    )
    init_distributed_environment(
        world_size=world_size, rank=rank, local_rank=local_rank, backend="nccl"
    )
    initialize_model_parallel()
    _tp_group = get_tp_group()
    return _tp_group


def test_sglang_outplace_all_reduce(
    M,
    N,
    world_size=8,
    in_dtype="bf16",
    num_warmup=3,
    **_,
):
    """``sglang::outplace_all_reduce`` on an ``(M, N)`` tensor over a TP group.

    Calls ``GroupCoordinator.all_reduce`` on the TP group, the path the server
    takes for ``sglang::outplace_all_reduce``. The returned callable is what
    ``_runner.measure`` times.

    Parameters
    ----------
    M, N : int
        Input tensor shape (tokens x hidden).
    world_size : int
        Tensor-parallel width; one rank per GPU. Must be at least 2.
    in_dtype : {"bf16"}
        Activation dtype.
    """
    import torch

    if world_size < 2:
        raise ValueError(
            "sglang_outplace_all_reduce needs --world_size >= 2 (a TP group)"
        )
    group = _init_tp_group(world_size)
    x = torch.randn(M, N, dtype=_resolve_dtype(in_dtype), device="cuda")

    print(
        f"test: sglang_outplace_all_reduce M={M} N={N} world_size={world_size} "
        f"dtype={in_dtype}",
        flush=True,
    )

    def call():
        group.all_reduce(x)

    return call
