###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Profile one bf16 MLP training step for the tracelens-profile-analyze walkthrough."""

import argparse

import torch
from torch import nn

# Constants
WAIT = 1
WARMUP = 1
ACTIVE = 2
HIDDEN = 4096
EXPANSION = 4
BLOCKS = 4
TOKENS = 8192
DTYPE = torch.bfloat16


class Block(nn.Module):
    """LayerNorm, Linear, GELU, Linear and the residual, left unfused."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(HIDDEN)
        self.up = nn.Linear(HIDDEN, EXPANSION * HIDDEN)
        self.act = nn.GELU()
        self.down = nn.Linear(EXPANSION * HIDDEN, HIDDEN)

    def forward(self, x):
        return x + self.down(self.act(self.up(self.norm(x))))


def profile(step_fn, out_path):
    """Run step_fn under the profiler schedule and write the active steps to out_path."""
    with torch.profiler.profile(
        record_shapes=True,
        with_stack=True,
        schedule=torch.profiler.schedule(wait=WAIT, warmup=WARMUP, active=ACTIVE),
        on_trace_ready=lambda prof: prof.export_chrome_trace(out_path),
    ) as prof:
        for _ in range(WAIT + WARMUP + ACTIVE):
            step_fn()
            torch.cuda.synchronize()
            prof.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="trace path ending in .json.gz")
    args = parser.parse_args()
    with torch.device("cuda"):
        model = nn.Sequential(*(Block() for _ in range(BLOCKS))).to(DTYPE)
        x = torch.randn(TOKENS, HIDDEN, dtype=DTYPE)
    opt = torch.optim.AdamW(model.parameters())

    def step():
        opt.zero_grad(set_to_none=True)
        model(x).square().mean().backward()
        opt.step()

    profile(step, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
