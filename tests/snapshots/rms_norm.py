# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""RMS norm op: definition and snapshot specs."""

from __future__ import annotations

import torch
from torch.export import Dim

from torch_export_python._testing import SnapshotSpec

B = Dim("B")
T = Dim("T")


def rms_norm(*, eps: float = 1e-6):
    """Returns a specialized RMS norm kernel."""

    def kernel(x: torch.Tensor, weight: torch.Tensor):
        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + eps)
        return x / rms * weight

    return kernel


fn = rms_norm(eps=1e-6)


def make_args(
    *, B: int = 4, T: int = 64, hidden_dim: int = 256
) -> tuple[torch.Tensor, ...]:
    x = torch.randn(B, T, hidden_dim, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(hidden_dim, device="cuda", dtype=torch.bfloat16)
    return x, weight


DYNAMIC_SHAPES = {"x": (B, T, Dim.STATIC), "weight": (Dim.STATIC,)}


def snapshot_specs():
    yield (
        "rms_norm",
        SnapshotSpec(
            fn=fn,
            dynamic_shapes=DYNAMIC_SHAPES,
            make_args=make_args,
        ),
    )
