# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""XSA forward op: definition and snapshot specs."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.export import Dim

from torch_export_python._testing import SnapshotSpec

B = Dim("B")
T = Dim("T")

DYNAMIC_SHAPES = {
    "output": (B, T, Dim.STATIC, Dim.STATIC),
    "xv": (B, T, Dim.STATIC, Dim.STATIC),
}

N_KV = 12


def xsa_with_stats(output: torch.Tensor, xv: torch.Tensor):
    """Exclusive Self-Attention forward: out = y - (y . v_hat) v_hat."""
    n_local_heads = output.shape[2]
    n_local_kv_heads = xv.shape[2]
    head_dim = output.shape[3]
    n_rep = n_local_heads // n_local_kv_heads
    vn = F.normalize(xv, dim=-1, eps=1e-6).unsqueeze(3)
    B_T = output.shape[:2]
    y_grouped = output.view(*B_T, n_local_kv_heads, n_rep, head_dim)
    proj_scalar = (y_grouped * vn).sum(dim=-1, keepdim=True)
    xsa_cos_sim = proj_scalar.squeeze(-1).abs()
    proj_frac = xsa_cos_sim / y_grouped.norm(dim=-1).clamp(min=1e-6)
    result = (y_grouped - proj_scalar * vn).view_as(output)
    return result, xsa_cos_sim, proj_frac


def make_args(
    *,
    B: int = 2,
    T: int = 128,
    n_kv: int = N_KV,
    head_dim: int = 64,
    n_rep: int = 8,
) -> tuple[torch.Tensor, ...]:
    n_heads = n_kv * n_rep
    output = torch.randn(B, T, n_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    xv = torch.randn(B, T, n_kv, head_dim, device="cuda", dtype=torch.bfloat16)
    return output, xv


def snapshot_specs():
    for head_dim in [64, 128]:
        yield (
            f"xsa_fwd_d{head_dim}",
            SnapshotSpec(
                fn=xsa_with_stats,
                dynamic_shapes=DYNAMIC_SHAPES,
                make_args=lambda hd=head_dim: make_args(head_dim=hd),
            ),
        )
    yield (
        "xsa_fwd_static",
        SnapshotSpec(
            fn=xsa_with_stats,
            make_args=make_args,
        ),
    )
