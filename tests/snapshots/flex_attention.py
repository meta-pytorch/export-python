# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Flex attention op: definition and snapshot specs."""

from __future__ import annotations

import torch
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention

from torch_export_python._testing import SnapshotSpec

Q_LEN = 128
KV_LEN = 128
HEAD_DIM = 64
BLOCK_SIZE = 128


def causal_mask(b, h, q_idx, kv_idx):
    return q_idx >= kv_idx


def flex_attention_causal(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_num_blocks: torch.Tensor,
    kv_indices: torch.Tensor,
    full_kv_num_blocks: torch.Tensor,
    full_kv_indices: torch.Tensor,
):
    block_mask = BlockMask.from_kv_blocks(
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        BLOCK_SIZE=(BLOCK_SIZE, BLOCK_SIZE),
        mask_mod=causal_mask,
        seq_lengths=(Q_LEN, KV_LEN),
        compute_q_blocks=False,
    )
    return flex_attention(q, k, v, block_mask=block_mask)


def make_args() -> tuple[torch.Tensor, ...]:
    q = torch.randn(1, 1, Q_LEN, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    block_mask = create_block_mask(
        causal_mask,
        B=None,
        H=None,
        Q_LEN=Q_LEN,
        KV_LEN=KV_LEN,
        device="cuda",
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return (
        q,
        k,
        v,
        block_mask.kv_num_blocks,
        block_mask.kv_indices,
        block_mask.full_kv_num_blocks,
        block_mask.full_kv_indices,
    )


def snapshot_specs():
    yield (
        "flex_attention",
        SnapshotSpec(
            fn=flex_attention_causal,
            make_args=make_args,
        ),
    )
