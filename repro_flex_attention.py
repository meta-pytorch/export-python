import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from torch_export_python import torch_export_python


def causal_mask(b, h, q_idx, kv_idx):
    return q_idx >= kv_idx


block_mask = create_block_mask(causal_mask, B=None, H=None, Q_LEN=128, KV_LEN=128, device="cuda")


def f(q, k, v):
    return flex_attention(q, k, v, block_mask=block_mask)


q = torch.randn(1, 1, 128, 64, device="cuda", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn_like(q)

with torch.inference_mode():
    torch_export_python(f, (q, k, v))
