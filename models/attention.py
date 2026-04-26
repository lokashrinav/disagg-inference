import math
import torch
import torch.nn.functional as F
from typing import Optional


def prefill_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
) -> torch.Tensor:
    """Standard scaled dot-product attention for the prefill phase.

    q, k, v: [batch, num_heads, seq_len, head_dim]

    During prefill we have the full prompt so we can use dense attention.
    Falls through to torch SDPA which picks flash/mem-efficient automatically.
    """
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


def paged_attention(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    context_len: int,
    block_size: int,
    num_kv_heads: int,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Attention against a paged KV cache, for the decode phase.

    q:           [batch, num_heads, 1, head_dim] -- single query token
    k_pool:      [num_blocks, block_size, num_kv_heads, head_dim]
    v_pool:      [num_blocks, block_size, num_kv_heads, head_dim]
    block_table: [batch, max_blocks] -- maps logical block idx -> physical
    context_len: number of valid KV tokens per sequence
    block_size:  tokens per block

    This is a reference implementation. In production you'd want a fused
    Triton/CUDA kernel (see benchmarks/ for a Triton version).
    """
    batch, num_heads, _, head_dim = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    num_gqa_groups = num_heads // num_kv_heads

    # reconstruct contiguous K, V from paged blocks
    num_blocks_per_seq = (context_len + block_size - 1) // block_size
    k_list = []
    v_list = []

    for b in range(batch):
        k_parts = []
        v_parts = []
        remaining = context_len
        for bi in range(num_blocks_per_seq):
            phys_id = block_table[b, bi].item()
            n = min(remaining, block_size)
            k_parts.append(k_pool[phys_id, :n])  # [n, num_kv_heads, head_dim]
            v_parts.append(v_pool[phys_id, :n])
            remaining -= n
        k_list.append(torch.cat(k_parts, dim=0))
        v_list.append(torch.cat(v_parts, dim=0))

    k_seqs = torch.stack(k_list)  # [batch, context_len, num_kv_heads, head_dim]
    v_seqs = torch.stack(v_list)

    # reshape for GQA: repeat kv heads to match query heads
    # k_seqs: [batch, context_len, num_kv_heads, head_dim]
    #       -> [batch, num_heads, context_len, head_dim]
    k_seqs = k_seqs.permute(0, 2, 1, 3)  # [batch, num_kv_heads, ctx, hd]
    v_seqs = v_seqs.permute(0, 2, 1, 3)

    if num_gqa_groups > 1:
        k_seqs = k_seqs.repeat_interleave(num_gqa_groups, dim=1)
        v_seqs = v_seqs.repeat_interleave(num_gqa_groups, dim=1)

    # match dtypes -- cache might be fp16 while q is fp32
    k_seqs = k_seqs.to(q.dtype)
    v_seqs = v_seqs.to(q.dtype)

    attn_weights = torch.matmul(q, k_seqs.transpose(-2, -1)) * scale
    attn_weights = F.softmax(attn_weights, dim=-1)
    out = torch.matmul(attn_weights, v_seqs)

    return out  # [batch, num_heads, 1, head_dim]


def rope_embed(x: torch.Tensor, positions: torch.Tensor, theta: float = 10000.0):
    """Rotary position embedding (RoPE).

    x: [batch, seq_len, num_heads, head_dim] or [batch, seq_len, head_dim]
    positions: [batch, seq_len] -- broadcastable with x's leading dims.
               For multi-head x, pass shape [batch, seq_len, 1] so angles
               broadcast across the heads dimension.
    """
    head_dim = x.shape[-1]
    assert head_dim % 2 == 0

    dim_pairs = head_dim // 2
    freq_seq = torch.arange(dim_pairs, device=x.device, dtype=torch.float32)
    freqs = 1.0 / (theta ** (freq_seq / dim_pairs))

    # angles needs shape that broadcasts with x[..., :dim_pairs]
    # positions.unsqueeze(-1) * freqs gives [..., dim_pairs]
    angles = positions.float().unsqueeze(-1) * freqs

    cos = angles.cos()
    sin = angles.sin()

    x1 = x[..., :dim_pairs]
    x2 = x[..., dim_pairs:]

    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos

    return torch.cat([out1, out2], dim=-1).to(x.dtype)
