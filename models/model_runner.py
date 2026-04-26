import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List

from config import ModelConfig
from engine.kv_cache import KVCacheManager
from models.attention import prefill_attention, paged_attention, rope_embed


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x * norm).to(x.dtype) * self.weight


class FeedForward(nn.Module):
    def __init__(self, dim: int, intermediate: int):
        super().__init__()
        self.gate = nn.Linear(dim, intermediate, bias=False)
        self.up = nn.Linear(dim, intermediate, bias=False)
        self.down = nn.Linear(intermediate, dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.rope_theta = cfg.rope_theta

        self.attn_norm = RMSNorm(cfg.hidden_size)
        self.ffn_norm = RMSNorm(cfg.hidden_size)

        self.wq = nn.Linear(cfg.hidden_size, cfg.num_heads * cfg.head_dim, bias=False)
        self.wk = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.wv = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.wo = nn.Linear(cfg.num_heads * cfg.head_dim, cfg.hidden_size, bias=False)

        self.ffn = FeedForward(cfg.hidden_size, cfg.intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        cache_mgr: Optional[KVCacheManager] = None,
        seq_id: Optional[int] = None,
        is_prefill: bool = True,
    ) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        residual = x
        x = self.attn_norm(x)

        q = self.wq(x).view(batch, seq_len, self.num_heads, self.head_dim)
        k = self.wk(x).view(batch, seq_len, self.num_kv_heads, self.head_dim)
        v = self.wv(x).view(batch, seq_len, self.num_kv_heads, self.head_dim)

        # apply RoPE -- positions: [seq_len] -> [batch, seq_len, 1] for head broadcast
        pos = positions.unsqueeze(0).expand(batch, -1).unsqueeze(-1)
        q = rope_embed(q, pos, self.rope_theta)
        k = rope_embed(k, pos, self.rope_theta)

        if cache_mgr is not None and seq_id is not None:
            gqa_groups = self.num_heads // self.num_kv_heads

            if is_prefill:
                cache_mgr.write_kv_contiguous(
                    seq_id, self.layer_idx,
                    k.squeeze(0), v.squeeze(0),
                )
                q_t = q.permute(0, 2, 1, 3)  # [B, num_heads, S, D]
                k_t = k.permute(0, 2, 1, 3)  # [B, num_kv_heads, S, D]
                v_t = v.permute(0, 2, 1, 3)
                if gqa_groups > 1:
                    k_t = k_t.repeat_interleave(gqa_groups, dim=1)
                    v_t = v_t.repeat_interleave(gqa_groups, dim=1)
                attn_out = prefill_attention(q_t, k_t, v_t, causal=True)
            else:
                # single-token decode -- write new KV slot then do paged attention
                cache_mgr.write_kv(
                    seq_id, self.layer_idx,
                    positions.expand(batch, -1).reshape(-1),
                    k.reshape(-1, self.num_kv_heads, self.head_dim),
                    v.reshape(-1, self.num_kv_heads, self.head_dim),
                )
                alloc = cache_mgr.allocators[self.layer_idx]
                block_table = cache_mgr.get_block_table_tensor(seq_id, self.layer_idx)
                context_len = cache_mgr.seq_len(seq_id)

                q_t = q.permute(0, 2, 1, 3)
                attn_out = paged_attention(
                    q_t, alloc.k_pool, alloc.v_pool,
                    block_table.unsqueeze(0),
                    context_len, cache_mgr.block_size,
                    self.num_kv_heads,
                )
        else:
            gqa_groups = self.num_heads // self.num_kv_heads
            q_t = q.permute(0, 2, 1, 3)
            k_t = k.permute(0, 2, 1, 3)
            v_t = v.permute(0, 2, 1, 3)
            if gqa_groups > 1:
                k_t = k_t.repeat_interleave(gqa_groups, dim=1)
                v_t = v_t.repeat_interleave(gqa_groups, dim=1)
            attn_out = prefill_attention(q_t, k_t, v_t, causal=True)

        attn_out = attn_out.permute(0, 2, 1, 3).contiguous().view(batch, seq_len, -1)
        x = residual + self.wo(attn_out)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class MiniTransformer(nn.Module):
    """Small transformer for testing the disaggregated inference pipeline.

    Follows LLaMA architecture: RMSNorm, SwiGLU FFN, RoPE, GQA.
    Not meant to produce coherent text -- just exercises the KV cache path.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(
            [TransformerBlock(cfg, i) for i in range(cfg.num_layers)]
        )
        self.norm = RMSNorm(cfg.hidden_size)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        cache_mgr: Optional[KVCacheManager] = None,
        seq_id: Optional[int] = None,
        is_prefill: bool = True,
    ) -> torch.Tensor:
        x = self.embed(token_ids)
        for layer in self.layers:
            x = layer(x, positions, cache_mgr, seq_id, is_prefill)
        x = self.norm(x)
        logits = self.lm_head(x)
        return logits


class ModelRunner:
    """Wraps a MiniTransformer and provides prefill/decode entry points."""

    def __init__(self, cfg: ModelConfig, device: str = "cuda"):
        self.cfg = cfg
        self.device = torch.device(device)
        self.model = MiniTransformer(cfg).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def prefill(
        self,
        token_ids: List[int],
        cache_mgr: KVCacheManager,
        seq_id: int,
    ) -> torch.Tensor:
        """Run prefill: process full prompt, populate KV cache, return logits."""
        tokens = torch.tensor([token_ids], device=self.device, dtype=torch.long)
        positions = torch.arange(len(token_ids), device=self.device)
        logits = self.model(tokens, positions, cache_mgr, seq_id, is_prefill=True)
        return logits[:, -1, :]  # logits for next token

    @torch.inference_mode()
    def decode_step(
        self,
        token_id: int,
        position: int,
        cache_mgr: KVCacheManager,
        seq_id: int,
    ) -> torch.Tensor:
        """Run one decode step: process single token using cached KV."""
        tokens = torch.tensor([[token_id]], device=self.device, dtype=torch.long)
        positions = torch.tensor([position], device=self.device)
        logits = self.model(tokens, positions, cache_mgr, seq_id, is_prefill=False)
        return logits[:, -1, :]

    def sample(self, logits: torch.Tensor, temperature: float = 1.0, top_k: int = -1) -> int:
        if temperature <= 0:
            return logits.argmax(dim=-1).item()

        logits = logits / temperature
        if top_k > 0:
            top_vals, top_idx = logits.topk(top_k, dim=-1)
            logits = torch.full_like(logits, float("-inf"))
            logits.scatter_(-1, top_idx, top_vals)

        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).item()

    def num_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())
