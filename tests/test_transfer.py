import asyncio
import sys
import pytest
import torch

from config import EngineConfig, CacheConfig, ModelConfig, TransferConfig
from engine.kv_cache import KVCacheManager
from engine.transfer import CacheTransferEngine
from transport.tcp_transport import TransferServer, TransferClient

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def _make_cfg(port):
    c = EngineConfig()
    c.device = "cpu"
    c.cache = CacheConfig(block_size=4, num_gpu_blocks=64, dtype="float32")
    c.model = ModelConfig(
        num_layers=2, num_heads=4, num_kv_heads=2,
        head_dim=8, hidden_size=32, intermediate_size=64, vocab_size=100,
    )
    c.transfer = TransferConfig(host="127.0.0.1", port=port, pin_memory=False)
    return c


def test_tcp_roundtrip():
    """Send KV over TCP and verify the receiver gets identical data."""
    cfg = _make_cfg(19500)
    cache_mgr = KVCacheManager(cfg.cache, cfg.model, device="cpu")
    seq_id = 1
    seq_len = 7
    cache_mgr.allocate_blocks(seq_id, seq_len)

    original = {}
    for layer in range(cfg.model.num_layers):
        k = torch.randn(seq_len, cfg.model.num_kv_heads, cfg.model.head_dim)
        v = torch.randn(seq_len, cfg.model.num_kv_heads, cfg.model.head_dim)
        cache_mgr.write_kv_contiguous(seq_id, layer, k, v)
        original[layer] = (k.clone(), v.clone())

    received = {}

    async def _run():
        async def handler(sid, layer_kv):
            received[sid] = layer_kv

        server = TransferServer("127.0.0.1", cfg.transfer.port, handler)
        await server.start()

        engine = CacheTransferEngine(cfg.transfer, cfg.model)
        stats = await engine.transfer_kv(
            cache_mgr, seq_id, "127.0.0.1", cfg.transfer.port,
        )
        await server.stop()
        return stats

    stats = asyncio.run(_run())

    assert seq_id in received
    for layer in range(cfg.model.num_layers):
        k_recv, v_recv = received[seq_id][layer]
        k_orig, v_orig = original[layer]
        assert torch.allclose(k_recv, k_orig, atol=1e-5)
        assert torch.allclose(v_recv, v_orig, atol=1e-5)

    assert stats.bytes_sent > 0
    assert stats.elapsed_s >= 0


def test_transfer_stats():
    cfg = _make_cfg(19501)
    cache_mgr = KVCacheManager(cfg.cache, cfg.model, device="cpu")
    seq_id = 5
    seq_len = 12
    cache_mgr.allocate_blocks(seq_id, seq_len)

    for layer in range(cfg.model.num_layers):
        k = torch.zeros(seq_len, cfg.model.num_kv_heads, cfg.model.head_dim)
        v = torch.zeros_like(k)
        cache_mgr.write_kv_contiguous(seq_id, layer, k, v)

    async def _run():
        async def handler(sid, layer_kv):
            pass

        server = TransferServer("127.0.0.1", cfg.transfer.port, handler)
        await server.start()
        engine = CacheTransferEngine(cfg.transfer, cfg.model)
        stats = await engine.transfer_kv(
            cache_mgr, seq_id, "127.0.0.1", cfg.transfer.port,
        )
        await server.stop()
        return stats

    stats = asyncio.run(_run())

    # 2 layers * 2 (K+V) * 12 tokens * 2 heads * 8 dim * 4 bytes (float32)
    expected_bytes = 2 * 2 * 12 * 2 * 8 * 4
    assert stats.bytes_sent == expected_bytes
    assert stats.seq_len == seq_len


def test_estimate_transfer_time():
    cfg = _make_cfg(19502)
    engine = CacheTransferEngine(cfg.transfer, cfg.model)
    t = engine.estimate_transfer_time(1024, bandwidth_gbps=100.0)
    assert t > 0
    t2 = engine.estimate_transfer_time(2048, bandwidth_gbps=100.0)
    assert t2 > t
