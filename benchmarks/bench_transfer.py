"""
Benchmark KV cache transfer throughput.

Measures time to serialize and send KV cache of various sizes over TCP.
Run with: python -m benchmarks.bench_transfer
"""
import asyncio
import time
import sys
import torch

from config import EngineConfig, CacheConfig, ModelConfig, TransferConfig
from engine.kv_cache import KVCacheManager
from engine.transfer import CacheTransferEngine
from transport.tcp_transport import TransferServer


async def bench_one(seq_len: int, cfg: EngineConfig, results: list):
    """Transfer KV cache for a single sequence and record stats."""
    cache_mgr = KVCacheManager(cfg.cache, cfg.model, device=cfg.device)
    transfer_engine = CacheTransferEngine(cfg.transfer, cfg.model)

    seq_id = 42
    ok = cache_mgr.allocate_blocks(seq_id, seq_len)
    assert ok, f"failed to allocate {seq_len} tokens"

    # fill with random data to simulate real cache contents
    for layer_idx in range(cfg.model.num_layers):
        k = torch.randn(seq_len, cfg.model.num_kv_heads, cfg.model.head_dim,
                         device=cfg.device, dtype=torch.float16)
        v = torch.randn_like(k)
        cache_mgr.write_kv_contiguous(seq_id, layer_idx, k, v)

    received = {}

    async def handler(sid, layer_kv):
        received[sid] = layer_kv

    server = TransferServer("127.0.0.1", cfg.transfer.port, handler)
    await server.start()

    t0 = time.monotonic()
    stats = await transfer_engine.transfer_kv(
        cache_mgr, seq_id, "127.0.0.1", cfg.transfer.port,
    )
    elapsed = time.monotonic() - t0

    await server.stop()
    cache_mgr.free_seq(seq_id)

    results.append({
        "seq_len": seq_len,
        "bytes": stats.bytes_sent,
        "time_ms": elapsed * 1000,
        "throughput_gbps": stats.throughput_gbps,
    })


async def run_benchmarks():
    cfg = EngineConfig.from_model_name("llama-7b-gqa")
    cfg.device = "cpu"
    cfg.cache.num_gpu_blocks = 4096
    cfg.model.num_layers = 4  # keep it fast for the bench

    seq_lens = [64, 128, 256, 512, 1024, 2048]
    results = []

    for sl in seq_lens:
        cfg.transfer.port += 1  # use different port each run to avoid bind issues
        await bench_one(sl, cfg, results)

    print(f"\nKV Cache Transfer Benchmark (layers={cfg.model.num_layers}, "
          f"kv_heads={cfg.model.num_kv_heads}, head_dim={cfg.model.head_dim})")
    print("-" * 65)
    print(f"{'seq_len':>8}  {'size_MB':>8}  {'time_ms':>9}  {'gbps':>8}")
    print("-" * 65)

    for r in results:
        size_mb = r["bytes"] / 1e6
        print(f"{r['seq_len']:>8}  {size_mb:>8.2f}  {r['time_ms']:>9.2f}  "
              f"{r['throughput_gbps']:>8.3f}")


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(run_benchmarks())
