"""
End-to-end latency benchmark for disaggregated inference.

Measures TTFT, transfer overhead, and decode throughput across
different prompt lengths and batch sizes.

Run with: python -m benchmarks.bench_e2e
"""
import asyncio
import time
import sys

from config import EngineConfig
from engine.scheduler import DisaggScheduler
from engine.prefill_worker import PrefillWorker
from engine.decode_worker import DecodeWorker


def make_prompt(length: int) -> list:
    return [i % 31000 + 100 for i in range(length)]


async def bench_batch(
    cfg: EngineConfig,
    prompt_len: int,
    max_tokens: int,
    batch_size: int,
) -> dict:
    pw = PrefillWorker(0, cfg)
    dw = DecodeWorker(0, cfg, port_offset=0)

    sched = DisaggScheduler(cfg)
    sched.add_prefill_worker(pw)
    sched.add_decode_worker(dw)
    await sched.start()

    sched_task = asyncio.create_task(sched.run())

    reqs = []
    for _ in range(batch_size):
        req = sched.submit(make_prompt(prompt_len), max_new_tokens=max_tokens)
        reqs.append(req)

    t0 = time.monotonic()
    while not all(r.is_done for r in reqs):
        if time.monotonic() - t0 > 60:
            break
        await asyncio.sleep(0.02)
    wall = time.monotonic() - t0

    sched_task.cancel()
    await sched.stop()

    ttfts = [r.ttft * 1000 for r in reqs if r.ttft]
    transfers = [r.transfer_latency * 1000 for r in reqs if r.transfer_latency]
    total_tokens = sum(r.num_generated for r in reqs)
    finished = sum(1 for r in reqs if r.state.value == "finished")

    return {
        "prompt_len": prompt_len,
        "batch_size": batch_size,
        "finished": finished,
        "total_tokens": total_tokens,
        "wall_s": wall,
        "tok_per_s": total_tokens / wall if wall > 0 else 0,
        "avg_ttft_ms": sum(ttfts) / len(ttfts) if ttfts else 0,
        "p99_ttft_ms": sorted(ttfts)[int(len(ttfts) * 0.99)] if ttfts else 0,
        "avg_transfer_ms": sum(transfers) / len(transfers) if transfers else 0,
    }


async def main():
    cfg = EngineConfig.from_model_name("llama-7b-gqa")
    cfg.device = "cpu"
    cfg.cache.num_gpu_blocks = 2048
    cfg.model.num_layers = 4

    configs = [
        (64, 16, 1),
        (128, 16, 1),
        (256, 16, 1),
        (128, 16, 4),
        (256, 32, 4),
    ]

    print(f"E2E Disaggregated Inference Benchmark")
    print(f"model: {cfg.model.num_layers}L, {cfg.model.num_kv_heads}KVH")
    print("=" * 80)
    header = (f"{'prompt':>7} {'max_tok':>8} {'batch':>6} {'done':>5} "
              f"{'tok/s':>8} {'ttft_ms':>8} {'xfer_ms':>8} {'wall_s':>7}")
    print(header)
    print("-" * 80)

    base_port = cfg.transfer.port
    for i, (pl, mt, bs) in enumerate(configs):
        cfg.transfer.port = base_port + i * 10
        r = await bench_batch(cfg, pl, mt, bs)
        print(f"{r['prompt_len']:>7} {mt:>8} {r['batch_size']:>6} "
              f"{r['finished']:>5} {r['tok_per_s']:>8.1f} "
              f"{r['avg_ttft_ms']:>8.1f} {r['avg_transfer_ms']:>8.1f} "
              f"{r['wall_s']:>7.2f}")


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
