"""
Disaggregated LLM inference engine demo.

Spins up prefill and decode workers on the same machine (separate cache pools)
and runs a batch of requests through the full pipeline:
    prompt -> prefill -> KV transfer -> decode -> output tokens

Usage:
    python main.py --num-requests 8 --prompt-len 512 --max-tokens 64
    python main.py --model llama-7b-gqa --device cpu  # for testing without GPU
"""
import argparse
import asyncio
import logging
import time
import sys

from config import EngineConfig
from engine.scheduler import DisaggScheduler
from engine.prefill_worker import PrefillWorker
from engine.decode_worker import DecodeWorker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)-20s %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("main")


def make_dummy_prompt(length: int) -> list:
    """Synthetic prompt tokens. Content doesn't matter for benchmarking."""
    return [i % 31000 + 100 for i in range(length)]


async def run_demo(args):
    cfg = EngineConfig.from_model_name(args.model)
    cfg.device = args.device

    # scale down for CPU testing -- full model is way too slow
    if args.device == "cpu":
        cfg.cache.num_gpu_blocks = 256
        cfg.model.num_layers = min(cfg.model.num_layers, 4)
        cfg.model.num_heads = 4
        cfg.model.num_kv_heads = 2
        cfg.model.head_dim = 64
        cfg.model.hidden_size = 256
        cfg.model.intermediate_size = 512

    log.info(f"model config: {cfg.model.num_layers}L, "
             f"{cfg.model.num_heads}H, {cfg.model.num_kv_heads}KVH, "
             f"d={cfg.model.head_dim}")

    # single-node setup: 1 prefill worker, 1 decode worker
    pw = PrefillWorker(worker_id=0, cfg=cfg)
    dw = DecodeWorker(worker_id=0, cfg=cfg, port_offset=0)

    scheduler = DisaggScheduler(cfg)
    scheduler.add_prefill_worker(pw)
    scheduler.add_decode_worker(dw)

    await scheduler.start()

    log.info(f"model params: {pw.model.num_params() / 1e6:.1f}M")

    scheduler_task = asyncio.create_task(scheduler.run())

    # submit requests
    requests = []
    for i in range(args.num_requests):
        prompt = make_dummy_prompt(args.prompt_len)
        req = scheduler.submit(prompt, max_new_tokens=args.max_tokens)
        requests.append(req)

    log.info(f"submitted {len(requests)} requests "
             f"(prompt_len={args.prompt_len}, max_tokens={args.max_tokens})")

    # wait for all to finish
    t0 = time.monotonic()
    timeout = 120.0
    while True:
        all_done = all(r.is_done for r in requests)
        if all_done:
            break
        if time.monotonic() - t0 > timeout:
            log.error("timed out waiting for requests")
            break
        await asyncio.sleep(0.05)

    elapsed = time.monotonic() - t0

    # results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    total_output_tokens = 0
    total_ttft = 0.0
    ttft_count = 0
    total_transfer = 0.0
    transfer_count = 0

    for req in requests:
        summary = req.latency_summary()
        print(f"  req {summary['req_id']:3d}: "
              f"prompt={summary['prompt_len']:4d}  "
              f"output={summary['output_len']:3d}  "
              f"ttft={summary['ttft_ms']}ms  "
              f"transfer={summary['transfer_ms']}ms  "
              f"total={summary['total_ms']}ms")

        total_output_tokens += summary["output_len"]
        if summary["ttft_ms"] is not None:
            total_ttft += summary["ttft_ms"]
            ttft_count += 1
        if summary["transfer_ms"] is not None:
            total_transfer += summary["transfer_ms"]
            transfer_count += 1

    print("-" * 60)
    print(f"  total elapsed:      {elapsed:.2f}s")
    print(f"  total output tokens: {total_output_tokens}")
    if elapsed > 0:
        print(f"  throughput:          {total_output_tokens / elapsed:.1f} tok/s")
    if ttft_count > 0:
        print(f"  avg TTFT:            {total_ttft / ttft_count:.1f} ms")
    if transfer_count > 0:
        print(f"  avg transfer:        {total_transfer / transfer_count:.1f} ms")
    print("=" * 60)

    scheduler_task.cancel()
    await scheduler.stop()


def main():
    parser = argparse.ArgumentParser(description="disaggregated inference demo")
    parser.add_argument("--model", default="llama-7b-gqa", help="model preset name")
    parser.add_argument("--device", default="cpu", help="cuda or cpu")
    parser.add_argument("--num-requests", type=int, default=4)
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    asyncio.run(run_demo(args))


if __name__ == "__main__":
    main()
