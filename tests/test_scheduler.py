import asyncio
import sys
import pytest

from config import EngineConfig, CacheConfig, ModelConfig, TransferConfig, SchedulerConfig
from engine.request import InferenceRequest, RequestState
from engine.scheduler import DisaggScheduler
from engine.prefill_worker import PrefillWorker
from engine.decode_worker import DecodeWorker

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def _make_cfg(port):
    cfg = EngineConfig()
    cfg.device = "cpu"
    cfg.cache = CacheConfig(block_size=4, num_gpu_blocks=128, dtype="float32")
    cfg.model = ModelConfig(
        num_layers=2, num_heads=4, num_kv_heads=2,
        head_dim=8, hidden_size=32, intermediate_size=64, vocab_size=100,
    )
    cfg.transfer = TransferConfig(host="127.0.0.1", port=port, pin_memory=False)
    cfg.scheduler = SchedulerConfig(
        max_batch_size=16, max_prefill_batch=4, max_decode_batch=12,
    )
    return cfg


class TestRequestState:
    def test_lifecycle(self):
        req = InferenceRequest(req_id=0, prompt_tokens=[1, 2, 3])
        assert req.state == RequestState.QUEUED
        assert req.prompt_len == 3
        assert not req.is_done

        req.mark_prefill_start()
        assert req.state == RequestState.PREFILLING

        req.mark_prefill_done()
        req.mark_transfer_start()
        assert req.state == RequestState.TRANSFERRING

        req.mark_transfer_done()
        req.mark_decode_start()
        assert req.state == RequestState.DECODING

        req.add_token(100)
        req.add_token(200)
        assert req.num_generated == 2
        assert req.first_token_at > 0

        req.mark_finished()
        assert req.is_done
        assert req.ttft is not None

    def test_failure(self):
        req = InferenceRequest(req_id=1, prompt_tokens=[1, 2])
        req.mark_failed("test error")
        assert req.is_done
        assert req.state == RequestState.FAILED


def test_scheduler_e2e():
    """Run a single request through the full disaggregated pipeline."""
    cfg = _make_cfg(19600)

    async def _run():
        pw = PrefillWorker(0, cfg)
        dw = DecodeWorker(0, cfg, port_offset=0)

        sched = DisaggScheduler(cfg)
        sched.add_prefill_worker(pw)
        sched.add_decode_worker(dw)
        await sched.start()

        sched_task = asyncio.create_task(sched.run())

        prompt = [i % 90 + 10 for i in range(16)]
        req = sched.submit(prompt, max_new_tokens=5)

        for _ in range(200):
            if req.is_done:
                break
            await asyncio.sleep(0.05)

        sched_task.cancel()
        await sched.stop()
        return req

    req = asyncio.run(_run())
    assert req.state == RequestState.FINISHED
    assert req.num_generated > 0
    assert req.ttft is not None
    assert req.transfer_latency is not None


def test_scheduler_multiple():
    """Run multiple concurrent requests."""
    cfg = _make_cfg(19610)

    async def _run():
        pw = PrefillWorker(0, cfg)
        dw = DecodeWorker(0, cfg, port_offset=0)

        sched = DisaggScheduler(cfg)
        sched.add_prefill_worker(pw)
        sched.add_decode_worker(dw)
        await sched.start()

        sched_task = asyncio.create_task(sched.run())

        reqs = []
        for i in range(3):
            prompt = [i * 10 + j for j in range(8)]
            req = sched.submit(prompt, max_new_tokens=4)
            reqs.append(req)

        for _ in range(300):
            if all(r.is_done for r in reqs):
                break
            await asyncio.sleep(0.05)

        sched_task.cancel()
        await sched.stop()
        return reqs

    reqs = asyncio.run(_run())
    finished = [r for r in reqs if r.state == RequestState.FINISHED]
    assert len(finished) >= 2


def test_scheduler_stats():
    cfg = _make_cfg(19620)
    pw = PrefillWorker(0, cfg)
    dw = DecodeWorker(0, cfg, port_offset=0)

    sched = DisaggScheduler(cfg)
    sched.add_prefill_worker(pw)
    sched.add_decode_worker(dw)

    stats = sched.stats()
    assert stats["queued"] == 0
    assert len(stats["prefill_workers"]) == 1
    assert len(stats["decode_workers"]) == 1
