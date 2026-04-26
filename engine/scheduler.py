import asyncio
import logging
import time
from typing import Dict, List, Optional
from collections import deque

from config import EngineConfig, SchedulerConfig
from engine.request import InferenceRequest, RequestState
from engine.prefill_worker import PrefillWorker
from engine.decode_worker import DecodeWorker

log = logging.getLogger(__name__)


class DisaggScheduler:
    """Routes inference requests between prefill and decode worker pools.

    Scheduling flow:
      1. New request arrives -> queued
      2. Pick least-loaded prefill worker -> run prefill
      3. Pick a decode worker -> transfer KV cache there
      4. Decode worker generates tokens until done

    Policies:
      - shortest_queue: pick worker with fewest active requests
      - cache_aware: (TODO) try to reuse KV cache on same decode node
        for requests sharing a common prefix
    """

    def __init__(self, cfg: EngineConfig):
        self.cfg = cfg
        self.sched_cfg = cfg.scheduler

        self.prefill_workers: List[PrefillWorker] = []
        self.decode_workers: List[DecodeWorker] = []

        self._queue: deque[InferenceRequest] = deque()
        self._inflight: Dict[int, InferenceRequest] = {}
        self._finished: List[InferenceRequest] = []

        self._running = False
        self._next_req_id = 0
        self._queue_event = asyncio.Event()

    def add_prefill_worker(self, worker: PrefillWorker):
        self.prefill_workers.append(worker)

    def add_decode_worker(self, worker: DecodeWorker):
        self.decode_workers.append(worker)

    def submit(self, prompt_tokens: List[int], **kwargs) -> InferenceRequest:
        req = InferenceRequest(
            req_id=self._next_req_id,
            prompt_tokens=prompt_tokens,
            **kwargs,
        )
        self._next_req_id += 1
        self._queue.append(req)
        self._queue_event.set()
        log.debug(f"submitted req {req.req_id} (prompt_len={req.prompt_len})")
        return req

    async def start(self):
        """Start all workers and the scheduling loop."""
        for dw in self.decode_workers:
            await dw.start()

        self._running = True
        log.info(
            f"scheduler started: {len(self.prefill_workers)} prefill, "
            f"{len(self.decode_workers)} decode workers"
        )

    async def stop(self):
        self._running = False
        for dw in self.decode_workers:
            await dw.stop()

    async def run(self):
        """Main scheduler loop. Dispatches queued requests to workers."""
        decode_tasks = []
        for dw in self.decode_workers:
            t = asyncio.create_task(dw.run_decode_loop())
            decode_tasks.append(t)

        try:
            while self._running:
                if not self._queue:
                    self._queue_event.clear()
                    # check for completed requests while waiting
                    self._collect_finished()
                    try:
                        await asyncio.wait_for(self._queue_event.wait(), timeout=0.1)
                    except asyncio.TimeoutError:
                        continue

                while self._queue:
                    req = self._queue[0]

                    pw = self._pick_prefill_worker()
                    dw = self._pick_decode_worker()

                    if pw is None or dw is None:
                        # all workers busy, back off
                        await asyncio.sleep(0.01)
                        break

                    self._queue.popleft()
                    self._inflight[req.req_id] = req

                    asyncio.create_task(
                        self._process_request(req, pw, dw)
                    )

                self._collect_finished()

        finally:
            for t in decode_tasks:
                t.cancel()

    async def _process_request(
        self,
        req: InferenceRequest,
        pw: PrefillWorker,
        dw: DecodeWorker,
    ):
        """Full lifecycle: prefill -> transfer -> decode."""
        req.prefill_worker_id = pw.worker_id
        req.decode_worker_id = dw.worker_id

        # register with decode worker before prefill starts
        # so it's ready to receive the transferred KV
        dw.submit_request(req)

        # 0.0.0.0 is the listen addr; connect to loopback for same-host transfers
        decode_addr = self.cfg.transfer.host
        if decode_addr == "0.0.0.0":
            decode_addr = "127.0.0.1"
        decode_port = dw.transfer_port

        first_token = await pw.process_request(req, decode_addr, decode_port)

        if first_token is not None:
            req.add_token(first_token)
        else:
            self._inflight.pop(req.req_id, None)

    def _pick_prefill_worker(self) -> Optional[PrefillWorker]:
        if not self.prefill_workers:
            return None

        if self.sched_cfg.policy == "shortest_queue":
            best = min(self.prefill_workers, key=lambda w: w.load)
            if best.load >= self.sched_cfg.max_prefill_batch:
                return None
            return best

        # fallback: round-robin would go here
        return self.prefill_workers[0]

    def _pick_decode_worker(self) -> Optional[DecodeWorker]:
        if not self.decode_workers:
            return None

        best = min(self.decode_workers, key=lambda w: w.active_count)
        if best.active_count >= self.sched_cfg.max_decode_batch:
            return None
        return best

    def _collect_finished(self):
        for dw in self.decode_workers:
            done = dw.get_completed()
            for req in done:
                self._inflight.pop(req.req_id, None)
                self._finished.append(req)

    def get_finished(self) -> List[InferenceRequest]:
        self._collect_finished()
        out = list(self._finished)
        self._finished.clear()
        return out

    def pending_count(self) -> int:
        return len(self._queue)

    def inflight_count(self) -> int:
        return len(self._inflight)

    def stats(self) -> dict:
        return {
            "queued": len(self._queue),
            "inflight": len(self._inflight),
            "prefill_workers": [pw.stats() for pw in self.prefill_workers],
            "decode_workers": [dw.stats() for dw in self.decode_workers],
        }
