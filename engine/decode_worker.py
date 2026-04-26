import asyncio
import logging
import time
from typing import Dict, Tuple, Optional, Callable, List

import torch

from config import EngineConfig
from engine.kv_cache import KVCacheManager
from engine.request import InferenceRequest, RequestState
from models.model_runner import ModelRunner
from transport.tcp_transport import TransferServer

log = logging.getLogger(__name__)

EOS_TOKEN = 2  # standard llama EOS


class DecodeWorker:
    """Handles the decode phase after receiving KV cache from prefill.

    Runs a transfer server to receive KV data, then generates tokens
    autoregressively using the cached key-values.

    The decode loop runs continuously, batching multiple sequences
    together when possible (continuous batching).
    """

    def __init__(self, worker_id: int, cfg: EngineConfig, port_offset: int = 0):
        self.worker_id = worker_id
        self.cfg = cfg
        self.device = cfg.device

        self.model = ModelRunner(cfg.model, device=self.device)
        self.cache_mgr = KVCacheManager(cfg.cache, cfg.model, device=self.device)

        self.transfer_port = cfg.transfer.port + port_offset
        self.transfer_server = TransferServer(
            cfg.transfer.host,
            self.transfer_port,
            self._on_kv_received,
        )

        # requests waiting for decode after their KV cache arrives
        self._pending: Dict[int, InferenceRequest] = {}
        self._active: Dict[int, InferenceRequest] = {}
        self._completed: List[InferenceRequest] = []

        self._running = False
        self._decode_event = asyncio.Event()
        self._total_generated = 0

    async def start(self):
        await self.transfer_server.start()
        self._running = True
        log.info(f"decode worker {self.worker_id} started on port {self.transfer_port}")

    async def stop(self):
        self._running = False
        await self.transfer_server.stop()

    def submit_request(self, req: InferenceRequest):
        """Register a request that's about to receive its KV cache."""
        self._pending[req.req_id] = req

    async def _on_kv_received(
        self,
        seq_id: int,
        layer_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    ):
        """Callback from the transfer server when KV data arrives."""
        log.debug(f"worker {self.worker_id}: received KV for seq {seq_id}")

        self.cache_mgr.import_kv_data(seq_id, layer_kv)

        if seq_id in self._pending:
            req = self._pending.pop(seq_id)
            req.mark_transfer_done()
            req.mark_decode_start()
            self._active[seq_id] = req
            self._decode_event.set()
        else:
            log.warning(f"received KV for unknown seq {seq_id}")

    async def run_decode_loop(self):
        """Main decode loop. Processes active sequences one step at a time."""
        while self._running:
            if not self._active:
                self._decode_event.clear()
                await self._decode_event.wait()
                continue

            finished_ids = []
            for seq_id, req in self._active.items():
                token = self._decode_one_step(req)
                req.add_token(token)

                if token == EOS_TOKEN or req.num_generated >= req.max_new_tokens:
                    req.mark_finished()
                    self.cache_mgr.free_seq(seq_id)
                    finished_ids.append(seq_id)
                    self._total_generated += req.num_generated
                    log.debug(
                        f"seq {seq_id} finished: {req.num_generated} tokens, "
                        f"ttft={req.ttft * 1000:.1f}ms"
                    )

            for sid in finished_ids:
                self._completed.append(self._active.pop(sid))

            # yield to event loop so transfer server can accept new connections
            await asyncio.sleep(0)

    def _decode_one_step(self, req: InferenceRequest) -> int:
        seq_id = req.req_id
        cur_len = self.cache_mgr.seq_len(seq_id)

        # extend the cache by one slot for the new token
        ok = self.cache_mgr.append_slot(seq_id)
        if not ok:
            log.error(f"decode OOM for seq {seq_id}")
            req.mark_failed("decode OOM")
            return EOS_TOKEN

        last_token = req.output_tokens[-1] if req.output_tokens else req.prompt_tokens[-1]
        logits = self.model.decode_step(last_token, cur_len, self.cache_mgr, seq_id)
        return self.model.sample(logits, req.temperature, req.top_k)

    @property
    def active_count(self) -> int:
        return len(self._active)

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def get_completed(self) -> List[InferenceRequest]:
        out = list(self._completed)
        self._completed.clear()
        return out

    def stats(self) -> dict:
        return {
            "worker_id": self.worker_id,
            "active": self.active_count,
            "pending": self.pending_count,
            "total_generated": self._total_generated,
            "free_blocks": self.cache_mgr.num_free_blocks(),
        }
