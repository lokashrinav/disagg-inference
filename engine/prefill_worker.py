import asyncio
import logging
import time
from typing import Optional

from config import EngineConfig
from engine.kv_cache import KVCacheManager
from engine.request import InferenceRequest
from engine.transfer import CacheTransferEngine
from models.model_runner import ModelRunner

log = logging.getLogger(__name__)


class PrefillWorker:
    """Handles the prefill phase of disaggregated inference.

    Responsibilities:
      1. Run the prompt through the model to build KV cache
      2. Transfer the KV cache to the assigned decode node
      3. Return the first token logits

    Each PrefillWorker owns a model replica and a local KV cache.
    After transfer completes, the local cache for that seq is freed.
    """

    def __init__(self, worker_id: int, cfg: EngineConfig):
        self.worker_id = worker_id
        self.cfg = cfg
        self.device = cfg.device

        self.model = ModelRunner(cfg.model, device=self.device)
        self.cache_mgr = KVCacheManager(cfg.cache, cfg.model, device=self.device)
        self.transfer_engine = CacheTransferEngine(cfg.transfer, cfg.model)

        self._active_count = 0
        self._total_processed = 0
        self._total_tokens = 0

    @property
    def load(self) -> int:
        return self._active_count

    async def process_request(
        self,
        req: InferenceRequest,
        decode_host: str,
        decode_port: int,
    ) -> Optional[int]:
        """Prefill a request and transfer KV to the decode node.

        Returns the first generated token id, or None on failure.
        """
        self._active_count += 1
        seq_id = req.req_id

        try:
            req.mark_prefill_start()

            ok = self.cache_mgr.allocate_blocks(seq_id, req.prompt_len)
            if not ok:
                log.warning(
                    f"worker {self.worker_id}: OOM for seq {seq_id} "
                    f"(need {req.prompt_len} tokens, "
                    f"free blocks: {self.cache_mgr.num_free_blocks()})"
                )
                req.mark_failed("prefill OOM")
                return None

            logits = self.model.prefill(req.prompt_tokens, self.cache_mgr, seq_id)
            first_token = self.model.sample(logits, req.temperature, req.top_k)

            req.mark_prefill_done()
            log.debug(
                f"worker {self.worker_id}: prefill seq {seq_id} done "
                f"({req.prompt_len} tokens in "
                f"{(req.prefill_end - req.prefill_start) * 1000:.1f} ms)"
            )

            # transfer KV to decode node
            req.mark_transfer_start()
            stats = await self.transfer_engine.transfer_kv(
                self.cache_mgr, seq_id,
                decode_host, decode_port,
            )
            req.mark_transfer_done()

            self._total_processed += 1
            self._total_tokens += req.prompt_len
            return first_token

        except Exception as e:
            log.error(f"worker {self.worker_id}: prefill failed for seq {seq_id}: {e}")
            req.mark_failed(str(e))
            return None

        finally:
            # always free local cache after transfer (or failure)
            self.cache_mgr.free_seq(seq_id)
            self._active_count -= 1

    def stats(self) -> dict:
        return {
            "worker_id": self.worker_id,
            "active": self._active_count,
            "total_processed": self._total_processed,
            "total_tokens": self._total_tokens,
            "free_blocks": self.cache_mgr.num_free_blocks(),
        }
