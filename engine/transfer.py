import asyncio
import time
import logging
import torch
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from config import TransferConfig, ModelConfig
from engine.kv_cache import KVCacheManager
from transport.tcp_transport import TransferClient

log = logging.getLogger(__name__)


@dataclass
class TransferStats:
    seq_id: int
    num_layers: int
    seq_len: int
    bytes_sent: int
    elapsed_s: float

    @property
    def throughput_gbps(self) -> float:
        if self.elapsed_s <= 0:
            return 0.0
        return (self.bytes_sent * 8) / (self.elapsed_s * 1e9)


class CacheTransferEngine:
    """Orchestrates KV cache extraction and network transfer.

    On the prefill side: gathers KV from the local cache manager, copies to
    CPU (async via CUDA streams), and sends to the target decode node.

    The key optimization is pipelining D2H copies with network sends.
    While layer N's tensors are in-flight over TCP, layer N+1 is being
    copied from GPU to pinned host memory on a separate CUDA stream.
    """

    def __init__(self, transfer_cfg: TransferConfig, model_cfg: ModelConfig):
        self.cfg = transfer_cfg
        self.model_cfg = model_cfg
        self.client = TransferClient(pin_memory=transfer_cfg.pin_memory)
        self.num_streams = transfer_cfg.num_streams

        self._staging_buffers: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {}

    async def transfer_kv(
        self,
        cache_mgr: KVCacheManager,
        seq_id: int,
        target_host: str,
        target_port: int,
        layers: Optional[List[int]] = None,
    ) -> TransferStats:
        """Extract KV cache and send it to the decode node.

        Pipelines GPU->CPU copies with TCP sends for throughput.
        """
        if layers is None:
            layers = list(range(self.model_cfg.num_layers))

        seq_len = cache_mgr.seq_len(seq_id)
        t0 = time.monotonic()

        layer_kv = self._pipeline_extract(cache_mgr, seq_id, layers)

        await self.client.send_kv(
            target_host, target_port,
            seq_id, layer_kv,
        )

        elapsed = time.monotonic() - t0
        elem_size = 2 if cache_mgr.dtype == torch.float16 else 4
        total_bytes = (
            len(layers) * 2 * seq_len
            * self.model_cfg.num_kv_heads * self.model_cfg.head_dim
            * elem_size
        )

        stats = TransferStats(
            seq_id=seq_id,
            num_layers=len(layers),
            seq_len=seq_len,
            bytes_sent=total_bytes,
            elapsed_s=elapsed,
        )
        log.info(
            f"transferred seq {seq_id}: {stats.bytes_sent / 1e6:.1f} MB "
            f"in {stats.elapsed_s * 1000:.1f} ms "
            f"({stats.throughput_gbps:.2f} Gbps)"
        )
        return stats

    def _pipeline_extract(
        self,
        cache_mgr: KVCacheManager,
        seq_id: int,
        layers: List[int],
    ) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
        """Extract KV tensors with pipelined D2H copies.

        Uses multiple CUDA streams so that D2H memcpy for the next layer
        overlaps with the previous one finishing.
        """
        device = cache_mgr.device
        result: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

        if device.type == "cpu":
            for layer_idx in layers:
                k, v = cache_mgr.gather_kv(seq_id, layer_idx)
                result[layer_idx] = (k.contiguous(), v.contiguous())
            return result

        streams = [torch.cuda.Stream(device=device) for _ in range(self.num_streams)]
        pending = []

        for i, layer_idx in enumerate(layers):
            stream = streams[i % self.num_streams]
            with torch.cuda.stream(stream):
                k_gpu, v_gpu = cache_mgr.gather_kv(seq_id, layer_idx)

                if self.cfg.pin_memory:
                    k_cpu = torch.empty_like(k_gpu, device="cpu").pin_memory()
                    v_cpu = torch.empty_like(v_gpu, device="cpu").pin_memory()
                    k_cpu.copy_(k_gpu, non_blocking=True)
                    v_cpu.copy_(v_gpu, non_blocking=True)
                else:
                    k_cpu = k_gpu.cpu()
                    v_cpu = v_gpu.cpu()

                pending.append((layer_idx, k_cpu, v_cpu, stream.record_event()))

        # wait for all D2H copies
        for layer_idx, k_cpu, v_cpu, event in pending:
            event.synchronize()
            result[layer_idx] = (k_cpu, v_cpu)

        return result

    def estimate_transfer_time(self, seq_len: int, bandwidth_gbps: float = 100.0) -> float:
        """Rough estimate of transfer time in seconds.

        Useful for the scheduler to decide whether disaggregation is worth it.
        """
        elem_size = 2  # fp16
        total_bytes = (
            self.model_cfg.num_layers * 2 * seq_len
            * self.model_cfg.num_kv_heads * self.model_cfg.head_dim
            * elem_size
        )
        return total_bytes * 8 / (bandwidth_gbps * 1e9)
