import torch
import threading
from typing import Dict, List, Optional, Tuple


DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


class BlockAllocator:
    """Pool of fixed-size KV blocks on a single device.

    Each block stores K and V for `block_size` tokens. Blocks are pre-allocated
    as two big tensors and indexed by block id, avoiding per-request mallocs.
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.device = device

        # [num_blocks, block_size, num_kv_heads, head_dim]
        self.k_pool = torch.zeros(
            num_blocks, block_size, num_kv_heads, head_dim,
            device=device, dtype=dtype,
        )
        self.v_pool = torch.zeros(
            num_blocks, block_size, num_kv_heads, head_dim,
            device=device, dtype=dtype,
        )

        self.ref_counts = [0] * num_blocks
        self.free_list: List[int] = list(range(num_blocks - 1, -1, -1))
        self._lock = threading.Lock()

    def allocate(self) -> Optional[int]:
        with self._lock:
            if not self.free_list:
                return None
            bid = self.free_list.pop()
            self.ref_counts[bid] = 1
            return bid

    def allocate_n(self, n: int) -> Optional[List[int]]:
        with self._lock:
            if len(self.free_list) < n:
                return None
            out = [self.free_list.pop() for _ in range(n)]
            for bid in out:
                self.ref_counts[bid] = 1
            return out

    def free(self, block_id: int):
        with self._lock:
            self.ref_counts[block_id] -= 1
            if self.ref_counts[block_id] <= 0:
                self.ref_counts[block_id] = 0
                # zero out for safety -- prevents stale data leaking between seqs
                self.k_pool[block_id].zero_()
                self.v_pool[block_id].zero_()
                self.free_list.append(block_id)

    def incref(self, block_id: int):
        with self._lock:
            self.ref_counts[block_id] += 1

    @property
    def num_free(self) -> int:
        return len(self.free_list)

    def get_kv(self, block_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.k_pool[block_id], self.v_pool[block_id]


class KVCacheManager:
    """Manages paged KV cache across all transformer layers.

    Block table layout: for each sequence we keep a list-of-lists
        block_tables[seq_id][layer] = [phys_block_0, phys_block_1, ...]
    where phys_block_i holds tokens [i*block_size, (i+1)*block_size).

    Ref: Kwon et al., "Efficient Memory Management for Large Language Model
    Serving with PagedAttention" (SOSP 2023)
    """

    def __init__(self, cache_cfg, model_cfg, device: str = "cuda"):
        self.block_size = cache_cfg.block_size
        self.num_layers = model_cfg.num_layers
        self.num_kv_heads = model_cfg.num_kv_heads
        self.head_dim = model_cfg.head_dim
        self.dtype = DTYPE_MAP[cache_cfg.dtype]
        self.device = torch.device(device)

        self.allocators: List[BlockAllocator] = []
        for _ in range(self.num_layers):
            alloc = BlockAllocator(
                cache_cfg.num_gpu_blocks,
                self.block_size,
                self.num_kv_heads,
                self.head_dim,
                self.device,
                self.dtype,
            )
            self.allocators.append(alloc)

        self.block_tables: Dict[int, List[List[int]]] = {}
        self._seq_lens: Dict[int, int] = {}

    def can_allocate(self, num_tokens: int) -> bool:
        needed = (num_tokens + self.block_size - 1) // self.block_size
        return all(a.num_free >= needed for a in self.allocators)

    def allocate_blocks(self, seq_id: int, num_tokens: int) -> bool:
        needed = (num_tokens + self.block_size - 1) // self.block_size
        if not self.can_allocate(num_tokens):
            return False

        table = []
        for layer_idx in range(self.num_layers):
            bids = self.allocators[layer_idx].allocate_n(needed)
            assert bids is not None
            table.append(bids)

        self.block_tables[seq_id] = table
        self._seq_lens[seq_id] = num_tokens
        return True

    def append_slot(self, seq_id: int) -> bool:
        """Extend sequence by one token. Allocates new block if current is full."""
        cur_len = self._seq_lens[seq_id]
        pos_in_block = cur_len % self.block_size

        if pos_in_block == 0 and cur_len > 0:
            for layer_idx in range(self.num_layers):
                bid = self.allocators[layer_idx].allocate()
                if bid is None:
                    # rollback
                    for prev_layer in range(layer_idx):
                        self.allocators[prev_layer].free(
                            self.block_tables[seq_id][prev_layer][-1]
                        )
                        self.block_tables[seq_id][prev_layer].pop()
                    return False
                self.block_tables[seq_id][layer_idx].append(bid)

        self._seq_lens[seq_id] = cur_len + 1
        return True

    def free_seq(self, seq_id: int):
        if seq_id not in self.block_tables:
            return
        table = self.block_tables.pop(seq_id)
        self._seq_lens.pop(seq_id, None)
        for layer_idx, bids in enumerate(table):
            for bid in bids:
                self.allocators[layer_idx].free(bid)

    def write_kv(
        self,
        seq_id: int,
        layer_idx: int,
        positions: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ):
        """Write K,V values at given positions into the paged cache.

        k, v: [num_tokens, num_kv_heads, head_dim]
        positions: [num_tokens] -- absolute position indices
        """
        alloc = self.allocators[layer_idx]
        bids = self.block_tables[seq_id][layer_idx]

        block_indices = positions // self.block_size
        offsets = positions % self.block_size

        for i in range(len(positions)):
            bi = block_indices[i].item()
            off = offsets[i].item()
            phys_bid = bids[bi]
            alloc.k_pool[phys_bid, off] = k[i]
            alloc.v_pool[phys_bid, off] = v[i]

    def write_kv_contiguous(
        self,
        seq_id: int,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
    ):
        """Bulk-write K,V for a contiguous sequence starting at position 0.

        Used during prefill or after receiving a transferred cache.
        """
        alloc = self.allocators[layer_idx]
        bids = self.block_tables[seq_id][layer_idx]
        seq_len = k.shape[0]
        written = 0

        for block_idx, phys_bid in enumerate(bids):
            start = block_idx * self.block_size
            end = min(start + self.block_size, seq_len)
            n = end - start
            if n <= 0:
                break
            alloc.k_pool[phys_bid, :n] = k[start:end]
            alloc.v_pool[phys_bid, :n] = v[start:end]
            written += n

    def gather_kv(
        self, seq_id: int, layer_idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Read back all K,V for a sequence at one layer as contiguous tensors."""
        alloc = self.allocators[layer_idx]
        bids = self.block_tables[seq_id][layer_idx]
        seq_len = self._seq_lens[seq_id]

        k_out = torch.empty(seq_len, self.num_kv_heads, self.head_dim,
                            device=self.device, dtype=self.dtype)
        v_out = torch.empty_like(k_out)

        remaining = seq_len
        for i, phys_bid in enumerate(bids):
            n = min(remaining, self.block_size)
            offset = i * self.block_size
            k_out[offset:offset + n] = alloc.k_pool[phys_bid, :n]
            v_out[offset:offset + n] = alloc.v_pool[phys_bid, :n]
            remaining -= n

        return k_out, v_out

    def get_block_table_tensor(self, seq_id: int, layer_idx: int) -> torch.Tensor:
        """Return block table as int tensor for use in paged attention kernel."""
        bids = self.block_tables[seq_id][layer_idx]
        return torch.tensor(bids, dtype=torch.int32, device=self.device)

    def seq_len(self, seq_id: int) -> int:
        return self._seq_lens.get(seq_id, 0)

    def num_free_blocks(self) -> int:
        return min(a.num_free for a in self.allocators)

    def has_seq(self, seq_id: int) -> bool:
        return seq_id in self.block_tables

    def import_kv_data(
        self,
        seq_id: int,
        layer_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    ):
        """Import externally-received KV tensors into the local cache.

        Used on the decode side after a cache transfer. Allocates blocks
        if the seq doesn't exist yet.
        """
        some_k = next(iter(layer_kv.values()))[0]
        seq_len = some_k.shape[0]

        if not self.has_seq(seq_id):
            ok = self.allocate_blocks(seq_id, seq_len)
            if not ok:
                raise RuntimeError(
                    f"not enough blocks to import seq {seq_id} (len={seq_len})"
                )

        for layer_idx, (k, v) in layer_kv.items():
            k_dev = k.to(self.device, non_blocking=True)
            v_dev = v.to(self.device, non_blocking=True)
            self.write_kv_contiguous(seq_id, layer_idx, k_dev, v_dev)
