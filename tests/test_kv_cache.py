import pytest
import torch

from config import CacheConfig, ModelConfig
from engine.kv_cache import BlockAllocator, KVCacheManager


@pytest.fixture
def small_cfg():
    cache = CacheConfig(block_size=4, num_gpu_blocks=32, dtype="float32")
    model = ModelConfig(
        num_layers=2, num_heads=4, num_kv_heads=2,
        head_dim=8, hidden_size=32, intermediate_size=64, vocab_size=100,
    )
    return cache, model


class TestBlockAllocator:
    def test_allocate_and_free(self):
        alloc = BlockAllocator(8, 4, 2, 8, torch.device("cpu"), torch.float32)
        assert alloc.num_free == 8

        bid = alloc.allocate()
        assert bid is not None
        assert alloc.num_free == 7

        alloc.free(bid)
        assert alloc.num_free == 8

    def test_allocate_n(self):
        alloc = BlockAllocator(8, 4, 2, 8, torch.device("cpu"), torch.float32)
        bids = alloc.allocate_n(5)
        assert len(bids) == 5
        assert alloc.num_free == 3

    def test_oom(self):
        alloc = BlockAllocator(4, 4, 2, 8, torch.device("cpu"), torch.float32)
        bids = alloc.allocate_n(4)
        assert bids is not None
        assert alloc.allocate() is None
        assert alloc.allocate_n(1) is None

    def test_refcount(self):
        alloc = BlockAllocator(4, 4, 2, 8, torch.device("cpu"), torch.float32)
        bid = alloc.allocate()
        alloc.incref(bid)
        alloc.free(bid)
        assert alloc.num_free == 3  # still held
        alloc.free(bid)
        assert alloc.num_free == 4  # now released

    def test_zeroing_on_free(self):
        alloc = BlockAllocator(4, 4, 2, 8, torch.device("cpu"), torch.float32)
        bid = alloc.allocate()
        alloc.k_pool[bid].fill_(1.0)
        alloc.free(bid)
        assert alloc.k_pool[bid].abs().sum().item() == 0.0


class TestKVCacheManager:
    def test_allocate_and_free(self, small_cfg):
        cache_cfg, model_cfg = small_cfg
        mgr = KVCacheManager(cache_cfg, model_cfg, device="cpu")

        assert mgr.allocate_blocks(0, 8)  # needs 2 blocks
        assert mgr.has_seq(0)
        assert mgr.seq_len(0) == 8

        mgr.free_seq(0)
        assert not mgr.has_seq(0)

    def test_write_and_gather(self, small_cfg):
        cache_cfg, model_cfg = small_cfg
        mgr = KVCacheManager(cache_cfg, model_cfg, device="cpu")

        seq_len = 6
        mgr.allocate_blocks(0, seq_len)

        for layer in range(model_cfg.num_layers):
            k = torch.randn(seq_len, model_cfg.num_kv_heads, model_cfg.head_dim)
            v = torch.randn(seq_len, model_cfg.num_kv_heads, model_cfg.head_dim)
            mgr.write_kv_contiguous(0, layer, k, v)

            k_out, v_out = mgr.gather_kv(0, layer)
            assert torch.allclose(k, k_out, atol=1e-6)
            assert torch.allclose(v, v_out, atol=1e-6)

    def test_append_slot(self, small_cfg):
        cache_cfg, model_cfg = small_cfg
        mgr = KVCacheManager(cache_cfg, model_cfg, device="cpu")

        mgr.allocate_blocks(0, 4)  # exactly 1 block
        assert mgr.seq_len(0) == 4

        ok = mgr.append_slot(0)
        assert ok
        assert mgr.seq_len(0) == 5
        # should have allocated a second block
        assert len(mgr.block_tables[0][0]) == 2

    def test_oom_on_allocate(self, small_cfg):
        cache_cfg, model_cfg = small_cfg
        cache_cfg.num_gpu_blocks = 2
        mgr = KVCacheManager(cache_cfg, model_cfg, device="cpu")

        # 12 tokens needs 3 blocks, but only 2 available
        assert not mgr.allocate_blocks(0, 12)

    def test_import_kv_data(self, small_cfg):
        cache_cfg, model_cfg = small_cfg
        mgr = KVCacheManager(cache_cfg, model_cfg, device="cpu")

        seq_len = 5
        layer_kv = {}
        for layer in range(model_cfg.num_layers):
            k = torch.randn(seq_len, model_cfg.num_kv_heads, model_cfg.head_dim)
            v = torch.randn(seq_len, model_cfg.num_kv_heads, model_cfg.head_dim)
            layer_kv[layer] = (k, v)

        mgr.import_kv_data(99, layer_kv)
        assert mgr.has_seq(99)
        assert mgr.seq_len(99) == seq_len

        for layer in range(model_cfg.num_layers):
            k_out, v_out = mgr.gather_kv(99, layer)
            k_exp, v_exp = layer_kv[layer]
            assert torch.allclose(k_exp, k_out, atol=1e-6)


class TestMultipleSequences:
    def test_concurrent_seqs(self, small_cfg):
        cache_cfg, model_cfg = small_cfg
        mgr = KVCacheManager(cache_cfg, model_cfg, device="cpu")

        for sid in range(5):
            assert mgr.allocate_blocks(sid, 4)

        # each uses 1 block per layer, total 5*2 = 10 blocks per layer
        assert mgr.num_free_blocks() == 32 - 5

        mgr.free_seq(2)
        assert mgr.num_free_blocks() == 32 - 4
        assert not mgr.has_seq(2)
        assert mgr.has_seq(3)
