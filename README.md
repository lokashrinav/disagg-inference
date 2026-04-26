# disagg-inference

Disaggregated LLM inference engine that separates prefill and decode into independent worker pools with KV cache transfer over the network.

## Motivation

Standard LLM serving colocates prefill (prompt processing) and decode (token generation) on the same GPU. This creates a fundamental scheduling conflict: prefill is compute-bound and processes many tokens at once, while decode is memory-bandwidth-bound and processes one token at a time. Mixing them on the same device means neither runs at peak efficiency.

Disaggregation solves this by giving each phase its own pool of workers, so you can independently scale prefill and decode capacity. The tricky part is that the KV cache built during prefill needs to get to the decode node *fast* -- that's the core of this project.

**Key ideas:**
- Paged KV cache management (based on [PagedAttention](https://arxiv.org/abs/2309.06180)) for efficient memory utilization
- Pipelined GPU→CPU→Network transfer that overlaps D2H copies with TCP sends
- Async scheduler routing requests between worker pools

Related work: [DistServe (OSDI '24)](https://arxiv.org/abs/2401.09670), [Splitwise (ISCA '24)](https://arxiv.org/abs/2311.18677), [TetriInfer](https://arxiv.org/abs/2401.11181)

## Architecture

```
                    ┌──────────────────────┐
                    │      Scheduler       │
                    │  (request routing)   │
                    └──────┬───────┬───────┘
                           │       │
              ┌────────────┘       └────────────┐
              ▼                                  ▼
    ┌──────────────────┐              ┌──────────────────┐
    │  Prefill Workers  │              │  Decode Workers   │
    │  ┌──────────────┐ │   KV cache   │  ┌──────────────┐ │
    │  │ Model Replica │ │ ──────────> │  │ Model Replica │ │
    │  │ + KV Cache    │ │   TCP xfer  │  │ + KV Cache    │ │
    │  └──────────────┘ │              │  └──────────────┘ │
    └──────────────────┘              └──────────────────┘
```

A request flows through: **submit → prefill → transfer → decode → done**

The scheduler picks the least-loaded prefill worker, runs the full prompt to build KV, then pipelines the cache transfer to a decode worker which generates tokens autoregressively.

## Project structure

```
engine/
  kv_cache.py       -- paged block allocator + cache manager
  transfer.py       -- pipelined KV extraction and send
  scheduler.py      -- request routing between worker pools
  prefill_worker.py -- prefill phase (prompt → KV cache)
  decode_worker.py  -- decode phase (KV cache → output tokens)
  request.py        -- request lifecycle and metrics

models/
  attention.py      -- prefill attention, paged decode attention, RoPE
  model_runner.py   -- minimal LLaMA-style transformer for testing

transport/
  tcp_transport.py  -- async TCP server/client for cache transfer
```

## Quick start

```bash
pip install -e ".[dev]"

# run the demo (uses CPU, small model for testing)
python main.py --device cpu --num-requests 4 --prompt-len 128 --max-tokens 32

# run on GPU
python main.py --device cuda --num-requests 16 --prompt-len 512 --max-tokens 64

# benchmarks
python -m benchmarks.bench_transfer
python -m benchmarks.bench_e2e

# tests
pytest tests/ -v
```

## KV cache transfer details

The transfer is the critical path for disaggregation latency. For a 7B model with 32 layers, 8 KV heads, dim=128, and a 2048-token prompt in fp16:

```
  per-layer KV size = 2 * 2048 * 8 * 128 * 2 bytes = 8 MB
  total across layers = 32 * 8 MB = 256 MB
```

At 100 Gbps (typical InfiniBand or RoCE), that's ~20ms. The transfer engine pipelines this:

1. Layer 0: GPU → pinned CPU (stream 0)
2. Layer 1: GPU → pinned CPU (stream 1)  ← overlaps with (3)
3. Layer 0: CPU → network (TCP send)
4. Layer 2: GPU → pinned CPU (stream 0)  ← overlaps with (5)
5. Layer 1: CPU → network (TCP send)
6. ...

Using 4 CUDA streams so D2H copies for the next batch of layers overlap with network sends of the previous batch.

## Configuration

See `config.py` for all options. Key ones:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `cache.block_size` | 16 | Tokens per KV block |
| `cache.num_gpu_blocks` | 2048 | Total blocks in the cache pool |
| `transfer.num_streams` | 4 | CUDA streams for pipelined D2H |
| `transfer.pin_memory` | true | Use pinned memory for transfers |
| `scheduler.policy` | `shortest_queue` | Worker selection strategy |

## Limitations / future work

- TCP transport only -- RDMA/NCCL backends not yet implemented
- No prefix caching across requests (could skip transfer for shared prefixes)
- Single-machine tested; multi-node needs proper service discovery
- Decode loop is sequential per-request; continuous batching across seqs would improve throughput
- No speculative decoding integration
