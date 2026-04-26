from dataclasses import dataclass, field


@dataclass
class CacheConfig:
    block_size: int = 16
    num_gpu_blocks: int = 2048
    num_cpu_blocks: int = 512
    dtype: str = "float16"


@dataclass
class ModelConfig:
    num_layers: int = 32
    num_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    hidden_size: int = 4096
    intermediate_size: int = 11008
    vocab_size: int = 32000
    max_seq_len: int = 4096
    rope_theta: float = 10000.0


@dataclass
class TransferConfig:
    host: str = "0.0.0.0"
    port: int = 29500
    num_streams: int = 4
    chunk_size: int = 1 << 20  # 1MB
    pin_memory: bool = True
    use_compression: bool = False


@dataclass
class SchedulerConfig:
    max_batch_size: int = 256
    max_prefill_batch: int = 32
    max_decode_batch: int = 224
    prefill_timeout_s: float = 30.0
    transfer_timeout_s: float = 10.0
    policy: str = "shortest_queue"  # shortest_queue | cache_aware


@dataclass
class EngineConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    transfer: TransferConfig = field(default_factory=TransferConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    device: str = "cuda"

    @classmethod
    def from_model_name(cls, name: str) -> "EngineConfig":
        presets = {
            "llama-7b": ModelConfig(
                num_layers=32, num_heads=32, num_kv_heads=32,
                head_dim=128, hidden_size=4096, intermediate_size=11008,
                vocab_size=32000,
            ),
            "llama-13b": ModelConfig(
                num_layers=40, num_heads=40, num_kv_heads=40,
                head_dim=128, hidden_size=5120, intermediate_size=13824,
                vocab_size=32000,
            ),
            "llama-7b-gqa": ModelConfig(
                num_layers=32, num_heads=32, num_kv_heads=8,
                head_dim=128, hidden_size=4096, intermediate_size=11008,
                vocab_size=32000,
            ),
        }
        cfg = cls()
        if name in presets:
            cfg.model = presets[name]
        return cfg
