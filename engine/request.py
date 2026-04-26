import time
import enum
from dataclasses import dataclass, field
from typing import List, Optional


class RequestState(enum.Enum):
    QUEUED = "queued"
    PREFILLING = "prefilling"
    TRANSFERRING = "transferring"
    DECODING = "decoding"
    FINISHED = "finished"
    FAILED = "failed"


@dataclass
class InferenceRequest:
    req_id: int
    prompt_tokens: List[int]
    max_new_tokens: int = 128
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1

    state: RequestState = RequestState.QUEUED
    output_tokens: List[int] = field(default_factory=list)
    prefill_worker_id: Optional[int] = None
    decode_worker_id: Optional[int] = None

    created_at: float = field(default_factory=time.time)
    prefill_start: float = 0.0
    prefill_end: float = 0.0
    transfer_start: float = 0.0
    transfer_end: float = 0.0
    decode_start: float = 0.0
    first_token_at: float = 0.0
    finished_at: float = 0.0

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_tokens)

    @property
    def num_generated(self) -> int:
        return len(self.output_tokens)

    @property
    def total_len(self) -> int:
        return self.prompt_len + self.num_generated

    @property
    def is_done(self) -> bool:
        return self.state in (RequestState.FINISHED, RequestState.FAILED)

    @property
    def ttft(self) -> Optional[float]:
        """Time to first token."""
        if self.first_token_at > 0 and self.created_at > 0:
            return self.first_token_at - self.created_at
        return None

    @property
    def transfer_latency(self) -> Optional[float]:
        if self.transfer_end > 0 and self.transfer_start > 0:
            return self.transfer_end - self.transfer_start
        return None

    def mark_prefill_start(self):
        self.state = RequestState.PREFILLING
        self.prefill_start = time.time()

    def mark_prefill_done(self):
        self.prefill_end = time.time()

    def mark_transfer_start(self):
        self.state = RequestState.TRANSFERRING
        self.transfer_start = time.time()

    def mark_transfer_done(self):
        self.transfer_end = time.time()

    def mark_decode_start(self):
        self.state = RequestState.DECODING
        self.decode_start = time.time()

    def mark_finished(self):
        self.state = RequestState.FINISHED
        self.finished_at = time.time()

    def mark_failed(self, reason: str = ""):
        self.state = RequestState.FAILED
        self.finished_at = time.time()
        self._fail_reason = reason

    def add_token(self, token_id: int):
        if not self.output_tokens:
            self.first_token_at = time.time()
        self.output_tokens.append(token_id)

    def latency_summary(self) -> dict:
        return {
            "req_id": self.req_id,
            "prompt_len": self.prompt_len,
            "output_len": self.num_generated,
            "ttft_ms": round(self.ttft * 1000, 2) if self.ttft else None,
            "transfer_ms": (
                round(self.transfer_latency * 1000, 2)
                if self.transfer_latency else None
            ),
            "total_ms": (
                round((self.finished_at - self.created_at) * 1000, 2)
                if self.finished_at > 0 else None
            ),
        }
