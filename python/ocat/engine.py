"""Python API types for the native ocat engine."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SamplingParams:
    """Sampling parameters accepted by the native runtime."""

    greedy: bool = True
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    max_new_tokens: int = 128
    stop_token_ids: list[int] = field(default_factory=list)


@dataclass
class Emission:
    request_id: int
    token: int
    finished: bool


class Engine:
    """Placeholder that reports the absence of Python native bindings."""

    def __init__(self, model: str, dtype: str = "bf16", device: int = 0):
        del model, dtype, device
        raise RuntimeError(
            "Python native bindings are unavailable; use the C++ Engine API"
        )

    def submit(self, input_ids: list[int], params: SamplingParams) -> int:
        """Queue a request; returns the request id."""
        raise RuntimeError("Python native bindings are unavailable")

    def step(self) -> list[Emission]:
        """Run one engine step over the active batch."""
        raise RuntimeError("Python native bindings are unavailable")

    def cancel(self, request_id: int) -> None:
        raise RuntimeError("Python native bindings are unavailable")

    def generate(self, prompt: str, params: SamplingParams | None = None) -> str:
        """Blocking single-request generation (tokenize + submit + step loop)."""
        raise RuntimeError("Python native bindings are unavailable")
