"""Python facade over the C++ engine.

The CLI and tests drive the engine through this class, and tokenization
lives entirely on this side (HF tokenizers) — the C++ engine speaks token
ids only, so no C++ tokenizer is ever needed.

The API mirrors the C++ submit()/step() form from day one; single-request
generate() is just batch=1 sugar, so continuous batching (M2) lands without
an API break.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SamplingParams:
    """Staged: M1 greedy -> M1 temperature/top-k -> M2 top-p -> M6 grammar.

    stop_token_ids mirrors the C++ schema, which stores them in a fixed
    4-slot array so params can live in fixed-address GPU buffers; the
    binding rejects longer lists. Qwen needs im_end plus endoftext, so a
    single eos id is not enough.
    """

    greedy: bool = True
    temperature: float = 1.0  # M1
    top_k: int = 0  # M1 (0 = disabled)
    top_p: float = 1.0  # M2
    max_new_tokens: int = 128
    stop_token_ids: list[int] = field(default_factory=list)


@dataclass
class Emission:
    request_id: int
    token: int
    finished: bool


class Engine:
    """ocat inference engine.

    Example (target shape, lands in M1)::

        engine = Engine(model="qwen3-0.6b.ocat", dtype="bf16")
        text = engine.generate("hello", SamplingParams(max_new_tokens=64))
    """

    def __init__(self, model: str, dtype: str = "bf16", device: int = 0):
        # TODO(M1): load tokenizer here; construct C++ engine via pybind11.
        raise NotImplementedError("ocat.Engine: not implemented (M1)")

    def submit(self, input_ids: list[int], params: SamplingParams) -> int:
        """Queue a request; returns the request id."""
        raise NotImplementedError("M1")

    def step(self) -> list[Emission]:
        """Run one engine step over the active batch."""
        raise NotImplementedError("M1")

    def cancel(self, request_id: int) -> None:
        raise NotImplementedError("M1")

    def generate(self, prompt: str, params: SamplingParams | None = None) -> str:
        """Blocking single-request generation (tokenize + submit + step loop)."""
        raise NotImplementedError("M1")
