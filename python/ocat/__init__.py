"""ocat: Optimized CUDA Autoregressive Transformer runtime.

Single-GPU, SM89+, Llama/Qwen-like dense decoder-only models.
"""

__version__ = "0.0.1"

from ocat.engine import Emission, Engine, SamplingParams  # noqa: F401
