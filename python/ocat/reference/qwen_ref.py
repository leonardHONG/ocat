"""Qwen-family reference forward (fp32, eager attention).

Differences from llama_ref that M0 must cover:
  - Qwen2: QKV bias
  - Qwen3: per-head q_norm/k_norm, head_dim independent of hidden/num_heads,
    tie_word_embeddings (0.6B)
"""
