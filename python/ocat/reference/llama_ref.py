"""Llama-family reference forward (fp32, eager attention).

TODO(M0): minimal from-scratch forward that mirrors ocat's op order exactly
(rmsnorm -> qkv -> rope -> attn -> o_proj -> rmsnorm -> gate_up -> silu*mul
-> down), so per-layer hidden states are comparable one-to-one.
"""
