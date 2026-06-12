"""Pure-PyTorch reference implementations used as correctness golden.

Rules:
  - golden runs in fp32 (HF, eager attention pinned — sdpa and eager differ)
  - decode comparison is teacher-forced: feed reference tokens every step and
    compare logits; free-running comparison diverges even when correct
"""
