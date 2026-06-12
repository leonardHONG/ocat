"""Dump fp32 golden reference from a HF checkpoint for correctness tests.

Outputs per test prompt:
  - prefill logits (fp32)
  - teacher-forced per-step decode logits (fp32)
  - per-layer hidden states (for layer-by-layer bisection)

HF attention implementation is pinned to eager.
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="ocat-dump-ref", description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt-file", required=True)
    parser.add_argument("--out", required=True, help="output .npz / directory")
    parser.add_argument("--decode-steps", type=int, default=32)
    args = parser.parse_args()

    raise NotImplementedError(f"ocat-dump-ref: not implemented (M0); args={args}")


if __name__ == "__main__":
    main()
