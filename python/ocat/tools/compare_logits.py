"""Compare ocat outputs against the fp32 golden reference.

Reported per position: max_abs_error, mean_abs_error, top-1 agreement,
top-k agreement. Acceptance gates (v0_scope.md): bf16-tolerance bands on
logits + 100% greedy top-1 agreement over the teacher-forced window.
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="ocat-compare", description=__doc__)
    parser.add_argument("--reference", required=True, help="golden .npz")
    parser.add_argument("--candidate", required=True, help="ocat dump .npz")
    parser.add_argument("--atol", type=float, default=None)
    args = parser.parse_args()

    raise NotImplementedError(f"ocat-compare: not implemented (M0); args={args}")


if __name__ == "__main__":
    main()
