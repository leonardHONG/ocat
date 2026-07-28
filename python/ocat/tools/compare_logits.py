"""Compare numeric arrays in two NumPy reference dumps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load_arrays(path: Path) -> dict[str, Any]:
    try:
        import numpy as np
    except ImportError as error:
        raise RuntimeError("ocat-compare requires NumPy") from error
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.ndarray):
        return {"array": loaded}
    try:
        return {key: loaded[key] for key in loaded.files}
    finally:
        loaded.close()


def _metrics(reference: Any, candidate: Any, top_k: int) -> dict[str, Any]:
    import numpy as np

    if reference.shape != candidate.shape:
        raise ValueError(
            f"shape mismatch: reference={reference.shape}, candidate={candidate.shape}"
        )
    if not np.issubdtype(reference.dtype, np.number) or not np.issubdtype(
        candidate.dtype, np.number
    ):
        raise ValueError("arrays must have numeric dtypes")
    reference_f64 = reference.astype(np.float64, copy=False)
    candidate_f64 = candidate.astype(np.float64, copy=False)
    absolute = np.abs(reference_f64 - candidate_f64)
    result: dict[str, Any] = {
        "shape": list(reference.shape),
        "max_abs_error": float(absolute.max(initial=0.0)),
        "mean_abs_error": float(absolute.mean()) if absolute.size else 0.0,
    }
    if reference.ndim > 0 and reference.shape[-1] > 1:
        reference_top1 = np.argmax(reference_f64, axis=-1)
        candidate_top1 = np.argmax(candidate_f64, axis=-1)
        result["top1_agreement"] = float(np.mean(reference_top1 == candidate_top1))
        width = min(top_k, reference.shape[-1])
        reference_topk = np.argpartition(reference_f64, -width, axis=-1)[..., -width:]
        candidate_topk = np.argpartition(candidate_f64, -width, axis=-1)[..., -width:]
        matches = np.all(
            np.sort(reference_topk, axis=-1) == np.sort(candidate_topk, axis=-1),
            axis=-1,
        )
        result[f"top{width}_set_agreement"] = float(np.mean(matches))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(prog="ocat-compare", description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--atol", type=float, default=2e-2)
    parser.add_argument("--rtol", type=float, default=2e-2)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    if args.atol < 0.0 or args.rtol < 0.0 or args.top_k <= 0:
        parser.error("tolerances must be non-negative and top-k must be positive")
    reference = _load_arrays(args.reference)
    candidate = _load_arrays(args.candidate)
    if set(reference) != set(candidate):
        missing = sorted(set(reference) - set(candidate))
        extra = sorted(set(candidate) - set(reference))
        raise SystemExit(f"array key mismatch: missing={missing}, extra={extra}")

    import numpy as np

    report: dict[str, Any] = {}
    failures: list[str] = []
    for key in sorted(reference):
        try:
            report[key] = _metrics(reference[key], candidate[key], args.top_k)
            if not np.allclose(
                reference[key],
                candidate[key],
                atol=args.atol,
                rtol=args.rtol,
                equal_nan=False,
            ):
                failures.append(key)
        except ValueError as error:
            report[key] = {"error": str(error)}
            failures.append(key)
    print(json.dumps(report, indent=2, sort_keys=True))
    if failures:
        raise SystemExit("comparison failed for: " + ", ".join(failures))


if __name__ == "__main__":
    main()
