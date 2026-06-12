#!/usr/bin/env bash
# Local pre-push gate on a GPU machine. CI has no GPU, so this is the real
# correctness gate: full CUDA build, unit tests, then golden compare against
# the HF fp32 reference.
set -euo pipefail
cd "$(dirname "$0")/.."

cmake -B build -DCMAKE_BUILD_TYPE=Release -DOCAT_BUILD_TESTS=ON
cmake --build build -j"$(nproc)"

# TODO(M1): ctest --test-dir build
# TODO(M1): python -m pytest tests/python
# TODO(M1): teacher-forced compare against golden/ (see docs/adr/003)
echo "prepush_gpu: build OK (test gates land with M1)"
