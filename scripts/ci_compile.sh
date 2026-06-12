#!/usr/bin/env bash
# Compile-only CI gate. Runs on GPU-less runners: pure C++ build plus Python
# byte-compilation. CUDA correctness lives in prepush_gpu.sh.
set -euo pipefail
cd "$(dirname "$0")/.."

cmake -B build-ci -DCMAKE_BUILD_TYPE=Release -DOCAT_ENABLE_CUDA=OFF
cmake --build build-ci -j"$(nproc)"

python3 -m compileall -q python tests
