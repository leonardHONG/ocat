#!/usr/bin/env bash
# Build under WSL2/Linux. Windows-native builds are a non-goal (docs/non_goals.md).
# Tip: clone the repo into WSL ext4 — building from /mnt/d is several times slower.
set -euo pipefail
cd "$(dirname "$0")/.."

cmake -B build -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build build -j"$(nproc)"
