#!/usr/bin/env bash
# Build from a Unix-like shell on Linux or WSL2.
# WSL2 builds are faster from ext4 than from /mnt.
set -euo pipefail
cd "$(dirname "$0")/.."

cmake -B build -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build build -j"$(nproc)"
