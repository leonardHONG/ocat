#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

find cpp kernels -name '*.h' -o -name '*.cpp' -o -name '*.cu' -o -name '*.cuh' \
  | xargs clang-format -i

if command -v ruff >/dev/null 2>&1; then
  ruff format python tests
  ruff check --fix python tests
fi
