#!/usr/bin/env bash
# Verify every public header compiles standalone.
set -euo pipefail
cd "$(dirname "$0")/.."

for h in cpp/include/ocat/*.h kernels/include/ocat/kernels/*.h \
         kernels/rmsnorm/*.h kernels/rope/*.h kernels/silu_mul/*.h \
         kernels/attention/*.h kernels/sampling/*.h kernels/quant/*.h; do
  echo "#include \"$h\"" | g++ -std=c++20 -fsyntax-only \
    -Icpp/include -Ikernels/include -I. -x c++ - \
    || { echo "FAIL: $h"; exit 1; }
done
echo "all headers OK"
