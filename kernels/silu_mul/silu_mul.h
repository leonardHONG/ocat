#pragma once

#include "ocat/types.h"

namespace ocat::kernels {

// out[i] = silu(gate[i]) * up[i], reading the fused [gate; up] projection
// output: gate_up is [rows, 2 * intermediate].
void silu_mul(void* out, const void* gate_up, int rows, int intermediate,
              DType dtype, Stream stream);

}  // namespace ocat::kernels
