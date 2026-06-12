#pragma once

#include "ocat/types.h"

namespace ocat::kernels {

// y = rmsnorm(x) * w
void rmsnorm(void* y, const void* x, const void* w, int rows, int hidden,
             float eps, DType dtype, Stream stream);

// Fused residual variant: residual += x; y = rmsnorm(residual) * w.
// Saves one full activation round-trip per layer.
void rmsnorm_residual(void* y, void* residual, const void* x, const void* w,
                      int rows, int hidden, float eps, DType dtype,
                      Stream stream);

// Qwen3 per-head q/k norm: RMSNorm over head_dim for each head, in place.
void qk_norm(void* qk, const void* w, int tokens, int num_heads, int head_dim,
             float eps, DType dtype, Stream stream);

}  // namespace ocat::kernels
