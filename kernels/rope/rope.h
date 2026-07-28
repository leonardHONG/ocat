#pragma once

#include <cstdint>

#include "ocat/model_spec.h"
#include "ocat/types.h"

namespace ocat::kernels {

// Applies NeoX-style rotary embedding to contiguous
// [token, head, head_dim] Q and K tensors in place.
void rope(void *q, void *k, const int32_t *positions, int tokens,
          int num_q_heads, int num_kv_heads, int head_dim,
          const RopeConfig &rope_config, DType dtype, Stream stream);

}  // namespace ocat::kernels
