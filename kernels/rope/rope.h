#pragma once

#include <cstdint>

#include "ocat/model_spec.h"
#include "ocat/types.h"

namespace ocat::kernels {

// In-place rotary embedding on q and k. `positions` lives in the Metadata
// arena at a fixed device address, so the call is graph-safe. Handles
// NeoX-style interleaving and linear / NTK / Llama3 / YaRN scaling per
// RopeConfig.
void rope(void* q, void* k, const int32_t* positions, int tokens,
          int num_q_heads, int num_kv_heads, int head_dim,
          const RopeConfig& rope_config, DType dtype, Stream stream);

}  // namespace ocat::kernels
