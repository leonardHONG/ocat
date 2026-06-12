#pragma once

#include <cstdint>

#include "ocat/types.h"

namespace ocat::kernels {

// Reserved for M5: FP8 KV cache.
//
// Design constraints fixed now so the M2 pool layout doesn't break later:
//   - scale granularity: per [layer, block, kv_head] for both K and V
//   - scales colocated with the pool for attention-kernel locality
//   - quantization happens at KV append time; dequant inside attention
//   - K is harder than V (RoPE channel outliers) — the interface permits
//     asymmetric formats, e.g. finer K scales or bf16 K + fp8 V
//   - prefix-cache block hashes (post-M6) cover quantized payload + scales
//   - block eviction releases scales together with the block

// Append-time quantization into the FP8 KV pool. (signature stabilizes in M5)
void kv_append_quant_fp8(/* TODO(M5) */);

}  // namespace ocat::kernels
