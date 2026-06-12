#pragma once

#include <cstdint>

#include "ocat/types.h"

namespace ocat::kernels {

// Kernel specializations register themselves per (arch, shape, dtype) key;
// the ExecutionPlanner resolves KernelPlan::fn through these lookups once at
// plan time — no dispatch branching in the hot path.
struct DecodeAttnDispatchKey {
  ArchFamily arch;
  int head_dim;
  int block_size;
  int num_q_heads;
  int num_kv_heads;
  int batch_bucket;
  DType q_dtype;
  DType kv_dtype;
};

using KernelFn = void (*)();

// Returns nullptr when no specialization exists; caller falls back to the
// generic path. Definitions land with the first kernel implementations (M1).
KernelFn lookup_decode_attn(const DecodeAttnDispatchKey& key);

}  // namespace ocat::kernels
