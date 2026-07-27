#pragma once

#include <cstddef>
#include <cstdint>

#include "ocat/types.h"

namespace ocat {

enum class KVLayout : uint8_t {
  kNHD,      // [block, token, kv_head, head_dim]
  kHND,      // [block, kv_head, token, head_dim]
  kXPacked,  // internal experimental layout
};

enum class KVBackend : uint8_t {
  kContiguousDebug,
  kPagedNHD,
  kPagedHND,
  kPagedXPackedExperimental,
};

enum class ScaleGranularity : uint8_t {
  kNone,
  kPerBlockPerKVHead,
};

struct KVLayoutPlan {
  KVBackend backend = KVBackend::kPagedNHD;
  KVLayout layout = KVLayout::kNHD;
  DType kv_dtype = DType::kBF16;
  DType scale_dtype = DType::kF32;
  ScaleGranularity scale_granularity =
      ScaleGranularity::kPerBlockPerKVHead;

  int block_size = 16;
  int max_blocks_per_request = 0;
  int64_t pool_bytes = 0;

  size_t k_base_offset = 0;
  size_t v_base_offset = 0;
  size_t k_scale_base_offset = 0;
  size_t v_scale_base_offset = 0;
  size_t block_stride_bytes = 0;
  size_t scale_stride_bytes = 0;
};

using KVCacheLayoutPlan = KVLayoutPlan;

}  // namespace ocat
