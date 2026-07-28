#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "ocat/kv_layout.h"
#include "ocat/memory_pool.h"
#include "ocat/types.h"

namespace ocat {

struct KVBlockMeta {
  int32_t block_id = -1;
  int32_t ref_count = 0;
  int16_t num_tokens = 0;
  int16_t flags = 0;
  uint64_t prefix_hash = 0;
};

struct KVCacheConfig {
  KVBackend backend = KVBackend::kPagedNHD;
  KVLayout layout = KVLayout::kNHD;
  int block_size = 16;
  int num_layers = 0;
  int num_kv_heads = 0;
  int head_dim = 0;
  DType kv_dtype = DType::kBF16;
  bool has_scale = false;
  ScaleGranularity scale_granularity = ScaleGranularity::kPerBlockPerKVHead;
  int64_t pool_bytes = 0;
};

class KVCacheManager {
 public:
  KVCacheManager(const KVCacheConfig &config, const EngineLimits &limits,
                 MemoryPool &pool);
  ~KVCacheManager();
  KVCacheManager(const KVCacheManager &) = delete;
  KVCacheManager &operator=(const KVCacheManager &) = delete;

  const KVCacheLayoutPlan &layout_plan() const;

  bool allocate(RequestId id, int num_new_tokens);
  void free(RequestId id);

  int num_free_blocks() const;
  const std::vector<int32_t> &block_table(RequestId id) const;

  const int32_t *device_block_tables() const;
  const int32_t *device_seq_lens() const;
  const int32_t *device_slot_mapping() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ocat
