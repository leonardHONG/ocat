#include "ocat/kv_cache.h"

#include <stdexcept>

namespace ocat {

struct KVCacheManager::Impl {};  // TODO(M1 contiguous / M2 paged)

KVCacheManager::KVCacheManager(const KVCacheConfig& /*config*/,
                               const EngineLimits& /*limits*/,
                               MemoryPool& /*pool*/) {
  throw std::runtime_error("ocat::KVCacheManager: not implemented (M1)");
}

KVCacheManager::~KVCacheManager() = default;

const KVCacheLayoutPlan& KVCacheManager::layout_plan() const {
  throw std::runtime_error(
      "ocat::KVCacheManager::layout_plan: not implemented (M2)");
}

bool KVCacheManager::allocate(RequestId /*id*/, int /*num_new_tokens*/) {
  throw std::runtime_error(
      "ocat::KVCacheManager::allocate: not implemented (M1)");
}

void KVCacheManager::free(RequestId /*id*/) {}

int KVCacheManager::num_free_blocks() const { return 0; }

const std::vector<int32_t>& KVCacheManager::block_table(
    RequestId /*id*/) const {
  throw std::runtime_error(
      "ocat::KVCacheManager::block_table: not implemented (M2)");
}

const int32_t* KVCacheManager::device_block_tables() const { return nullptr; }
const int32_t* KVCacheManager::device_seq_lens() const { return nullptr; }
const int32_t* KVCacheManager::device_slot_mapping() const { return nullptr; }

}  // namespace ocat
