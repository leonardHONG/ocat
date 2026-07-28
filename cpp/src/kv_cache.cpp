#include "ocat/kv_cache.h"

#include <stdexcept>

namespace ocat {

struct KVCacheManager::Impl {};

KVCacheManager::KVCacheManager(const KVCacheConfig & /*config*/,
                               const EngineLimits & /*limits*/,
                               MemoryPool & /*pool*/) {
  throw std::runtime_error("ocat::KVCacheManager is unavailable");
}

KVCacheManager::~KVCacheManager() = default;

const KVCacheLayoutPlan &KVCacheManager::layout_plan() const {
  throw std::runtime_error("ocat::KVCacheManager::layout_plan is unavailable");
}

bool KVCacheManager::allocate(RequestId /*id*/, int /*num_new_tokens*/) {
  throw std::runtime_error("ocat::KVCacheManager::allocate is unavailable");
}

void KVCacheManager::free(RequestId /*id*/) {}

int KVCacheManager::num_free_blocks() const { return 0; }

const std::vector<int32_t> &KVCacheManager::block_table(
    RequestId /*id*/) const {
  throw std::runtime_error("ocat::KVCacheManager::block_table is unavailable");
}

const int32_t *KVCacheManager::device_block_tables() const { return nullptr; }
const int32_t *KVCacheManager::device_seq_lens() const { return nullptr; }
const int32_t *KVCacheManager::device_slot_mapping() const { return nullptr; }

}  // namespace ocat
