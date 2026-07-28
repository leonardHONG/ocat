#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "ocat/types.h"

namespace ocat {

enum class Arena : uint8_t {
  kWeights,
  kActivations,
  kKVCache,
  kWorkspace,
  kGraphStatic,
  kMetadata,
};

struct MemoryPoolConfig {
  int device = 0;
  int64_t weight_bytes = 0;
  int64_t activation_bytes = 0;
  int64_t kv_pool_bytes = 0;
  int64_t workspace_bytes = 0;
  int64_t graph_static_bytes = 0;
  int64_t metadata_bytes = 0;
  int64_t pinned_host_bytes = 0;
};

class WeightLoader;

class MemoryPool {
 public:
  explicit MemoryPool(const MemoryPoolConfig &config);
  ~MemoryPool();
  MemoryPool(const MemoryPool &) = delete;
  MemoryPool &operator=(const MemoryPool &) = delete;

  void *allocate(Arena arena, size_t bytes, size_t alignment = 256);
  void *allocate_pinned(size_t bytes, size_t alignment = 256);

  void reset(Arena arena);

  int device() const noexcept;
  size_t used(Arena arena) const;
  size_t capacity(Arena arena) const;

 private:
  void rewind(Arena arena, size_t checkpoint);

  struct Impl;
  std::unique_ptr<Impl> impl_;

  friend class WeightLoader;
};

}  // namespace ocat
