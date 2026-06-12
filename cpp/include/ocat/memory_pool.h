#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "ocat/types.h"

namespace ocat {

// Logical arenas inside one upfront device allocation. Steady-state
// invariant: no cudaMalloc/cudaFree after engine init.
enum class Arena : uint8_t {
  kWeights,
  kActivations,   // ping-pong buffers
  kKVCache,
  kWorkspace,     // cuBLASLt workspace etc., fixed at warmup for graph safety
  kGraphStatic,   // CUDA-graph static input/output buffers
  kMetadata,      // block tables, seq lens, sampling params (fixed addresses)
};

struct MemoryPoolConfig {
  int device = 0;
  int64_t weight_bytes = 0;
  int64_t activation_bytes = 0;
  int64_t kv_pool_bytes = 0;
  int64_t workspace_bytes = 0;
  int64_t graph_static_bytes = 0;
  int64_t metadata_bytes = 0;
  int64_t pinned_host_bytes = 0;  // async token/metadata staging
};

class MemoryPool {
 public:
  explicit MemoryPool(const MemoryPoolConfig& config);
  ~MemoryPool();
  MemoryPool(const MemoryPool&) = delete;
  MemoryPool& operator=(const MemoryPool&) = delete;

  // Bump allocation within an arena. Alignment defaults to 256B.
  void* allocate(Arena arena, size_t bytes, size_t alignment = 256);
  void* allocate_pinned(size_t bytes, size_t alignment = 256);

  // Rewind an arena's bump pointer (e.g. activation ping-pong between steps).
  void reset(Arena arena);

  size_t used(Arena arena) const;
  size_t capacity(Arena arena) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ocat
