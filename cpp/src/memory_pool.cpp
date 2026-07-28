#include "ocat/memory_pool.h"

#include <array>
#include <cstddef>
#include <limits>
#include <sstream>
#include <stdexcept>

#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
#include <cuda_runtime_api.h>
#endif

namespace ocat {
namespace {

constexpr size_t kArenaCount = 6;
constexpr size_t kArenaAlignment = 256;

size_t arena_index(Arena arena) {
  const size_t index = static_cast<size_t>(arena);
  if (index >= kArenaCount) {
    throw std::invalid_argument("invalid memory arena");
  }
  return index;
}

size_t checked_size(int64_t value, const char *name) {
  if (value < 0) {
    throw std::invalid_argument(std::string(name) + " must not be negative");
  }
  if (static_cast<uint64_t>(value) >
      static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    throw std::overflow_error(std::string(name) + " exceeds size_t");
  }
  return static_cast<size_t>(value);
}

size_t align_up(size_t value, size_t alignment) {
  if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
    throw std::invalid_argument("memory alignment must be a power of two");
  }
  const size_t mask = alignment - 1;
  if (value > std::numeric_limits<size_t>::max() - mask) {
    throw std::overflow_error("memory alignment overflow");
  }
  return (value + mask) & ~mask;
}

size_t aligned_offset(const std::byte *base, size_t used, size_t alignment) {
  if (base == nullptr) return align_up(used, alignment);
  const uintptr_t address = reinterpret_cast<uintptr_t>(base);
  if (used > std::numeric_limits<uintptr_t>::max() - address) {
    throw std::overflow_error("memory address overflow");
  }
  const uintptr_t current = address + used;
  const uintptr_t aligned = align_up(current, alignment);
  return static_cast<size_t>(aligned - address);
}

size_t checked_add(size_t lhs, size_t rhs, const char *name) {
  if (rhs > std::numeric_limits<size_t>::max() - lhs) {
    throw std::overflow_error(std::string(name) + " size overflow");
  }
  return lhs + rhs;
}

#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
void check_cuda(cudaError_t status, const char *operation) {
  if (status == cudaSuccess) return;
  std::ostringstream message;
  message << operation << " failed: " << cudaGetErrorString(status) << " ("
          << static_cast<int>(status) << ")";
  throw std::runtime_error(message.str());
}
#endif

}  // namespace

struct MemoryPool::Impl {
  struct ArenaState {
    std::byte *base = nullptr;
    size_t capacity = 0;
    size_t used = 0;
  };

  int device = 0;
  void *device_allocation = nullptr;
  size_t device_allocation_bytes = 0;
  std::array<ArenaState, kArenaCount> arenas{};

  void *pinned_allocation = nullptr;
  size_t pinned_capacity = 0;
  size_t pinned_used = 0;
};

MemoryPool::MemoryPool(const MemoryPoolConfig &config)
    : impl_(std::make_unique<Impl>()) {
  impl_->device = config.device;
  const std::array<size_t, kArenaCount> capacities = {
      checked_size(config.weight_bytes, "weight_bytes"),
      checked_size(config.activation_bytes, "activation_bytes"),
      checked_size(config.kv_pool_bytes, "kv_pool_bytes"),
      checked_size(config.workspace_bytes, "workspace_bytes"),
      checked_size(config.graph_static_bytes, "graph_static_bytes"),
      checked_size(config.metadata_bytes, "metadata_bytes"),
  };
  impl_->pinned_capacity =
      checked_size(config.pinned_host_bytes, "pinned_host_bytes");

  std::array<size_t, kArenaCount> offsets{};
  size_t total_bytes = 0;
  for (size_t index = 0; index < kArenaCount; ++index) {
    total_bytes = align_up(total_bytes, kArenaAlignment);
    offsets[index] = total_bytes;
    total_bytes =
        checked_add(total_bytes, capacities[index], "device allocation");
  }
  impl_->device_allocation_bytes = total_bytes;

#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
  check_cuda(cudaSetDevice(config.device), "cudaSetDevice");
  try {
    if (total_bytes != 0) {
      check_cuda(cudaMalloc(&impl_->device_allocation, total_bytes),
                 "cudaMalloc");
    }
    if (impl_->pinned_capacity != 0) {
      check_cuda(cudaHostAlloc(&impl_->pinned_allocation,
                               impl_->pinned_capacity, cudaHostAllocPortable),
                 "cudaHostAlloc");
    }
  } catch (...) {
    if (impl_->pinned_allocation != nullptr) {
      cudaFreeHost(impl_->pinned_allocation);
      impl_->pinned_allocation = nullptr;
    }
    if (impl_->device_allocation != nullptr) {
      cudaFree(impl_->device_allocation);
      impl_->device_allocation = nullptr;
    }
    throw;
  }
#else
  if (total_bytes != 0 || impl_->pinned_capacity != 0) {
    throw std::runtime_error("MemoryPool requires a CUDA-enabled ocat build");
  }
#endif

  auto *device_base = static_cast<std::byte *>(impl_->device_allocation);
  for (size_t index = 0; index < kArenaCount; ++index) {
    impl_->arenas[index].base =
        device_base == nullptr ? nullptr : device_base + offsets[index];
    impl_->arenas[index].capacity = capacities[index];
  }
}

MemoryPool::~MemoryPool() {
#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
  if (impl_ == nullptr) return;
  cudaSetDevice(impl_->device);
  if (impl_->pinned_allocation != nullptr) {
    cudaFreeHost(impl_->pinned_allocation);
  }
  if (impl_->device_allocation != nullptr) {
    cudaFree(impl_->device_allocation);
  }
#endif
}

void *MemoryPool::allocate(Arena arena, size_t bytes, size_t alignment) {
  if (bytes == 0) {
    throw std::invalid_argument("device allocation size must be positive");
  }
  auto &state = impl_->arenas[arena_index(arena)];
  const size_t offset = aligned_offset(state.base, state.used, alignment);
  const size_t end = checked_add(offset, bytes, "arena allocation");
  if (end > state.capacity) {
    throw std::bad_alloc();
  }
  state.used = end;
  return state.base + offset;
}

void *MemoryPool::allocate_pinned(size_t bytes, size_t alignment) {
  if (bytes == 0) {
    throw std::invalid_argument("pinned allocation size must be positive");
  }
  const size_t offset =
      aligned_offset(static_cast<const std::byte *>(impl_->pinned_allocation),
                     impl_->pinned_used, alignment);
  const size_t end = checked_add(offset, bytes, "pinned allocation");
  if (end > impl_->pinned_capacity) {
    throw std::bad_alloc();
  }
  impl_->pinned_used = end;
  return static_cast<std::byte *>(impl_->pinned_allocation) + offset;
}

void MemoryPool::reset(Arena arena) {
  if (arena != Arena::kActivations && arena != Arena::kWorkspace) {
    throw std::logic_error("only transient arenas can be reset");
  }
  impl_->arenas[arena_index(arena)].used = 0;
}

void MemoryPool::rewind(Arena arena, size_t checkpoint) {
  auto &state = impl_->arenas[arena_index(arena)];
  if (checkpoint > state.used) {
    throw std::invalid_argument(
        "memory checkpoint exceeds the arena allocation");
  }
  state.used = checkpoint;
}

int MemoryPool::device() const noexcept { return impl_->device; }

size_t MemoryPool::used(Arena arena) const {
  return impl_->arenas[arena_index(arena)].used;
}

size_t MemoryPool::capacity(Arena arena) const {
  return impl_->arenas[arena_index(arena)].capacity;
}

}  // namespace ocat
