#include "ocat/memory_pool.h"

#include <stdexcept>

namespace ocat {

struct MemoryPool::Impl {};  // TODO(M1)

MemoryPool::MemoryPool(const MemoryPoolConfig& /*config*/) {
  throw std::runtime_error("ocat::MemoryPool: not implemented (M1)");
}

MemoryPool::~MemoryPool() = default;

void* MemoryPool::allocate(Arena /*arena*/, size_t /*bytes*/,
                           size_t /*alignment*/) {
  throw std::runtime_error("ocat::MemoryPool::allocate: not implemented (M1)");
}

void* MemoryPool::allocate_pinned(size_t /*bytes*/, size_t /*alignment*/) {
  throw std::runtime_error(
      "ocat::MemoryPool::allocate_pinned: not implemented (M1)");
}

void MemoryPool::reset(Arena /*arena*/) {}

size_t MemoryPool::used(Arena /*arena*/) const { return 0; }

size_t MemoryPool::capacity(Arena /*arena*/) const { return 0; }

}  // namespace ocat
