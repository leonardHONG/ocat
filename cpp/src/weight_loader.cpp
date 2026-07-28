#include "ocat/weight_loader.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>

#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
#include <cuda_runtime_api.h>
#endif

namespace ocat {
namespace {

#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
void check_cuda(cudaError_t status, const char *operation) {
  if (status == cudaSuccess) return;
  std::ostringstream message;
  message << operation << " failed: " << cudaGetErrorString(status) << " ("
          << static_cast<int>(status) << ")";
  throw std::runtime_error(message.str());
}

class TransferResources {
 public:
  TransferResources(int device, size_t staging_bytes) {
    check_cuda(cudaSetDevice(device), "cudaSetDevice");
    check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
               "cudaStreamCreateWithFlags");
    try {
      for (auto &slot : slots_) {
        check_cuda(
            cudaHostAlloc(&slot.data, staging_bytes, cudaHostAllocPortable),
            "cudaHostAlloc");
        check_cuda(
            cudaEventCreateWithFlags(&slot.reusable, cudaEventDisableTiming),
            "cudaEventCreateWithFlags");
      }
      check_cuda(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming),
                 "cudaEventCreateWithFlags");
    } catch (...) {
      release();
      throw;
    }
  }

  ~TransferResources() { release(); }

  TransferResources(const TransferResources &) = delete;
  TransferResources &operator=(const TransferResources &) = delete;

  struct Slot {
    void *data = nullptr;
    cudaEvent_t reusable = nullptr;
    bool in_flight = false;
  };

  Slot &slot(size_t index) { return slots_[index]; }
  cudaStream_t stream() const { return stream_; }
  cudaEvent_t ready() const { return ready_; }

 private:
  void release() noexcept {
    if (stream_ != nullptr) cudaStreamSynchronize(stream_);
    if (ready_ != nullptr) cudaEventDestroy(ready_);
    for (auto &slot : slots_) {
      if (slot.reusable != nullptr) cudaEventDestroy(slot.reusable);
      if (slot.data != nullptr) cudaFreeHost(slot.data);
    }
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
    ready_ = nullptr;
    stream_ = nullptr;
  }

  std::array<Slot, 2> slots_{};
  cudaStream_t stream_ = nullptr;
  cudaEvent_t ready_ = nullptr;
};
#endif

size_t checked_size(uint64_t value, const char *field) {
  if (value > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    throw std::overflow_error(std::string(field) + " exceeds size_t");
  }
  return static_cast<size_t>(value);
}

uint64_t checked_add(uint64_t lhs, uint64_t rhs, const char *field) {
  if (rhs > std::numeric_limits<uint64_t>::max() - lhs) {
    throw std::overflow_error(std::string(field) + " overflow");
  }
  return lhs + rhs;
}

void validate_plan(const WeightPlacementPlan &plan) {
  if (plan.arena_bytes == 0) {
    throw std::invalid_argument("weight placement arena is empty");
  }
  for (const auto &operation : plan.materializations) {
    if (operation.kind == WeightMaterializationKind::kAlias) {
      if (operation.source.has_value()) {
        throw std::invalid_argument(
            "alias materialization must not have a source");
      }
      continue;
    }
    if (!operation.source.has_value() || operation.source->file == nullptr) {
      throw std::invalid_argument(
          "direct-copy materialization has no source file");
    }
    if (operation.size_bytes == 0 ||
        operation.source->size_bytes != operation.size_bytes) {
      throw std::invalid_argument(
          "direct-copy materialization size is invalid");
    }
    if (operation.device_offset_bytes > plan.arena_bytes ||
        operation.size_bytes >
            plan.arena_bytes - operation.device_offset_bytes) {
      throw std::invalid_argument(
          "direct-copy materialization exceeds the weight arena");
    }
  }
}

}  // namespace

void *DeviceWeights::base() const noexcept { return base_; }

size_t DeviceWeights::size_bytes() const noexcept { return size_bytes_; }

const WeightPlacementPlan &DeviceWeights::placement() const noexcept {
  return placement_;
}

std::optional<DeviceWeightView> DeviceWeights::find(WeightRole role,
                                                    int layer) const {
  const auto weight = placement_.find(role, layer);
  if (!weight.has_value()) return std::nullopt;
  const size_t offset = checked_size(weight->offset_bytes, "weight offset");
  const size_t bytes = checked_size(weight->size_bytes, "weight size");
  if (offset > size_bytes_ || bytes > size_bytes_ - offset) {
    throw std::logic_error("device weight lies outside its arena");
  }
  return DeviceWeightView{
      static_cast<std::byte *>(base_) + offset,
      bytes,
      weight->dtype,
      weight->layout,
  };
}

WeightLoader::WeightLoader(WeightLoaderConfig config) : config_(config) {
  if (config_.staging_buffer_bytes == 0) {
    throw std::invalid_argument("weight staging buffer size must be positive");
  }
}

DeviceWeights WeightLoader::load(const WeightPlacementPlan &plan,
                                 std::shared_ptr<MemoryPool> pool) const {
  if (pool == nullptr) {
    throw std::invalid_argument("weight loader requires a memory pool");
  }
  validate_plan(plan);
  const size_t arena_bytes = checked_size(plan.arena_bytes, "weight arena");
  DeviceWeights loaded;
  loaded.size_bytes_ = arena_bytes;
  loaded.placement_ = plan;
  loaded.placement_.materializations.clear();
  loaded.owner_ = pool;

  const size_t checkpoint = pool->used(Arena::kWeights);
  void *destination = nullptr;
  try {
    destination = pool->allocate(Arena::kWeights, arena_bytes, plan.alignment);
#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
    TransferResources transfer(pool->device(), config_.staging_buffer_bytes);
    size_t chunk_index = 0;
    for (const auto &operation : plan.materializations) {
      if (operation.kind == WeightMaterializationKind::kAlias) continue;
      const SourceSlice &source = *operation.source;
      uint64_t copied = 0;
      while (copied < operation.size_bytes) {
        auto &slot = transfer.slot(chunk_index % 2);
        if (slot.in_flight) {
          check_cuda(cudaEventSynchronize(slot.reusable),
                     "cudaEventSynchronize(staging)");
        }
        const uint64_t remaining = operation.size_bytes - copied;
        const size_t bytes = static_cast<size_t>(
            std::min<uint64_t>(remaining, config_.staging_buffer_bytes));
        source.file->read_exact(
            checked_add(source.absolute_file_offset, copied,
                        "source copy offset"),
            std::span<std::byte>(static_cast<std::byte *>(slot.data), bytes));
        const uint64_t destination_offset = checked_add(
            operation.device_offset_bytes, copied, "device copy offset");
        check_cuda(
            cudaMemcpyAsync(
                static_cast<std::byte *>(destination) +
                    checked_size(destination_offset, "device copy offset"),
                slot.data, bytes, cudaMemcpyHostToDevice, transfer.stream()),
            "cudaMemcpyAsync(weights)");
        check_cuda(cudaEventRecord(slot.reusable, transfer.stream()),
                   "cudaEventRecord(staging)");
        slot.in_flight = true;
        copied += bytes;
        ++chunk_index;
      }
    }
    check_cuda(cudaEventRecord(transfer.ready(), transfer.stream()),
               "cudaEventRecord(weights_ready)");
    check_cuda(cudaEventSynchronize(transfer.ready()),
               "cudaEventSynchronize(weights_ready)");
#else
    (void)destination;
    throw std::runtime_error("WeightLoader requires a CUDA-enabled ocat build");
#endif
  } catch (...) {
    pool->rewind(Arena::kWeights, checkpoint);
    throw;
  }
  loaded.base_ = destination;
  return loaded;
}

}  // namespace ocat
