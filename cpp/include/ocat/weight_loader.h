#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

#include "ocat/memory_pool.h"
#include "ocat/types.h"
#include "ocat/weight_plan.h"

namespace ocat {

struct WeightLoaderConfig {
  size_t staging_buffer_bytes = 64ULL * 1024 * 1024;
};

struct DeviceWeightView {
  void *data = nullptr;
  size_t size_bytes = 0;
  DType dtype = DType::kBF16;
  TensorLayout layout = TensorLayout::kRowMajor;
};

class DeviceWeights {
 public:
  void *base() const noexcept;
  size_t size_bytes() const noexcept;
  const WeightPlacementPlan &placement() const noexcept;

  std::optional<DeviceWeightView> find(WeightRole role, int layer = -1) const;

 private:
  void *base_ = nullptr;
  size_t size_bytes_ = 0;
  WeightPlacementPlan placement_;
  std::shared_ptr<MemoryPool> owner_;

  friend class WeightLoader;
};

class WeightLoader {
 public:
  explicit WeightLoader(WeightLoaderConfig config = {});

  DeviceWeights load(const WeightPlacementPlan &plan,
                     std::shared_ptr<MemoryPool> pool) const;

 private:
  WeightLoaderConfig config_;
};

}  // namespace ocat
