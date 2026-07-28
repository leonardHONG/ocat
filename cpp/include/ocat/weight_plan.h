#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "ocat/artifact_loader.h"

namespace ocat {

struct DeviceWeightSlice {
  std::string semantic_name;
  WeightRole role = WeightRole::kTokenEmbedding;
  int layer = -1;
  uint32_t physical_storage = 0;
  uint64_t offset_bytes = 0;
  uint64_t size_bytes = 0;
  uint32_t alignment = 256;
  DType dtype = DType::kBF16;
  std::vector<int64_t> shape;
  TensorLayout layout = TensorLayout::kRowMajor;
};

enum class WeightMaterializationKind : uint8_t {
  kDirectCopy,
  kAlias,
};

struct WeightMaterialization {
  WeightMaterializationKind kind = WeightMaterializationKind::kDirectCopy;
  std::string semantic_name;
  std::string canonical_name;
  uint32_t physical_storage = 0;
  std::optional<SourceSlice> source;
  uint64_t device_offset_bytes = 0;
  uint64_t size_bytes = 0;
};

struct WeightPlacementPlan {
  uint64_t arena_bytes = 0;
  uint32_t alignment = 256;
  std::vector<DeviceWeightSlice> weights;
  std::vector<WeightMaterialization> materializations;

  std::optional<DeviceWeightSlice> find(WeightRole role, int layer = -1) const;
  std::optional<DeviceWeightSlice> find(const std::string &semantic_name) const;
  ModelArtifact as_model_artifact(const std::string &artifact_path) const;
};

WeightPlacementPlan make_weight_placement_plan(
    const ValidatedArtifact &artifact, uint32_t alignment = 256);

}  // namespace ocat
