#include "ocat/weight_plan.h"

#include <algorithm>
#include <bit>
#include <limits>
#include <map>
#include <stdexcept>

namespace ocat {
namespace {

uint64_t align_up(uint64_t value, uint32_t alignment) {
  const uint64_t mask = static_cast<uint64_t>(alignment) - 1;
  if (value > std::numeric_limits<uint64_t>::max() - mask) {
    throw ArtifactError("weight arena size overflow");
  }
  return (value + mask) & ~mask;
}

}  // namespace

std::optional<DeviceWeightSlice> WeightPlacementPlan::find(WeightRole role,
                                                           int layer) const {
  for (const DeviceWeightSlice &weight : weights) {
    if (weight.role == role && weight.layer == layer) return weight;
  }
  return std::nullopt;
}

std::optional<DeviceWeightSlice> WeightPlacementPlan::find(
    const std::string &semantic_name) const {
  for (const DeviceWeightSlice &weight : weights) {
    if (weight.semantic_name == semantic_name) return weight;
  }
  return std::nullopt;
}

ModelArtifact WeightPlacementPlan::as_model_artifact(
    const std::string &artifact_path) const {
  if (arena_bytes > std::numeric_limits<size_t>::max()) {
    throw ArtifactError("weight arena size exceeds host size_t");
  }
  ModelArtifact result;
  result.path = artifact_path;
  result.weight_bytes = static_cast<size_t>(arena_bytes);
  result.weights.reserve(weights.size());
  for (const DeviceWeightSlice &weight : weights) {
    if (weight.offset_bytes > std::numeric_limits<size_t>::max() ||
        weight.size_bytes > std::numeric_limits<size_t>::max()) {
      throw ArtifactError("device weight slice exceeds host size_t");
    }
    result.weights.push_back(WeightSlice{
        weight.role, weight.layer, static_cast<size_t>(weight.offset_bytes),
        static_cast<size_t>(weight.size_bytes), weight.dtype});
  }
  return result;
}

WeightPlacementPlan make_weight_placement_plan(
    const ValidatedArtifact &artifact, uint32_t alignment) {
  if (alignment == 0 || !std::has_single_bit(alignment)) {
    throw ArtifactError("weight alignment must be a non-zero power of two");
  }
  if (alignment > 256) {
    throw ArtifactError("weight alignment exceeds the device arena guarantee");
  }

  std::vector<const ArtifactTensor *> physical;
  std::vector<const ArtifactTensor *> aliases;
  for (const ArtifactTensor &tensor : artifact.tensors()) {
    if (tensor.alias_of.has_value()) {
      aliases.push_back(&tensor);
    } else {
      if (!tensor.source.has_value() || tensor.source->file == nullptr ||
          tensor.source->file_id == kInvalidArtifactFileId ||
          tensor.source->size_bytes == 0) {
        throw ArtifactError("physical tensor has no validated source: " +
                            tensor.semantic_name);
      }
      physical.push_back(&tensor);
    }
  }
  const auto name_order = [](const ArtifactTensor *left,
                             const ArtifactTensor *right) {
    return left->semantic_name < right->semantic_name;
  };
  std::sort(physical.begin(), physical.end(), name_order);
  std::sort(aliases.begin(), aliases.end(), name_order);

  WeightPlacementPlan result;
  result.alignment = alignment;
  std::map<std::string, DeviceWeightSlice, std::less<>> placed;
  uint64_t cursor = 0;
  for (size_t index = 0; index < physical.size(); ++index) {
    if (index > std::numeric_limits<uint32_t>::max()) {
      throw ArtifactError("too many physical weight tensors");
    }
    const ArtifactTensor &tensor = *physical[index];
    cursor = align_up(cursor, alignment);
    if (tensor.source->size_bytes >
        std::numeric_limits<uint64_t>::max() - cursor) {
      throw ArtifactError("weight arena size overflow");
    }

    DeviceWeightSlice slice;
    slice.semantic_name = tensor.semantic_name;
    slice.role = tensor.role;
    slice.layer = tensor.layer;
    slice.physical_storage = static_cast<uint32_t>(index);
    slice.offset_bytes = cursor;
    slice.size_bytes = tensor.source->size_bytes;
    slice.alignment = alignment;
    slice.dtype = tensor.dtype;
    slice.shape = tensor.shape;
    slice.layout = tensor.layout;
    placed.emplace(slice.semantic_name, slice);

    WeightMaterialization materialization;
    materialization.kind = WeightMaterializationKind::kDirectCopy;
    materialization.semantic_name = tensor.semantic_name;
    materialization.canonical_name = tensor.semantic_name;
    materialization.physical_storage = slice.physical_storage;
    materialization.source = tensor.source;
    materialization.device_offset_bytes = slice.offset_bytes;
    materialization.size_bytes = slice.size_bytes;
    result.materializations.push_back(std::move(materialization));
    cursor += tensor.source->size_bytes;
  }

  for (const ArtifactTensor *tensor : aliases) {
    const auto target = placed.find(*tensor->alias_of);
    if (target == placed.end()) {
      throw ArtifactError("alias target has no device placement: " +
                          *tensor->alias_of);
    }
    DeviceWeightSlice slice = target->second;
    slice.semantic_name = tensor->semantic_name;
    slice.role = tensor->role;
    slice.layer = tensor->layer;
    placed.emplace(slice.semantic_name, slice);

    WeightMaterialization materialization;
    materialization.kind = WeightMaterializationKind::kAlias;
    materialization.semantic_name = tensor->semantic_name;
    materialization.canonical_name = *tensor->alias_of;
    materialization.physical_storage = slice.physical_storage;
    materialization.device_offset_bytes = slice.offset_bytes;
    materialization.size_bytes = slice.size_bytes;
    result.materializations.push_back(std::move(materialization));
  }

  result.arena_bytes = align_up(cursor, alignment);
  result.weights.reserve(placed.size());
  for (auto &[name, slice] : placed) {
    static_cast<void>(name);
    result.weights.push_back(std::move(slice));
  }
  return result;
}

}  // namespace ocat
