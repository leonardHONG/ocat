#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "ocat/types.h"

namespace ocat {

enum class WeightRole : uint8_t {
  kTokenEmbedding,
  kInputNorm,
  kQkv,
  kQkvBias,
  kQNorm,
  kKNorm,
  kOProj,
  kPostAttentionNorm,
  kGateUp,
  kDown,
  kFinalNorm,
  kLmHead,
};

struct WeightSlice {
  WeightRole role = WeightRole::kTokenEmbedding;
  int layer = -1;
  size_t offset_bytes = 0;
  size_t size_bytes = 0;
  DType dtype = DType::kBF16;
};

struct ModelArtifact {
  std::string path;
  size_t weight_bytes = 0;
  std::vector<WeightSlice> weights;

  std::optional<WeightSlice> find(WeightRole role, int layer = -1) const {
    for (const auto& weight : weights) {
      if (weight.role == role && weight.layer == layer) return weight;
    }
    return std::nullopt;
  }
};

}  // namespace ocat
