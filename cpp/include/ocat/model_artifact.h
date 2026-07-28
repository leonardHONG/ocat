#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "ocat/types.h"

namespace ocat {

namespace artifact_internal {
class ArtifactDirectory;
}

using ArtifactFileId = uint32_t;
inline constexpr ArtifactFileId kInvalidArtifactFileId =
    static_cast<ArtifactFileId>(-1);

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

enum class TensorLayout : uint8_t {
  kRowMajor,
  kColumnMajor,
  kFusedQkvRowMajor,
  kFusedGateUpRowMajor,
};

class ArtifactFile {
 public:
  ~ArtifactFile();

  ArtifactFile(const ArtifactFile &) = delete;
  ArtifactFile &operator=(const ArtifactFile &) = delete;

  const std::string &relative_path() const noexcept;
  uint64_t size_bytes() const noexcept;
  bool same_physical_file(const ArtifactFile &other) const noexcept;
  void read_exact(uint64_t offset, std::span<std::byte> destination) const;

 private:
  struct Impl;

  explicit ArtifactFile(std::unique_ptr<Impl> impl);

  std::unique_ptr<Impl> impl_;

  friend class artifact_internal::ArtifactDirectory;
};

struct SourceSlice {
  ArtifactFileId file_id = kInvalidArtifactFileId;
  uint64_t absolute_file_offset = 0;
  uint64_t size_bytes = 0;
  std::shared_ptr<const ArtifactFile> file;
};

struct ArtifactTensor {
  std::string semantic_name;
  WeightRole role = WeightRole::kTokenEmbedding;
  int layer = -1;
  DType dtype = DType::kBF16;
  std::vector<int64_t> shape;
  TensorLayout layout = TensorLayout::kRowMajor;
  std::optional<SourceSlice> source;
  std::optional<std::string> storage_file;
  std::optional<std::string> storage_key;
  std::optional<std::string> alias_of;
  std::optional<std::string> payload_sha256;
};

// This compatibility view always describes offsets in a device weight arena.
struct WeightSlice {
  WeightRole role = WeightRole::kTokenEmbedding;
  int layer = -1;
  size_t offset_bytes = 0;
  size_t size_bytes = 0;
  DType dtype = DType::kBF16;
};

// ModelArtifact is the device-placement view consumed by the current planner.
struct ModelArtifact {
  std::string path;
  size_t weight_bytes = 0;
  std::vector<WeightSlice> weights;

  std::optional<WeightSlice> find(WeightRole role, int layer = -1) const {
    for (const auto &weight : weights) {
      if (weight.role == role && weight.layer == layer) return weight;
    }
    return std::nullopt;
  }
};

}  // namespace ocat
