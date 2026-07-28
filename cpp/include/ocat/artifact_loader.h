#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "ocat/model_artifact.h"
#include "ocat/model_spec.h"

namespace ocat {

class ArtifactError : public std::runtime_error {
 public:
  explicit ArtifactError(const std::string &message)
      : std::runtime_error(message) {}
};

enum class WeightQuantType : uint8_t {
  kNone,
  kFP8E4M3,
  kInt8,
  kInt4,
};

enum class ActivationQuantType : uint8_t {
  kNone,
  kFP8E4M3,
  kInt8,
};

enum class KVQuantType : uint8_t {
  kNone,
  kFP8E4M3,
};

struct WeightQuantSpec {
  WeightQuantType type = WeightQuantType::kNone;
  std::optional<int> group_size;
  std::optional<DType> scale_dtype;
  bool zero_point = false;
  std::optional<std::string> layout;
};

struct ActivationQuantSpec {
  ActivationQuantType type = ActivationQuantType::kNone;
};

struct KVQuantSpec {
  KVQuantType type = KVQuantType::kNone;
  std::optional<std::string> scale_granularity;
  std::optional<DType> scale_dtype;
};

struct QuantizationSpec {
  WeightQuantSpec weight;
  ActivationQuantSpec activation;
  KVQuantSpec kv;
};

struct SourceModelInfo {
  std::string reference;
  std::optional<std::string> revision;
  std::string model_type;
  std::vector<std::string> architectures;
};

class ValidatedArtifact {
 public:
  ValidatedArtifact() = default;

  const std::filesystem::path &root_path() const noexcept { return root_path_; }

  const ModelSpec &model_spec() const noexcept { return model_spec_; }
  const QuantizationSpec &quantization() const noexcept {
    return quantization_;
  }
  const SourceModelInfo &source_model() const noexcept { return source_model_; }
  const std::vector<ArtifactTensor> &tensors() const noexcept {
    return tensors_;
  }
  const std::vector<std::shared_ptr<const ArtifactFile>> &files()
      const noexcept {
    return files_;
  }

  const ArtifactTensor *find(WeightRole role, int layer = -1) const noexcept;
  const ArtifactTensor *find(const std::string &semantic_name) const noexcept;
  std::shared_ptr<const ArtifactFile> file(ArtifactFileId id) const;

 private:
  std::filesystem::path root_path_;
  ModelSpec model_spec_;
  QuantizationSpec quantization_;
  SourceModelInfo source_model_;
  std::vector<ArtifactTensor> tensors_;
  std::vector<std::shared_ptr<const ArtifactFile>> files_;

  friend class ArtifactLoader;
};

class ArtifactLoader {
 public:
  ValidatedArtifact inspect(const std::filesystem::path &artifact_root) const;
};

}  // namespace ocat
