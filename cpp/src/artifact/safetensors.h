#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "ocat/model_artifact.h"

namespace ocat::artifact_internal {

struct SafeTensorRecord {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t absolute_file_offset = 0;
  uint64_t size_bytes = 0;
};

using SafeTensorCatalog = std::map<std::string, SafeTensorRecord, std::less<>>;

SafeTensorCatalog read_safetensors_catalog(
    const std::shared_ptr<const ArtifactFile> &file);

}  // namespace ocat::artifact_internal
