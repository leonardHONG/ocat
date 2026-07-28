#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include "ocat/model_artifact.h"

namespace ocat::artifact_internal {

class ArtifactDirectory {
 public:
  explicit ArtifactDirectory(const std::filesystem::path &root_path);
  ~ArtifactDirectory();

  ArtifactDirectory(const ArtifactDirectory &) = delete;
  ArtifactDirectory &operator=(const ArtifactDirectory &) = delete;

  const std::filesystem::path &root_path() const noexcept;
  std::shared_ptr<ArtifactFile> open_file(
      const std::string &relative_path) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ocat::artifact_internal
