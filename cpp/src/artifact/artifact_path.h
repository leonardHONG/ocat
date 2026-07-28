#pragma once

#include <string>
#include <string_view>

namespace ocat::artifact_internal {

void validate_relative_artifact_path(std::string_view path,
                                     std::string_view field);

std::string portable_artifact_path_key(std::string_view path);

}  // namespace ocat::artifact_internal
