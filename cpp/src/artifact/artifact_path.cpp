#include "artifact/artifact_path.h"

#include <array>
#include <string>

#include "ocat/artifact_loader.h"

namespace ocat::artifact_internal {
namespace {

constexpr std::array<std::string_view, 6> kWindowsReservedNames = {
    "AUX", "CON", "CONIN$", "CONOUT$", "NUL", "PRN"};

char ascii_upper(char value) {
  if (value >= 'a' && value <= 'z') {
    return static_cast<char>(value - ('a' - 'A'));
  }
  return value;
}

bool ascii_equal_ignore_case(std::string_view left, std::string_view right) {
  if (left.size() != right.size()) return false;
  for (size_t index = 0; index < left.size(); ++index) {
    if (ascii_upper(left[index]) != ascii_upper(right[index])) return false;
  }
  return true;
}

bool is_windows_reserved_name(std::string_view component) {
  const size_t dot = component.find('.');
  std::string_view stem = component.substr(0, dot);
  while (!stem.empty() && stem.back() == ' ') stem.remove_suffix(1);
  for (const std::string_view reserved : kWindowsReservedNames) {
    if (ascii_equal_ignore_case(stem, reserved)) return true;
  }
  if (stem.size() != 4 || stem[3] < '1' || stem[3] > '9') return false;
  const std::string_view prefix = stem.substr(0, 3);
  return ascii_equal_ignore_case(prefix, "COM") ||
         ascii_equal_ignore_case(prefix, "LPT");
}

[[noreturn]] void path_error(std::string_view field, std::string_view message) {
  throw ArtifactError(std::string(field) + ": " + std::string(message));
}

}  // namespace

void validate_relative_artifact_path(std::string_view path,
                                     std::string_view field) {
  if (path.empty() || path.front() == '/' || path.back() == '/') {
    path_error(field, "expected normalized relative artifact path");
  }
  for (const unsigned char value : path) {
    if (value < 0x20 || value > 0x7e || value == '\\' || value == ':' ||
        value == '<' || value == '>' || value == '"' || value == '|' ||
        value == '?' || value == '*') {
      path_error(field, "artifact path contains a nonportable character");
    }
  }

  size_t begin = 0;
  while (begin < path.size()) {
    const size_t end = path.find('/', begin);
    const std::string_view component =
        path.substr(begin, end == std::string_view::npos ? path.size() - begin
                                                         : end - begin);
    if (component.empty() || component == "." || component == "..") {
      path_error(field, "expected normalized relative artifact path");
    }
    if (component.back() == '.' || component.back() == ' ') {
      path_error(field,
                 "artifact path components must not end with '.' or space");
    }
    if (is_windows_reserved_name(component)) {
      path_error(field, "artifact path contains a reserved Windows name");
    }
    if (end == std::string_view::npos) break;
    begin = end + 1;
  }
}

std::string portable_artifact_path_key(std::string_view path) {
  std::string key(path);
  for (char &value : key) {
    if (value >= 'A' && value <= 'Z') {
      value = static_cast<char>(value + ('a' - 'A'));
    }
  }
  return key;
}

}  // namespace ocat::artifact_internal
