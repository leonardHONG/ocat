#include "artifact/safetensors.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <optional>
#include <sstream>
#include <string_view>
#include <tuple>

#include "artifact/json.h"
#include "ocat/artifact_loader.h"

namespace ocat::artifact_internal {
namespace {

constexpr uint64_t kMaximumHeaderBytes = 100'000'000;

uint64_t load_le64(const std::array<std::byte, 8> &bytes) {
  uint64_t result = 0;
  for (size_t index = 0; index < bytes.size(); ++index) {
    result |= static_cast<uint64_t>(std::to_integer<uint8_t>(bytes[index]))
              << (index * 8);
  }
  return result;
}

std::optional<uint32_t> dtype_bits(std::string_view dtype) {
  if (dtype == "BOOL" || dtype == "U8" || dtype == "I8" || dtype == "F8_E4M3" ||
      dtype == "F8_E5M2") {
    return 8;
  }
  if (dtype == "U16" || dtype == "I16" || dtype == "F16" || dtype == "BF16") {
    return 16;
  }
  if (dtype == "U32" || dtype == "I32" || dtype == "F32") return 32;
  if (dtype == "U64" || dtype == "I64" || dtype == "F64") return 64;
  if (dtype == "I4" || dtype == "U4") return 4;
  return std::nullopt;
}

uint64_t tensor_size_bytes(const std::vector<int64_t> &shape, uint32_t bits,
                           std::string_view tensor_name) {
  uint64_t elements = 1;
  for (const int64_t dimension : shape) {
    if (dimension < 0) {
      throw ArtifactError("safetensors tensor '" + std::string(tensor_name) +
                          "' has a negative dimension");
    }
    if (dimension != 0 && elements > std::numeric_limits<uint64_t>::max() /
                                         static_cast<uint64_t>(dimension)) {
      throw ArtifactError("safetensors tensor '" + std::string(tensor_name) +
                          "' shape overflows");
    }
    elements *= static_cast<uint64_t>(dimension);
  }
  if (elements > std::numeric_limits<uint64_t>::max() / bits) {
    throw ArtifactError("safetensors tensor '" + std::string(tensor_name) +
                        "' byte size overflows");
  }
  const uint64_t total_bits = elements * bits;
  if (total_bits % 8 != 0) {
    throw ArtifactError("safetensors tensor '" + std::string(tensor_name) +
                        "' is not byte aligned");
  }
  return total_bits / 8;
}

uint64_t offset_value(const JsonValue &value, std::string_view field) {
  const int64_t result = json_integer(value, field, 0);
  return static_cast<uint64_t>(result);
}

void validate_metadata(const JsonValue &value, std::string_view field) {
  const auto &metadata = json_object(value, field);
  for (const auto &[key, item] : metadata) {
    if (key.empty()) {
      throw ArtifactError(std::string(field) +
                          ": metadata key must not be empty");
    }
    json_string(item, std::string(field) + "." + key, true);
  }
  const auto format = metadata.find("format");
  if (format == metadata.end() ||
      json_string(format->second, "safetensors.__metadata__.format") !=
          "ocat") {
    throw ArtifactError("safetensors.__metadata__.format: expected 'ocat'");
  }
  const auto schema = metadata.find("tensor_index_schema_version");
  if (schema == metadata.end() ||
      json_string(schema->second,
                  "safetensors.__metadata__.tensor_index_schema_version") !=
          "2") {
    throw ArtifactError(
        "safetensors.__metadata__.tensor_index_schema_version: expected '2'");
  }
}

}  // namespace

SafeTensorCatalog read_safetensors_catalog(
    const std::shared_ptr<const ArtifactFile> &file) {
  if (file == nullptr) throw ArtifactError("null safetensors file handle");
  if (file->size_bytes() < 10) {
    throw ArtifactError("safetensors file is too small: " +
                        file->relative_path());
  }

  std::array<std::byte, 8> prefix{};
  file->read_exact(0, prefix);
  const uint64_t header_size = load_le64(prefix);
  if (header_size < 2 || header_size > kMaximumHeaderBytes ||
      header_size > file->size_bytes() - prefix.size()) {
    throw ArtifactError("invalid safetensors header size: " +
                        file->relative_path());
  }

  std::string header(static_cast<size_t>(header_size), '\0');
  file->read_exact(
      prefix.size(),
      std::span<std::byte>(reinterpret_cast<std::byte *>(header.data()),
                           header.size()));
  size_t json_size = header.size();
  while (json_size != 0 && header[json_size - 1] == ' ') --json_size;
  if (json_size < 2 || header.front() != '{' || header[json_size - 1] != '}') {
    throw ArtifactError("invalid safetensors JSON header padding: " +
                        file->relative_path());
  }
  const JsonValue root_value =
      parse_json(std::string_view(header.data(), json_size),
                 "safetensors header " + file->relative_path());
  const auto &root = json_object(root_value, "safetensors header");

  const uint64_t data_base = prefix.size() + header_size;
  const uint64_t data_size = file->size_bytes() - data_base;
  SafeTensorCatalog result;
  std::vector<std::tuple<uint64_t, uint64_t, std::string>> ranges;
  bool metadata_found = false;

  for (const auto &[name, value] : root) {
    if (name == "__metadata__") {
      validate_metadata(value, "safetensors.__metadata__");
      metadata_found = true;
      continue;
    }
    if (name.empty()) {
      throw ArtifactError("safetensors tensor name must not be empty");
    }
    const std::string field = "safetensors." + name;
    const auto &descriptor = json_object(value, field);
    json_exact_keys(descriptor, {"dtype", "shape", "data_offsets"}, field);
    const std::string dtype =
        json_string(json_member(descriptor, "dtype", field), field + ".dtype");
    const auto bits = dtype_bits(dtype);
    if (!bits.has_value()) {
      throw ArtifactError(field + ": unsupported dtype '" + dtype + "'");
    }

    const auto &shape_values =
        json_array(json_member(descriptor, "shape", field), field + ".shape");
    std::vector<int64_t> shape;
    shape.reserve(shape_values.size());
    for (size_t index = 0; index < shape_values.size(); ++index) {
      shape.push_back(
          json_integer(shape_values[index],
                       field + ".shape[" + std::to_string(index) + "]", 0));
    }

    const auto &offsets =
        json_array(json_member(descriptor, "data_offsets", field),
                   field + ".data_offsets");
    if (offsets.size() != 2) {
      throw ArtifactError(field +
                          ".data_offsets: expected exactly two offsets");
    }
    const uint64_t begin = offset_value(offsets[0], field + ".data_offsets[0]");
    const uint64_t end = offset_value(offsets[1], field + ".data_offsets[1]");
    if (begin > end || end > data_size) {
      throw ArtifactError(field + ": data offsets are out of bounds");
    }
    const uint64_t expected = tensor_size_bytes(shape, *bits, name);
    if (end - begin != expected) {
      throw ArtifactError(field + ": byte size does not match dtype and shape");
    }

    SafeTensorRecord record;
    record.dtype = dtype;
    record.shape = std::move(shape);
    record.absolute_file_offset = data_base + begin;
    record.size_bytes = end - begin;
    result.emplace(name, std::move(record));
    ranges.emplace_back(begin, end, name);
  }

  if (!metadata_found) {
    throw ArtifactError("safetensors.__metadata__: required object is missing");
  }
  if (result.empty()) {
    throw ArtifactError("safetensors file contains no tensors: " +
                        file->relative_path());
  }
  std::sort(ranges.begin(), ranges.end());
  uint64_t cursor = 0;
  for (const auto &[begin, end, name] : ranges) {
    if (begin < cursor) {
      throw ArtifactError("safetensors tensor overlaps another tensor: " +
                          name);
    }
    if (begin != cursor) {
      throw ArtifactError(
          "safetensors tensor data contains an unindexed "
          "gap before: " +
          name);
    }
    cursor = end;
  }
  if (cursor != data_size) {
    throw ArtifactError(
        "safetensors tensor data does not cover the complete file: " +
        file->relative_path());
  }
  return result;
}

}  // namespace ocat::artifact_internal
