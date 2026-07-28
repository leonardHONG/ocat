#include "ocat/artifact_loader.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

#include "artifact/artifact_file.h"
#include "artifact/artifact_path.h"
#include "artifact/json.h"
#include "artifact/safetensors.h"
#include "artifact/sha256.h"

namespace ocat {
namespace {

using artifact_internal::json_array;
using artifact_internal::json_boolean;
using artifact_internal::json_exact_keys;
using artifact_internal::json_integer;
using artifact_internal::json_is_null;
using artifact_internal::json_member;
using artifact_internal::json_number;
using artifact_internal::json_object;
using artifact_internal::json_string;
using artifact_internal::JsonValue;
using artifact_internal::parse_json;

constexpr uint64_t kMaximumManifestBytes = 16 * 1024 * 1024;
constexpr uint64_t kMaximumSchemaBytes = 64 * 1024 * 1024;
constexpr int64_t kArtifactFormatVersion = 1;
constexpr int64_t kModelSchemaVersion = 1;
constexpr int64_t kQuantSchemaVersion = 1;
constexpr int64_t kTensorIndexSchemaVersion = 2;

struct ManifestFileRecord {
  std::string path;
  uint64_t size_bytes = 0;
  std::string sha256;
};

struct ParsedManifest {
  SourceModelInfo source;
  std::string model_file;
  std::string tensor_index_file;
  std::string quantization_file;
  std::optional<std::string> tokenizer_directory;
  std::optional<std::string> generation_config_file;
  std::vector<std::string> weight_files;
  std::vector<ManifestFileRecord> files;
};

std::string field_at(std::string_view field, size_t index) {
  return std::string(field) + "[" + std::to_string(index) + "]";
}

int checked_int(const JsonValue &value, std::string_view field,
                int64_t minimum) {
  const int64_t parsed = json_integer(value, field, minimum);
  if (parsed > std::numeric_limits<int>::max()) {
    throw ArtifactError(std::string(field) + ": value exceeds int range");
  }
  return static_cast<int>(parsed);
}

float checked_float(const JsonValue &value, std::string_view field,
                    bool positive = false, double minimum = 0.0) {
  const double parsed = json_number(value, field);
  if (!std::isfinite(parsed) ||
      std::abs(parsed) > std::numeric_limits<float>::max()) {
    throw ArtifactError(std::string(field) +
                        ": value exceeds finite float range");
  }
  if ((positive && parsed <= 0.0) || (!positive && parsed < minimum)) {
    throw ArtifactError(std::string(field) + ": value is out of range");
  }
  return static_cast<float>(parsed);
}

std::optional<std::string> optional_string(const JsonValue &value,
                                           std::string_view field) {
  if (json_is_null(value)) return std::nullopt;
  return json_string(value, field);
}

bool has_suffix(std::string_view value, std::string_view suffix) {
  return value.size() >= suffix.size() &&
         value.substr(value.size() - suffix.size()) == suffix;
}

std::string artifact_path(const JsonValue &value, std::string_view field) {
  std::string path = json_string(value, field);
  artifact_internal::validate_relative_artifact_path(path, field);
  return path;
}

void reject_portable_path_collision(
    std::map<std::string, std::string, std::less<>> &paths,
    const std::string &path, std::string_view field) {
  const std::string key = artifact_internal::portable_artifact_path_key(path);
  const auto [iterator, inserted] = paths.emplace(key, path);
  if (!inserted && iterator->second != path) {
    throw ArtifactError(std::string(field) + ": paths '" + iterator->second +
                        "' and '" + path +
                        "' have a case-insensitive collision");
  }
}

std::optional<std::string> optional_artifact_path(const JsonValue &value,
                                                  std::string_view field) {
  if (json_is_null(value)) return std::nullopt;
  return artifact_path(value, field);
}

void require_version(const JsonValue &value, int64_t expected,
                     std::string_view field) {
  const int64_t actual = json_integer(value, field, 1);
  if (actual != expected) {
    throw ArtifactError(std::string(field) + ": unsupported version " +
                        std::to_string(actual));
  }
}

std::string read_text(const ArtifactFile &file, uint64_t maximum_size,
                      std::string_view context) {
  if (file.size_bytes() > maximum_size) {
    throw ArtifactError(std::string(context) + ": file exceeds size limit");
  }
  std::string result(static_cast<size_t>(file.size_bytes()), '\0');
  file.read_exact(
      0, std::span<std::byte>(reinterpret_cast<std::byte *>(result.data()),
                              result.size()));
  return result;
}

std::vector<std::string> string_array(const JsonValue &value,
                                      std::string_view field,
                                      bool allow_empty) {
  const auto &array = json_array(value, field);
  if (!allow_empty && array.empty()) {
    throw ArtifactError(std::string(field) + ": must not be empty");
  }
  std::vector<std::string> result;
  result.reserve(array.size());
  std::set<std::string, std::less<>> unique;
  for (size_t index = 0; index < array.size(); ++index) {
    const std::string item = json_string(array[index], field_at(field, index));
    if (!unique.insert(item).second) {
      throw ArtifactError(std::string(field) + ": duplicate value '" + item +
                          "'");
    }
    result.push_back(item);
  }
  return result;
}

SourceModelInfo parse_source_model(const JsonValue &value) {
  const auto &source = json_object(value, "manifest.source");
  json_exact_keys(source,
                  {"architectures", "model_type", "reference", "revision"},
                  "manifest.source");
  SourceModelInfo result;
  result.reference =
      json_string(json_member(source, "reference", "manifest.source"),
                  "manifest.source.reference");
  result.revision =
      optional_string(json_member(source, "revision", "manifest.source"),
                      "manifest.source.revision");
  result.model_type =
      json_string(json_member(source, "model_type", "manifest.source"),
                  "manifest.source.model_type");
  result.architectures =
      string_array(json_member(source, "architectures", "manifest.source"),
                   "manifest.source.architectures", true);
  return result;
}

ParsedManifest parse_manifest(std::string_view text) {
  const JsonValue value = parse_json(text, "manifest");
  const auto &manifest = json_object(value, "manifest");
  json_exact_keys(
      manifest,
      {"files", "format", "format_version", "generation_config_file",
       "model_file", "model_schema_version", "quant_schema_version",
       "quantization_file", "source", "tensor_index_file",
       "tensor_index_schema_version", "tokenizer_directory", "weight_container",
       "weight_files"},
      "manifest");

  if (json_string(json_member(manifest, "format", "manifest"),
                  "manifest.format") != "ocat") {
    throw ArtifactError("manifest.format: expected 'ocat'");
  }
  if (json_string(json_member(manifest, "weight_container", "manifest"),
                  "manifest.weight_container") != "safetensors") {
    throw ArtifactError("manifest.weight_container: expected 'safetensors'");
  }
  require_version(json_member(manifest, "format_version", "manifest"),
                  kArtifactFormatVersion, "manifest.format_version");
  require_version(json_member(manifest, "model_schema_version", "manifest"),
                  kModelSchemaVersion, "manifest.model_schema_version");
  require_version(json_member(manifest, "quant_schema_version", "manifest"),
                  kQuantSchemaVersion, "manifest.quant_schema_version");
  require_version(
      json_member(manifest, "tensor_index_schema_version", "manifest"),
      kTensorIndexSchemaVersion, "manifest.tensor_index_schema_version");

  ParsedManifest result;
  result.source =
      parse_source_model(json_member(manifest, "source", "manifest"));
  result.model_file = artifact_path(
      json_member(manifest, "model_file", "manifest"), "manifest.model_file");
  result.tensor_index_file =
      artifact_path(json_member(manifest, "tensor_index_file", "manifest"),
                    "manifest.tensor_index_file");
  result.quantization_file =
      artifact_path(json_member(manifest, "quantization_file", "manifest"),
                    "manifest.quantization_file");
  result.tokenizer_directory = optional_artifact_path(
      json_member(manifest, "tokenizer_directory", "manifest"),
      "manifest.tokenizer_directory");
  result.generation_config_file = optional_artifact_path(
      json_member(manifest, "generation_config_file", "manifest"),
      "manifest.generation_config_file");

  const auto &weight_values =
      json_array(json_member(manifest, "weight_files", "manifest"),
                 "manifest.weight_files");
  if (weight_values.empty()) {
    throw ArtifactError("manifest.weight_files: must not be empty");
  }
  std::set<std::string, std::less<>> weight_paths;
  std::map<std::string, std::string, std::less<>> portable_weight_paths;
  for (size_t index = 0; index < weight_values.size(); ++index) {
    const std::string field = field_at("manifest.weight_files", index);
    std::string path = artifact_path(weight_values[index], field);
    if (!has_suffix(path, ".safetensors")) {
      throw ArtifactError(field + ": expected .safetensors file");
    }
    if (!weight_paths.insert(path).second) {
      throw ArtifactError("manifest.weight_files: duplicate path '" + path +
                          "'");
    }
    reject_portable_path_collision(portable_weight_paths, path,
                                   "manifest.weight_files");
    result.weight_files.push_back(std::move(path));
  }
  std::sort(result.weight_files.begin(), result.weight_files.end());

  const auto &file_values =
      json_array(json_member(manifest, "files", "manifest"), "manifest.files");
  if (file_values.empty()) {
    throw ArtifactError("manifest.files: must not be empty");
  }
  std::set<std::string, std::less<>> file_paths;
  std::map<std::string, std::string, std::less<>> portable_file_paths;
  for (size_t index = 0; index < file_values.size(); ++index) {
    const std::string field = field_at("manifest.files", index);
    const auto &record = json_object(file_values[index], field);
    json_exact_keys(record, {"path", "sha256", "size_bytes"}, field);
    ManifestFileRecord parsed;
    parsed.path =
        artifact_path(json_member(record, "path", field), field + ".path");
    if (artifact_internal::portable_artifact_path_key(parsed.path) ==
        "manifest.json") {
      throw ArtifactError(field + ": manifest cannot hash itself");
    }
    parsed.size_bytes = static_cast<uint64_t>(json_integer(
        json_member(record, "size_bytes", field), field + ".size_bytes", 0));
    parsed.sha256 =
        json_string(json_member(record, "sha256", field), field + ".sha256");
    if (!artifact_internal::is_lowercase_sha256(parsed.sha256)) {
      throw ArtifactError(field + ".sha256: expected lowercase SHA-256 digest");
    }
    if (!file_paths.insert(parsed.path).second) {
      throw ArtifactError("manifest.files: duplicate path '" + parsed.path +
                          "'");
    }
    reject_portable_path_collision(portable_file_paths, parsed.path,
                                   "manifest.files");
    result.files.push_back(std::move(parsed));
  }
  std::sort(
      result.files.begin(), result.files.end(),
      [](const ManifestFileRecord &left, const ManifestFileRecord &right) {
        return left.path < right.path;
      });

  std::set<std::string, std::less<>> required{
      result.model_file, result.tensor_index_file, result.quantization_file};
  required.insert(result.weight_files.begin(), result.weight_files.end());
  if (result.generation_config_file.has_value()) {
    required.insert(*result.generation_config_file);
  }
  for (const std::string &path : required) {
    if (!file_paths.contains(path)) {
      throw ArtifactError("manifest.files: missing referenced file '" + path +
                          "'");
    }
  }
  if (result.tokenizer_directory.has_value()) {
    const std::string prefix = *result.tokenizer_directory + "/";
    const bool found = std::any_of(result.files.begin(), result.files.end(),
                                   [&prefix](const ManifestFileRecord &file) {
                                     return file.path.starts_with(prefix);
                                   });
    if (!found) {
      throw ArtifactError(
          "manifest.files: tokenizer directory has no file records");
    }
  }
  return result;
}

DType parse_dtype(const JsonValue &value, std::string_view field) {
  const std::string &name = json_string(value, field);
  if (name == "f32") return DType::kF32;
  if (name == "f16") return DType::kF16;
  if (name == "bf16") return DType::kBF16;
  if (name == "fp8_e4m3") return DType::kFP8E4M3;
  if (name == "fp8_e5m2") return DType::kFP8E5M2;
  if (name == "int8") return DType::kInt8;
  if (name == "int4") return DType::kInt4;
  throw ArtifactError(std::string(field) + ": unsupported dtype '" + name +
                      "'");
}

NormType parse_norm_type(const JsonValue &value, std::string_view field) {
  const std::string &name = json_string(value, field);
  if (name == "rms_norm") return NormType::kRMSNorm;
  if (name == "layer_norm") return NormType::kLayerNorm;
  throw ArtifactError(std::string(field) + ": unsupported norm type '" + name +
                      "'");
}

ActivationType parse_activation(const JsonValue &value,
                                std::string_view field) {
  const std::string &name = json_string(value, field);
  if (name == "silu") return ActivationType::kSilu;
  if (name == "gelu") return ActivationType::kGelu;
  if (name == "relu_squared") return ActivationType::kReluSquared;
  throw ArtifactError(std::string(field) + ": unsupported activation '" + name +
                      "'");
}

RopeScalingType parse_rope_scaling(const JsonValue &value,
                                   std::string_view field) {
  const std::string &name = json_string(value, field);
  if (name == "none") return RopeScalingType::kNone;
  if (name == "linear") return RopeScalingType::kLinear;
  if (name == "dynamic_ntk") return RopeScalingType::kDynamicNTK;
  if (name == "llama3") return RopeScalingType::kLlama3;
  if (name == "yarn") return RopeScalingType::kYarn;
  throw ArtifactError(std::string(field) + ": unsupported RoPE scaling type '" +
                      name + "'");
}

ModelSpec parse_model_spec(std::string_view text) {
  const JsonValue value = parse_json(text, "model");
  const auto &model = json_object(value, "model");
  json_exact_keys(model,
                  {"activation",
                   "activation_dtype",
                   "head_dim",
                   "hidden_size",
                   "intermediate_size",
                   "kv_dtype",
                   "max_position_embeddings",
                   "model_kind",
                   "norm_type",
                   "num_attention_heads",
                   "num_kv_heads",
                   "num_layers",
                   "qk_norm",
                   "qkv_bias",
                   "rms_norm_eps",
                   "rope",
                   "schema_version",
                   "tied_embeddings",
                   "vocab_size",
                   "weight_dtype"},
                  "model");
  require_version(json_member(model, "schema_version", "model"),
                  kModelSchemaVersion, "model.schema_version");
  if (json_string(json_member(model, "model_kind", "model"),
                  "model.model_kind") != "dense_decoder") {
    throw ArtifactError("model.model_kind: expected 'dense_decoder'");
  }

  ModelSpec result;
  result.num_layers = checked_int(json_member(model, "num_layers", "model"),
                                  "model.num_layers", 1);
  result.hidden_size = checked_int(json_member(model, "hidden_size", "model"),
                                   "model.hidden_size", 1);
  result.intermediate_size =
      checked_int(json_member(model, "intermediate_size", "model"),
                  "model.intermediate_size", 1);
  result.vocab_size = checked_int(json_member(model, "vocab_size", "model"),
                                  "model.vocab_size", 1);
  result.num_attention_heads =
      checked_int(json_member(model, "num_attention_heads", "model"),
                  "model.num_attention_heads", 1);
  result.num_kv_heads = checked_int(json_member(model, "num_kv_heads", "model"),
                                    "model.num_kv_heads", 1);
  result.head_dim =
      checked_int(json_member(model, "head_dim", "model"), "model.head_dim", 1);
  result.max_position_embeddings =
      checked_int(json_member(model, "max_position_embeddings", "model"),
                  "model.max_position_embeddings", 1);
  if (result.num_attention_heads % result.num_kv_heads != 0) {
    throw ArtifactError(
        "model.num_attention_heads must be divisible by "
        "model.num_kv_heads");
  }
  result.norm_type = parse_norm_type(json_member(model, "norm_type", "model"),
                                     "model.norm_type");
  result.activation = parse_activation(
      json_member(model, "activation", "model"), "model.activation");
  result.rms_norm_eps = checked_float(
      json_member(model, "rms_norm_eps", "model"), "model.rms_norm_eps", true);

  const auto &rope =
      json_object(json_member(model, "rope", "model"), "model.rope");
  json_exact_keys(rope,
                  {"factor", "high_freq_factor", "low_freq_factor",
                   "original_max_position_embeddings", "scaling_type", "theta"},
                  "model.rope");
  result.rope.theta = checked_float(json_member(rope, "theta", "model.rope"),
                                    "model.rope.theta", true);
  result.rope.scaling_type =
      parse_rope_scaling(json_member(rope, "scaling_type", "model.rope"),
                         "model.rope.scaling_type");
  result.rope.factor = checked_float(json_member(rope, "factor", "model.rope"),
                                     "model.rope.factor", true);
  result.rope.low_freq_factor =
      checked_float(json_member(rope, "low_freq_factor", "model.rope"),
                    "model.rope.low_freq_factor");
  result.rope.high_freq_factor =
      checked_float(json_member(rope, "high_freq_factor", "model.rope"),
                    "model.rope.high_freq_factor");
  result.rope.original_max_position_embeddings = checked_int(
      json_member(rope, "original_max_position_embeddings", "model.rope"),
      "model.rope.original_max_position_embeddings", 0);

  result.tied_embeddings = json_boolean(
      json_member(model, "tied_embeddings", "model"), "model.tied_embeddings");
  result.qkv_bias =
      json_boolean(json_member(model, "qkv_bias", "model"), "model.qkv_bias");
  result.qk_norm =
      json_boolean(json_member(model, "qk_norm", "model"), "model.qk_norm");
  result.weight_dtype = parse_dtype(json_member(model, "weight_dtype", "model"),
                                    "model.weight_dtype");
  result.activation_dtype =
      parse_dtype(json_member(model, "activation_dtype", "model"),
                  "model.activation_dtype");
  result.kv_dtype =
      parse_dtype(json_member(model, "kv_dtype", "model"), "model.kv_dtype");
  return result;
}

std::optional<int> optional_positive_int(const JsonValue &value,
                                         std::string_view field) {
  if (json_is_null(value)) return std::nullopt;
  return checked_int(value, field, 1);
}

std::optional<DType> optional_dtype(const JsonValue &value,
                                    std::string_view field) {
  if (json_is_null(value)) return std::nullopt;
  return parse_dtype(value, field);
}

WeightQuantType parse_weight_quant_type(const JsonValue &value,
                                        std::string_view field) {
  const std::string &name = json_string(value, field);
  if (name == "none") return WeightQuantType::kNone;
  if (name == "fp8_e4m3") return WeightQuantType::kFP8E4M3;
  if (name == "int8") return WeightQuantType::kInt8;
  if (name == "int4") return WeightQuantType::kInt4;
  throw ArtifactError(std::string(field) +
                      ": unsupported weight quantization type '" + name + "'");
}

ActivationQuantType parse_activation_quant_type(const JsonValue &value,
                                                std::string_view field) {
  const std::string &name = json_string(value, field);
  if (name == "none") return ActivationQuantType::kNone;
  if (name == "fp8_e4m3") return ActivationQuantType::kFP8E4M3;
  if (name == "int8") return ActivationQuantType::kInt8;
  throw ArtifactError(std::string(field) +
                      ": unsupported activation quantization type '" + name +
                      "'");
}

KVQuantType parse_kv_quant_type(const JsonValue &value,
                                std::string_view field) {
  const std::string &name = json_string(value, field);
  if (name == "none") return KVQuantType::kNone;
  if (name == "fp8_e4m3") return KVQuantType::kFP8E4M3;
  throw ArtifactError(std::string(field) +
                      ": unsupported KV quantization type '" + name + "'");
}

QuantizationSpec parse_quantization(std::string_view text) {
  const JsonValue value = parse_json(text, "quant");
  const auto &quant = json_object(value, "quant");
  json_exact_keys(
      quant, {"activation_quant", "format_version", "kv_quant", "weight_quant"},
      "quant");
  require_version(json_member(quant, "format_version", "quant"),
                  kQuantSchemaVersion, "quant.format_version");

  QuantizationSpec result;
  const auto &weight = json_object(json_member(quant, "weight_quant", "quant"),
                                   "quant.weight_quant");
  json_exact_keys(weight,
                  {"group_size", "layout", "scale_dtype", "type", "zero_point"},
                  "quant.weight_quant");
  result.weight.type =
      parse_weight_quant_type(json_member(weight, "type", "quant.weight_quant"),
                              "quant.weight_quant.type");
  result.weight.group_size = optional_positive_int(
      json_member(weight, "group_size", "quant.weight_quant"),
      "quant.weight_quant.group_size");
  result.weight.scale_dtype =
      optional_dtype(json_member(weight, "scale_dtype", "quant.weight_quant"),
                     "quant.weight_quant.scale_dtype");
  result.weight.zero_point =
      json_boolean(json_member(weight, "zero_point", "quant.weight_quant"),
                   "quant.weight_quant.zero_point");
  result.weight.layout =
      optional_string(json_member(weight, "layout", "quant.weight_quant"),
                      "quant.weight_quant.layout");
  if (result.weight.type == WeightQuantType::kNone) {
    if (result.weight.group_size.has_value() ||
        result.weight.scale_dtype.has_value() ||
        result.weight.layout.has_value() || result.weight.zero_point) {
      throw ArtifactError(
          "quant.weight_quant: type 'none' cannot carry quant metadata");
    }
  } else {
    if (!result.weight.scale_dtype.has_value() ||
        !result.weight.layout.has_value()) {
      throw ArtifactError(
          "quant.weight_quant: quantized weights require scale dtype and "
          "layout");
    }
    if (*result.weight.scale_dtype != DType::kF32 &&
        *result.weight.scale_dtype != DType::kF16 &&
        *result.weight.scale_dtype != DType::kBF16) {
      throw ArtifactError(
          "quant.weight_quant.scale_dtype: expected floating-point dtype");
    }
    if (result.weight.type == WeightQuantType::kInt4 &&
        !result.weight.group_size.has_value()) {
      throw ArtifactError(
          "quant.weight_quant.group_size: required for int4 weights");
    }
  }

  const auto &activation =
      json_object(json_member(quant, "activation_quant", "quant"),
                  "quant.activation_quant");
  json_exact_keys(activation, {"type"}, "quant.activation_quant");
  result.activation.type = parse_activation_quant_type(
      json_member(activation, "type", "quant.activation_quant"),
      "quant.activation_quant.type");

  const auto &kv =
      json_object(json_member(quant, "kv_quant", "quant"), "quant.kv_quant");
  json_exact_keys(kv, {"scale_dtype", "scale_granularity", "type"},
                  "quant.kv_quant");
  result.kv.type = parse_kv_quant_type(
      json_member(kv, "type", "quant.kv_quant"), "quant.kv_quant.type");
  result.kv.scale_granularity =
      optional_string(json_member(kv, "scale_granularity", "quant.kv_quant"),
                      "quant.kv_quant.scale_granularity");
  result.kv.scale_dtype =
      optional_dtype(json_member(kv, "scale_dtype", "quant.kv_quant"),
                     "quant.kv_quant.scale_dtype");
  if (result.kv.type == KVQuantType::kNone) {
    if (result.kv.scale_granularity.has_value() ||
        result.kv.scale_dtype.has_value()) {
      throw ArtifactError(
          "quant.kv_quant: type 'none' cannot carry quant metadata");
    }
  } else if (result.kv.scale_granularity != "per_block_per_kv_head" ||
             result.kv.scale_dtype != DType::kF32) {
    throw ArtifactError(
        "quant.kv_quant: FP8 requires per_block_per_kv_head F32 scales");
  }
  return result;
}

WeightRole parse_weight_role(const JsonValue &value, std::string_view field) {
  const std::string &name = json_string(value, field);
  if (name == "token_embedding") return WeightRole::kTokenEmbedding;
  if (name == "input_norm") return WeightRole::kInputNorm;
  if (name == "qkv") return WeightRole::kQkv;
  if (name == "qkv_bias") return WeightRole::kQkvBias;
  if (name == "q_norm") return WeightRole::kQNorm;
  if (name == "k_norm") return WeightRole::kKNorm;
  if (name == "o_proj") return WeightRole::kOProj;
  if (name == "post_attention_norm") return WeightRole::kPostAttentionNorm;
  if (name == "gate_up") return WeightRole::kGateUp;
  if (name == "down") return WeightRole::kDown;
  if (name == "final_norm") return WeightRole::kFinalNorm;
  if (name == "lm_head") return WeightRole::kLmHead;
  throw ArtifactError(std::string(field) + ": unsupported tensor role '" +
                      name + "'");
}

bool is_layer_role(WeightRole role) {
  switch (role) {
    case WeightRole::kInputNorm:
    case WeightRole::kQkv:
    case WeightRole::kQkvBias:
    case WeightRole::kQNorm:
    case WeightRole::kKNorm:
    case WeightRole::kOProj:
    case WeightRole::kPostAttentionNorm:
    case WeightRole::kGateUp:
    case WeightRole::kDown:
      return true;
    case WeightRole::kTokenEmbedding:
    case WeightRole::kFinalNorm:
    case WeightRole::kLmHead:
      return false;
  }
  return false;
}

TensorLayout parse_tensor_layout(const JsonValue &value,
                                 std::string_view field) {
  const std::string &name = json_string(value, field);
  if (name == "row_major") return TensorLayout::kRowMajor;
  if (name == "column_major") return TensorLayout::kColumnMajor;
  if (name == "fused_qkv_row_major") return TensorLayout::kFusedQkvRowMajor;
  if (name == "fused_gate_up_row_major")
    return TensorLayout::kFusedGateUpRowMajor;
  throw ArtifactError(std::string(field) + ": unsupported tensor layout '" +
                      name + "'");
}

std::vector<int64_t> parse_shape(const JsonValue &value,
                                 std::string_view field) {
  const auto &dimensions = json_array(value, field);
  if (dimensions.empty()) {
    throw ArtifactError(std::string(field) + ": must not be empty");
  }
  std::vector<int64_t> result;
  result.reserve(dimensions.size());
  for (size_t index = 0; index < dimensions.size(); ++index) {
    result.push_back(
        json_integer(dimensions[index], field_at(field, index), 1));
  }
  return result;
}

std::optional<int> parse_layer(const JsonValue &value, std::string_view field) {
  if (json_is_null(value)) return std::nullopt;
  return checked_int(value, field, 0);
}

std::vector<ArtifactTensor> parse_tensor_index(
    std::string_view text,
    const std::set<std::string, std::less<>> &weight_files) {
  const JsonValue value = parse_json(text, "tensor_index");
  const auto &index = json_object(value, "tensor_index");
  json_exact_keys(index, {"schema_version", "tensors"}, "tensor_index");
  require_version(json_member(index, "schema_version", "tensor_index"),
                  kTensorIndexSchemaVersion, "tensor_index.schema_version");
  const auto &tensors = json_object(
      json_member(index, "tensors", "tensor_index"), "tensor_index.tensors");
  if (tensors.empty()) {
    throw ArtifactError("tensor_index.tensors: must not be empty");
  }

  std::vector<ArtifactTensor> result;
  std::set<std::pair<WeightRole, int>> semantic_roles;
  std::set<std::pair<std::string, std::string>> physical_keys;
  for (const auto &[name, value] : tensors) {
    if (name.empty()) {
      throw ArtifactError("tensor_index tensor name must not be empty");
    }
    const std::string field = "tensor_index.tensors['" + name + "']";
    const auto &descriptor = json_object(value, field);
    json_exact_keys(descriptor,
                    {"alias_of", "dtype", "layer", "layout", "role", "sha256",
                     "shape", "storage_file", "storage_key"},
                    field);

    ArtifactTensor tensor;
    tensor.semantic_name = name;
    tensor.role = parse_weight_role(json_member(descriptor, "role", field),
                                    field + ".role");
    const std::optional<int> layer =
        parse_layer(json_member(descriptor, "layer", field), field + ".layer");
    if (is_layer_role(tensor.role)) {
      if (!layer.has_value()) {
        throw ArtifactError(field + ".layer: required for layer role");
      }
      tensor.layer = *layer;
    } else if (layer.has_value()) {
      throw ArtifactError(field + ".layer: forbidden for global role");
    }
    if (!semantic_roles.insert({tensor.role, tensor.layer}).second) {
      throw ArtifactError("tensor_index.tensors: duplicate role and layer");
    }
    tensor.dtype =
        parse_dtype(json_member(descriptor, "dtype", field), field + ".dtype");
    tensor.shape =
        parse_shape(json_member(descriptor, "shape", field), field + ".shape");
    tensor.layout = parse_tensor_layout(
        json_member(descriptor, "layout", field), field + ".layout");

    if (!json_is_null(json_member(descriptor, "alias_of", field))) {
      tensor.alias_of = json_string(json_member(descriptor, "alias_of", field),
                                    field + ".alias_of");
      for (const std::string_view key :
           {"storage_file", "storage_key", "sha256"}) {
        if (!json_is_null(json_member(descriptor, key, field))) {
          throw ArtifactError(field + "." + std::string(key) +
                              ": alias fields must be null");
        }
      }
    } else {
      const std::string storage_file =
          artifact_path(json_member(descriptor, "storage_file", field),
                        field + ".storage_file");
      if (!has_suffix(storage_file, ".safetensors") ||
          !weight_files.contains(storage_file)) {
        throw ArtifactError(field +
                            ".storage_file: expected manifest weight file");
      }
      const std::string storage_key =
          json_string(json_member(descriptor, "storage_key", field),
                      field + ".storage_key");
      if (!physical_keys.insert({storage_file, storage_key}).second) {
        throw ArtifactError("tensor_index: duplicate physical storage key");
      }
      const std::string payload_hash = json_string(
          json_member(descriptor, "sha256", field), field + ".sha256");
      if (!artifact_internal::is_lowercase_sha256(payload_hash)) {
        throw ArtifactError(field + ".sha256: expected lowercase SHA-256");
      }
      tensor.payload_sha256 = payload_hash;
      SourceSlice unresolved;
      unresolved.file_id = kInvalidArtifactFileId;
      unresolved.size_bytes = 0;
      tensor.source = unresolved;
      tensor.storage_file = storage_file;
      tensor.storage_key = storage_key;
      tensor.alias_of = std::nullopt;
      tensor.source->file = nullptr;
      tensor.source->absolute_file_offset = 0;
      tensor.source->size_bytes = 0;
      tensor.source->file_id = kInvalidArtifactFileId;
    }
    result.push_back(std::move(tensor));
  }
  return result;
}

std::string safetensors_dtype(DType dtype) {
  switch (dtype) {
    case DType::kF32:
      return "F32";
    case DType::kF16:
      return "F16";
    case DType::kBF16:
      return "BF16";
    case DType::kFP8E4M3:
      return "F8_E4M3";
    case DType::kFP8E5M2:
      return "F8_E5M2";
    case DType::kInt8:
      return "I8";
    case DType::kInt4:
      return "I4";
  }
  throw ArtifactError("unsupported tensor dtype");
}

uint64_t tensor_bytes(const ArtifactTensor &tensor) {
  uint64_t elements = 1;
  for (const int64_t dimension : tensor.shape) {
    if (elements > std::numeric_limits<uint64_t>::max() /
                       static_cast<uint64_t>(dimension)) {
      throw ArtifactError("tensor shape overflows: " + tensor.semantic_name);
    }
    elements *= static_cast<uint64_t>(dimension);
  }
  const uint64_t bits = dtype_size_bits(tensor.dtype);
  if (elements > std::numeric_limits<uint64_t>::max() / bits) {
    throw ArtifactError("tensor byte size overflows");
  }
  const uint64_t total_bits = elements * bits;
  if (total_bits % 8 != 0) {
    throw ArtifactError("tensor byte size is not byte aligned");
  }
  return total_bits / 8;
}

void reconcile_safetensors(
    std::vector<ArtifactTensor> &tensors,
    const std::vector<std::string> &weight_paths,
    const std::map<
        std::string,
        std::pair<ArtifactFileId, std::shared_ptr<const ArtifactFile>>,
        std::less<>> &files) {
  std::map<std::string, std::map<std::string, ArtifactTensor *, std::less<>>,
           std::less<>>
      expected;
  for (ArtifactTensor &tensor : tensors) {
    if (!tensor.source.has_value()) continue;
    if (!tensor.storage_file.has_value() || !tensor.storage_key.has_value()) {
      throw ArtifactError("physical tensor has no storage identity: " +
                          tensor.semantic_name);
    }
    expected[*tensor.storage_file].emplace(*tensor.storage_key, &tensor);
  }

  for (const std::string &weight_path : weight_paths) {
    const auto file_iterator = files.find(weight_path);
    if (file_iterator == files.end()) {
      throw ArtifactError("missing open weight file: " + weight_path);
    }
    const auto catalog = artifact_internal::read_safetensors_catalog(
        file_iterator->second.second);
    const auto expected_iterator = expected.find(weight_path);
    if (expected_iterator == expected.end()) {
      throw ArtifactError("weight file has no indexed tensors: " + weight_path);
    }
    if (catalog.size() != expected_iterator->second.size()) {
      throw ArtifactError("safetensors catalog does not match tensor index: " +
                          weight_path);
    }
    for (const auto &[storage_key, tensor] : expected_iterator->second) {
      const auto record_iterator = catalog.find(storage_key);
      if (record_iterator == catalog.end()) {
        throw ArtifactError("safetensors tensor is missing: " + storage_key);
      }
      const auto &record = record_iterator->second;
      if (record.dtype != safetensors_dtype(tensor->dtype) ||
          record.shape != tensor->shape ||
          record.size_bytes != tensor_bytes(*tensor)) {
        throw ArtifactError(
            "safetensors tensor metadata does not match index: " +
            tensor->semantic_name);
      }
      tensor->source =
          SourceSlice{file_iterator->second.first, record.absolute_file_offset,
                      record.size_bytes, file_iterator->second.second};
      if (tensor->payload_sha256.has_value()) {
        const std::string actual = artifact_internal::sha256_hex(
            *file_iterator->second.second, record.absolute_file_offset,
            record.size_bytes);
        if (actual != *tensor->payload_sha256) {
          throw ArtifactError("tensor payload SHA-256 mismatch: " +
                              tensor->semantic_name);
        }
      }
    }
  }
}

void validate_aliases(std::vector<ArtifactTensor> &tensors) {
  std::map<std::string, ArtifactTensor *, std::less<>> by_name;
  for (ArtifactTensor &tensor : tensors) {
    if (!by_name.emplace(tensor.semantic_name, &tensor).second) {
      throw ArtifactError("duplicate semantic tensor name: " +
                          tensor.semantic_name);
    }
  }
  for (ArtifactTensor &tensor : tensors) {
    if (!tensor.alias_of.has_value()) continue;
    if (*tensor.alias_of == tensor.semantic_name) {
      throw ArtifactError("tensor aliases itself: " + tensor.semantic_name);
    }
    const auto target_iterator = by_name.find(*tensor.alias_of);
    if (target_iterator == by_name.end()) {
      throw ArtifactError("tensor alias target is missing: " +
                          *tensor.alias_of);
    }
    const ArtifactTensor &target = *target_iterator->second;
    if (target.alias_of.has_value() || !target.source.has_value()) {
      throw ArtifactError(
          "tensor alias target must be canonical physical storage: " +
          *tensor.alias_of);
    }
    if (tensor.dtype != target.dtype || tensor.shape != target.shape ||
        tensor.layout != target.layout) {
      throw ArtifactError("tensor alias metadata does not match target: " +
                          tensor.semantic_name);
    }
  }
}

std::vector<int64_t> shape1(int64_t first) { return {first}; }

std::vector<int64_t> shape2(int64_t first, int64_t second) {
  return {first, second};
}

struct ExpectedTensor {
  WeightRole role;
  int layer;
  std::vector<int64_t> shape;
  TensorLayout layout;
};

int64_t checked_product(int first, int second, std::string_view field) {
  const int64_t result =
      static_cast<int64_t>(first) * static_cast<int64_t>(second);
  if (result > std::numeric_limits<int>::max()) {
    throw ArtifactError(std::string(field) + ": dimension exceeds range");
  }
  return result;
}

void validate_model_tensors(const ModelSpec &model,
                            const std::vector<ArtifactTensor> &tensors) {
  const int64_t query_width =
      checked_product(model.num_attention_heads, model.head_dim, "query width");
  const int64_t kv_width =
      checked_product(model.num_kv_heads, model.head_dim, "KV width");
  if (query_width > std::numeric_limits<int64_t>::max() - 2 * kv_width) {
    throw ArtifactError("QKV width overflows");
  }
  const int64_t qkv_width = query_width + 2 * kv_width;
  const int64_t gate_up_width =
      checked_product(2, model.intermediate_size, "gate/up width");

  std::vector<ExpectedTensor> expected{
      {WeightRole::kTokenEmbedding, -1,
       shape2(model.vocab_size, model.hidden_size), TensorLayout::kRowMajor},
      {WeightRole::kFinalNorm, -1, shape1(model.hidden_size),
       TensorLayout::kRowMajor},
      {WeightRole::kLmHead, -1, shape2(model.vocab_size, model.hidden_size),
       TensorLayout::kRowMajor},
  };
  for (int layer = 0; layer < model.num_layers; ++layer) {
    expected.push_back({WeightRole::kInputNorm, layer,
                        shape1(model.hidden_size), TensorLayout::kRowMajor});
    expected.push_back({WeightRole::kQkv, layer,
                        shape2(qkv_width, model.hidden_size),
                        TensorLayout::kFusedQkvRowMajor});
    if (model.qkv_bias) {
      expected.push_back({WeightRole::kQkvBias, layer, shape1(qkv_width),
                          TensorLayout::kRowMajor});
    }
    if (model.qk_norm) {
      expected.push_back({WeightRole::kQNorm, layer, shape1(model.head_dim),
                          TensorLayout::kRowMajor});
      expected.push_back({WeightRole::kKNorm, layer, shape1(model.head_dim),
                          TensorLayout::kRowMajor});
    }
    expected.push_back({WeightRole::kOProj, layer,
                        shape2(model.hidden_size, query_width),
                        TensorLayout::kRowMajor});
    expected.push_back({WeightRole::kPostAttentionNorm, layer,
                        shape1(model.hidden_size), TensorLayout::kRowMajor});
    expected.push_back({WeightRole::kGateUp, layer,
                        shape2(gate_up_width, model.hidden_size),
                        TensorLayout::kFusedGateUpRowMajor});
    expected.push_back({WeightRole::kDown, layer,
                        shape2(model.hidden_size, model.intermediate_size),
                        TensorLayout::kRowMajor});
  }

  std::map<std::pair<WeightRole, int>, const ArtifactTensor *> actual;
  for (const ArtifactTensor &tensor : tensors) {
    if (tensor.layer >= model.num_layers) {
      throw ArtifactError("tensor layer is outside model range: " +
                          tensor.semantic_name);
    }
    if (tensor.dtype != model.weight_dtype) {
      throw ArtifactError("tensor dtype does not match model weight dtype: " +
                          tensor.semantic_name);
    }
    actual.emplace(std::make_pair(tensor.role, tensor.layer), &tensor);
  }
  if (actual.size() != expected.size()) {
    throw ArtifactError(
        "tensor index does not contain the exact dense-decoder weight set");
  }
  for (const ExpectedTensor &item : expected) {
    const auto iterator = actual.find({item.role, item.layer});
    if (iterator == actual.end()) {
      throw ArtifactError("tensor index is missing a required model weight");
    }
    const ArtifactTensor &tensor = *iterator->second;
    if (tensor.shape != item.shape || tensor.layout != item.layout) {
      throw ArtifactError("tensor shape or layout is invalid for role: " +
                          tensor.semantic_name);
    }
  }

  const ArtifactTensor &embedding =
      *actual.at({WeightRole::kTokenEmbedding, -1});
  const ArtifactTensor &lm_head = *actual.at({WeightRole::kLmHead, -1});
  if (model.tied_embeddings) {
    if (lm_head.alias_of != embedding.semantic_name) {
      throw ArtifactError("tied LM head must alias the token embedding tensor");
    }
  } else if (lm_head.alias_of.has_value()) {
    throw ArtifactError(
        "untied LM head must have independent physical storage");
  }
  for (const ArtifactTensor &tensor : tensors) {
    if (tensor.alias_of.has_value() &&
        (&tensor != &lm_head || !model.tied_embeddings)) {
      throw ArtifactError(
          "dense-decoder schema only permits the tied LM head alias");
    }
  }
}

}  // namespace

const ArtifactTensor *ValidatedArtifact::find(WeightRole role,
                                              int layer) const noexcept {
  for (const ArtifactTensor &tensor : tensors_) {
    if (tensor.role == role && tensor.layer == layer) return &tensor;
  }
  return nullptr;
}

const ArtifactTensor *ValidatedArtifact::find(
    const std::string &semantic_name) const noexcept {
  for (const ArtifactTensor &tensor : tensors_) {
    if (tensor.semantic_name == semantic_name) return &tensor;
  }
  return nullptr;
}

std::shared_ptr<const ArtifactFile> ValidatedArtifact::file(
    ArtifactFileId id) const {
  if (id >= files_.size()) {
    throw ArtifactError("artifact file id is out of range");
  }
  return files_[id];
}

ValidatedArtifact ArtifactLoader::inspect(
    const std::filesystem::path &artifact_root) const {
  if (artifact_root.empty()) {
    throw ArtifactError("artifact root path must not be empty");
  }
  artifact_internal::ArtifactDirectory directory(artifact_root);
  auto manifest_file = directory.open_file("manifest.json");
  const ParsedManifest manifest = parse_manifest(
      read_text(*manifest_file, kMaximumManifestBytes, "manifest"));

  ValidatedArtifact result;
  result.root_path_ = directory.root_path();
  result.source_model_ = manifest.source;
  result.files_.push_back(manifest_file);

  std::map<std::string,
           std::pair<ArtifactFileId, std::shared_ptr<const ArtifactFile>>,
           std::less<>>
      files_by_path;
  for (const ManifestFileRecord &record : manifest.files) {
    auto file = directory.open_file(record.path);
    for (const auto &opened : result.files_) {
      if (file->same_physical_file(*opened)) {
        throw ArtifactError("artifact paths '" + opened->relative_path() +
                            "' and '" + record.path +
                            "' refer to the same physical file");
      }
    }
    if (file->size_bytes() != record.size_bytes) {
      throw ArtifactError("manifest file size mismatch: " + record.path);
    }
    const std::string digest =
        artifact_internal::sha256_hex(*file, 0, file->size_bytes());
    if (digest != record.sha256) {
      throw ArtifactError("manifest file SHA-256 mismatch: " + record.path);
    }
    if (result.files_.size() >= kInvalidArtifactFileId) {
      throw ArtifactError("artifact contains too many files");
    }
    const ArtifactFileId id = static_cast<ArtifactFileId>(result.files_.size());
    result.files_.push_back(file);
    files_by_path.emplace(record.path, std::make_pair(id, std::move(file)));
  }

  const auto required_file = [&files_by_path](const std::string &path)
      -> const std::shared_ptr<const ArtifactFile> & {
    const auto iterator = files_by_path.find(path);
    if (iterator == files_by_path.end()) {
      throw ArtifactError("manifest referenced file is not open: " + path);
    }
    return iterator->second.second;
  };

  result.model_spec_ = parse_model_spec(read_text(
      *required_file(manifest.model_file), kMaximumSchemaBytes, "model"));
  result.quantization_ =
      parse_quantization(read_text(*required_file(manifest.quantization_file),
                                   kMaximumSchemaBytes, "quant"));
  const std::set<std::string, std::less<>> weight_paths(
      manifest.weight_files.begin(), manifest.weight_files.end());
  result.tensors_ =
      parse_tensor_index(read_text(*required_file(manifest.tensor_index_file),
                                   kMaximumSchemaBytes, "tensor_index"),
                         weight_paths);
  if (manifest.generation_config_file.has_value()) {
    const JsonValue generation =
        parse_json(read_text(*required_file(*manifest.generation_config_file),
                             kMaximumSchemaBytes, "generation_config"),
                   "generation_config");
    static_cast<void>(json_object(generation, "generation_config"));
  }

  reconcile_safetensors(result.tensors_, manifest.weight_files, files_by_path);
  validate_aliases(result.tensors_);
  validate_model_tensors(result.model_spec_, result.tensors_);
  std::sort(result.tensors_.begin(), result.tensors_.end(),
            [](const ArtifactTensor &left, const ArtifactTensor &right) {
              return left.semantic_name < right.semantic_name;
            });
  return result;
}

}  // namespace ocat
