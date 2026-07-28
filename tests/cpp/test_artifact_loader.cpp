#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "artifact/artifact_path.h"
#include "artifact/sha256.h"
#include "ocat/artifact_loader.h"
#include "ocat/weight_plan.h"

namespace {

using namespace ocat;

struct TensorFixture {
  std::string name;
  std::string role;
  int layer = -1;
  std::string layout;
  std::vector<int64_t> shape;
  std::vector<std::byte> data;
};

struct FixtureOptions {
  bool duplicate_manifest_key = false;
  bool bad_tensor_hash = false;
  bool bad_alias_target = false;
  bool bad_index_shape = false;
  bool safetensors_gap = false;
  bool path_escape = false;
  bool empty_model_path = false;
  bool legacy_tensor_version = false;
  bool unsupported_tensor_version = false;
  bool missing_safetensors_metadata = false;
  bool bad_safetensors_format = false;
  bool bad_safetensors_schema = false;
  bool non_object_generation_config = false;
  bool nonportable_storage_file = false;
};

void check(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

std::span<const std::byte> bytes(const std::string &value) {
  return std::as_bytes(std::span(value.data(), value.size()));
}

std::string hash(const std::string &value) {
  return ocat::artifact_internal::sha256_hex(bytes(value));
}

std::string hash(const std::vector<std::byte> &value) {
  return ocat::artifact_internal::sha256_hex(value);
}

void write_file(const std::filesystem::path &path,
                const std::string &contents) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output) throw std::runtime_error("cannot create test fixture");
  output.write(contents.data(), static_cast<std::streamsize>(contents.size()));
  if (!output) throw std::runtime_error("cannot write test fixture");
}

std::string quoted(const std::string &value) { return "\"" + value + "\""; }

std::string shape_json(const std::vector<int64_t> &shape) {
  std::ostringstream output;
  output << "[";
  for (size_t index = 0; index < shape.size(); ++index) {
    if (index != 0) output << ",";
    output << shape[index];
  }
  output << "]";
  return output.str();
}

std::vector<std::byte> make_data(size_t bytes, uint8_t seed) {
  std::vector<std::byte> result(bytes);
  for (size_t index = 0; index < result.size(); ++index) {
    result[index] = static_cast<std::byte>(
        static_cast<uint8_t>(seed + static_cast<uint8_t>(index * 17)));
  }
  return result;
}

std::vector<TensorFixture> make_tensors() {
  return {
      {"token_embedding.weight",
       "token_embedding",
       -1,
       "row_major",
       {8, 4},
       make_data(64, 1)},
      {"layers.0.input_norm.weight",
       "input_norm",
       0,
       "row_major",
       {4},
       make_data(8, 2)},
      {"layers.0.qkv.weight",
       "qkv",
       0,
       "fused_qkv_row_major",
       {8, 4},
       make_data(64, 3)},
      {"layers.0.q_norm.weight",
       "q_norm",
       0,
       "row_major",
       {2},
       make_data(4, 4)},
      {"layers.0.k_norm.weight",
       "k_norm",
       0,
       "row_major",
       {2},
       make_data(4, 5)},
      {"layers.0.o_proj.weight",
       "o_proj",
       0,
       "row_major",
       {4, 4},
       make_data(32, 6)},
      {"layers.0.post_attention_norm.weight",
       "post_attention_norm",
       0,
       "row_major",
       {4},
       make_data(8, 7)},
      {"layers.0.gate_up.weight",
       "gate_up",
       0,
       "fused_gate_up_row_major",
       {12, 4},
       make_data(96, 8)},
      {"layers.0.down.weight",
       "down",
       0,
       "row_major",
       {4, 6},
       make_data(48, 9)},
      {"final_norm.weight",
       "final_norm",
       -1,
       "row_major",
       {4},
       make_data(8, 10)},
  };
}

std::string make_model_json() {
  return R"({
  "activation": "silu",
  "activation_dtype": "bf16",
  "head_dim": 2,
  "hidden_size": 4,
  "intermediate_size": 6,
  "kv_dtype": "bf16",
  "max_position_embeddings": 32,
  "model_kind": "dense_decoder",
  "norm_type": "rms_norm",
  "num_attention_heads": 2,
  "num_kv_heads": 1,
  "num_layers": 1,
  "qk_norm": true,
  "qkv_bias": false,
  "rms_norm_eps": 0.000001,
  "rope": {
    "factor": 1.0,
    "high_freq_factor": 0.0,
    "low_freq_factor": 0.0,
    "original_max_position_embeddings": 0,
    "scaling_type": "none",
    "theta": 10000.0
  },
  "schema_version": 1,
  "tied_embeddings": true,
  "vocab_size": 8,
  "weight_dtype": "bf16"
}
)";
}

std::string make_quant_json() {
  return R"({
  "activation_quant": {"type": "none"},
  "format_version": 1,
  "kv_quant": {
    "scale_dtype": null,
    "scale_granularity": null,
    "type": "none"
  },
  "weight_quant": {
    "group_size": null,
    "layout": null,
    "scale_dtype": null,
    "type": "none",
    "zero_point": false
  }
}
)";
}

struct SafeTensorsFixture {
  std::string file;
  std::map<std::string, std::string, std::less<>> payload_hashes;
};

SafeTensorsFixture make_safetensors(const std::vector<TensorFixture> &tensors,
                                    const FixtureOptions &options) {
  std::ostringstream header;
  std::vector<std::byte> payload;
  uint64_t cursor = options.safetensors_gap ? 1 : 0;
  if (options.safetensors_gap) payload.push_back(std::byte{0});
  std::map<std::string, std::string, std::less<>> payload_hashes;

  header << "{";
  bool first = true;
  if (!options.missing_safetensors_metadata) {
    header << "\"__metadata__\":{\"format\":"
           << quoted(options.bad_safetensors_format ? "other" : "ocat")
           << ",\"tensor_index_schema_version\":"
           << quoted(options.bad_safetensors_schema ? "1" : "2") << "}";
    first = false;
  }
  for (const TensorFixture &tensor : tensors) {
    if (!first) header << ",";
    first = false;
    header << quoted(tensor.name) << ":{\"data_offsets\":[" << cursor << ","
           << cursor + tensor.data.size()
           << "],\"dtype\":\"BF16\",\"shape\":" << shape_json(tensor.shape)
           << "}";
    payload.insert(payload.end(), tensor.data.begin(), tensor.data.end());
    cursor += tensor.data.size();
    payload_hashes.emplace(tensor.name, hash(tensor.data));
  }
  header << "}";
  std::string header_text = header.str();
  while (header_text.size() % 8 != 0) header_text.push_back(' ');

  std::string file(8, '\0');
  const uint64_t header_size = header_text.size();
  for (size_t index = 0; index < 8; ++index) {
    file[index] = static_cast<char>((header_size >> (index * 8)) & 0xff);
  }
  file += header_text;
  file.append(reinterpret_cast<const char *>(payload.data()), payload.size());
  return {std::move(file), std::move(payload_hashes)};
}

int tensor_schema_version(const FixtureOptions &options) {
  if (options.legacy_tensor_version) return 1;
  if (options.unsupported_tensor_version) return 3;
  return 2;
}

std::string make_index_json(
    const std::vector<TensorFixture> &tensors,
    const std::map<std::string, std::string, std::less<>> &payload_hashes,
    const FixtureOptions &options) {
  std::ostringstream output;
  output << "{\"schema_version\":" << tensor_schema_version(options)
         << ",\"tensors\":{";
  bool first = true;
  for (const TensorFixture &tensor : tensors) {
    if (!first) output << ",";
    first = false;
    std::vector<int64_t> shape = tensor.shape;
    if (options.bad_index_shape && tensor.name == "layers.0.q_norm.weight") {
      shape = {3};
    }
    std::string payload_hash = payload_hashes.at(tensor.name);
    if (options.bad_tensor_hash && tensor.name == "token_embedding.weight") {
      payload_hash.assign(64, '0');
    }
    output << quoted(tensor.name)
           << ":{\"alias_of\":null,\"dtype\":\"bf16\",\"layer\":";
    if (tensor.layer < 0) {
      output << "null";
    } else {
      output << tensor.layer;
    }
    const std::string storage_file =
        options.nonportable_storage_file
            ? "weights/model.safetensors\\u0000ignored"
            : "weights/model.safetensors";
    output << ",\"layout\":" << quoted(tensor.layout)
           << ",\"role\":" << quoted(tensor.role)
           << ",\"sha256\":" << quoted(payload_hash)
           << ",\"shape\":" << shape_json(shape)
           << ",\"storage_file\":" << quoted(storage_file)
           << ",\"storage_key\":" << quoted(tensor.name) << "}";
  }
  output << ",\"lm_head.weight\":{"
         << "\"alias_of\":"
         << quoted(options.bad_alias_target ? "missing.weight"
                                            : "token_embedding.weight")
         << ",\"dtype\":\"bf16\",\"layer\":null"
         << ",\"layout\":\"row_major\",\"role\":\"lm_head\""
         << ",\"sha256\":null,\"shape\":[8,4]"
         << ",\"storage_file\":null,\"storage_key\":null}}}\n";
  return output.str();
}

struct FileContents {
  std::string path;
  std::string contents;
};

std::string make_manifest(const std::vector<FileContents> &files,
                          const FixtureOptions &options) {
  std::ostringstream output;
  output << "{";
  output << "\"files\":[";
  for (size_t index = 0; index < files.size(); ++index) {
    if (index != 0) output << ",";
    output << "{\"path\":" << quoted(files[index].path)
           << ",\"sha256\":" << quoted(hash(files[index].contents))
           << ",\"size_bytes\":" << files[index].contents.size() << "}";
  }
  output << "],\"format\":\"ocat\"";
  if (options.duplicate_manifest_key) {
    output << ",\"format\":\"ocat\"";
  }
  output << ",\"format_version\":1"
         << ",\"generation_config_file\":";
  if (options.non_object_generation_config) {
    output << "\"generation_config.json\"";
  } else {
    output << "null";
  }
  output << ",\"model_file\":"
         << quoted(options.empty_model_path
                       ? ""
                       : (options.path_escape ? "../model.json" : "model.json"))
         << ",\"model_schema_version\":1"
         << ",\"quant_schema_version\":1"
         << ",\"quantization_file\":\"quant.json\""
         << ",\"source\":{\"architectures\":[\"Qwen3ForCausalLM\"]"
         << ",\"model_type\":\"qwen3\",\"reference\":\"test-model\""
         << ",\"revision\":null}"
         << ",\"tensor_index_file\":\"tensors.index.json\""
         << ",\"tensor_index_schema_version\":"
         << tensor_schema_version(options) << ",\"tokenizer_directory\":null"
         << ",\"weight_container\":\"safetensors\""
         << ",\"weight_files\":[\"weights/model.safetensors\"]}\n";
  return output.str();
}

class ArtifactFixture {
 public:
  explicit ArtifactFixture(const FixtureOptions &options = {}) {
    static std::atomic<uint64_t> counter = 0;
    const uint64_t id =
        static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count()) +
        counter.fetch_add(1);
    root = std::filesystem::temp_directory_path() /
           ("ocat-artifact-loader-test-" + std::to_string(id));
    std::filesystem::create_directories(root);

    const auto tensors = make_tensors();
    const auto safetensors = make_safetensors(tensors, options);
    const std::string model = make_model_json();
    const std::string quant = make_quant_json();
    const std::string index =
        make_index_json(tensors, safetensors.payload_hashes, options);
    std::vector<FileContents> files{
        {"model.json", model},
        {"quant.json", quant},
        {"tensors.index.json", index},
        {"weights/model.safetensors", safetensors.file},
    };
    if (options.non_object_generation_config) {
      files.push_back({"generation_config.json", "[]\n"});
    }
    for (const FileContents &file : files) {
      write_file(root / std::filesystem::path(file.path), file.contents);
    }
    write_file(root / "manifest.json", make_manifest(files, options));
  }

  ~ArtifactFixture() {
    std::error_code error;
    std::filesystem::remove_all(root, error);
    if (!outside_root.empty()) {
      std::filesystem::remove_all(outside_root, error);
    }
  }

  void corrupt_model() const {
    std::ofstream output(root / "model.json", std::ios::binary | std::ios::app);
    output.put(' ');
  }

  void replace_manifest_text(const std::string &before,
                             const std::string &after) const {
    std::ifstream input(root / "manifest.json", std::ios::binary);
    if (!input) throw std::runtime_error("cannot read test manifest");
    std::ostringstream contents;
    contents << input.rdbuf();
    std::string text = contents.str();
    const size_t position = text.find(before);
    if (position == std::string::npos) {
      throw std::runtime_error("test manifest replacement target is missing");
    }
    text.replace(position, before.size(), after);
    write_file(root / "manifest.json", text);
  }

  bool add_hard_link_alias() const {
    std::error_code error;
    std::filesystem::create_hard_link(root / "model.json",
                                      root / "model-alias.json", error);
    if (error) return false;
    const std::string model = make_model_json();
    const std::string prefix =
        "\"files\":[{\"path\":\"model-alias.json\",\"sha256\":\"" +
        hash(model) + "\",\"size_bytes\":" + std::to_string(model.size()) +
        "},";
    replace_manifest_text("\"files\":[", prefix);
    return true;
  }

  bool redirect_weights_through_symlink() {
    outside_root = root;
    outside_root += "-outside";
    std::error_code error;
    std::filesystem::create_directories(outside_root, error);
    if (error) return false;
    std::filesystem::rename(root / "weights", outside_root / "weights", error);
    if (error) return false;
    std::filesystem::create_directory_symlink(outside_root / "weights",
                                              root / "weights", error);
    if (!error) return true;
    std::filesystem::rename(outside_root / "weights", root / "weights", error);
    std::filesystem::remove_all(outside_root, error);
    outside_root.clear();
    return false;
  }

  std::filesystem::path root;
  std::filesystem::path outside_root;
};

template <typename Function>
void expect_artifact_error(Function function, const std::string &message) {
  try {
    function();
  } catch (const ArtifactError &) {
    return;
  }
  throw std::runtime_error(message);
}

template <typename Function>
void expect_artifact_error_containing(Function function,
                                      const std::string &expected,
                                      const std::string &message) {
  try {
    function();
  } catch (const ArtifactError &error) {
    if (std::string(error.what()).find(expected) != std::string::npos) return;
    throw std::runtime_error(message + ": " + error.what());
  }
  throw std::runtime_error(message);
}

void test_sha256() {
  check(hash("") ==
            "e3b0c44298fc1c149afbf4c8996fb924"
            "27ae41e4649b934ca495991b7852b855",
        "empty SHA-256 vector failed");
  check(hash("abc") ==
            "ba7816bf8f01cfea414140de5dae2223"
            "b00361a396177a9cb410ff61f20015ad",
        "abc SHA-256 vector failed");
}

void test_portable_artifact_paths() {
  std::vector<std::string> invalid{
      "",
      ".",
      "..",
      "/model.json",
      "model.json/",
      "weights//model.safetensors",
      "weights/./model.safetensors",
      "weights/../model.safetensors",
      R"(weights\model.safetensors)",
      "C:model.json",
      "weights/a:b",
      "weights/a<b",
      "weights/a>b",
      "weights/a\"b",
      "weights/a|b",
      "weights/a?b",
      "weights/a*b",
      "weights/model.",
      "weights/model ",
      "CON",
      "weights/con.txt",
      "weights/PrN",
      "weights/aux.bin",
      "weights/NUL",
      "weights/com1.bin",
      "weights/COM9",
      "weights/lpt1.bin",
      "weights/LPT9",
      "weights/NUL .txt",
      "weights/COM1 .bin",
      "weights/CONIN$",
      "weights/conout$.bin",
  };
  std::string nul = "weights/a";
  nul.push_back('\0');
  nul += "b";
  invalid.push_back(std::move(nul));
  std::string control = "weights/a";
  control.push_back('\x01');
  control += "b";
  invalid.push_back(std::move(control));
  std::string unit_separator = "weights/a";
  unit_separator.push_back('\x1f');
  unit_separator += "b";
  invalid.push_back(std::move(unit_separator));
  std::string del = "weights/a";
  del.push_back('\x7f');
  del += "b";
  invalid.push_back(std::move(del));
  invalid.push_back("weights/\xc3\xa9.bin");

  for (const std::string &path : invalid) {
    expect_artifact_error(
        [&] {
          artifact_internal::validate_relative_artifact_path(path, "test.path");
        },
        "nonportable artifact path was accepted");
  }

  for (const std::string &path :
       {"model.json", "weights/model.safetensors", "weights/COM0.bin",
        "weights/COM10.bin", "weights/console.txt", ".hidden"}) {
    artifact_internal::validate_relative_artifact_path(path, "test.path");
  }
  check(artifact_internal::portable_artifact_path_key(
            "Weights/Model.SAFETENSORS") == "weights/model.safetensors",
        "portable artifact path key is not case insensitive");
}

void test_valid_artifact_and_placement() {
  ArtifactFixture fixture;
  const ValidatedArtifact artifact = ArtifactLoader{}.inspect(fixture.root);
  check(artifact.model_spec().hidden_size == 4, "model spec was not loaded");
  check(artifact.tensors().size() == 11, "unexpected logical tensor count");
  check(artifact.files().size() == 5,
        "verified file handles were not retained");

  const ArtifactTensor *embedding = artifact.find(WeightRole::kTokenEmbedding);
  const ArtifactTensor *lm_head = artifact.find(WeightRole::kLmHead);
  check(embedding != nullptr && embedding->source.has_value(),
        "embedding source was not resolved");
  check(lm_head != nullptr && lm_head->alias_of == "token_embedding.weight",
        "LM head alias was not loaded");

  std::array<std::byte, 4> source_bytes{};
  embedding->source->file->read_exact(embedding->source->absolute_file_offset,
                                      source_bytes);
  check(source_bytes[0] == std::byte{1} && source_bytes[1] == std::byte{18},
        "validated source handle returned wrong data");

  const WeightPlacementPlan first = make_weight_placement_plan(artifact);
  const WeightPlacementPlan second = make_weight_placement_plan(artifact);
  check(first.arena_bytes == second.arena_bytes &&
            first.weights.size() == second.weights.size(),
        "weight placement is not deterministic");
  check(first.arena_bytes % 256 == 0, "weight arena is not aligned");
  check(first.materializations.size() == 11,
        "unexpected materialization count");

  const auto embedding_device = first.find(WeightRole::kTokenEmbedding);
  const auto lm_head_device = first.find(WeightRole::kLmHead);
  check(embedding_device.has_value() && lm_head_device.has_value(),
        "device weight lookup failed");
  check(embedding_device->offset_bytes == lm_head_device->offset_bytes &&
            embedding_device->physical_storage ==
                lm_head_device->physical_storage,
        "alias did not share physical storage");
  for (const DeviceWeightSlice &weight : first.weights) {
    check(weight.offset_bytes % 256 == 0,
          "device weight offset is not aligned");
  }
  expect_artifact_error(
      [&] { static_cast<void>(make_weight_placement_plan(artifact, 512)); },
      "weight alignment above the arena guarantee was accepted");

  const ModelArtifact compatibility =
      first.as_model_artifact(fixture.root.string());
  check(compatibility.weight_bytes == first.arena_bytes,
        "compatibility artifact has wrong arena size");
  check(compatibility.find(WeightRole::kLmHead).has_value(),
        "compatibility artifact lookup failed");
}

void test_manifest_and_file_validation() {
  {
    ArtifactFixture fixture(FixtureOptions{.duplicate_manifest_key = true});
    expect_artifact_error([&] { ArtifactLoader{}.inspect(fixture.root); },
                          "duplicate manifest key was accepted");
  }
  {
    ArtifactFixture fixture;
    fixture.corrupt_model();
    expect_artifact_error([&] { ArtifactLoader{}.inspect(fixture.root); },
                          "manifest size/hash mismatch was accepted");
  }
  {
    ArtifactFixture fixture(FixtureOptions{.path_escape = true});
    expect_artifact_error([&] { ArtifactLoader{}.inspect(fixture.root); },
                          "artifact path escape was accepted");
  }
  {
    ArtifactFixture fixture(FixtureOptions{.empty_model_path = true});
    expect_artifact_error([&] { ArtifactLoader{}.inspect(fixture.root); },
                          "empty artifact path was accepted");
  }
  {
    ArtifactFixture fixture;
    std::string root = fixture.root.string();
    root.push_back('\0');
    root += "ignored";
    expect_artifact_error(
        [&] { ArtifactLoader{}.inspect(std::filesystem::path(root)); },
        "embedded NUL artifact root was accepted");
  }
  {
    ArtifactFixture fixture;
    fixture.replace_manifest_text(
        "\"model_file\":\"model.json\"",
        "\"model_file\":\"model.json\\u0000ignored\"");
    expect_artifact_error_containing(
        [&] { ArtifactLoader{}.inspect(fixture.root); },
        "nonportable character", "embedded NUL artifact path was accepted");
  }
  {
    ArtifactFixture fixture;
    fixture.replace_manifest_text(
        "\"weight_files\":[\"weights/model.safetensors\"]",
        "\"weight_files\":[\"weights/model.safetensors\","
        "\"Weights/Model.safetensors\"]");
    expect_artifact_error_containing(
        [&] { ArtifactLoader{}.inspect(fixture.root); },
        "case-insensitive collision",
        "case-colliding weight paths were accepted");
  }
  {
    ArtifactFixture fixture;
    const std::string prefix =
        "\"files\":[{\"path\":\"MODEL.JSON\",\"sha256\":\"" +
        std::string(64, '0') + "\",\"size_bytes\":0},";
    fixture.replace_manifest_text("\"files\":[", prefix);
    expect_artifact_error_containing(
        [&] { ArtifactLoader{}.inspect(fixture.root); },
        "case-insensitive collision",
        "case-colliding manifest file paths were accepted");
  }
  {
    ArtifactFixture fixture;
    const std::string prefix =
        "\"files\":[{\"path\":\"MANIFEST.JSON\",\"sha256\":\"" +
        std::string(64, '0') + "\",\"size_bytes\":0},";
    fixture.replace_manifest_text("\"files\":[", prefix);
    expect_artifact_error_containing(
        [&] { ArtifactLoader{}.inspect(fixture.root); },
        "manifest cannot hash itself",
        "case-variant manifest self-reference was accepted");
  }
  {
    ArtifactFixture fixture(FixtureOptions{.nonportable_storage_file = true});
    expect_artifact_error_containing(
        [&] { ArtifactLoader{}.inspect(fixture.root); },
        "nonportable character",
        "nonportable tensor storage path was accepted");
  }
  {
    ArtifactFixture fixture;
    if (fixture.add_hard_link_alias()) {
      expect_artifact_error_containing(
          [&] { ArtifactLoader{}.inspect(fixture.root); }, "same physical file",
          "physical artifact file alias was accepted");
    }
  }
  {
    ArtifactFixture fixture(FixtureOptions{.legacy_tensor_version = true});
    expect_artifact_error([&] { ArtifactLoader{}.inspect(fixture.root); },
                          "legacy tensor index version was accepted");
  }
  {
    ArtifactFixture fixture(FixtureOptions{.unsupported_tensor_version = true});
    expect_artifact_error([&] { ArtifactLoader{}.inspect(fixture.root); },
                          "unsupported tensor index version was accepted");
  }
  {
    ArtifactFixture fixture(
        FixtureOptions{.non_object_generation_config = true});
    expect_artifact_error([&] { ArtifactLoader{}.inspect(fixture.root); },
                          "non-object generation config was accepted");
  }
  {
    ArtifactFixture fixture;
    if (fixture.redirect_weights_through_symlink()) {
      expect_artifact_error(
          [&] { ArtifactLoader{}.inspect(fixture.root); },
          "weight path outside the opened artifact root was accepted");
    }
  }
}

void test_tensor_validation() {
  {
    ArtifactFixture fixture(
        FixtureOptions{.missing_safetensors_metadata = true});
    expect_artifact_error([&] { ArtifactLoader{}.inspect(fixture.root); },
                          "missing safetensors metadata was accepted");
  }
  {
    ArtifactFixture fixture(FixtureOptions{.bad_safetensors_format = true});
    expect_artifact_error([&] { ArtifactLoader{}.inspect(fixture.root); },
                          "invalid safetensors format metadata was accepted");
  }
  {
    ArtifactFixture fixture(FixtureOptions{.bad_safetensors_schema = true});
    expect_artifact_error([&] { ArtifactLoader{}.inspect(fixture.root); },
                          "invalid safetensors schema metadata was accepted");
  }
  {
    ArtifactFixture fixture(FixtureOptions{.bad_tensor_hash = true});
    expect_artifact_error([&] { ArtifactLoader{}.inspect(fixture.root); },
                          "tensor payload hash mismatch was accepted");
  }
  {
    ArtifactFixture fixture(FixtureOptions{.bad_alias_target = true});
    expect_artifact_error([&] { ArtifactLoader{}.inspect(fixture.root); },
                          "missing alias target was accepted");
  }
  {
    ArtifactFixture fixture(FixtureOptions{.bad_index_shape = true});
    expect_artifact_error([&] { ArtifactLoader{}.inspect(fixture.root); },
                          "tensor shape mismatch was accepted");
  }
  {
    ArtifactFixture fixture(FixtureOptions{.safetensors_gap = true});
    expect_artifact_error([&] { ArtifactLoader{}.inspect(fixture.root); },
                          "safetensors data gap was accepted");
  }
}

}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc == 2) {
      const ValidatedArtifact artifact =
          ArtifactLoader{}.inspect(std::filesystem::path(argv[1]));
      const WeightPlacementPlan placement =
          make_weight_placement_plan(artifact);
      check(!placement.weights.empty() && placement.arena_bytes != 0,
            "external artifact produced an empty placement");
      std::cout << "external artifact validated\n";
      return 0;
    }
    test_sha256();
    test_portable_artifact_paths();
    test_valid_artifact_and_placement();
    test_manifest_and_file_validation();
    test_tensor_validation();
    std::cout << "artifact loader tests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
}
