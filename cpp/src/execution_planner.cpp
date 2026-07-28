#include "ocat/execution_planner.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ocat {

struct PlanBlueprint::TrustedState {
  MemoryPlan memory_plan;
  KVLayoutPlan kv_plan;
  std::vector<ExecutionPlanBlueprint> prefill_plans;
  std::vector<ExecutionPlanBlueprint> decode_plans;
};

KernelArgument KernelArgument::buffer_argument(
    uint16_t argument_index, BufferRegion region, BufferAccess access,
    ArgumentBindingTime binding_time, DType dtype, uint32_t required_alignment,
    KernelArgumentKind kind) {
  KernelArgument argument;
  argument.argument_index = argument_index;
  argument.kind = kind;
  argument.binding_time = binding_time;
  argument.access = access;
  argument.dtype = dtype;
  argument.required_alignment = required_alignment;
  argument.buffer = region;
  return argument;
}

KernelArgument KernelArgument::scalar_argument(uint16_t argument_index,
                                               ScalarValue value) {
  KernelArgument argument;
  argument.argument_index = argument_index;
  argument.kind = KernelArgumentKind::kScalar;
  argument.binding_time = ArgumentBindingTime::kPlan;
  argument.access = BufferAccess::kRead;
  argument.scalar = value;
  return argument;
}

KernelArgument KernelArgument::runtime_scalar_argument(uint16_t argument_index,
                                                       ScalarType type,
                                                       RuntimeScalar source) {
  KernelArgument argument;
  argument.argument_index = argument_index;
  argument.kind = KernelArgumentKind::kScalar;
  argument.binding_time = ArgumentBindingTime::kRuntime;
  argument.access = BufferAccess::kRead;
  argument.scalar.type = type;
  argument.runtime_scalar = source;
  return argument;
}

void LoadTimeBindings::bind(BufferSlot slot, DeviceBufferView view) {
  const size_t index = static_cast<size_t>(slot);
  if (index >= static_cast<size_t>(BufferSlot::kCount)) {
    throw std::invalid_argument("invalid load-time buffer slot");
  }
  values[index] = view;
  bound[index] = true;
}

void LoadTimeBindings::retain(std::shared_ptr<void> allocation_owner) {
  if (allocation_owner == nullptr) {
    throw std::invalid_argument("load-time allocation owner is null");
  }
  owner = std::move(allocation_owner);
}

namespace {

struct BindingSpec {
  BufferRegion region;
  BufferAccess access;
  ArgumentBindingTime binding_time = ArgumentBindingTime::kRuntime;
  DType dtype = DType::kF32;
  uint32_t alignment = 1;
  KernelArgumentKind kind = KernelArgumentKind::kTensor;
};

struct RuntimeScalarSpec {
  ScalarType type;
  RuntimeScalar source;
};

using WeightKey = std::pair<int, int>;

struct WeightLayout {
  size_t arena_bytes = 0;
  std::map<WeightKey, BufferRegion> regions;
};

int64_t checked_mul(int64_t lhs, int64_t rhs, const char *label) {
  if (lhs < 0 || rhs < 0 ||
      (lhs != 0 && rhs > std::numeric_limits<int64_t>::max() / lhs)) {
    throw std::overflow_error(std::string("overflow while planning ") + label);
  }
  return lhs * rhs;
}

int64_t checked_add(int64_t lhs, int64_t rhs, const char *label) {
  if (lhs < 0 || rhs < 0 || rhs > std::numeric_limits<int64_t>::max() - lhs) {
    throw std::overflow_error(std::string("overflow while planning ") + label);
  }
  return lhs + rhs;
}

size_t checked_size(int64_t value, const char *label) {
  if (value < 0 ||
      static_cast<uint64_t>(value) >
          static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    throw std::overflow_error(std::string("invalid size while planning ") +
                              label);
  }
  return static_cast<size_t>(value);
}

size_t align_up(size_t value, size_t alignment, const char *label) {
  if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
    throw std::invalid_argument("alignment must be a power of two");
  }
  const size_t mask = alignment - 1;
  if (value > std::numeric_limits<size_t>::max() - mask) {
    throw std::overflow_error(std::string("overflow while aligning ") + label);
  }
  return (value + mask) & ~mask;
}

int64_t add_aligned(int64_t total, int64_t bytes, const char *label) {
  const size_t aligned = align_up(checked_size(bytes, label), 256, label);
  if (aligned > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
    throw std::overflow_error(std::string("overflow while planning ") + label);
  }
  return checked_add(total, static_cast<int64_t>(aligned), label);
}

int64_t dtype_bytes(DType dtype) {
  return static_cast<int64_t>((dtype_size_bits(dtype) + 7) / 8);
}

bool is_fp8(DType dtype) {
  return dtype == DType::kFP8E4M3 || dtype == DType::kFP8E5M2;
}

bool is_dense_runtime_dtype(DType dtype) {
  return dtype == DType::kF32 || dtype == DType::kF16 || dtype == DType::kBF16;
}

void validate_model(const ModelSpec &model) {
  if (model.num_layers <= 0 || model.hidden_size <= 0 ||
      model.intermediate_size <= 0 || model.vocab_size <= 0 ||
      model.num_attention_heads <= 0 || model.num_kv_heads <= 0 ||
      model.head_dim <= 0 || model.max_position_embeddings <= 0) {
    throw std::invalid_argument("ModelSpec dimensions must all be positive");
  }
  if (model.num_attention_heads % model.num_kv_heads != 0) {
    throw std::invalid_argument(
        "num_attention_heads must be divisible by num_kv_heads");
  }
  if (model.head_dim % 2 != 0 || model.head_dim > 256) {
    throw std::invalid_argument(
        "native attention requires an even head_dim no greater than 256");
  }
  if (!is_dense_runtime_dtype(model.weight_dtype) ||
      !is_dense_runtime_dtype(model.activation_dtype) ||
      !is_dense_runtime_dtype(model.kv_dtype) ||
      model.weight_dtype != model.activation_dtype ||
      model.kv_dtype != model.activation_dtype) {
    throw std::invalid_argument(
        "dense runtime requires matching F32, F16, or BF16 dtypes");
  }
  if (model.norm_type != NormType::kRMSNorm) {
    throw std::invalid_argument(
        "the first dense-decoder planner supports RMSNorm only");
  }
  if (model.activation != ActivationType::kSilu) {
    throw std::invalid_argument(
        "the first dense-decoder planner supports SwiGLU/SiLU only");
  }
  if (model.rope.scaling_type != RopeScalingType::kNone &&
      model.rope.scaling_type != RopeScalingType::kLinear) {
    throw std::invalid_argument("native RoPE supports none or linear scaling");
  }
  if (!std::isfinite(model.rope.theta) || model.rope.theta <= 0.0f ||
      !std::isfinite(model.rope.factor) || model.rope.factor <= 0.0f ||
      !std::isfinite(model.rms_norm_eps) || model.rms_norm_eps <= 0.0f) {
    throw std::invalid_argument(
        "model normalization and RoPE parameters must be positive and finite");
  }
}

void validate_device(const ModelSpec &model, const DeviceInfo &device) {
  if (device.arch == ArchFamily::kUnknown) {
    throw std::invalid_argument("unsupported or unknown GPU architecture");
  }
  if ((model.weight_dtype == DType::kBF16 ||
       model.activation_dtype == DType::kBF16 ||
       model.kv_dtype == DType::kBF16) &&
      !device.supports_bf16) {
    throw std::invalid_argument("device does not support requested BF16 path");
  }
  if ((is_fp8(model.weight_dtype) || is_fp8(model.activation_dtype) ||
       is_fp8(model.kv_dtype)) &&
      !device.supports_fp8) {
    throw std::invalid_argument("device does not support requested FP8 path");
  }
  if (device.sm_major > 0) {
    const auto detected = arch_family_from_sm(device.sm_major, device.sm_minor);
    if (detected != device.arch) {
      throw std::invalid_argument(
          "DeviceInfo architecture does not match its SM version");
    }
  }
}

void validate_config(const ModelSpec &model, const PlannerConfig &config) {
  if (config.kv_block_size <= 0) {
    throw std::invalid_argument("kv_block_size must be positive");
  }
  if (config.max_workspace_bytes <= 0) {
    throw std::invalid_argument("max_workspace_bytes must be positive");
  }
  if (config.limits.max_requests <= 0 || config.limits.max_batch_size <= 0 ||
      config.limits.max_seq_len <= 0 ||
      config.limits.max_tokens_per_step <= 0) {
    throw std::invalid_argument("EngineLimits values must be positive");
  }
  if (config.limits.max_batch_size > config.limits.max_requests) {
    throw std::invalid_argument("max_batch_size must not exceed max_requests");
  }
  if (config.limits.max_tokens_per_step < config.limits.max_batch_size) {
    throw std::invalid_argument(
        "max_tokens_per_step must cover a full decode batch");
  }
  if (config.limits.max_seq_len > model.max_position_embeddings) {
    throw std::invalid_argument("max_seq_len exceeds the model position limit");
  }
  if (config.kv_backend != KVBackend::kContiguousDebug) {
    throw std::invalid_argument(
        "the executable runtime supports contiguous KV only");
  }
  if (config.kv_backend == KVBackend::kContiguousDebug &&
      model.kv_dtype != model.activation_dtype) {
    throw std::invalid_argument(
        "contiguous KV requires matching activation and KV dtypes");
  }
  if (config.prefill_logits_mode == LogitsMode::kSelected ||
      !config.selected_positions.empty()) {
    throw std::invalid_argument("selected-position logits are not executable");
  }
}

bool is_layer_weight(WeightRole role) {
  return role != WeightRole::kTokenEmbedding &&
         role != WeightRole::kFinalNorm && role != WeightRole::kLmHead;
}

size_t expected_weight_bytes(const ModelSpec &model, WeightRole role) {
  int64_t elements = 0;
  const int64_t query_width =
      checked_mul(model.num_attention_heads, model.head_dim, "query width");
  const int64_t kv_width =
      checked_mul(model.num_kv_heads, model.head_dim, "KV width");
  switch (role) {
    case WeightRole::kTokenEmbedding:
    case WeightRole::kLmHead:
      elements = checked_mul(model.vocab_size, model.hidden_size,
                             "embedding elements");
      break;
    case WeightRole::kInputNorm:
    case WeightRole::kPostAttentionNorm:
    case WeightRole::kFinalNorm:
      elements = model.hidden_size;
      break;
    case WeightRole::kQkv:
      elements = checked_mul(
          checked_add(query_width, checked_mul(2, kv_width, "KV width"),
                      "QKV width"),
          model.hidden_size, "QKV elements");
      break;
    case WeightRole::kQkvBias:
      elements = checked_add(query_width, checked_mul(2, kv_width, "KV width"),
                             "QKV width");
      break;
    case WeightRole::kQNorm:
    case WeightRole::kKNorm:
      elements = model.head_dim;
      break;
    case WeightRole::kOProj:
      elements =
          checked_mul(model.hidden_size, query_width, "O projection elements");
      break;
    case WeightRole::kGateUp:
      elements =
          checked_mul(checked_mul(2, model.intermediate_size, "gate/up width"),
                      model.hidden_size, "gate/up elements");
      break;
    case WeightRole::kDown:
      elements = checked_mul(model.hidden_size, model.intermediate_size,
                             "down projection elements");
      break;
  }
  const int64_t bits = checked_mul(
      elements, static_cast<int64_t>(dtype_size_bits(model.weight_dtype)),
      "weight bits");
  if (bits % 8 != 0) {
    throw std::invalid_argument("weight byte size is not integral");
  }
  return checked_size(bits / 8, "weight bytes");
}

void validate_artifact(const ModelSpec &model, const ModelArtifact &artifact) {
  if (artifact.weight_bytes == 0) {
    throw std::invalid_argument("model artifact contains no weights");
  }
  if (artifact.weight_bytes >
      static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
    throw std::invalid_argument("model artifact is too large");
  }

  std::set<std::pair<int, int>> keys;
  for (const auto &weight : artifact.weights) {
    if (weight.size_bytes == 0) {
      throw std::invalid_argument("model artifact contains an empty weight");
    }
    if (weight.offset_bytes > artifact.weight_bytes ||
        weight.size_bytes > artifact.weight_bytes - weight.offset_bytes) {
      throw std::invalid_argument("weight slice is outside the artifact");
    }
    if (weight.dtype != model.weight_dtype) {
      throw std::invalid_argument("weight dtype does not match ModelSpec");
    }
    if (is_layer_weight(weight.role)) {
      if (weight.layer < 0 || weight.layer >= model.num_layers) {
        throw std::invalid_argument(
            "layer weight is outside the model layer range");
      }
    } else if (weight.layer != -1) {
      throw std::invalid_argument("global weight must not have a layer index");
    }
    if (weight.role == WeightRole::kQkvBias && !model.qkv_bias) {
      throw std::invalid_argument("model artifact contains an unused QKV bias");
    }
    if ((weight.role == WeightRole::kQNorm ||
         weight.role == WeightRole::kKNorm) &&
        !model.qk_norm) {
      throw std::invalid_argument(
          "model artifact contains unused Q/K normalization");
    }
    if (weight.size_bytes != expected_weight_bytes(model, weight.role)) {
      throw std::invalid_argument(
          "weight slice byte size does not match ModelSpec");
    }
    const auto key = std::pair{static_cast<int>(weight.role), weight.layer};
    if (!keys.insert(key).second) {
      throw std::invalid_argument(
          "model artifact contains a duplicate weight role");
    }
  }

  const auto require_role = [&keys](WeightRole role, int layer = -1) {
    if (!keys.contains({static_cast<int>(role), layer})) {
      throw std::invalid_argument(
          "model artifact is missing a required weight role");
    }
  };
  require_role(WeightRole::kTokenEmbedding);
  require_role(WeightRole::kFinalNorm);
  if (!model.tied_embeddings) require_role(WeightRole::kLmHead);
  for (int layer = 0; layer < model.num_layers; ++layer) {
    require_role(WeightRole::kInputNorm, layer);
    require_role(WeightRole::kQkv, layer);
    require_role(WeightRole::kOProj, layer);
    require_role(WeightRole::kPostAttentionNorm, layer);
    require_role(WeightRole::kGateUp, layer);
    require_role(WeightRole::kDown, layer);
    if (model.qkv_bias) require_role(WeightRole::kQkvBias, layer);
    if (model.qk_norm) {
      require_role(WeightRole::kQNorm, layer);
      require_role(WeightRole::kKNorm, layer);
    }
  }

  const auto embedding = artifact.find(WeightRole::kTokenEmbedding);
  const auto lm_head = artifact.find(WeightRole::kLmHead);
  if (model.tied_embeddings && lm_head.has_value() &&
      (lm_head->offset_bytes != embedding->offset_bytes ||
       lm_head->size_bytes != embedding->size_bytes)) {
    throw std::invalid_argument(
        "tied LM head must share the embedding storage");
  }

  std::vector<const WeightSlice *> ordered;
  ordered.reserve(artifact.weights.size());
  for (const auto &weight : artifact.weights) ordered.push_back(&weight);
  std::sort(ordered.begin(), ordered.end(),
            [](const WeightSlice *left, const WeightSlice *right) {
              if (left->offset_bytes != right->offset_bytes) {
                return left->offset_bytes < right->offset_bytes;
              }
              return left->size_bytes < right->size_bytes;
            });
  for (size_t index = 1; index < ordered.size(); ++index) {
    const WeightSlice &previous = *ordered[index - 1];
    const WeightSlice &current = *ordered[index];
    if (current.offset_bytes >= previous.offset_bytes + previous.size_bytes) {
      continue;
    }
    const bool tied_alias = model.tied_embeddings &&
                            current.offset_bytes == previous.offset_bytes &&
                            current.size_bytes == previous.size_bytes &&
                            ((current.role == WeightRole::kLmHead &&
                              previous.role == WeightRole::kTokenEmbedding) ||
                             (previous.role == WeightRole::kLmHead &&
                              current.role == WeightRole::kTokenEmbedding));
    if (!tied_alias) {
      throw std::invalid_argument(
          "model artifact contains overlapping weight slices");
    }
  }
}

WeightSlice require_weight(const ModelArtifact &artifact, WeightRole role,
                           int layer = -1) {
  const auto weight = artifact.find(role, layer);
  if (!weight.has_value()) {
    std::ostringstream message;
    message << "model artifact is missing weight role "
            << static_cast<int>(role);
    if (layer >= 0) message << " for layer " << layer;
    throw std::invalid_argument(message.str());
  }
  if (weight->offset_bytes > artifact.weight_bytes ||
      weight->size_bytes > artifact.weight_bytes - weight->offset_bytes) {
    throw std::invalid_argument("weight slice is outside the artifact");
  }
  return *weight;
}

WeightSlice lm_head_weight(const ModelSpec &model,
                           const ModelArtifact &artifact) {
  if (const auto lm_head = artifact.find(WeightRole::kLmHead);
      lm_head.has_value()) {
    return require_weight(artifact, WeightRole::kLmHead);
  }
  if (model.tied_embeddings) {
    return require_weight(artifact, WeightRole::kTokenEmbedding);
  }
  throw std::invalid_argument(
      "untied model artifact is missing the LM-head weight");
}

WeightKey weight_key(WeightRole role, int layer = -1) {
  return {static_cast<int>(role), layer};
}

WeightLayout make_weight_layout(const ModelArtifact &artifact) {
  WeightLayout layout;
  layout.arena_bytes = artifact.weight_bytes;
  for (const auto &weight : artifact.weights) {
    layout.regions.emplace(
        weight_key(weight.role, weight.layer),
        BufferRegion{BufferSlot::kWeights, weight.offset_bytes,
                     weight.size_bytes});
  }
  return layout;
}

BufferRegion require_weight_region(const WeightLayout &layout, WeightRole role,
                                   int layer = -1) {
  const auto found = layout.regions.find(weight_key(role, layer));
  if (found == layout.regions.end()) {
    throw std::logic_error("planned weight region is missing");
  }
  return found->second;
}

BufferRegion lm_head_region(const ModelSpec &model,
                            const ModelArtifact &artifact,
                            const WeightLayout &layout) {
  const WeightSlice weight = lm_head_weight(model, artifact);
  return require_weight_region(layout, weight.role, weight.layer);
}

LaunchConfig launch_for(KernelProvider provider) {
  LaunchConfig launch;
  launch.mode = provider == KernelProvider::kOcatNative
                    ? LaunchMode::kRuntimeResolved
                    : LaunchMode::kProviderManaged;
  return launch;
}

KernelInvocation invocation(
    KernelProvider provider, KernelOp op, uint16_t variant,
    const LaunchConfig &launch, std::initializer_list<BindingSpec> bindings,
    std::initializer_list<ScalarValue> scalars,
    std::initializer_list<RuntimeScalarSpec> runtime_scalars = {}) {
  KernelInvocation result;
  result.kernel_id = KernelId{provider, op, variant};
  result.launch = launch;
  uint16_t argument_index = 0;
  for (const auto &binding : bindings) {
    result.arguments.push_back(KernelArgument::buffer_argument(
        argument_index++, binding.region, binding.access, binding.binding_time,
        binding.dtype, binding.alignment, binding.kind));
  }
  for (const auto &scalar : scalars) {
    result.arguments.push_back(
        KernelArgument::scalar_argument(argument_index++, scalar));
  }
  for (const auto &scalar : runtime_scalars) {
    result.arguments.push_back(KernelArgument::runtime_scalar_argument(
        argument_index++, scalar.type, scalar.source));
  }
  return result;
}

void set_buffer_region(MemoryPlan &plan, BufferSlot slot, int64_t size_bytes) {
  const size_t index = static_cast<size_t>(slot);
  plan.buffer_regions[index] =
      BufferRegion{slot, 0, checked_size(size_bytes, "buffer region")};
}

MemoryPlan make_memory_plan(const ModelSpec &model, const WeightLayout &weights,
                            const PlannerConfig &config,
                            const KVLayoutPlan &kv_plan) {
  const int64_t activation_bytes = dtype_bytes(model.activation_dtype);
  const int64_t tokens = config.limits.max_tokens_per_step;

  const int64_t hidden =
      checked_mul(checked_mul(tokens, model.hidden_size, "hidden elements"),
                  activation_bytes, "hidden bytes");
  const int64_t qkv_width =
      checked_mul(model.num_attention_heads + 2LL * model.num_kv_heads,
                  model.head_dim, "qkv width");
  const int64_t qkv =
      checked_mul(checked_mul(tokens, qkv_width, "qkv elements"),
                  activation_bytes, "qkv bytes");
  const int64_t gate_up = checked_mul(
      checked_mul(tokens, 2LL * model.intermediate_size, "gate-up elements"),
      activation_bytes, "gate-up bytes");
  const int64_t mlp =
      checked_mul(checked_mul(tokens, model.intermediate_size, "mlp elements"),
                  activation_bytes, "mlp bytes");
  const int64_t attention = checked_mul(
      checked_mul(
          checked_mul(tokens, model.num_attention_heads, "attention heads"),
          model.head_dim, "attention elements"),
      activation_bytes, "attention bytes");

  int64_t prefill_logit_rows = config.limits.max_requests;
  if (config.prefill_logits_mode == LogitsMode::kAll) {
    prefill_logit_rows = tokens;
  } else if (config.prefill_logits_mode == LogitsMode::kSelected) {
    prefill_logit_rows = static_cast<int64_t>(config.selected_positions.size());
  }
  const int64_t logit_rows = std::max(
      prefill_logit_rows, static_cast<int64_t>(config.limits.max_batch_size));
  const int64_t lm_input = checked_mul(
      checked_mul(logit_rows, model.hidden_size, "LM input elements"),
      activation_bytes, "LM input bytes");
  const int64_t logits =
      checked_mul(checked_mul(logit_rows, model.vocab_size, "logit elements"),
                  static_cast<int64_t>(sizeof(float)), "logit bytes");

  MemoryPlan plan;
  if (weights.arena_bytes >
      static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
    throw std::overflow_error("weight arena exceeds planner capacity");
  }
  plan.weight_bytes = static_cast<int64_t>(weights.arena_bytes);
  set_buffer_region(plan, BufferSlot::kWeights, plan.weight_bytes);
  set_buffer_region(plan, BufferSlot::kInputTokens,
                    checked_mul(tokens, static_cast<int64_t>(sizeof(TokenId)),
                                "input token bytes"));
  set_buffer_region(plan, BufferSlot::kPositions,
                    checked_mul(tokens, static_cast<int64_t>(sizeof(int32_t)),
                                "position bytes"));
  set_buffer_region(plan, BufferSlot::kHidden, hidden);
  set_buffer_region(plan, BufferSlot::kResidual, hidden);
  set_buffer_region(plan, BufferSlot::kNorm, hidden);
  set_buffer_region(plan, BufferSlot::kQkvProjected, qkv);
  set_buffer_region(plan, BufferSlot::kQkv, qkv);
  set_buffer_region(plan, BufferSlot::kAttention, attention);
  set_buffer_region(plan, BufferSlot::kGateUp, gate_up);
  set_buffer_region(plan, BufferSlot::kMlp, mlp);
  set_buffer_region(plan, BufferSlot::kLmInput, lm_input);
  set_buffer_region(plan, BufferSlot::kLogits, logits);
  set_buffer_region(plan, BufferSlot::kKvPool, kv_plan.pool_bytes);

  const int64_t block_table_bytes = checked_mul(
      checked_mul(config.limits.max_requests,
                  config.limits.max_blocks_per_request, "block table elements"),
      static_cast<int64_t>(sizeof(int32_t)), "block table bytes");
  set_buffer_region(plan, BufferSlot::kBlockTables, block_table_bytes);
  set_buffer_region(plan, BufferSlot::kSequenceLengths,
                    checked_mul(config.limits.max_requests,
                                static_cast<int64_t>(sizeof(int32_t)),
                                "sequence length bytes"));
  set_buffer_region(plan, BufferSlot::kSlotMapping,
                    checked_mul(tokens, static_cast<int64_t>(sizeof(int32_t)),
                                "slot mapping bytes"));
  set_buffer_region(plan, BufferSlot::kSelectedTokenIndices,
                    checked_mul(tokens, static_cast<int64_t>(sizeof(int32_t)),
                                "selected token index bytes"));
  set_buffer_region(plan, BufferSlot::kWorkspace, config.max_workspace_bytes);

  plan.activation_bytes = 0;
  for (const BufferSlot slot :
       {BufferSlot::kHidden, BufferSlot::kResidual, BufferSlot::kNorm,
        BufferSlot::kQkvProjected, BufferSlot::kQkv, BufferSlot::kAttention,
        BufferSlot::kGateUp, BufferSlot::kMlp, BufferSlot::kLmInput,
        BufferSlot::kLogits}) {
    plan.activation_bytes = add_aligned(
        plan.activation_bytes,
        static_cast<int64_t>(
            plan.buffer_regions[static_cast<size_t>(slot)].size_bytes),
        "activation arena");
  }
  plan.kv_pool_bytes = kv_plan.pool_bytes;
  plan.workspace_bytes = config.max_workspace_bytes;
  plan.graph_static_bytes = 0;
  plan.metadata_bytes = 0;
  for (const BufferSlot slot :
       {BufferSlot::kInputTokens, BufferSlot::kPositions,
        BufferSlot::kBlockTables, BufferSlot::kSequenceLengths,
        BufferSlot::kSlotMapping, BufferSlot::kSelectedTokenIndices}) {
    plan.metadata_bytes = add_aligned(
        plan.metadata_bytes,
        static_cast<int64_t>(
            plan.buffer_regions[static_cast<size_t>(slot)].size_bytes),
        "metadata arena");
  }
  return plan;
}

KVLayoutPlan make_kv_plan(const ModelSpec &model, const PlannerConfig &config) {
  KVLayoutPlan plan;
  plan.backend = config.kv_backend;
  plan.layout = config.kv_backend == KVBackend::kContiguousDebug
                    ? KVLayout::kHND
                    : KVLayout::kNHD;
  plan.kv_dtype = model.kv_dtype;
  const bool contiguous = config.kv_backend == KVBackend::kContiguousDebug;
  plan.block_size =
      contiguous ? config.limits.max_seq_len : config.kv_block_size;
  plan.max_blocks_per_request =
      contiguous ? 1
                 : (config.limits.max_seq_len + config.kv_block_size - 1) /
                       config.kv_block_size;

  const int64_t total_blocks =
      checked_mul(config.limits.max_requests, plan.max_blocks_per_request,
                  "total KV blocks");
  const int64_t elements_per_layer_block = checked_mul(
      checked_mul(plan.block_size, model.num_kv_heads, "KV block heads"),
      model.head_dim, "KV block elements");
  const int64_t bytes_per_layer_block = checked_mul(
      elements_per_layer_block, dtype_bytes(model.kv_dtype), "KV block bytes");
  const int64_t one_side_bytes = checked_mul(
      checked_mul(total_blocks, model.num_layers, "layer KV blocks"),
      bytes_per_layer_block, "one KV side");
  const bool scaled = is_fp8(model.kv_dtype);
  plan.scale_granularity =
      scaled ? ScaleGranularity::kPerBlockPerKVHead : ScaleGranularity::kNone;
  const int64_t scale_stride =
      scaled
          ? checked_mul(model.num_kv_heads, static_cast<int64_t>(sizeof(float)),
                        "KV scale stride")
          : 0;
  const int64_t one_side_scale_bytes = checked_mul(
      checked_mul(total_blocks, model.num_layers, "layer KV scale blocks"),
      scale_stride, "one KV scale side");

  plan.k_base_offset = 0;
  plan.v_base_offset = static_cast<size_t>(one_side_bytes);
  plan.k_scale_base_offset =
      static_cast<size_t>(checked_mul(one_side_bytes, 2, "K/V bytes"));
  plan.v_scale_base_offset =
      plan.k_scale_base_offset + static_cast<size_t>(one_side_scale_bytes);
  plan.block_stride_bytes = static_cast<size_t>(bytes_per_layer_block);
  plan.scale_stride_bytes = static_cast<size_t>(scale_stride);
  plan.pool_bytes = checked_add(
      checked_mul(one_side_bytes, 2, "K/V pool bytes"),
      checked_mul(one_side_scale_bytes, 2, "K/V scale bytes"), "KV pool bytes");
  return plan;
}

TensorRegion make_rank_3_region(BufferRegion buffer, DType dtype, int64_t dim0,
                                int64_t dim1, int64_t dim2) {
  const size_t element_bytes =
      checked_size(dtype_bytes(dtype), "tensor element");
  TensorRegion region;
  region.buffer = buffer;
  region.dtype = dtype;
  region.rank = 3;
  region.dimensions = {dim0, dim1, dim2, 0};
  region.strides_bytes = {
      checked_size(
          checked_mul(checked_mul(dim1, dim2, "tensor row elements"),
                      static_cast<int64_t>(element_bytes), "tensor row bytes"),
          "tensor row stride"),
      checked_size(checked_mul(dim2, static_cast<int64_t>(element_bytes),
                               "tensor head bytes"),
                   "tensor head stride"),
      element_bytes, 0};
  return region;
}

TensorRegion make_rank_2_region(BufferRegion buffer, DType dtype, int64_t rows,
                                int64_t columns) {
  const size_t element_bytes =
      checked_size(dtype_bytes(dtype), "tensor element");
  TensorRegion region;
  region.buffer = buffer;
  region.dtype = dtype;
  region.rank = 2;
  region.dimensions = {rows, columns, 0, 0};
  region.strides_bytes = {
      checked_size(checked_mul(columns, static_cast<int64_t>(element_bytes),
                               "tensor row bytes"),
                   "tensor row stride"),
      element_bytes, 0, 0};
  return region;
}

PlanTensorRegions make_tensor_regions(const ModelSpec &model,
                                      const MemoryPlan &memory_plan,
                                      const PlannerConfig &config,
                                      ExecutionPhase phase, int batch_bucket,
                                      int token_capacity,
                                      LogitsMode logits_mode) {
  const int64_t tokens = token_capacity;
  const int64_t element_bytes = dtype_bytes(model.activation_dtype);
  const int64_t query_bytes = checked_mul(
      checked_mul(checked_mul(tokens, model.num_attention_heads, "query heads"),
                  model.head_dim, "query elements"),
      element_bytes, "query bytes");
  const int64_t key_bytes = checked_mul(
      checked_mul(checked_mul(tokens, model.num_kv_heads, "key heads"),
                  model.head_dim, "key elements"),
      element_bytes, "key bytes");
  const int64_t value_bytes = key_bytes;

  const BufferRegion qkv_buffer =
      memory_plan.buffer_regions[static_cast<size_t>(BufferSlot::kQkv)];
  PlanTensorRegions regions;
  const int64_t projected_bytes =
      checked_add(checked_add(query_bytes, key_bytes, "projected QK bytes"),
                  value_bytes, "projected QKV bytes");
  const int64_t projected_width = checked_mul(
      checked_add(model.num_attention_heads,
                  checked_mul(2, model.num_kv_heads, "KV head count"),
                  "QKV head count"),
      model.head_dim, "projected QKV width");
  regions.qkv_projected = make_rank_2_region(
      BufferRegion{BufferSlot::kQkvProjected, 0,
                   checked_size(projected_bytes, "projected QKV bytes")},
      model.activation_dtype, tokens, projected_width);
  regions.qkv.query =
      make_rank_3_region(BufferRegion{BufferSlot::kQkv, 0,
                                      checked_size(query_bytes, "query bytes")},
                         model.activation_dtype, tokens,
                         model.num_attention_heads, model.head_dim);
  regions.qkv.key = make_rank_3_region(
      BufferRegion{BufferSlot::kQkv, checked_size(query_bytes, "key offset"),
                   checked_size(key_bytes, "key bytes")},
      model.activation_dtype, tokens, model.num_kv_heads, model.head_dim);
  regions.qkv.value = make_rank_3_region(
      BufferRegion{
          BufferSlot::kQkv,
          checked_size(checked_add(query_bytes, key_bytes, "value offset"),
                       "value offset"),
          checked_size(value_bytes, "value bytes")},
      model.activation_dtype, tokens, model.num_kv_heads, model.head_dim);
  const size_t qkv_end = regions.qkv.value.buffer.offset_bytes +
                         regions.qkv.value.buffer.size_bytes;
  if (qkv_end > qkv_buffer.size_bytes) {
    throw std::logic_error("Q/K/V regions exceed the QKV buffer");
  }

  int64_t output_rows = batch_bucket;
  if (phase == ExecutionPhase::kPrefill) {
    if (logits_mode == LogitsMode::kAll) {
      output_rows = tokens;
    } else if (logits_mode == LogitsMode::kLast) {
      output_rows = config.limits.max_requests;
    } else {
      output_rows = static_cast<int64_t>(config.selected_positions.size());
    }
  }
  const int64_t lm_input_bytes = checked_mul(
      checked_mul(output_rows, model.hidden_size, "LM input elements"),
      element_bytes, "LM input bytes");
  regions.lm_input = make_rank_2_region(
      BufferRegion{BufferSlot::kLmInput, 0,
                   checked_size(lm_input_bytes, "LM input bytes")},
      model.activation_dtype, output_rows, model.hidden_size);
  const int64_t logits_bytes =
      checked_mul(checked_mul(output_rows, model.vocab_size, "logit elements"),
                  static_cast<int64_t>(sizeof(float)), "logit bytes");
  regions.logits = make_rank_2_region(
      BufferRegion{BufferSlot::kLogits, 0,
                   checked_size(logits_bytes, "logit bytes")},
      DType::kF32, output_rows, model.vocab_size);
  return regions;
}

BindingSpec runtime_buffer(
    const MemoryPlan &memory_plan, BufferSlot slot, BufferAccess access,
    DType dtype, uint32_t alignment = 0,
    KernelArgumentKind kind = KernelArgumentKind::kTensor) {
  if (alignment == 0) {
    alignment = static_cast<uint32_t>(
        std::max<size_t>(1, (dtype_size_bits(dtype) + 7) / 8));
  }
  return BindingSpec{memory_plan.buffer_regions[static_cast<size_t>(slot)],
                     access,
                     ArgumentBindingTime::kRuntime,
                     dtype,
                     alignment,
                     kind};
}

BindingSpec runtime_tensor(const TensorRegion &tensor, BufferAccess access,
                           uint32_t alignment = 0) {
  if (alignment == 0) {
    alignment = static_cast<uint32_t>(
        std::max<size_t>(1, (dtype_size_bits(tensor.dtype) + 7) / 8));
  }
  return BindingSpec{tensor.buffer, access,    ArgumentBindingTime::kRuntime,
                     tensor.dtype,  alignment, KernelArgumentKind::kTensor};
}

BindingSpec load_buffer(BufferRegion region, BufferAccess access, DType dtype,
                        uint32_t alignment = 256,
                        KernelArgumentKind kind = KernelArgumentKind::kTensor) {
  return BindingSpec{region, access,    ArgumentBindingTime::kLoad,
                     dtype,  alignment, kind};
}

void add_layer_invocations(ExecutionPlanBlueprint &plan,
                           const PlanTensorRegions &tensors,
                           const ModelSpec &model,
                           const ModelArtifact &artifact,
                           const WeightLayout &weights,
                           const MemoryPlan &memory_plan,
                           KernelProvider gemm_provider, int layer) {
  const auto native_launch = launch_for(KernelProvider::kOcatNative);
  const auto gemm_launch = launch_for(gemm_provider);
  constexpr uint16_t variant = 0;

  require_weight(artifact, WeightRole::kInputNorm, layer);
  require_weight(artifact, WeightRole::kQkv, layer);
  require_weight(artifact, WeightRole::kOProj, layer);
  require_weight(artifact, WeightRole::kPostAttentionNorm, layer);
  require_weight(artifact, WeightRole::kGateUp, layer);
  require_weight(artifact, WeightRole::kDown, layer);
  const BufferRegion input_norm =
      require_weight_region(weights, WeightRole::kInputNorm, layer);
  const BufferRegion qkv =
      require_weight_region(weights, WeightRole::kQkv, layer);
  const BufferRegion o_proj =
      require_weight_region(weights, WeightRole::kOProj, layer);
  const BufferRegion post_norm =
      require_weight_region(weights, WeightRole::kPostAttentionNorm, layer);
  const BufferRegion gate_up =
      require_weight_region(weights, WeightRole::kGateUp, layer);
  const BufferRegion down =
      require_weight_region(weights, WeightRole::kDown, layer);

  const auto layer_scalars = {
      ScalarValue::i32(layer),
      ScalarValue::i32(model.hidden_size),
      ScalarValue::i32(model.intermediate_size),
      ScalarValue::i32(model.num_attention_heads),
      ScalarValue::i32(model.num_kv_heads),
      ScalarValue::i32(model.head_dim),
      ScalarValue::f32(model.rms_norm_eps),
  };
  const auto runtime_shape = {
      RuntimeScalarSpec{ScalarType::kI32, RuntimeScalar::kBatchSize},
      RuntimeScalarSpec{ScalarType::kI32, RuntimeScalar::kNumTokens},
  };

  plan.invocations.push_back(invocation(
      KernelProvider::kOcatNative, KernelOp::kNorm, variant, native_launch,
      {runtime_buffer(memory_plan, BufferSlot::kHidden, BufferAccess::kRead,
                      model.activation_dtype),
       load_buffer(input_norm, BufferAccess::kRead, model.weight_dtype),
       runtime_buffer(memory_plan, BufferSlot::kNorm, BufferAccess::kWrite,
                      model.activation_dtype)},
      layer_scalars, runtime_shape));

  if (model.qkv_bias) {
    require_weight(artifact, WeightRole::kQkvBias, layer);
    const BufferRegion bias =
        require_weight_region(weights, WeightRole::kQkvBias, layer);
    plan.invocations.push_back(invocation(
        gemm_provider, KernelOp::kQkvProjection, variant, gemm_launch,
        {runtime_buffer(memory_plan, BufferSlot::kNorm, BufferAccess::kRead,
                        model.activation_dtype, 256),
         load_buffer(qkv, BufferAccess::kRead, model.weight_dtype),
         load_buffer(bias, BufferAccess::kRead, model.weight_dtype),
         runtime_tensor(tensors.qkv_projected, BufferAccess::kWrite, 256),
         load_buffer(memory_plan.buffer_regions[static_cast<size_t>(
                         BufferSlot::kWorkspace)],
                     BufferAccess::kReadWrite, DType::kInt8, 256,
                     KernelArgumentKind::kWorkspace)},
        layer_scalars, runtime_shape));
  } else {
    plan.invocations.push_back(invocation(
        gemm_provider, KernelOp::kQkvProjection, variant, gemm_launch,
        {runtime_buffer(memory_plan, BufferSlot::kNorm, BufferAccess::kRead,
                        model.activation_dtype, 256),
         load_buffer(qkv, BufferAccess::kRead, model.weight_dtype),
         runtime_tensor(tensors.qkv_projected, BufferAccess::kWrite, 256),
         load_buffer(memory_plan.buffer_regions[static_cast<size_t>(
                         BufferSlot::kWorkspace)],
                     BufferAccess::kReadWrite, DType::kInt8, 256,
                     KernelArgumentKind::kWorkspace)},
        layer_scalars, runtime_shape));
  }

  plan.invocations.push_back(invocation(
      KernelProvider::kOcatNative, KernelOp::kQkvSplit, variant, native_launch,
      {runtime_tensor(tensors.qkv_projected, BufferAccess::kRead),
       runtime_tensor(tensors.qkv.query, BufferAccess::kWrite),
       runtime_tensor(tensors.qkv.key, BufferAccess::kWrite),
       runtime_tensor(tensors.qkv.value, BufferAccess::kWrite)},
      layer_scalars, runtime_shape));

  if (model.qk_norm) {
    require_weight(artifact, WeightRole::kQNorm, layer);
    require_weight(artifact, WeightRole::kKNorm, layer);
    const BufferRegion q_norm =
        require_weight_region(weights, WeightRole::kQNorm, layer);
    const BufferRegion k_norm =
        require_weight_region(weights, WeightRole::kKNorm, layer);
    plan.invocations.push_back(invocation(
        KernelProvider::kOcatNative, KernelOp::kQkNorm, variant, native_launch,
        {runtime_tensor(tensors.qkv.query, BufferAccess::kReadWrite),
         runtime_tensor(tensors.qkv.key, BufferAccess::kReadWrite),
         load_buffer(q_norm, BufferAccess::kRead, model.weight_dtype),
         load_buffer(k_norm, BufferAccess::kRead, model.weight_dtype)},
        layer_scalars, runtime_shape));
  }

  plan.invocations.push_back(invocation(
      KernelProvider::kOcatNative, KernelOp::kRope, variant, native_launch,
      {runtime_tensor(tensors.qkv.query, BufferAccess::kReadWrite),
       runtime_tensor(tensors.qkv.key, BufferAccess::kReadWrite),
       runtime_buffer(memory_plan, BufferSlot::kPositions, BufferAccess::kRead,
                      DType::kI32)},
      {ScalarValue::i32(layer), ScalarValue::i32(model.num_attention_heads),
       ScalarValue::i32(model.num_kv_heads), ScalarValue::i32(model.head_dim),
       ScalarValue::f32(model.rope.theta),
       ScalarValue::i32(static_cast<int32_t>(model.rope.scaling_type)),
       ScalarValue::f32(model.rope.factor),
       ScalarValue::i32(model.rope.original_max_position_embeddings)},
      runtime_shape));

  plan.invocations.push_back(invocation(
      KernelProvider::kOcatNative, KernelOp::kKvAppend, variant, native_launch,
      {runtime_tensor(tensors.qkv.key, BufferAccess::kRead),
       runtime_tensor(tensors.qkv.value, BufferAccess::kRead),
       load_buffer(
           memory_plan.buffer_regions[static_cast<size_t>(BufferSlot::kKvPool)],
           BufferAccess::kWrite, model.kv_dtype),
       runtime_buffer(memory_plan, BufferSlot::kBlockTables,
                      BufferAccess::kRead, DType::kI32),
       runtime_buffer(memory_plan, BufferSlot::kSlotMapping,
                      BufferAccess::kRead, DType::kI32),
       runtime_buffer(memory_plan, BufferSlot::kPositions, BufferAccess::kRead,
                      DType::kI32)},
      layer_scalars, runtime_shape));

  if (plan.phase == ExecutionPhase::kPrefill) {
    plan.invocations.push_back(invocation(
        KernelProvider::kOcatNative, KernelOp::kPrefillAttention, variant,
        native_launch,
        {runtime_tensor(tensors.qkv.query, BufferAccess::kRead),
         runtime_tensor(tensors.qkv.key, BufferAccess::kRead),
         runtime_tensor(tensors.qkv.value, BufferAccess::kRead),
         runtime_buffer(memory_plan, BufferSlot::kAttention,
                        BufferAccess::kWrite, model.activation_dtype)},
        layer_scalars, runtime_shape));
  } else {
    plan.invocations.push_back(invocation(
        KernelProvider::kOcatNative, KernelOp::kDecodeAttention, variant,
        native_launch,
        {runtime_tensor(tensors.qkv.query, BufferAccess::kRead),
         load_buffer(memory_plan.buffer_regions[static_cast<size_t>(
                         BufferSlot::kKvPool)],
                     BufferAccess::kRead, model.kv_dtype),
         runtime_buffer(memory_plan, BufferSlot::kBlockTables,
                        BufferAccess::kRead, DType::kI32),
         runtime_buffer(memory_plan, BufferSlot::kSlotMapping,
                        BufferAccess::kRead, DType::kI32),
         runtime_buffer(memory_plan, BufferSlot::kSequenceLengths,
                        BufferAccess::kRead, DType::kI32),
         runtime_buffer(memory_plan, BufferSlot::kAttention,
                        BufferAccess::kWrite, model.activation_dtype)},
        layer_scalars, runtime_shape));
  }

  plan.invocations.push_back(invocation(
      gemm_provider, KernelOp::kOProjection, variant, gemm_launch,
      {runtime_buffer(memory_plan, BufferSlot::kAttention, BufferAccess::kRead,
                      model.activation_dtype, 256),
       load_buffer(o_proj, BufferAccess::kRead, model.weight_dtype),
       runtime_buffer(memory_plan, BufferSlot::kResidual, BufferAccess::kWrite,
                      model.activation_dtype, 256),
       load_buffer(memory_plan.buffer_regions[static_cast<size_t>(
                       BufferSlot::kWorkspace)],
                   BufferAccess::kReadWrite, DType::kInt8, 256,
                   KernelArgumentKind::kWorkspace)},
      layer_scalars, runtime_shape));

  plan.invocations.push_back(invocation(
      KernelProvider::kOcatNative, KernelOp::kResidualAdd, variant,
      native_launch,
      {runtime_buffer(memory_plan, BufferSlot::kHidden,
                      BufferAccess::kReadWrite, model.activation_dtype),
       runtime_buffer(memory_plan, BufferSlot::kResidual, BufferAccess::kRead,
                      model.activation_dtype)},
      layer_scalars, runtime_shape));

  plan.invocations.push_back(invocation(
      KernelProvider::kOcatNative, KernelOp::kNorm, variant, native_launch,
      {runtime_buffer(memory_plan, BufferSlot::kHidden, BufferAccess::kRead,
                      model.activation_dtype),
       load_buffer(post_norm, BufferAccess::kRead, model.weight_dtype),
       runtime_buffer(memory_plan, BufferSlot::kNorm, BufferAccess::kWrite,
                      model.activation_dtype)},
      layer_scalars, runtime_shape));

  plan.invocations.push_back(invocation(
      gemm_provider, KernelOp::kGateUpProjection, variant, gemm_launch,
      {runtime_buffer(memory_plan, BufferSlot::kNorm, BufferAccess::kRead,
                      model.activation_dtype, 256),
       load_buffer(gate_up, BufferAccess::kRead, model.weight_dtype),
       runtime_buffer(memory_plan, BufferSlot::kGateUp, BufferAccess::kWrite,
                      model.activation_dtype, 256),
       load_buffer(memory_plan.buffer_regions[static_cast<size_t>(
                       BufferSlot::kWorkspace)],
                   BufferAccess::kReadWrite, DType::kInt8, 256,
                   KernelArgumentKind::kWorkspace)},
      layer_scalars, runtime_shape));

  plan.invocations.push_back(
      invocation(KernelProvider::kOcatNative, KernelOp::kActivationMul, variant,
                 native_launch,
                 {runtime_buffer(memory_plan, BufferSlot::kGateUp,
                                 BufferAccess::kRead, model.activation_dtype),
                  runtime_buffer(memory_plan, BufferSlot::kMlp,
                                 BufferAccess::kWrite, model.activation_dtype)},
                 layer_scalars, runtime_shape));

  plan.invocations.push_back(invocation(
      gemm_provider, KernelOp::kDownProjection, variant, gemm_launch,
      {runtime_buffer(memory_plan, BufferSlot::kMlp, BufferAccess::kRead,
                      model.activation_dtype, 256),
       load_buffer(down, BufferAccess::kRead, model.weight_dtype),
       runtime_buffer(memory_plan, BufferSlot::kResidual, BufferAccess::kWrite,
                      model.activation_dtype, 256),
       load_buffer(memory_plan.buffer_regions[static_cast<size_t>(
                       BufferSlot::kWorkspace)],
                   BufferAccess::kReadWrite, DType::kInt8, 256,
                   KernelArgumentKind::kWorkspace)},
      layer_scalars, runtime_shape));

  plan.invocations.push_back(invocation(
      KernelProvider::kOcatNative, KernelOp::kResidualAdd, variant,
      native_launch,
      {runtime_buffer(memory_plan, BufferSlot::kHidden,
                      BufferAccess::kReadWrite, model.activation_dtype),
       runtime_buffer(memory_plan, BufferSlot::kResidual, BufferAccess::kRead,
                      model.activation_dtype)},
      layer_scalars, runtime_shape));
}

bool is_layer_op(KernelOp op) {
  switch (op) {
    case KernelOp::kNorm:
    case KernelOp::kQkvProjection:
    case KernelOp::kQkvSplit:
    case KernelOp::kQkNorm:
    case KernelOp::kRope:
    case KernelOp::kKvAppend:
    case KernelOp::kPrefillAttention:
    case KernelOp::kDecodeAttention:
    case KernelOp::kOProjection:
    case KernelOp::kResidualAdd:
    case KernelOp::kGateUpProjection:
    case KernelOp::kActivationMul:
    case KernelOp::kDownProjection:
      return true;
    default:
      return false;
  }
}

int layer_from_arguments(const KernelInvocation &invocation) {
  if (!is_layer_op(invocation.kernel_id.op)) return -1;
  for (const KernelArgument &argument : invocation.arguments) {
    if (argument.kind == KernelArgumentKind::kScalar &&
        argument.binding_time == ArgumentBindingTime::kPlan &&
        argument.scalar.type == ScalarType::kI32) {
      return argument.scalar.value.i32;
    }
  }
  throw std::logic_error("layer invocation has no layer scalar");
}

void annotate_kernel_problems(ExecutionPlanBlueprint &plan,
                              const ModelSpec &model,
                              const PlannerConfig &config,
                              const KVLayoutPlan &kv_plan) {
  const int64_t token_rows = plan.constraints.max_num_tokens;
  const size_t layer_stride =
      model.num_layers == 0
          ? 0
          : kv_plan.v_base_offset / static_cast<size_t>(model.num_layers);
  for (auto &invocation : plan.invocations) {
    KernelProblem &problem = invocation.problem;
    problem.layer = layer_from_arguments(invocation);
    problem.num_layers = model.num_layers;
    problem.max_batch_size = plan.constraints.max_batch_size;
    problem.max_num_tokens = plan.constraints.max_num_tokens;
    problem.max_requests = config.limits.max_requests;
    problem.max_seq_len = config.limits.max_seq_len;
    problem.hidden_size = model.hidden_size;
    problem.intermediate_size = model.intermediate_size;
    problem.vocab_size = model.vocab_size;
    problem.num_query_heads = model.num_attention_heads;
    problem.num_kv_heads = model.num_kv_heads;
    problem.head_dim = model.head_dim;
    problem.rms_norm_eps = model.rms_norm_eps;
    problem.attention_scale =
        1.0f / std::sqrt(static_cast<float>(model.head_dim));
    problem.rope_theta = model.rope.theta;
    problem.rope_factor = model.rope.factor;
    problem.rope_scaling_type = static_cast<int>(model.rope.scaling_type);
    problem.rope_original_max_positions =
        model.rope.original_max_position_embeddings;
    problem.kv_backend = kv_plan.backend;
    problem.k_cache_base_offset = kv_plan.k_base_offset;
    problem.v_cache_base_offset = kv_plan.v_base_offset;
    problem.kv_layer_stride_bytes = layer_stride;
    problem.kv_dtype = model.kv_dtype;
    problem.activation_dtype = model.activation_dtype;
    problem.weight_dtype = model.weight_dtype;
    problem.output_dtype = model.activation_dtype;

    switch (invocation.kernel_id.op) {
      case KernelOp::kQkvProjection:
        problem.gemm = true;
        problem.has_bias = model.qkv_bias;
        problem.m = token_rows;
        problem.n = checked_mul(
            checked_add(model.num_attention_heads,
                        checked_mul(2, model.num_kv_heads, "KV head count"),
                        "QKV head count"),
            model.head_dim, "QKV projection width");
        problem.k = model.hidden_size;
        break;
      case KernelOp::kOProjection:
        problem.gemm = true;
        problem.m = token_rows;
        problem.n = model.hidden_size;
        problem.k =
            static_cast<int64_t>(model.num_attention_heads) * model.head_dim;
        break;
      case KernelOp::kGateUpProjection:
        problem.gemm = true;
        problem.m = token_rows;
        problem.n = 2LL * model.intermediate_size;
        problem.k = model.hidden_size;
        break;
      case KernelOp::kDownProjection:
        problem.gemm = true;
        problem.m = token_rows;
        problem.n = model.hidden_size;
        problem.k = model.intermediate_size;
        break;
      case KernelOp::kLmHead:
        problem.gemm = true;
        problem.m = plan.tensor_regions.logits.dimensions[0];
        problem.n = model.vocab_size;
        problem.k = model.hidden_size;
        problem.output_dtype = DType::kF32;
        break;
      default:
        break;
    }
  }
}

ExecutionPlanBlueprint make_plan(ExecutionPhase phase, int batch_bucket,
                                 int token_capacity, const ModelSpec &model,
                                 const ModelArtifact &artifact,
                                 const WeightLayout &weights,
                                 const PlannerConfig &config,
                                 const MemoryPlan &memory_plan) {
  ExecutionPlanBlueprint plan;
  plan.phase = phase;
  plan.batch_bucket = batch_bucket;
  plan.logits_mode = phase == ExecutionPhase::kPrefill
                         ? config.prefill_logits_mode
                         : LogitsMode::kAll;
  plan.constraints.min_batch_size = 1;
  plan.constraints.max_batch_size =
      phase == ExecutionPhase::kPrefill ? 1 : batch_bucket;
  plan.constraints.min_num_tokens = 1;
  plan.constraints.max_num_tokens = token_capacity;
  plan.constraints.one_token_per_request = phase == ExecutionPhase::kDecode;
  plan.constraints.logits_mode = plan.logits_mode;
  plan.tensor_regions =
      make_tensor_regions(model, memory_plan, config, phase, batch_bucket,
                          token_capacity, plan.logits_mode);
  plan.graph_plan.requested =
      phase == ExecutionPhase::kDecode && config.enable_cuda_graphs;
  plan.graph_plan.enabled = false;
  plan.graph_plan.full_step_graph = false;
  plan.graph_plan.batch_bucket = -1;

  const auto native_launch = launch_for(KernelProvider::kOcatNative);
  const auto gemm_launch = launch_for(config.gemm_provider);
  constexpr uint16_t variant = 0;
  require_weight(artifact, WeightRole::kTokenEmbedding);
  const BufferRegion embedding =
      require_weight_region(weights, WeightRole::kTokenEmbedding);
  const auto runtime_shape = {
      RuntimeScalarSpec{ScalarType::kI32, RuntimeScalar::kBatchSize},
      RuntimeScalarSpec{ScalarType::kI32, RuntimeScalar::kNumTokens},
  };

  plan.invocations.push_back(invocation(
      KernelProvider::kOcatNative, KernelOp::kEmbedding, variant, native_launch,
      {runtime_buffer(memory_plan, BufferSlot::kInputTokens,
                      BufferAccess::kRead, DType::kI32),
       load_buffer(embedding, BufferAccess::kRead, model.weight_dtype),
       runtime_buffer(memory_plan, BufferSlot::kHidden, BufferAccess::kWrite,
                      model.activation_dtype)},
      {ScalarValue::i32(model.hidden_size), ScalarValue::i32(model.vocab_size)},
      runtime_shape));

  for (int layer = 0; layer < model.num_layers; ++layer) {
    add_layer_invocations(plan, plan.tensor_regions, model, artifact, weights,
                          memory_plan, config.gemm_provider, layer);
  }

  require_weight(artifact, WeightRole::kFinalNorm);
  const BufferRegion final_norm =
      require_weight_region(weights, WeightRole::kFinalNorm);
  plan.invocations.push_back(invocation(
      KernelProvider::kOcatNative, KernelOp::kFinalNorm, variant, native_launch,
      {runtime_buffer(memory_plan, BufferSlot::kHidden, BufferAccess::kRead,
                      model.activation_dtype),
       load_buffer(final_norm, BufferAccess::kRead, model.weight_dtype),
       runtime_buffer(memory_plan, BufferSlot::kNorm, BufferAccess::kWrite,
                      model.activation_dtype)},
      {ScalarValue::i32(model.hidden_size),
       ScalarValue::f32(model.rms_norm_eps)},
      runtime_shape));

  BindingSpec lm_input =
      runtime_buffer(memory_plan, BufferSlot::kNorm, BufferAccess::kRead,
                     model.activation_dtype);
  if (plan.logits_mode == LogitsMode::kLast) {
    plan.invocations.push_back(invocation(
        KernelProvider::kOcatNative, KernelOp::kLastTokenGather, variant,
        native_launch,
        {runtime_buffer(memory_plan, BufferSlot::kNorm, BufferAccess::kRead,
                        model.activation_dtype),
         runtime_buffer(memory_plan, BufferSlot::kSequenceLengths,
                        BufferAccess::kRead, DType::kI32),
         runtime_tensor(plan.tensor_regions.lm_input, BufferAccess::kWrite)},
        {ScalarValue::i32(model.hidden_size)}, runtime_shape));
    lm_input =
        runtime_tensor(plan.tensor_regions.lm_input, BufferAccess::kRead);
  } else if (plan.logits_mode == LogitsMode::kSelected) {
    plan.invocations.push_back(invocation(
        KernelProvider::kOcatNative, KernelOp::kSelectedTokenGather, variant,
        native_launch,
        {runtime_buffer(memory_plan, BufferSlot::kNorm, BufferAccess::kRead,
                        model.activation_dtype),
         runtime_buffer(memory_plan, BufferSlot::kSelectedTokenIndices,
                        BufferAccess::kRead, DType::kI32),
         runtime_tensor(plan.tensor_regions.lm_input, BufferAccess::kWrite)},
        {ScalarValue::i32(model.hidden_size)},
        {{ScalarType::kI32, RuntimeScalar::kBatchSize},
         {ScalarType::kI32, RuntimeScalar::kNumTokens},
         {ScalarType::kI32, RuntimeScalar::kSelectedTokenCount}}));
    lm_input =
        runtime_tensor(plan.tensor_regions.lm_input, BufferAccess::kRead);
  }

  const BufferRegion lm_head = lm_head_region(model, artifact, weights);
  lm_input.alignment = 256;
  plan.invocations.push_back(invocation(
      config.gemm_provider, KernelOp::kLmHead, variant, gemm_launch,
      {lm_input, load_buffer(lm_head, BufferAccess::kRead, model.weight_dtype),
       runtime_tensor(plan.tensor_regions.logits, BufferAccess::kWrite, 256),
       load_buffer(memory_plan.buffer_regions[static_cast<size_t>(
                       BufferSlot::kWorkspace)],
                   BufferAccess::kReadWrite, DType::kInt8, 256,
                   KernelArgumentKind::kWorkspace)},
      {ScalarValue::i32(model.hidden_size), ScalarValue::i32(model.vocab_size)},
      runtime_shape));
  annotate_kernel_problems(plan, model, config, make_kv_plan(model, config));
  return plan;
}

void validate_buffer_region(const BufferRegion &region,
                            const MemoryPlan &memory_plan) {
  const size_t slot = static_cast<size_t>(region.slot);
  if (slot >= memory_plan.buffer_regions.size()) {
    throw std::logic_error("kernel argument references an invalid buffer slot");
  }
  const BufferRegion &allocation = memory_plan.buffer_regions[slot];
  if (region.offset_bytes > allocation.size_bytes ||
      region.size_bytes > allocation.size_bytes - region.offset_bytes) {
    throw std::logic_error(
        "kernel argument references memory outside its buffer slot");
  }
}

void validate_invocation(const KernelInvocation &invocation,
                         const MemoryPlan &memory_plan) {
  if (invocation.arguments.empty()) {
    throw std::logic_error("kernel invocation contains no arguments");
  }
  for (size_t i = 0; i < invocation.arguments.size(); ++i) {
    const KernelArgument &argument = invocation.arguments[i];
    if (argument.argument_index != i) {
      throw std::logic_error(
          "kernel argument indexes must be dense and ordered");
    }
    if (argument.required_alignment == 0 ||
        (argument.required_alignment & (argument.required_alignment - 1)) !=
            0) {
      throw std::logic_error(
          "kernel argument alignment must be a power of two");
    }
    if (argument.kind == KernelArgumentKind::kScalar) {
      if (argument.binding_time == ArgumentBindingTime::kLoad) {
        throw std::logic_error("scalar arguments cannot use load-time binding");
      }
      continue;
    }
    if (argument.binding_time == ArgumentBindingTime::kPlan) {
      throw std::logic_error("buffer arguments cannot use plan-time binding");
    }
    validate_buffer_region(argument.buffer, memory_plan);
    if (argument.buffer.offset_bytes % argument.required_alignment != 0) {
      throw std::logic_error(
          "kernel buffer offset violates its alignment requirement");
    }
  }
}

void validate_plan(const ExecutionPlanBlueprint &plan,
                   const MemoryPlan &memory_plan) {
  if (plan.invocations.empty()) {
    throw std::logic_error("execution plan contains no invocations");
  }
  if (plan.phase == ExecutionPhase::kDecode && plan.batch_bucket <= 0) {
    throw std::logic_error("decode plan has an invalid batch bucket");
  }
  if (plan.constraints.min_batch_size <= 0 ||
      plan.constraints.max_batch_size < plan.constraints.min_batch_size ||
      plan.constraints.min_num_tokens <= 0 ||
      plan.constraints.max_num_tokens < plan.constraints.min_num_tokens) {
    throw std::logic_error("execution plan constraints are invalid");
  }
  if (plan.constraints.logits_mode != plan.logits_mode) {
    throw std::logic_error("execution plan logits modes disagree");
  }
  if (plan.graph_plan.enabled || plan.graph_plan.full_step_graph ||
      plan.graph_plan.batch_bucket != -1) {
    throw std::logic_error(
        "CUDA graph execution is not available for this planner");
  }
  for (const auto &invocation : plan.invocations) {
    validate_invocation(invocation, memory_plan);
  }
}

DeviceBufferView bind_load_time_argument(const KernelArgument &argument,
                                         const LoadTimeBindings &bindings) {
  const size_t slot = static_cast<size_t>(argument.buffer.slot);
  if (!bindings.bound[slot]) {
    throw std::invalid_argument(
        "load-time kernel argument has no device buffer binding");
  }
  const DeviceBufferView allocation = bindings.values[slot];
  if (allocation.data == nullptr) {
    throw std::invalid_argument("load-time device buffer has a null address");
  }
  if (argument.buffer.offset_bytes > allocation.size_bytes ||
      argument.buffer.size_bytes >
          allocation.size_bytes - argument.buffer.offset_bytes) {
    throw std::invalid_argument(
        "load-time kernel argument exceeds its device buffer");
  }
  auto *address =
      static_cast<std::byte *>(allocation.data) + argument.buffer.offset_bytes;
  if (reinterpret_cast<uintptr_t>(address) % argument.required_alignment != 0) {
    throw std::invalid_argument(
        "load-time device address violates kernel alignment");
  }
  return DeviceBufferView{address, argument.buffer.size_bytes};
}

PreparedExecutionPlan prepare_plan(
    const ExecutionPlanBlueprint &blueprint, const LoadTimeBindings &bindings,
    KernelExecutor &kernel_executor,
    const std::shared_ptr<ExecutionDomain> &execution_domain) {
  PreparedExecutionPlan prepared;
  prepared.phase = blueprint.phase;
  prepared.batch_bucket = blueprint.batch_bucket;
  prepared.constraints = blueprint.constraints;
  prepared.logits_mode = blueprint.logits_mode;
  prepared.tensor_regions = blueprint.tensor_regions;
  prepared.graph_plan = blueprint.graph_plan;
  prepared.execution_domain = execution_domain;
  prepared.load_owner = bindings.owner;
  prepared.invocations.reserve(blueprint.invocations.size());

  for (const auto &invocation : blueprint.invocations) {
    PreparedKernelInvocation prepared_invocation;
    prepared_invocation.kernel_id = invocation.kernel_id;
    prepared_invocation.problem = invocation.problem;
    prepared_invocation.launch = invocation.launch;
    prepared_invocation.arguments.reserve(invocation.arguments.size());
    for (const KernelArgument &argument : invocation.arguments) {
      PreparedKernelArgument prepared_argument;
      prepared_argument.descriptor = argument;
      if (argument.binding_time == ArgumentBindingTime::kLoad) {
        prepared_argument.plan_buffer =
            bind_load_time_argument(argument, bindings);
      }
      prepared_invocation.arguments.push_back(std::move(prepared_argument));
    }
    prepared_invocation.prepared_launch =
        kernel_executor.prepare(prepared_invocation);
    if (prepared_invocation.prepared_launch.function == nullptr) {
      throw std::runtime_error(
          "kernel executor returned an empty launch thunk");
    }
    prepared.invocations.push_back(std::move(prepared_invocation));
  }
  return prepared;
}

void validate_device_capacity(const MemoryPlan &memory_plan,
                              const DeviceInfo &device) {
  if (device.total_memory_bytes != 0) {
    int64_t total_bytes = memory_plan.weight_bytes;
    total_bytes = checked_add(total_bytes, memory_plan.activation_bytes,
                              "total device bytes");
    total_bytes = checked_add(total_bytes, memory_plan.kv_pool_bytes,
                              "total device bytes");
    total_bytes = checked_add(total_bytes, memory_plan.workspace_bytes,
                              "total device bytes");
    total_bytes = checked_add(total_bytes, memory_plan.graph_static_bytes,
                              "total device bytes");
    total_bytes = checked_add(total_bytes, memory_plan.metadata_bytes,
                              "total device bytes");
    if (static_cast<uint64_t>(total_bytes) > device.total_memory_bytes) {
      throw std::invalid_argument(
          "planned model does not fit in device memory");
    }
  }
}

}  // namespace

PlanBlueprint ExecutionPlanner::analyze(const ModelSpec &model,
                                        const ModelArtifact &artifact,
                                        const DeviceInfo &device,
                                        const PlannerConfig &config) const {
  validate_model(model);
  validate_device(model, device);
  validate_config(model, config);
  validate_artifact(model, artifact);

  if (config.gemm_provider != KernelProvider::kCublasLt) {
    throw std::invalid_argument(
        "the executable runtime requires the cuBLASLt GEMM provider");
  }

  PlannerConfig resolved = config;
  resolved.limits.max_blocks_per_request =
      resolved.kv_backend == KVBackend::kContiguousDebug
          ? 1
          : (resolved.limits.max_seq_len + resolved.kv_block_size - 1) /
                resolved.kv_block_size;

  const WeightLayout weight_layout = make_weight_layout(artifact);
  PlanBlueprint blueprint;
  blueprint.kv_plan = make_kv_plan(model, resolved);
  blueprint.memory_plan =
      make_memory_plan(model, weight_layout, resolved, blueprint.kv_plan);
  validate_device_capacity(blueprint.memory_plan, device);

  std::vector<int> prefill_buckets = resolved.prefill_buckets;
  prefill_buckets.push_back(resolved.limits.max_tokens_per_step);
  std::sort(prefill_buckets.begin(), prefill_buckets.end());
  prefill_buckets.erase(
      std::unique(prefill_buckets.begin(), prefill_buckets.end()),
      prefill_buckets.end());
  for (const int bucket : prefill_buckets) {
    if (bucket <= 0 || bucket > resolved.limits.max_tokens_per_step) {
      continue;
    }
    auto plan = make_plan(ExecutionPhase::kPrefill, -1, bucket, model, artifact,
                          weight_layout, resolved, blueprint.memory_plan);
    validate_plan(plan, blueprint.memory_plan);
    blueprint.prefill_plans.push_back(std::move(plan));
  }
  if (blueprint.prefill_plans.empty()) {
    throw std::invalid_argument(
        "no prefill bucket fits within max_tokens_per_step");
  }

  std::vector<int> buckets = resolved.decode_buckets;
  buckets.push_back(resolved.limits.max_batch_size);
  std::sort(buckets.begin(), buckets.end());
  buckets.erase(std::unique(buckets.begin(), buckets.end()), buckets.end());
  for (const int bucket : buckets) {
    if (bucket <= 0 || bucket > resolved.limits.max_batch_size) continue;
    auto plan =
        make_plan(ExecutionPhase::kDecode, bucket, bucket, model, artifact,
                  weight_layout, resolved, blueprint.memory_plan);
    validate_plan(plan, blueprint.memory_plan);
    blueprint.decode_plans.push_back(std::move(plan));
  }
  if (blueprint.decode_plans.empty()) {
    throw std::invalid_argument("no decode bucket fits within max_batch_size");
  }
  auto trusted = std::make_shared<PlanBlueprint::TrustedState>();
  trusted->memory_plan = blueprint.memory_plan;
  trusted->kv_plan = blueprint.kv_plan;
  trusted->prefill_plans = blueprint.prefill_plans;
  trusted->decode_plans = blueprint.decode_plans;
  blueprint.trusted_ = std::move(trusted);
  return blueprint;
}

ExecutableModel ExecutionPlanner::finalize(
    const PlanBlueprint &blueprint, const LoadTimeBindings &bindings,
    KernelExecutor &kernel_executor) const {
  if (blueprint.trusted_ == nullptr) {
    throw std::invalid_argument(
        "plan blueprint was not produced by ExecutionPlanner");
  }
  const PlanBlueprint::TrustedState &trusted = *blueprint.trusted_;
  for (const auto &plan : trusted.prefill_plans) {
    validate_plan(plan, trusted.memory_plan);
  }
  for (const auto &plan : trusted.decode_plans) {
    validate_plan(plan, trusted.memory_plan);
  }
  if (bindings.owner == nullptr) {
    throw std::invalid_argument(
        "load-time bindings require an allocation owner");
  }

  ExecutableModel executable;
  auto execution_domain = std::make_shared<ExecutionDomain>();
  executable.memory_plan = trusted.memory_plan;
  executable.kv_plan = trusted.kv_plan;
  executable.prefill_plans.reserve(trusted.prefill_plans.size());
  for (const auto &plan : trusted.prefill_plans) {
    executable.prefill_plans.push_back(
        prepare_plan(plan, bindings, kernel_executor, execution_domain));
  }
  executable.decode_plans.reserve(trusted.decode_plans.size());
  for (const auto &plan : trusted.decode_plans) {
    executable.decode_plans.push_back(
        prepare_plan(plan, bindings, kernel_executor, execution_domain));
  }
  return executable;
}

}  // namespace ocat
