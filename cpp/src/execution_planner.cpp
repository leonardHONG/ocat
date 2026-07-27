#include "ocat/execution_planner.h"

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ocat {
namespace {

struct BindingSpec {
  BufferSlot slot;
  BufferAccess access;
  size_t offset_bytes = 0;
};

int64_t checked_mul(int64_t lhs, int64_t rhs, const char* label) {
  if (lhs < 0 || rhs < 0 ||
      (lhs != 0 && rhs > std::numeric_limits<int64_t>::max() / lhs)) {
    throw std::overflow_error(std::string("overflow while planning ") + label);
  }
  return lhs * rhs;
}

int64_t checked_add(int64_t lhs, int64_t rhs, const char* label) {
  if (lhs < 0 || rhs < 0 ||
      rhs > std::numeric_limits<int64_t>::max() - lhs) {
    throw std::overflow_error(std::string("overflow while planning ") + label);
  }
  return lhs + rhs;
}

int64_t dtype_bytes(DType dtype) {
  return static_cast<int64_t>((dtype_size_bits(dtype) + 7) / 8);
}

bool is_fp8(DType dtype) {
  return dtype == DType::kFP8E4M3 || dtype == DType::kFP8E5M2;
}

void validate_model(const ModelSpec& model) {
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
  if (model.norm_type != NormType::kRMSNorm) {
    throw std::invalid_argument(
        "the first dense-decoder planner supports RMSNorm only");
  }
  if (model.activation != ActivationType::kSilu) {
    throw std::invalid_argument(
        "the first dense-decoder planner supports SwiGLU/SiLU only");
  }
}

void validate_device(const ModelSpec& model, const DeviceInfo& device) {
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
    const auto detected =
        arch_family_from_sm(device.sm_major, device.sm_minor);
    if (detected != device.arch) {
      throw std::invalid_argument(
          "DeviceInfo architecture does not match its SM version");
    }
  }
}

void validate_config(const ModelSpec& model, const PlannerConfig& config) {
  if (config.kv_block_size <= 0) {
    throw std::invalid_argument("kv_block_size must be positive");
  }
  if (config.max_workspace_bytes < 0) {
    throw std::invalid_argument("max_workspace_bytes must not be negative");
  }
  if (config.limits.max_requests <= 0 ||
      config.limits.max_batch_size <= 0 ||
      config.limits.max_seq_len <= 0 ||
      config.limits.max_tokens_per_step <= 0) {
    throw std::invalid_argument("EngineLimits values must be positive");
  }
  if (config.limits.max_batch_size > config.limits.max_requests) {
    throw std::invalid_argument(
        "max_batch_size must not exceed max_requests");
  }
  if (config.limits.max_batch_size >
      static_cast<int>(std::numeric_limits<uint16_t>::max())) {
    throw std::invalid_argument("max_batch_size exceeds KernelId capacity");
  }
  if (config.limits.max_tokens_per_step <
      config.limits.max_batch_size) {
    throw std::invalid_argument(
        "max_tokens_per_step must cover a full decode batch");
  }
  if (config.limits.max_seq_len > model.max_position_embeddings) {
    throw std::invalid_argument(
        "max_seq_len exceeds the model position limit");
  }
}

void validate_artifact(const ModelSpec& model,
                       const ModelArtifact& artifact) {
  if (artifact.weight_bytes == 0) {
    throw std::invalid_argument("model artifact contains no weights");
  }
  if (artifact.weight_bytes >
      static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
    throw std::invalid_argument("model artifact is too large");
  }

  std::set<std::pair<int, int>> keys;
  for (const auto& weight : artifact.weights) {
    if (weight.size_bytes == 0) {
      throw std::invalid_argument("model artifact contains an empty weight");
    }
    if (weight.offset_bytes > artifact.weight_bytes ||
        weight.size_bytes > artifact.weight_bytes - weight.offset_bytes) {
      throw std::invalid_argument("weight slice is outside the artifact");
    }
    if (weight.dtype != model.weight_dtype) {
      throw std::invalid_argument(
          "weight dtype does not match ModelSpec");
    }
    const auto key =
        std::pair{static_cast<int>(weight.role), weight.layer};
    if (!keys.insert(key).second) {
      throw std::invalid_argument(
          "model artifact contains a duplicate weight role");
    }
  }
}

WeightSlice require_weight(const ModelArtifact& artifact, WeightRole role,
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

WeightSlice lm_head_weight(const ModelSpec& model,
                           const ModelArtifact& artifact) {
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

LaunchConfig launch_for(KernelProvider provider) {
  LaunchConfig launch;
  launch.mode = provider == KernelProvider::kOcatNative
                    ? LaunchMode::kRuntimeResolved
                    : LaunchMode::kProviderManaged;
  return launch;
}

KernelInvocation invocation(
    KernelProvider provider, KernelOp op, uint16_t variant,
    const LaunchConfig& launch, std::initializer_list<BindingSpec> bindings,
    std::initializer_list<ScalarArgument> scalars) {
  KernelInvocation result;
  result.kernel_id = KernelId{provider, op, variant};
  result.launch = launch;
  for (const auto& binding : bindings) {
    result.buffers.add(binding.slot, binding.access, binding.offset_bytes);
  }
  for (const auto& scalar : scalars) result.scalars.add(scalar);
  return result;
}

MemoryPlan make_memory_plan(const ModelSpec& model,
                            const ModelArtifact& artifact,
                            const PlannerConfig& config,
                            const KVLayoutPlan& kv_plan) {
  const int64_t activation_bytes = dtype_bytes(model.activation_dtype);
  const int64_t tokens = config.limits.max_tokens_per_step;

  const int64_t hidden = checked_mul(
      checked_mul(tokens, model.hidden_size, "hidden elements"),
      activation_bytes, "hidden bytes");
  const int64_t qkv_width =
      checked_mul(model.num_attention_heads + 2LL * model.num_kv_heads,
                  model.head_dim, "qkv width");
  const int64_t qkv = checked_mul(
      checked_mul(tokens, qkv_width, "qkv elements"), activation_bytes,
      "qkv bytes");
  const int64_t gate_up = checked_mul(
      checked_mul(tokens, 2LL * model.intermediate_size,
                  "gate-up elements"),
      activation_bytes, "gate-up bytes");
  const int64_t mlp = checked_mul(
      checked_mul(tokens, model.intermediate_size, "mlp elements"),
      activation_bytes, "mlp bytes");
  const int64_t logits = checked_mul(
      checked_mul(config.limits.max_requests, model.vocab_size,
                  "logit elements"),
      static_cast<int64_t>(sizeof(float)), "logit bytes");

  MemoryPlan plan;
  plan.weight_bytes = static_cast<int64_t>(artifact.weight_bytes);
  plan.activation_bytes = checked_mul(hidden, 4, "hidden buffers");
  plan.activation_bytes =
      checked_add(plan.activation_bytes, qkv, "activation bytes");
  plan.activation_bytes =
      checked_add(plan.activation_bytes, gate_up, "activation bytes");
  plan.activation_bytes =
      checked_add(plan.activation_bytes, mlp, "activation bytes");
  plan.activation_bytes =
      checked_add(plan.activation_bytes, logits, "activation bytes");
  plan.kv_pool_bytes = kv_plan.pool_bytes;
  plan.workspace_bytes = config.max_workspace_bytes;
  const int64_t graph_row =
      checked_mul(model.hidden_size, activation_bytes, "graph row bytes");
  plan.graph_static_bytes = checked_mul(
      config.limits.max_batch_size, graph_row, "graph static bytes");
  const int64_t block_table_row = checked_mul(
      config.limits.max_blocks_per_request,
      static_cast<int64_t>(sizeof(int32_t)), "block table row");
  const int64_t metadata_row = checked_add(
      block_table_row, static_cast<int64_t>(sizeof(int32_t)),
      "metadata row");
  plan.metadata_bytes = checked_mul(
      config.limits.max_requests, metadata_row, "metadata bytes");
  const int64_t token_metadata = checked_mul(
      checked_mul(config.limits.max_tokens_per_step, 3,
                  "per-token metadata elements"),
      static_cast<int64_t>(sizeof(int32_t)), "per-token metadata bytes");
  plan.metadata_bytes =
      checked_add(plan.metadata_bytes, token_metadata, "metadata bytes");
  return plan;
}

KVLayoutPlan make_kv_plan(const ModelSpec& model,
                          const PlannerConfig& config) {
  KVLayoutPlan plan;
  plan.backend = KVBackend::kPagedNHD;
  plan.layout = KVLayout::kNHD;
  plan.kv_dtype = model.kv_dtype;
  plan.block_size = config.kv_block_size;
  plan.max_blocks_per_request =
      (config.limits.max_seq_len + config.kv_block_size - 1) /
      config.kv_block_size;

  const int64_t total_blocks = checked_mul(
      config.limits.max_requests, plan.max_blocks_per_request,
      "total KV blocks");
  const int64_t elements_per_layer_block = checked_mul(
      checked_mul(config.kv_block_size, model.num_kv_heads,
                  "KV block heads"),
      model.head_dim, "KV block elements");
  const int64_t bytes_per_layer_block = checked_mul(
      elements_per_layer_block, dtype_bytes(model.kv_dtype),
      "KV block bytes");
  const int64_t one_side_bytes = checked_mul(
      checked_mul(total_blocks, model.num_layers, "layer KV blocks"),
      bytes_per_layer_block, "one KV side");
  const int64_t scale_stride = checked_mul(
      model.num_kv_heads, static_cast<int64_t>(sizeof(float)),
      "KV scale stride");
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
  plan.pool_bytes =
      checked_mul(one_side_bytes, 2, "K/V pool bytes") +
      checked_mul(one_side_scale_bytes, 2, "K/V scale bytes");
  return plan;
}

void add_layer_invocations(ExecutionPlan& plan, const ModelSpec& model,
                           const ModelArtifact& artifact,
                           KernelProvider gemm_provider, int layer) {
  const auto native_launch = launch_for(KernelProvider::kOcatNative);
  const auto gemm_launch = launch_for(gemm_provider);
  const uint16_t variant =
      plan.phase == ExecutionPhase::kDecode
          ? static_cast<uint16_t>(plan.batch_bucket)
          : 0;

  const auto input_norm =
      require_weight(artifact, WeightRole::kInputNorm, layer);
  const auto qkv = require_weight(artifact, WeightRole::kQkv, layer);
  const auto o_proj = require_weight(artifact, WeightRole::kOProj, layer);
  const auto post_norm =
      require_weight(artifact, WeightRole::kPostAttentionNorm, layer);
  const auto gate_up =
      require_weight(artifact, WeightRole::kGateUp, layer);
  const auto down = require_weight(artifact, WeightRole::kDown, layer);

  const auto layer_scalars = {
      ScalarArgument::i32(layer),
      ScalarArgument::i32(model.hidden_size),
      ScalarArgument::i32(model.intermediate_size),
      ScalarArgument::i32(model.num_attention_heads),
      ScalarArgument::i32(model.num_kv_heads),
      ScalarArgument::i32(model.head_dim),
      ScalarArgument::f32(model.rms_norm_eps),
  };

  plan.invocations.push_back(invocation(
      KernelProvider::kOcatNative, KernelOp::kNorm, variant, native_launch,
      {{BufferSlot::kHidden, BufferAccess::kRead},
       {BufferSlot::kWeights, BufferAccess::kRead, input_norm.offset_bytes},
       {BufferSlot::kNorm, BufferAccess::kWrite}},
      layer_scalars));

  auto qkv_invocation = invocation(
      gemm_provider, KernelOp::kQkvProjection, variant, gemm_launch,
      {{BufferSlot::kNorm, BufferAccess::kRead},
       {BufferSlot::kWeights, BufferAccess::kRead, qkv.offset_bytes},
       {BufferSlot::kQkv, BufferAccess::kWrite}},
      layer_scalars);
  if (model.qkv_bias) {
    const auto bias =
        require_weight(artifact, WeightRole::kQkvBias, layer);
    qkv_invocation.buffers.add(BufferSlot::kWeights, BufferAccess::kRead,
                               bias.offset_bytes);
  }
  plan.invocations.push_back(qkv_invocation);

  if (model.qk_norm) {
    const auto q_norm =
        require_weight(artifact, WeightRole::kQNorm, layer);
    const auto k_norm =
        require_weight(artifact, WeightRole::kKNorm, layer);
    plan.invocations.push_back(invocation(
        KernelProvider::kOcatNative, KernelOp::kQkNorm, variant,
        native_launch,
        {{BufferSlot::kQkv, BufferAccess::kReadWrite},
         {BufferSlot::kWeights, BufferAccess::kRead, q_norm.offset_bytes},
         {BufferSlot::kWeights, BufferAccess::kRead, k_norm.offset_bytes}},
        layer_scalars));
  }

  plan.invocations.push_back(invocation(
      KernelProvider::kOcatNative, KernelOp::kRope, variant, native_launch,
      {{BufferSlot::kQkv, BufferAccess::kReadWrite},
       {BufferSlot::kPositions, BufferAccess::kRead}},
      {ScalarArgument::i32(layer),
       ScalarArgument::i32(model.num_attention_heads),
       ScalarArgument::i32(model.num_kv_heads),
       ScalarArgument::i32(model.head_dim),
       ScalarArgument::f32(model.rope.theta),
       ScalarArgument::i32(
           static_cast<int32_t>(model.rope.scaling_type)),
       ScalarArgument::f32(model.rope.factor),
       ScalarArgument::i32(
           model.rope.original_max_position_embeddings)}));

  plan.invocations.push_back(invocation(
      KernelProvider::kOcatNative, KernelOp::kKvAppend, variant,
      native_launch,
      {{BufferSlot::kQkv, BufferAccess::kRead},
       {BufferSlot::kKvPool, BufferAccess::kWrite},
       {BufferSlot::kBlockTables, BufferAccess::kRead},
       {BufferSlot::kSequenceLengths, BufferAccess::kRead},
       {BufferSlot::kSlotMapping, BufferAccess::kRead}},
      layer_scalars));

  const KernelOp attention_op =
      plan.phase == ExecutionPhase::kPrefill
          ? KernelOp::kPrefillAttention
          : KernelOp::kDecodeAttention;
  plan.invocations.push_back(invocation(
      KernelProvider::kOcatNative, attention_op, variant, native_launch,
      {{BufferSlot::kQkv, BufferAccess::kRead},
       {BufferSlot::kKvPool, BufferAccess::kRead},
       {BufferSlot::kBlockTables, BufferAccess::kRead},
       {BufferSlot::kSequenceLengths, BufferAccess::kRead},
       {BufferSlot::kAttention, BufferAccess::kWrite}},
      layer_scalars));

  plan.invocations.push_back(invocation(
      gemm_provider, KernelOp::kOProjection, variant, gemm_launch,
      {{BufferSlot::kAttention, BufferAccess::kRead},
       {BufferSlot::kWeights, BufferAccess::kRead, o_proj.offset_bytes},
       {BufferSlot::kResidual, BufferAccess::kWrite}},
      layer_scalars));

  plan.invocations.push_back(invocation(
      KernelProvider::kOcatNative, KernelOp::kResidualAdd, variant,
      native_launch,
      {{BufferSlot::kHidden, BufferAccess::kReadWrite},
       {BufferSlot::kResidual, BufferAccess::kRead}},
      layer_scalars));

  plan.invocations.push_back(invocation(
      KernelProvider::kOcatNative, KernelOp::kNorm, variant, native_launch,
      {{BufferSlot::kHidden, BufferAccess::kRead},
       {BufferSlot::kWeights, BufferAccess::kRead, post_norm.offset_bytes},
       {BufferSlot::kNorm, BufferAccess::kWrite}},
      layer_scalars));

  plan.invocations.push_back(invocation(
      gemm_provider, KernelOp::kGateUpProjection, variant, gemm_launch,
      {{BufferSlot::kNorm, BufferAccess::kRead},
       {BufferSlot::kWeights, BufferAccess::kRead, gate_up.offset_bytes},
       {BufferSlot::kGateUp, BufferAccess::kWrite}},
      layer_scalars));

  plan.invocations.push_back(invocation(
      KernelProvider::kOcatNative, KernelOp::kActivationMul, variant,
      native_launch,
      {{BufferSlot::kGateUp, BufferAccess::kRead},
       {BufferSlot::kMlp, BufferAccess::kWrite}},
      layer_scalars));

  plan.invocations.push_back(invocation(
      gemm_provider, KernelOp::kDownProjection, variant, gemm_launch,
      {{BufferSlot::kMlp, BufferAccess::kRead},
       {BufferSlot::kWeights, BufferAccess::kRead, down.offset_bytes},
       {BufferSlot::kResidual, BufferAccess::kWrite}},
      layer_scalars));

  plan.invocations.push_back(invocation(
      KernelProvider::kOcatNative, KernelOp::kResidualAdd, variant,
      native_launch,
      {{BufferSlot::kHidden, BufferAccess::kReadWrite},
       {BufferSlot::kResidual, BufferAccess::kRead}},
      layer_scalars));
}

ExecutionPlan make_plan(ExecutionPhase phase, int batch_bucket,
                        const ModelSpec& model,
                        const ModelArtifact& artifact,
                        const PlannerConfig& config,
                        const MemoryPlan& memory_plan,
                        const KVLayoutPlan& kv_plan) {
  ExecutionPlan plan;
  plan.phase = phase;
  plan.batch_bucket = batch_bucket;
  plan.memory_plan = memory_plan;
  plan.kv_plan = kv_plan;
  plan.graph_plan.enabled =
      phase == ExecutionPhase::kDecode && config.enable_cuda_graphs;
  plan.graph_plan.full_step_graph = plan.graph_plan.enabled;
  plan.graph_plan.batch_bucket =
      plan.graph_plan.enabled ? batch_bucket : -1;

  const auto native_launch = launch_for(KernelProvider::kOcatNative);
  const auto gemm_launch = launch_for(config.gemm_provider);
  const uint16_t variant =
      phase == ExecutionPhase::kDecode ? static_cast<uint16_t>(batch_bucket)
                                       : 0;
  const auto embedding =
      require_weight(artifact, WeightRole::kTokenEmbedding);

  plan.invocations.push_back(invocation(
      KernelProvider::kOcatNative, KernelOp::kEmbedding, variant,
      native_launch,
      {{BufferSlot::kInputTokens, BufferAccess::kRead},
       {BufferSlot::kWeights, BufferAccess::kRead, embedding.offset_bytes},
       {BufferSlot::kHidden, BufferAccess::kWrite}},
      {ScalarArgument::i32(model.hidden_size),
       ScalarArgument::i32(model.vocab_size)}));

  for (int layer = 0; layer < model.num_layers; ++layer) {
    add_layer_invocations(plan, model, artifact, config.gemm_provider,
                          layer);
  }

  const auto final_norm =
      require_weight(artifact, WeightRole::kFinalNorm);
  plan.invocations.push_back(invocation(
      KernelProvider::kOcatNative, KernelOp::kFinalNorm, variant,
      native_launch,
      {{BufferSlot::kHidden, BufferAccess::kRead},
       {BufferSlot::kWeights, BufferAccess::kRead, final_norm.offset_bytes},
       {BufferSlot::kNorm, BufferAccess::kWrite}},
      {ScalarArgument::i32(model.hidden_size),
       ScalarArgument::f32(model.rms_norm_eps)}));

  const auto lm_head = lm_head_weight(model, artifact);
  plan.invocations.push_back(invocation(
      config.gemm_provider, KernelOp::kLmHead, variant, gemm_launch,
      {{BufferSlot::kNorm, BufferAccess::kRead},
       {BufferSlot::kWeights, BufferAccess::kRead, lm_head.offset_bytes},
       {BufferSlot::kLogits, BufferAccess::kWrite}},
      {ScalarArgument::i32(model.hidden_size),
       ScalarArgument::i32(model.vocab_size)}));
  return plan;
}

void validate_plan(const ExecutionPlan& plan) {
  if (plan.invocations.empty()) {
    throw std::logic_error("ExecutionPlan contains no invocations");
  }
  if (plan.phase == ExecutionPhase::kDecode && plan.batch_bucket <= 0) {
    throw std::logic_error("decode plan has an invalid batch bucket");
  }
  if (plan.graph_plan.enabled &&
      plan.graph_plan.batch_bucket != plan.batch_bucket) {
    throw std::logic_error("CUDA graph bucket does not match plan bucket");
  }
}

}  // namespace

ExecutableModel ExecutionPlanner::build(
    const ModelSpec& model, const ModelArtifact& artifact,
    const DeviceInfo& device, const PlannerConfig& config) const {
  validate_model(model);
  validate_device(model, device);
  validate_config(model, config);
  validate_artifact(model, artifact);

  if (config.gemm_provider == KernelProvider::kCudnn) {
    throw std::invalid_argument(
        "cuDNN is not a dense GEMM provider for this planner");
  }

  PlannerConfig resolved = config;
  resolved.limits.max_blocks_per_request =
      (resolved.limits.max_seq_len + resolved.kv_block_size - 1) /
      resolved.kv_block_size;

  const KVLayoutPlan kv_plan = make_kv_plan(model, resolved);
  const MemoryPlan memory_plan =
      make_memory_plan(model, artifact, resolved, kv_plan);

  if (device.total_memory_bytes != 0) {
    int64_t total_bytes = memory_plan.weight_bytes;
    total_bytes = checked_add(
        total_bytes, memory_plan.activation_bytes, "total device bytes");
    total_bytes = checked_add(
        total_bytes, memory_plan.kv_pool_bytes, "total device bytes");
    total_bytes = checked_add(
        total_bytes, memory_plan.workspace_bytes, "total device bytes");
    total_bytes = checked_add(
        total_bytes, memory_plan.graph_static_bytes, "total device bytes");
    total_bytes = checked_add(
        total_bytes, memory_plan.metadata_bytes, "total device bytes");
    if (static_cast<uint64_t>(total_bytes) > device.total_memory_bytes) {
      throw std::invalid_argument(
          "planned model does not fit in device memory");
    }
  }

  ExecutableModel executable;
  executable.prefill_plan =
      make_plan(ExecutionPhase::kPrefill, -1, model, artifact, resolved,
                memory_plan, kv_plan);
  validate_plan(executable.prefill_plan);

  std::vector<int> buckets = resolved.decode_buckets;
  std::sort(buckets.begin(), buckets.end());
  buckets.erase(std::unique(buckets.begin(), buckets.end()), buckets.end());
  for (const int bucket : buckets) {
    if (bucket <= 0 || bucket > resolved.limits.max_batch_size) continue;
    auto plan = make_plan(ExecutionPhase::kDecode, bucket, model, artifact,
                          resolved, memory_plan, kv_plan);
    validate_plan(plan);
    executable.decode_plans.push_back(std::move(plan));
  }
  if (executable.decode_plans.empty()) {
    throw std::invalid_argument(
        "no decode bucket fits within max_batch_size");
  }
  return executable;
}

}  // namespace ocat
