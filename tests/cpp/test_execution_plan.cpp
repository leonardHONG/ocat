#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "ocat/execution_planner.h"
#include "ocat/model_runner.h"

namespace {

using namespace ocat;

void check(bool condition, const char *message) {
  if (!condition) throw std::runtime_error(message);
}

size_t weight_bytes(const ModelSpec &model, WeightRole role) {
  const size_t query_width =
      static_cast<size_t>(model.num_attention_heads) * model.head_dim;
  const size_t kv_width =
      static_cast<size_t>(model.num_kv_heads) * model.head_dim;
  size_t elements = 0;
  switch (role) {
    case WeightRole::kTokenEmbedding:
    case WeightRole::kLmHead:
      elements = static_cast<size_t>(model.vocab_size) * model.hidden_size;
      break;
    case WeightRole::kInputNorm:
    case WeightRole::kPostAttentionNorm:
    case WeightRole::kFinalNorm:
      elements = model.hidden_size;
      break;
    case WeightRole::kQkv:
      elements = (query_width + 2 * kv_width) * model.hidden_size;
      break;
    case WeightRole::kQkvBias:
      elements = query_width + 2 * kv_width;
      break;
    case WeightRole::kQNorm:
    case WeightRole::kKNorm:
      elements = model.head_dim;
      break;
    case WeightRole::kOProj:
      elements = static_cast<size_t>(model.hidden_size) * query_width;
      break;
    case WeightRole::kGateUp:
      elements =
          static_cast<size_t>(2 * model.intermediate_size) * model.hidden_size;
      break;
    case WeightRole::kDown:
      elements =
          static_cast<size_t>(model.hidden_size) * model.intermediate_size;
      break;
  }
  return elements * 2;
}

void add_weight(ModelArtifact &artifact, const ModelSpec &model,
                WeightRole role, int layer = -1) {
  const size_t offset = (artifact.weight_bytes + 255) & ~size_t{255};
  const size_t bytes = weight_bytes(model, role);
  artifact.weights.push_back(
      WeightSlice{role, layer, offset, bytes, DType::kBF16});
  artifact.weight_bytes = offset + bytes;
}

ModelArtifact make_artifact(const ModelSpec &model) {
  ModelArtifact artifact;
  artifact.path = "test.ocat/weights.bin";
  add_weight(artifact, model, WeightRole::kTokenEmbedding);
  add_weight(artifact, model, WeightRole::kFinalNorm);
  for (int layer = 0; layer < model.num_layers; ++layer) {
    add_weight(artifact, model, WeightRole::kInputNorm, layer);
    add_weight(artifact, model, WeightRole::kQkv, layer);
    add_weight(artifact, model, WeightRole::kQkvBias, layer);
    add_weight(artifact, model, WeightRole::kQNorm, layer);
    add_weight(artifact, model, WeightRole::kKNorm, layer);
    add_weight(artifact, model, WeightRole::kOProj, layer);
    add_weight(artifact, model, WeightRole::kPostAttentionNorm, layer);
    add_weight(artifact, model, WeightRole::kGateUp, layer);
    add_weight(artifact, model, WeightRole::kDown, layer);
  }
  return artifact;
}

struct AlignedBuffer {
  explicit AlignedBuffer(size_t size = 0) { reset(size); }

  void reset(size_t size) {
    storage.resize(size + 255);
    const uintptr_t address = reinterpret_cast<uintptr_t>(storage.data());
    const uintptr_t aligned = (address + 255) & ~uintptr_t{255};
    view = DeviceBufferView{reinterpret_cast<void *>(aligned), size};
  }

  std::vector<std::byte> storage;
  DeviceBufferView view;
};

struct BufferSet {
  std::array<AlignedBuffer, static_cast<size_t>(BufferSlot::kCount)> buffers;
};

struct LaunchState {
  size_t *launches = nullptr;
};

void launch_thunk(void *state, const PreparedKernelInvocation &invocation,
                  const RuntimeBindings &runtime, Stream /*stream*/) {
  auto *launch_state = static_cast<LaunchState *>(state);
  ++*launch_state->launches;
  for (const auto &argument : invocation.arguments) {
    if (argument.descriptor.kind == KernelArgumentKind::kScalar) {
      runtime.resolve_scalar_argument(argument);
    } else {
      const DeviceBufferView view = runtime.resolve_buffer_argument(argument);
      check(view.data != nullptr, "resolved buffer is null");
      check(view.size_bytes == argument.descriptor.buffer.size_bytes,
            "resolved buffer has the wrong size");
    }
  }
}

class RecordingExecutor final : public KernelExecutor {
 public:
  PreparedLaunch prepare(const PreparedKernelInvocation &invocation) override {
    check(!invocation.arguments.empty(), "invocation has no arguments");
    ++prepared;
    return PreparedLaunch{std::make_shared<LaunchState>(LaunchState{&launches}),
                          launch_thunk};
  }

  size_t prepared = 0;
  size_t launches = 0;
};

DeviceBufferView resolve_buffer(void *context, BufferSlot slot) {
  auto *buffers = static_cast<BufferSet *>(context);
  return buffers->buffers[static_cast<size_t>(slot)].view;
}

bool has_op(const ExecutionPlanBlueprint &plan, KernelOp op) {
  for (const auto &invocation : plan.invocations) {
    if (invocation.kernel_id.op == op) return true;
  }
  return false;
}

}  // namespace

int main() {
  ModelSpec model;
  model.num_layers = 2;
  model.hidden_size = 256;
  model.intermediate_size = 512;
  model.vocab_size = 1024;
  model.num_attention_heads = 4;
  model.num_kv_heads = 2;
  model.head_dim = 64;
  model.max_position_embeddings = 128;
  model.qkv_bias = true;
  model.qk_norm = true;
  model.tied_embeddings = true;
  model.kv_dtype = DType::kBF16;

  const ModelArtifact artifact = make_artifact(model);

  DeviceInfo device;
  device.sm_major = 8;
  device.sm_minor = 9;
  device.arch = ArchFamily::kAdaSM89;
  device.supports_bf16 = true;

  PlannerConfig config;
  config.limits.max_requests = 8;
  config.limits.max_batch_size = 8;
  config.limits.max_seq_len = 128;
  config.limits.max_tokens_per_step = 64;
  config.max_workspace_bytes = 4096;

  static_assert(std::is_same_v<Stream, ::CUstream_st *>);

  const ExecutionPlanner planner;
  const PlanBlueprint blueprint =
      planner.analyze(model, artifact, device, config);
  const ExecutionPlanBlueprint &prefill = blueprint.prefill_plans.back();

  check(blueprint.prefill_plans.size() == 4, "unexpected prefill bucket count");
  check(prefill.phase == ExecutionPhase::kPrefill, "wrong prefill phase");
  check(prefill.batch_bucket == -1, "prefill has a decode batch bucket");
  check(prefill.constraints.max_num_tokens == 64,
        "largest prefill bucket is missing");
  check(prefill.invocations.size() == 32,
        "unexpected prefill invocation count");
  check(blueprint.decode_plans.size() == 4, "unexpected decode plan count");
  check(blueprint.decode_plans[0].batch_bucket == 1, "missing batch-1 plan");
  check(blueprint.decode_plans[3].batch_bucket == 8, "missing batch-8 plan");
  check(blueprint.decode_plans[1].graph_plan.requested,
        "decode graph request was not preserved");
  check(!blueprint.decode_plans[1].graph_plan.enabled &&
            !blueprint.decode_plans[1].graph_plan.full_step_graph,
        "unsupported CUDA graph was marked enabled");
  check(blueprint.kv_plan.kv_dtype == DType::kBF16,
        "KV dtype did not come from ModelSpec");
  check(blueprint.kv_plan.backend == KVBackend::kContiguousDebug,
        "correctness plan did not use contiguous KV");
  check(blueprint.kv_plan.scale_granularity == ScaleGranularity::kNone,
        "unquantized KV allocated scale metadata");
  check(prefill.invocations.front().launch.mode == LaunchMode::kRuntimeResolved,
        "native launch mode is incorrect");
  check(has_op(prefill, KernelOp::kPrefillAttention),
        "prefill plan has no prefill attention");
  check(has_op(prefill, KernelOp::kQkvSplit),
        "prefill plan does not split packed QKV output");
  check(has_op(prefill, KernelOp::kLastTokenGather),
        "last-token logits plan has no gather");
  check(has_op(blueprint.decode_plans[1], KernelOp::kDecodeAttention),
        "decode plan has no decode attention");

  bool saw_provider_managed_gemm = false;
  bool saw_load_time_weight = false;
  bool saw_runtime_scalar = false;
  for (const auto &invocation : prefill.invocations) {
    saw_provider_managed_gemm |=
        invocation.kernel_id.op == KernelOp::kQkvProjection &&
        invocation.launch.mode == LaunchMode::kProviderManaged;
    for (size_t i = 0; i < invocation.arguments.size(); ++i) {
      const KernelArgument &argument = invocation.arguments[i];
      check(argument.argument_index == i,
            "kernel argument indexes are not explicit and dense");
      saw_load_time_weight |=
          argument.kind == KernelArgumentKind::kTensor &&
          argument.binding_time == ArgumentBindingTime::kLoad &&
          argument.buffer.slot == BufferSlot::kWeights;
      saw_runtime_scalar |=
          argument.kind == KernelArgumentKind::kScalar &&
          argument.binding_time == ArgumentBindingTime::kRuntime;
    }
  }
  check(saw_provider_managed_gemm, "GEMM launch mode is incorrect");
  check(saw_load_time_weight, "weights are not load-time arguments");
  check(saw_runtime_scalar, "runtime scalars are missing from the ABI");

  const QkvTensorRegions &qkv = prefill.tensor_regions.qkv;
  check(qkv.query.dimensions[1] == model.num_attention_heads,
        "query region has the wrong head count");
  check(qkv.key.dimensions[1] == model.num_kv_heads,
        "key region has the wrong head count");
  check(qkv.key.buffer.offset_bytes == qkv.query.buffer.size_bytes,
        "key region does not follow query storage");
  check(qkv.value.buffer.offset_bytes ==
            qkv.query.buffer.size_bytes + qkv.key.buffer.size_bytes,
        "value region does not follow key storage");
  check(qkv.query.buffer.size_bytes == 2 * qkv.key.buffer.size_bytes,
        "GQA Q/K region sizes were treated as equal");

  const KernelId bucket_one =
      blueprint.decode_plans.front().invocations.front().kernel_id;
  const KernelId bucket_eight =
      blueprint.decode_plans.back().invocations.front().kernel_id;
  check(bucket_one.variant == bucket_eight.variant,
        "kernel variant encodes the decode bucket");
  const KernelProblem &decode_problem =
      blueprint.decode_plans[1].invocations[1].problem;
  check(
      decode_problem.max_batch_size == 2 && decode_problem.max_num_tokens == 2,
      "prepared kernel problem lost the decode bucket capacity");
  check(blueprint.memory_plan.weight_bytes ==
            static_cast<int64_t>(artifact.weight_bytes),
        "planner changed the loader's device weight placement");

  PlannerConfig all_logits = config;
  all_logits.prefill_logits_mode = LogitsMode::kAll;
  const PlanBlueprint all_blueprint =
      planner.analyze(model, artifact, device, all_logits);
  const auto &all_prefill = all_blueprint.prefill_plans.back();
  check(!has_op(all_prefill, KernelOp::kLastTokenGather),
        "all-token logits unexpectedly gather one row");
  check(all_prefill.tensor_regions.logits.dimensions[0] ==
            config.limits.max_tokens_per_step,
        "all-token logits region has the wrong row capacity");

  bool rejected_selected_logits = false;
  try {
    PlannerConfig selected_logits = config;
    selected_logits.prefill_logits_mode = LogitsMode::kSelected;
    selected_logits.selected_positions = {0, 3, 7};
    planner.analyze(model, artifact, device, selected_logits);
  } catch (const std::invalid_argument &) {
    rejected_selected_logits = true;
  }
  check(rejected_selected_logits,
        "planner accepted non-executable selected logits");

  bool rejected_mixed_contiguous_kv = false;
  try {
    ModelSpec mixed_kv = model;
    mixed_kv.kv_dtype = DType::kF16;
    planner.analyze(mixed_kv, artifact, device, config);
  } catch (const std::invalid_argument &) {
    rejected_mixed_contiguous_kv = true;
  }
  check(rejected_mixed_contiguous_kv,
        "contiguous KV accepted a mismatched dtype");

  auto load_buffers = std::make_shared<BufferSet>();
  LoadTimeBindings load_bindings;
  for (const BufferSlot slot :
       {BufferSlot::kWeights, BufferSlot::kKvPool, BufferSlot::kWorkspace}) {
    const size_t size =
        blueprint.memory_plan.buffer_regions[static_cast<size_t>(slot)]
            .size_bytes;
    load_buffers->buffers[static_cast<size_t>(slot)].reset(size);
    load_bindings.bind(slot,
                       load_buffers->buffers[static_cast<size_t>(slot)].view);
  }
  load_bindings.retain(load_buffers);

  RecordingExecutor kernel_executor;
  const ExecutableModel executable =
      planner.finalize(blueprint, load_bindings, kernel_executor);
  PlanBlueprint modified_blueprint = blueprint;
  modified_blueprint.decode_plans.front()
      .invocations.front()
      .problem.hidden_size = std::numeric_limits<int>::max();
  RecordingExecutor modified_executor;
  const ExecutableModel trusted_executable =
      planner.finalize(modified_blueprint, load_bindings, modified_executor);
  check(trusted_executable.decode_plans.front()
                .invocations.front()
                .problem.hidden_size == model.hidden_size,
        "finalize trusted a mutable blueprint view");
  size_t prepared_count = 0;
  for (const auto &plan : executable.prefill_plans) {
    prepared_count += plan.invocations.size();
  }
  prepared_count += executable.decode_plans[0].invocations.size() +
                    executable.decode_plans[1].invocations.size() +
                    executable.decode_plans[2].invocations.size() +
                    executable.decode_plans[3].invocations.size();
  check(kernel_executor.prepared == prepared_count,
        "finalize did not prepare every invocation");

  BufferSet runtime_buffers;
  for (size_t i = 0; i < runtime_buffers.buffers.size(); ++i) {
    runtime_buffers.buffers[i].reset(
        blueprint.memory_plan.buffer_regions[i].size_bytes);
  }
  RuntimeBindings bindings;
  bindings.context = &runtime_buffers;
  bindings.resolve_buffer = resolve_buffer;
  bindings.batch_size = 2;
  bindings.num_tokens = 2;

  ModelRunner runner(nullptr);
  runner.execute(executable.decode_plans[1], bindings);
  check(
      kernel_executor.launches == executable.decode_plans[1].invocations.size(),
      "model runner did not execute every invocation");

  bool rejected_invalid_decode = false;
  bindings.num_tokens = 3;
  try {
    runner.execute(executable.decode_plans[1], bindings);
  } catch (const std::invalid_argument &) {
    rejected_invalid_decode = true;
  }
  check(rejected_invalid_decode,
        "decode runtime constraints were not enforced");

  bool rejected_missing_load_binding = false;
  try {
    LoadTimeBindings incomplete;
    incomplete.bind(
        BufferSlot::kWeights,
        load_buffers->buffers[static_cast<size_t>(BufferSlot::kWeights)].view);
    incomplete.retain(load_buffers);
    planner.finalize(blueprint, incomplete, kernel_executor);
  } catch (const std::invalid_argument &) {
    rejected_missing_load_binding = true;
  }
  check(rejected_missing_load_binding,
        "finalize accepted an unresolved load-time argument");
}
