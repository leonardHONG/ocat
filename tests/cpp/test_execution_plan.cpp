#include <array>
#include <cstddef>
#include <stdexcept>

#include "ocat/execution_planner.h"
#include "ocat/model_runner.h"

namespace {

using namespace ocat;

void check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void add_weight(ModelArtifact& artifact, WeightRole role, int layer = -1) {
  constexpr size_t kWeightBytes = 64;
  const size_t offset = artifact.weight_bytes;
  artifact.weights.push_back(
      WeightSlice{role, layer, offset, kWeightBytes, DType::kBF16});
  artifact.weight_bytes += kWeightBytes;
}

ModelArtifact make_artifact(const ModelSpec& model) {
  ModelArtifact artifact;
  artifact.path = "test.ocat/weights.bin";
  add_weight(artifact, WeightRole::kTokenEmbedding);
  add_weight(artifact, WeightRole::kFinalNorm);
  for (int layer = 0; layer < model.num_layers; ++layer) {
    add_weight(artifact, WeightRole::kInputNorm, layer);
    add_weight(artifact, WeightRole::kQkv, layer);
    add_weight(artifact, WeightRole::kQkvBias, layer);
    add_weight(artifact, WeightRole::kQNorm, layer);
    add_weight(artifact, WeightRole::kKNorm, layer);
    add_weight(artifact, WeightRole::kOProj, layer);
    add_weight(artifact, WeightRole::kPostAttentionNorm, layer);
    add_weight(artifact, WeightRole::kGateUp, layer);
    add_weight(artifact, WeightRole::kDown, layer);
  }
  return artifact;
}

class RecordingExecutor final : public KernelExecutor {
 public:
  void launch(const KernelInvocation& invocation,
              const RuntimeBindings& runtime, Stream /*stream*/) override {
    check(runtime.batch_size == 2, "unexpected runtime batch size");
    check(invocation.buffers.size > 0, "invocation has no buffers");
    ++launches;
  }

  size_t launches = 0;
};

void* resolve_buffer(void* context, BufferSlot slot) {
  auto* buffers =
      static_cast<std::array<std::array<std::byte, 4096>,
                             static_cast<size_t>(BufferSlot::kCount)>*>(
          context);
  return (*buffers)[static_cast<size_t>(slot)].data();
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
  model.kv_dtype = DType::kF16;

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

  const ExecutableModel executable =
      ExecutionPlanner{}.build(model, artifact, device, config);

  check(executable.prefill_plan.phase == ExecutionPhase::kPrefill,
        "wrong prefill phase");
  check(executable.prefill_plan.batch_bucket == -1,
        "prefill must be dynamic");
  check(executable.prefill_plan.invocations.size() == 29,
        "unexpected prefill invocation count");
  check(executable.decode_plans.size() == 4,
        "unexpected decode plan count");
  check(executable.decode_plans[0].batch_bucket == 1,
        "missing batch-1 plan");
  check(executable.decode_plans[3].batch_bucket == 8,
        "missing batch-8 plan");
  check(executable.decode_plans[1].graph_plan.full_step_graph,
        "decode graph was not planned");
  check(executable.prefill_plan.kv_plan.kv_dtype == DType::kF16,
        "KV dtype did not come from ModelSpec");
  check(executable.prefill_plan.invocations.front().launch.mode ==
            LaunchMode::kRuntimeResolved,
        "native launch mode is incorrect");

  bool saw_prefill_attention = false;
  bool saw_provider_managed_gemm = false;
  for (const auto& invocation : executable.prefill_plan.invocations) {
    saw_prefill_attention |=
        invocation.kernel_id.op == KernelOp::kPrefillAttention;
    saw_provider_managed_gemm |=
        invocation.kernel_id.op == KernelOp::kQkvProjection &&
        invocation.launch.mode == LaunchMode::kProviderManaged;
  }
  check(saw_prefill_attention, "prefill plan has no prefill attention");
  check(saw_provider_managed_gemm, "GEMM launch mode is incorrect");

  bool saw_decode_attention = false;
  for (const auto& invocation : executable.decode_plans[1].invocations) {
    saw_decode_attention |=
        invocation.kernel_id.op == KernelOp::kDecodeAttention;
  }
  check(saw_decode_attention, "decode plan has no decode attention");

  std::array<std::array<std::byte, 4096>,
             static_cast<size_t>(BufferSlot::kCount)>
      buffers{};
  RuntimeBindings bindings;
  bindings.context = &buffers;
  bindings.resolve_buffer = resolve_buffer;
  bindings.batch_size = 2;
  bindings.num_tokens = 2;
  BufferBinding offset_binding;
  offset_binding.slot = BufferSlot::kWeights;
  offset_binding.offset_bytes = 32;
  check(bindings.resolve(offset_binding) ==
            static_cast<void*>(buffers[0].data() + 32),
        "runtime binding offset was not applied");

  RecordingExecutor kernel_executor;
  ModelRunner runner(kernel_executor, nullptr);
  runner.execute(executable.decode_plans[1], bindings);
  check(kernel_executor.launches ==
            executable.decode_plans[1].invocations.size(),
        "model runner did not execute every invocation");
}
