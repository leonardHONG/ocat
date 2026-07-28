#include "ocat/engine.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ocat/artifact_loader.h"
#include "ocat/cuda_kernel_executor.h"
#include "ocat/execution_planner.h"
#include "ocat/memory_pool.h"
#include "ocat/model_runner.h"
#include "ocat/sampler.h"
#include "ocat/weight_loader.h"
#include "ocat/weight_plan.h"

#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
#include <cuda_runtime_api.h>
#endif

namespace ocat {
namespace {

#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA

void check_cuda(cudaError_t status, const char *operation) {
  if (status == cudaSuccess) return;
  std::ostringstream message;
  message << operation << " failed: " << cudaGetErrorString(status) << " ("
          << static_cast<int>(status) << ")";
  throw std::runtime_error(message.str());
}

size_t slot_index(BufferSlot slot) {
  const size_t index = static_cast<size_t>(slot);
  if (index >= static_cast<size_t>(BufferSlot::kCount)) {
    throw std::invalid_argument("invalid runtime buffer slot");
  }
  return index;
}

bool is_stop_token(const SamplingParams &params, TokenId token) {
  for (int index = 0; index < params.num_stop_tokens; ++index) {
    if (params.stop_token_ids[static_cast<size_t>(index)] == token) {
      return true;
    }
  }
  return false;
}

#endif

}  // namespace

#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA

struct Engine::Impl {
  EngineConfig config;
  ModelSpec model_spec;
  PlanBlueprint blueprint;
  std::shared_ptr<MemoryPool> memory_pool;
  DeviceWeights weights;
  std::array<DeviceBufferView, static_cast<size_t>(BufferSlot::kCount)>
      buffers{};
  cudaStream_t stream = nullptr;
  std::unique_ptr<CudaKernelExecutor> kernel_executor;
  ExecutableModel executable;
  std::unique_ptr<ModelRunner> runner;
  Sampler sampler;
  TokenId *sampled_token = nullptr;
  TokenId sampled_host = -1;
  std::optional<RequestState> active_request;
  RequestId next_request_id = 1;
  int max_seq_len = 0;

  ~Impl() {
    if (stream != nullptr) {
      cudaSetDevice(config.device);
      cudaStreamSynchronize(stream);
      cudaStreamDestroy(stream);
    }
  }

  void activate_device() const {
    check_cuda(cudaSetDevice(config.device), "cudaSetDevice");
  }

  static DeviceBufferView resolve_buffer(void *context, BufferSlot slot) {
    auto *self = static_cast<Impl *>(context);
    return self->buffers[slot_index(slot)];
  }

  void validate_tokens(const std::vector<TokenId> &tokens) const {
    for (const TokenId token : tokens) {
      if (token < 0 || token >= model_spec.vocab_size) {
        throw std::invalid_argument(
            "input token is outside the model vocabulary");
      }
    }
  }

  void bind_runtime_buffer(BufferSlot slot, Arena arena) {
    const size_t index = slot_index(slot);
    const size_t bytes = blueprint.memory_plan.buffer_regions[index].size_bytes;
    if (bytes == 0) {
      buffers[index] = DeviceBufferView{};
      return;
    }
    buffers[index] =
        DeviceBufferView{memory_pool->allocate(arena, bytes, 256), bytes};
  }

  void initialize(const EngineConfig &input_config) {
    if (input_config.model_path.empty()) {
      throw std::invalid_argument("Engine model_path is empty");
    }
    if (input_config.max_batch_size != 1) {
      throw std::invalid_argument(
          "the contiguous runtime accepts max_batch_size=1");
    }
    if (input_config.max_seq_len <= 0) {
      throw std::invalid_argument("Engine max_seq_len must be positive");
    }
    config = input_config;

    ValidatedArtifact artifact = ArtifactLoader{}.inspect(config.model_path);
    const QuantizationSpec &quantization = artifact.quantization();
    if (quantization.weight.type != WeightQuantType::kNone ||
        quantization.activation.type != ActivationQuantType::kNone ||
        quantization.kv.type != KVQuantType::kNone) {
      throw std::invalid_argument("Engine supports unquantized artifacts only");
    }
    model_spec = artifact.model_spec();
    if (model_spec.activation_dtype != config.activation_dtype) {
      throw std::invalid_argument(
          "Engine activation dtype does not match the artifact");
    }
    WeightPlacementPlan placement = make_weight_placement_plan(artifact);
    const ModelArtifact model_artifact =
        placement.as_model_artifact(config.model_path);

    activate_device();
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
               "cudaStreamCreateWithFlags");

    cudaDeviceProp properties{};
    check_cuda(cudaGetDeviceProperties(&properties, config.device),
               "cudaGetDeviceProperties");
    DeviceInfo device;
    device.device = config.device;
    device.sm_major = properties.major;
    device.sm_minor = properties.minor;
    device.arch = arch_family_from_sm(properties.major, properties.minor);
    device.total_memory_bytes = properties.totalGlobalMem;
    device.supports_bf16 = properties.major >= 8;
    device.supports_fp8 = properties.major >= 9;

    max_seq_len =
        std::min(config.max_seq_len, model_spec.max_position_embeddings);
    PlannerConfig planner_config;
    planner_config.limits.max_requests = 1;
    planner_config.limits.max_batch_size = 1;
    planner_config.limits.max_seq_len = max_seq_len;
    planner_config.limits.max_tokens_per_step = max_seq_len;
    planner_config.enable_cuda_graphs = false;
    planner_config.decode_buckets = {1};
    planner_config.kv_backend = KVBackend::kContiguousDebug;
    planner_config.prefill_logits_mode = LogitsMode::kLast;
    blueprint = ExecutionPlanner{}.analyze(model_spec, model_artifact, device,
                                           planner_config);
    if (config.kv_pool_bytes > 0 &&
        config.kv_pool_bytes < blueprint.memory_plan.kv_pool_bytes) {
      throw std::invalid_argument(
          "configured KV pool is smaller than the planned cache");
    }

    MemoryPoolConfig memory_config;
    memory_config.device = config.device;
    memory_config.weight_bytes = blueprint.memory_plan.weight_bytes;
    memory_config.activation_bytes = blueprint.memory_plan.activation_bytes;
    memory_config.kv_pool_bytes = blueprint.memory_plan.kv_pool_bytes;
    memory_config.workspace_bytes = blueprint.memory_plan.workspace_bytes;
    memory_config.graph_static_bytes = blueprint.memory_plan.graph_static_bytes;
    memory_config.metadata_bytes = blueprint.memory_plan.metadata_bytes + 256;
    memory_pool = std::make_shared<MemoryPool>(memory_config);
    weights = WeightLoader{}.load(placement, memory_pool);
    buffers[slot_index(BufferSlot::kWeights)] =
        DeviceBufferView{weights.base(), weights.size_bytes()};

    for (const BufferSlot slot :
         {BufferSlot::kHidden, BufferSlot::kResidual, BufferSlot::kNorm,
          BufferSlot::kQkvProjected, BufferSlot::kQkv, BufferSlot::kAttention,
          BufferSlot::kGateUp, BufferSlot::kMlp, BufferSlot::kLmInput,
          BufferSlot::kLogits}) {
      bind_runtime_buffer(slot, Arena::kActivations);
    }
    for (const BufferSlot slot :
         {BufferSlot::kInputTokens, BufferSlot::kPositions,
          BufferSlot::kBlockTables, BufferSlot::kSequenceLengths,
          BufferSlot::kSlotMapping, BufferSlot::kSelectedTokenIndices}) {
      bind_runtime_buffer(slot, Arena::kMetadata);
    }
    bind_runtime_buffer(BufferSlot::kKvPool, Arena::kKVCache);
    bind_runtime_buffer(BufferSlot::kWorkspace, Arena::kWorkspace);
    sampled_token = static_cast<TokenId *>(memory_pool->allocate(
        Arena::kMetadata, sizeof(TokenId), alignof(TokenId)));

    check_cuda(cudaMemsetAsync(
                   buffers[slot_index(BufferSlot::kKvPool)].data, 0,
                   buffers[slot_index(BufferSlot::kKvPool)].size_bytes, stream),
               "cudaMemsetAsync(KV)");
    check_cuda(
        cudaMemsetAsync(
            buffers[slot_index(BufferSlot::kBlockTables)].data, 0,
            buffers[slot_index(BufferSlot::kBlockTables)].size_bytes, stream),
        "cudaMemsetAsync(block tables)");
    check_cuda(cudaStreamSynchronize(stream),
               "cudaStreamSynchronize(initialization)");

    LoadTimeBindings load_bindings;
    for (const BufferSlot slot :
         {BufferSlot::kWeights, BufferSlot::kKvPool, BufferSlot::kWorkspace}) {
      load_bindings.bind(slot, buffers[slot_index(slot)]);
    }
    load_bindings.retain(memory_pool);
    kernel_executor = std::make_unique<CudaKernelExecutor>();
    executable =
        ExecutionPlanner{}.finalize(blueprint, load_bindings, *kernel_executor);
    runner = std::make_unique<ModelRunner>(reinterpret_cast<Stream>(stream));
  }

  void copy_to_device(BufferSlot slot, const void *source, size_t bytes) {
    DeviceBufferView destination = buffers[slot_index(slot)];
    if (source == nullptr || bytes > destination.size_bytes) {
      throw std::invalid_argument("runtime metadata copy is out of range");
    }
    check_cuda(cudaMemcpyAsync(destination.data, source, bytes,
                               cudaMemcpyHostToDevice, stream),
               "cudaMemcpyAsync(runtime metadata)");
  }

  const PreparedExecutionPlan &select_prefill_plan(int tokens) const {
    for (const auto &plan : executable.prefill_plans) {
      if (tokens <= plan.constraints.max_num_tokens) return plan;
    }
    throw std::invalid_argument("prompt exceeds every prefill bucket");
  }

  const PreparedExecutionPlan &select_decode_plan(int batch) const {
    for (const auto &plan : executable.decode_plans) {
      if (batch <= plan.constraints.max_batch_size) return plan;
    }
    throw std::invalid_argument("batch exceeds every decode bucket");
  }

  void launch(const PreparedExecutionPlan &plan,
              const std::vector<TokenId> &tokens,
              const std::vector<int32_t> &positions, int sequence_length) {
    if (tokens.empty() || tokens.size() != positions.size()) {
      throw std::invalid_argument("runtime token metadata is inconsistent");
    }
    activate_device();
    std::vector<int32_t> sequence_indices(tokens.size(), 0);
    const int32_t length = sequence_length;
    copy_to_device(BufferSlot::kInputTokens, tokens.data(),
                   tokens.size() * sizeof(TokenId));
    copy_to_device(BufferSlot::kPositions, positions.data(),
                   positions.size() * sizeof(int32_t));
    copy_to_device(BufferSlot::kSlotMapping, sequence_indices.data(),
                   sequence_indices.size() * sizeof(int32_t));
    copy_to_device(BufferSlot::kSequenceLengths, &length, sizeof(length));

    RuntimeBindings runtime;
    runtime.context = this;
    runtime.resolve_buffer = resolve_buffer;
    runtime.batch_size = 1;
    runtime.num_tokens = static_cast<int>(tokens.size());
    runner->execute(plan, runtime);
  }

  TokenId sample_logits() {
    sampler.sample(
        SamplerInputs{
            static_cast<const float *>(
                buffers[slot_index(BufferSlot::kLogits)].data),
            1,
            model_spec.vocab_size,
            nullptr,
        },
        sampled_token, reinterpret_cast<Stream>(stream));
    check_cuda(cudaMemcpyAsync(&sampled_host, sampled_token, sizeof(TokenId),
                               cudaMemcpyDeviceToHost, stream),
               "cudaMemcpyAsync(sampled token)");
    check_cuda(cudaStreamSynchronize(stream),
               "cudaStreamSynchronize(inference step)");
    return sampled_host;
  }

  std::vector<float> read_logits() {
    std::vector<float> logits(static_cast<size_t>(model_spec.vocab_size));
    check_cuda(cudaMemcpyAsync(logits.data(),
                               buffers[slot_index(BufferSlot::kLogits)].data,
                               logits.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream),
               "cudaMemcpyAsync(logits)");
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(logits)");
    return logits;
  }

  StepResult run_step() {
    if (!active_request.has_value()) {
      throw std::logic_error("Engine has no active request");
    }
    RequestState &request = *active_request;
    TokenId token = -1;
    if (request.status == RequestStatus::kWaiting ||
        request.status == RequestStatus::kPrefill) {
      std::vector<int32_t> positions(request.prompt_ids.size());
      for (size_t index = 0; index < positions.size(); ++index) {
        positions[index] = static_cast<int32_t>(index);
      }
      request.status = RequestStatus::kPrefill;
      launch(select_prefill_plan(static_cast<int>(request.prompt_ids.size())),
             request.prompt_ids, positions,
             static_cast<int>(request.prompt_ids.size()));
      token = sample_logits();
      request.seq_len = static_cast<int>(request.prompt_ids.size());
      request.prefill_pos = request.seq_len;
      request.status = RequestStatus::kDecode;
    } else if (request.status == RequestStatus::kDecode) {
      if (request.output_ids.empty()) {
        throw std::logic_error("decode request has no previous token");
      }
      const TokenId input = request.output_ids.back();
      const int32_t position = request.seq_len;
      launch(select_decode_plan(1), {input}, {position}, request.seq_len + 1);
      token = sample_logits();
      ++request.seq_len;
    } else {
      throw std::logic_error("active request is not executable");
    }

    request.output_ids.push_back(token);
    const bool finished = is_stop_token(request.sampling, token) ||
                          static_cast<int>(request.output_ids.size()) >=
                              request.sampling.max_new_tokens ||
                          request.seq_len >= max_seq_len;
    const RequestId id = request.id;
    if (finished) request.status = RequestStatus::kFinished;
    StepResult result;
    result.emissions.push_back(StepResult::Emission{id, token, finished});
    if (finished) active_request.reset();
    return result;
  }
};

#else

struct Engine::Impl {};

#endif

Engine::Engine(const EngineConfig &config) {
#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
  auto implementation = std::make_unique<Impl>();
  implementation->initialize(config);
  impl_ = std::move(implementation);
#else
  (void)config;
  throw std::runtime_error("Engine requires a CUDA-enabled ocat build");
#endif
}

Engine::~Engine() = default;

RequestId Engine::submit(std::vector<TokenId> input_ids,
                         SamplingParams params) {
#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
  if (impl_->active_request.has_value()) {
    throw std::logic_error(
        "the single-request runtime already has an active request");
  }
  if (input_ids.empty() ||
      input_ids.size() > static_cast<size_t>(impl_->max_seq_len)) {
    throw std::invalid_argument("prompt length is outside Engine capacity");
  }
  impl_->validate_tokens(input_ids);
  if (!params.greedy) {
    throw std::invalid_argument(
        "the runtime currently accepts greedy sampling only");
  }
  if (params.max_new_tokens <= 0) {
    throw std::invalid_argument("max_new_tokens must be positive");
  }
  if (params.num_stop_tokens < 0 ||
      params.num_stop_tokens > SamplingParams::kMaxStopTokens) {
    throw std::invalid_argument("num_stop_tokens is out of range");
  }
  RequestState request;
  request.id = impl_->next_request_id++;
  request.status = RequestStatus::kWaiting;
  request.prompt_ids = std::move(input_ids);
  request.sampling = params;
  const RequestId id = request.id;
  impl_->active_request = std::move(request);
  return id;
#else
  (void)input_ids;
  (void)params;
  throw std::runtime_error("Engine requires a CUDA-enabled ocat build");
#endif
}

StepResult Engine::step() {
#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
  return impl_->run_step();
#else
  throw std::runtime_error("Engine requires a CUDA-enabled ocat build");
#endif
}

void Engine::cancel(RequestId id) {
#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
  if (impl_->active_request.has_value() && impl_->active_request->id == id) {
    impl_->active_request->status = RequestStatus::kCancelled;
    impl_->active_request.reset();
  }
#else
  (void)id;
#endif
}

bool Engine::has_active_requests() const {
#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
  return impl_->active_request.has_value();
#else
  return false;
#endif
}

std::vector<float> Engine::prefill_logits(std::vector<TokenId> input_ids) {
  auto rows = teacher_forced_logits(std::move(input_ids), {});
  return std::move(rows.front());
}

std::vector<std::vector<float>> Engine::teacher_forced_logits(
    std::vector<TokenId> prompt_ids, std::vector<TokenId> forced_ids) {
#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
  if (impl_->active_request.has_value()) {
    throw std::logic_error("teacher_forced_logits requires an idle Engine");
  }
  if (prompt_ids.empty() || prompt_ids.size() + forced_ids.size() >
                                static_cast<size_t>(impl_->max_seq_len)) {
    throw std::invalid_argument(
        "teacher-forced sequence is outside Engine capacity");
  }
  impl_->validate_tokens(prompt_ids);
  impl_->validate_tokens(forced_ids);
  std::vector<int32_t> positions(prompt_ids.size());
  for (size_t index = 0; index < positions.size(); ++index) {
    positions[index] = static_cast<int32_t>(index);
  }
  impl_->activate_device();
  check_cuda(cudaMemsetAsync(
                 impl_->buffers[slot_index(BufferSlot::kKvPool)].data, 0,
                 impl_->buffers[slot_index(BufferSlot::kKvPool)].size_bytes,
                 impl_->stream),
             "cudaMemsetAsync(KV)");
  impl_->launch(impl_->select_prefill_plan(static_cast<int>(prompt_ids.size())),
                prompt_ids, positions, static_cast<int>(prompt_ids.size()));
  std::vector<std::vector<float>> rows;
  rows.reserve(forced_ids.size() + 1);
  rows.push_back(impl_->read_logits());
  int sequence_length = static_cast<int>(prompt_ids.size());
  for (const TokenId token : forced_ids) {
    impl_->launch(impl_->select_decode_plan(1), {token}, {sequence_length},
                  sequence_length + 1);
    ++sequence_length;
    rows.push_back(impl_->read_logits());
  }
  return rows;
#else
  (void)prompt_ids;
  (void)forced_ids;
  throw std::runtime_error("Engine requires a CUDA-enabled ocat build");
#endif
}

std::vector<TokenId> Engine::generate(std::vector<TokenId> input_ids,
                                      SamplingParams params) {
  const RequestId id = submit(std::move(input_ids), params);
  std::vector<TokenId> output;
  while (has_active_requests()) {
    for (const auto &emission : step().emissions) {
      if (emission.id == id) output.push_back(emission.token);
    }
  }
  return output;
}

}  // namespace ocat
