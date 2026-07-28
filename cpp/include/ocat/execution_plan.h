#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "ocat/kv_layout.h"
#include "ocat/types.h"

namespace ocat {

struct RuntimeBindings;
class ExecutionPlanner;

enum class ExecutionPhase : uint8_t {
  kPrefill,
  kDecode,
};

enum class KernelProvider : uint8_t {
  kOcatNative,
  kCublasLt,
  kCutlass,
  kCudnn,
};

enum class KernelOp : uint8_t {
  kEmbedding,
  kNorm,
  kQkvProjection,
  kQkvSplit,
  kQkNorm,
  kRope,
  kKvAppend,
  kPrefillAttention,
  kDecodeAttention,
  kOProjection,
  kResidualAdd,
  kGateUpProjection,
  kActivationMul,
  kDownProjection,
  kFinalNorm,
  kLastTokenGather,
  kSelectedTokenGather,
  kLmHead,
};

struct KernelId {
  KernelProvider provider = KernelProvider::kOcatNative;
  KernelOp op = KernelOp::kEmbedding;
  uint16_t variant = 0;

  bool operator==(const KernelId &) const = default;
};

struct Dim3 {
  uint32_t x = 1;
  uint32_t y = 1;
  uint32_t z = 1;
};

enum class LaunchMode : uint8_t {
  kStatic,
  kRuntimeResolved,
  kProviderManaged,
};

struct LaunchConfig {
  LaunchMode mode = LaunchMode::kRuntimeResolved;
  Dim3 grid;
  Dim3 block;
  uint32_t dynamic_shared_memory_bytes = 0;
};

enum class BufferSlot : uint8_t {
  kWeights,
  kInputTokens,
  kPositions,
  kHidden,
  kResidual,
  kNorm,
  kQkvProjected,
  kQkv,
  kAttention,
  kGateUp,
  kMlp,
  kLmInput,
  kLogits,
  kKvPool,
  kBlockTables,
  kSequenceLengths,
  kSlotMapping,
  kSelectedTokenIndices,
  kWorkspace,
  kCount,
};

enum class BufferAccess : uint8_t {
  kRead,
  kWrite,
  kReadWrite,
};

struct BufferRegion {
  BufferSlot slot = BufferSlot::kWeights;
  size_t offset_bytes = 0;
  size_t size_bytes = 0;
};

struct DeviceBufferView {
  void *data = nullptr;
  size_t size_bytes = 0;
};

enum class ScalarType : uint8_t {
  kI32,
  kI64,
  kF32,
  kF64,
  kBool,
};

struct ScalarValue {
  ScalarType type = ScalarType::kI32;
  union {
    int32_t i32;
    int64_t i64;
    float f32;
    double f64;
    bool boolean;
  } value{0};

  static ScalarValue i32(int32_t input) {
    ScalarValue argument;
    argument.type = ScalarType::kI32;
    argument.value.i32 = input;
    return argument;
  }

  static ScalarValue i64(int64_t input) {
    ScalarValue argument;
    argument.type = ScalarType::kI64;
    argument.value.i64 = input;
    return argument;
  }

  static ScalarValue f32(float input) {
    ScalarValue argument;
    argument.type = ScalarType::kF32;
    argument.value.f32 = input;
    return argument;
  }

  static ScalarValue f64(double input) {
    ScalarValue argument;
    argument.type = ScalarType::kF64;
    argument.value.f64 = input;
    return argument;
  }

  static ScalarValue boolean(bool input) {
    ScalarValue argument;
    argument.type = ScalarType::kBool;
    argument.value.boolean = input;
    return argument;
  }
};

enum class KernelArgumentKind : uint8_t {
  kTensor,
  kScalar,
  kWorkspace,
  kOpaqueProviderState,
};

enum class ArgumentBindingTime : uint8_t {
  kPlan,
  kLoad,
  kRuntime,
};

enum class RuntimeScalar : uint8_t {
  kBatchSize,
  kNumTokens,
  kSelectedTokenCount,
};

struct KernelArgument {
  uint16_t argument_index = 0;
  KernelArgumentKind kind = KernelArgumentKind::kTensor;
  ArgumentBindingTime binding_time = ArgumentBindingTime::kRuntime;
  BufferAccess access = BufferAccess::kRead;
  DType dtype = DType::kF32;
  uint32_t required_alignment = 1;
  BufferRegion buffer;
  ScalarValue scalar;
  RuntimeScalar runtime_scalar = RuntimeScalar::kBatchSize;

  static KernelArgument buffer_argument(
      uint16_t argument_index, BufferRegion region, BufferAccess access,
      ArgumentBindingTime binding_time = ArgumentBindingTime::kRuntime,
      DType dtype = DType::kF32, uint32_t required_alignment = 1,
      KernelArgumentKind kind = KernelArgumentKind::kTensor);
  static KernelArgument scalar_argument(uint16_t argument_index,
                                        ScalarValue value);
  static KernelArgument runtime_scalar_argument(uint16_t argument_index,
                                                ScalarType type,
                                                RuntimeScalar source);
};

struct KernelProblem {
  int layer = -1;
  int num_layers = 0;
  int max_batch_size = 1;
  int max_num_tokens = 1;
  int max_requests = 1;
  int max_seq_len = 1;
  int hidden_size = 0;
  int intermediate_size = 0;
  int vocab_size = 0;
  int num_query_heads = 0;
  int num_kv_heads = 0;
  int head_dim = 0;
  float rms_norm_eps = 0.0f;
  float attention_scale = 0.0f;
  float rope_theta = 10000.0f;
  float rope_factor = 1.0f;
  int rope_scaling_type = 0;
  int rope_original_max_positions = 0;
  KVBackend kv_backend = KVBackend::kContiguousDebug;
  size_t k_cache_base_offset = 0;
  size_t v_cache_base_offset = 0;
  size_t kv_layer_stride_bytes = 0;
  DType kv_dtype = DType::kBF16;
  bool gemm = false;
  bool has_bias = false;
  int64_t m = 0;
  int64_t n = 0;
  int64_t k = 0;
  DType activation_dtype = DType::kF32;
  DType weight_dtype = DType::kF32;
  DType output_dtype = DType::kF32;
};

struct KernelInvocation {
  KernelId kernel_id;
  KernelProblem problem;
  LaunchConfig launch;
  std::vector<KernelArgument> arguments;
};

struct MemoryPlan {
  int64_t weight_bytes = 0;
  int64_t activation_bytes = 0;
  int64_t kv_pool_bytes = 0;
  int64_t workspace_bytes = 0;
  int64_t graph_static_bytes = 0;
  int64_t metadata_bytes = 0;
  std::array<BufferRegion, static_cast<size_t>(BufferSlot::kCount)>
      buffer_regions{};
};

struct TensorRegion {
  BufferRegion buffer;
  DType dtype = DType::kF32;
  uint8_t rank = 0;
  std::array<int64_t, 4> dimensions{};
  std::array<size_t, 4> strides_bytes{};
};

struct QkvTensorRegions {
  TensorRegion query;
  TensorRegion key;
  TensorRegion value;
};

struct PlanTensorRegions {
  TensorRegion qkv_projected;
  QkvTensorRegions qkv;
  TensorRegion lm_input;
  TensorRegion logits;
};

enum class LogitsMode : uint8_t {
  kAll,
  kLast,
  kSelected,
};

struct PlanConstraints {
  int min_batch_size = 1;
  int max_batch_size = 1;
  int min_num_tokens = 1;
  int max_num_tokens = 1;
  bool one_token_per_request = false;
  LogitsMode logits_mode = LogitsMode::kAll;
};

struct GraphPlan {
  bool requested = false;
  bool enabled = false;
  bool full_step_graph = false;
  int batch_bucket = -1;
};

struct ExecutionPlanBlueprint {
  ExecutionPhase phase = ExecutionPhase::kPrefill;
  int batch_bucket = -1;
  PlanConstraints constraints;
  LogitsMode logits_mode = LogitsMode::kAll;
  PlanTensorRegions tensor_regions;
  std::vector<KernelInvocation> invocations;
  GraphPlan graph_plan;
};

struct PlanBlueprint {
  MemoryPlan memory_plan;
  KVLayoutPlan kv_plan;
  std::vector<ExecutionPlanBlueprint> prefill_plans;
  std::vector<ExecutionPlanBlueprint> decode_plans;

 private:
  struct TrustedState;
  std::shared_ptr<const TrustedState> trusted_;

  friend class ExecutionPlanner;
};

struct LoadTimeBindings {
  std::array<DeviceBufferView, static_cast<size_t>(BufferSlot::kCount)>
      values{};
  std::array<bool, static_cast<size_t>(BufferSlot::kCount)> bound{};
  std::shared_ptr<void> owner;

  void bind(BufferSlot slot, DeviceBufferView view);
  void retain(std::shared_ptr<void> allocation_owner);
};

struct PreparedKernelArgument {
  KernelArgument descriptor;
  DeviceBufferView plan_buffer;
};

struct PreparedKernelInvocation;

using PreparedLaunchFn = void (*)(void *state,
                                  const PreparedKernelInvocation &invocation,
                                  const RuntimeBindings &runtime,
                                  Stream stream);

struct PreparedLaunch {
  std::shared_ptr<void> state;
  PreparedLaunchFn function = nullptr;
};

struct PreparedKernelInvocation {
  KernelId kernel_id;
  KernelProblem problem;
  LaunchConfig launch;
  std::vector<PreparedKernelArgument> arguments;
  PreparedLaunch prepared_launch;
};

struct ExecutionDomain {
  std::mutex mutex;
  Stream stream = nullptr;
  bool stream_bound = false;
};

class KernelExecutor {
 public:
  virtual ~KernelExecutor() = default;
  virtual PreparedLaunch prepare(
      const PreparedKernelInvocation &invocation) = 0;
};

struct PreparedExecutionPlan {
  ExecutionPhase phase = ExecutionPhase::kPrefill;
  int batch_bucket = -1;
  PlanConstraints constraints;
  LogitsMode logits_mode = LogitsMode::kAll;
  PlanTensorRegions tensor_regions;
  std::vector<PreparedKernelInvocation> invocations;
  GraphPlan graph_plan;
  std::shared_ptr<ExecutionDomain> execution_domain;
  std::shared_ptr<void> load_owner;
};

struct ExecutableModel {
  MemoryPlan memory_plan;
  KVLayoutPlan kv_plan;
  std::vector<PreparedExecutionPlan> prefill_plans;
  std::vector<PreparedExecutionPlan> decode_plans;
};

}  // namespace ocat
