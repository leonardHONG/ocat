#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "ocat/kv_layout.h"
#include "ocat/types.h"

namespace ocat {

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
  kLmHead,
};

struct KernelId {
  KernelProvider provider = KernelProvider::kOcatNative;
  KernelOp op = KernelOp::kEmbedding;
  uint16_t variant = 0;

  bool operator==(const KernelId&) const = default;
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
  kQkv,
  kAttention,
  kGateUp,
  kMlp,
  kLogits,
  kKvPool,
  kBlockTables,
  kSequenceLengths,
  kSlotMapping,
  kCount,
};

enum class BufferAccess : uint8_t {
  kRead,
  kWrite,
  kReadWrite,
};

struct BufferBinding {
  uint8_t argument_index = 0;
  BufferSlot slot = BufferSlot::kWeights;
  BufferAccess access = BufferAccess::kRead;
  size_t offset_bytes = 0;
};

struct BufferBindings {
  static constexpr size_t kMaxBindings = 12;

  std::array<BufferBinding, kMaxBindings> values{};
  uint8_t size = 0;

  void add(BufferSlot slot, BufferAccess access = BufferAccess::kRead,
           size_t offset_bytes = 0) {
    if (size == kMaxBindings) {
      throw std::length_error("too many kernel buffer bindings");
    }
    values[size] = BufferBinding{size, slot, access, offset_bytes};
    ++size;
  }
};

enum class ScalarType : uint8_t {
  kI32,
  kI64,
  kF32,
  kF64,
  kBool,
};

struct ScalarArgument {
  ScalarType type = ScalarType::kI32;
  union {
    int32_t i32;
    int64_t i64;
    float f32;
    double f64;
    bool boolean;
  } value{0};

  static ScalarArgument i32(int32_t input) {
    ScalarArgument argument;
    argument.type = ScalarType::kI32;
    argument.value.i32 = input;
    return argument;
  }

  static ScalarArgument i64(int64_t input) {
    ScalarArgument argument;
    argument.type = ScalarType::kI64;
    argument.value.i64 = input;
    return argument;
  }

  static ScalarArgument f32(float input) {
    ScalarArgument argument;
    argument.type = ScalarType::kF32;
    argument.value.f32 = input;
    return argument;
  }

  static ScalarArgument f64(double input) {
    ScalarArgument argument;
    argument.type = ScalarType::kF64;
    argument.value.f64 = input;
    return argument;
  }

  static ScalarArgument boolean(bool input) {
    ScalarArgument argument;
    argument.type = ScalarType::kBool;
    argument.value.boolean = input;
    return argument;
  }
};

struct ScalarArguments {
  static constexpr size_t kMaxScalars = 12;

  std::array<ScalarArgument, kMaxScalars> values{};
  uint8_t size = 0;

  void add(ScalarArgument value) {
    if (size == kMaxScalars) {
      throw std::length_error("too many kernel scalar arguments");
    }
    values[size++] = value;
  }
};

struct KernelInvocation {
  KernelId kernel_id;
  LaunchConfig launch;
  BufferBindings buffers;
  ScalarArguments scalars;
};

struct MemoryPlan {
  int64_t weight_bytes = 0;
  int64_t activation_bytes = 0;
  int64_t kv_pool_bytes = 0;
  int64_t workspace_bytes = 0;
  int64_t graph_static_bytes = 0;
  int64_t metadata_bytes = 0;
};

struct GraphPlan {
  bool enabled = false;
  bool full_step_graph = false;
  int batch_bucket = -1;
};

struct ExecutionPlan {
  ExecutionPhase phase = ExecutionPhase::kPrefill;
  int batch_bucket = -1;
  std::vector<KernelInvocation> invocations;
  MemoryPlan memory_plan;
  KVLayoutPlan kv_plan;
  GraphPlan graph_plan;
};

struct ExecutableModel {
  ExecutionPlan prefill_plan;
  std::vector<ExecutionPlan> decode_plans;
};

}  // namespace ocat
