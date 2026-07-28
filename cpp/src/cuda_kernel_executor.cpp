#include "ocat/cuda_kernel_executor.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>

#include "ocat/cublaslt_backend.h"
#include "ocat/kernel_registry.h"
#include "ocat/model_runner.h"
#include "ocat/model_spec.h"

#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
#include "attention/attention.h"
#include "basic/basic.h"
#include "rmsnorm/rmsnorm.h"
#include "rope/rope.h"
#include "silu_mul/silu_mul.h"
#endif

namespace ocat {
namespace {

#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA

struct NativeState {
  KernelProblem problem;
};

struct CublasState {
  CublasState(PreparedCublasLtMatmul prepared, size_t activation, size_t output,
              size_t workspace)
      : matmul(std::move(prepared)),
        activation_index(activation),
        output_index(output),
        workspace_index(workspace) {}

  PreparedCublasLtMatmul matmul;
  size_t activation_index;
  size_t output_index;
  size_t workspace_index;
};

const PreparedKernelArgument &argument(
    const PreparedKernelInvocation &invocation, size_t index) {
  if (index >= invocation.arguments.size()) {
    throw std::logic_error("prepared kernel argument index is out of range");
  }
  return invocation.arguments[index];
}

DeviceBufferView buffer(const PreparedKernelInvocation &invocation,
                        const RuntimeBindings &runtime, size_t index) {
  return runtime.resolve_buffer_argument(argument(invocation, index));
}

void validate_problem(const KernelProblem &problem) {
  if (problem.max_batch_size <= 0 || problem.max_num_tokens <= 0 ||
      problem.hidden_size <= 0 || problem.intermediate_size <= 0 ||
      problem.vocab_size <= 0 || problem.num_query_heads <= 0 ||
      problem.num_kv_heads <= 0 || problem.head_dim <= 0 ||
      problem.max_requests <= 0 || problem.max_seq_len <= 0 ||
      !(problem.rms_norm_eps > 0.0f) || !(problem.attention_scale > 0.0f)) {
    throw std::invalid_argument("kernel problem is incomplete");
  }
}

void validate_buffer_prefix(const PreparedKernelInvocation &invocation,
                            size_t count) {
  if (invocation.arguments.size() < count) {
    throw std::invalid_argument(
        "prepared invocation has too few buffer arguments");
  }
  for (size_t index = 0; index < count; ++index) {
    const KernelArgumentKind kind = invocation.arguments[index].descriptor.kind;
    if (kind != KernelArgumentKind::kTensor &&
        kind != KernelArgumentKind::kWorkspace) {
      throw std::invalid_argument("prepared invocation buffer ABI is invalid");
    }
  }
}

PreparedLaunch native_launch(const PreparedKernelInvocation &invocation,
                             PreparedLaunchFn function) {
  validate_problem(invocation.problem);
  return PreparedLaunch{
      std::make_shared<NativeState>(NativeState{invocation.problem}), function};
}

void launch_embedding(void *raw_state,
                      const PreparedKernelInvocation &invocation,
                      const RuntimeBindings &runtime, Stream stream) {
  const auto &state = *static_cast<NativeState *>(raw_state);
  const DeviceBufferView tokens = buffer(invocation, runtime, 0);
  const DeviceBufferView weight = buffer(invocation, runtime, 1);
  const DeviceBufferView output = buffer(invocation, runtime, 2);
  kernels::embedding(output.data, static_cast<const TokenId *>(tokens.data),
                     weight.data, runtime.num_tokens, state.problem.vocab_size,
                     state.problem.hidden_size, state.problem.activation_dtype,
                     stream);
}

void launch_norm(void *raw_state, const PreparedKernelInvocation &invocation,
                 const RuntimeBindings &runtime, Stream stream) {
  const auto &state = *static_cast<NativeState *>(raw_state);
  const DeviceBufferView input = buffer(invocation, runtime, 0);
  const DeviceBufferView weight = buffer(invocation, runtime, 1);
  const DeviceBufferView output = buffer(invocation, runtime, 2);
  kernels::rmsnorm(output.data, input.data, weight.data, runtime.num_tokens,
                   state.problem.hidden_size, state.problem.rms_norm_eps,
                   state.problem.activation_dtype, stream);
}

void launch_qkv_split(void *raw_state,
                      const PreparedKernelInvocation &invocation,
                      const RuntimeBindings &runtime, Stream stream) {
  const auto &state = *static_cast<NativeState *>(raw_state);
  const DeviceBufferView packed = buffer(invocation, runtime, 0);
  const DeviceBufferView query = buffer(invocation, runtime, 1);
  const DeviceBufferView key = buffer(invocation, runtime, 2);
  const DeviceBufferView value = buffer(invocation, runtime, 3);
  const int query_width =
      state.problem.num_query_heads * state.problem.head_dim;
  const int kv_width = state.problem.num_kv_heads * state.problem.head_dim;
  kernels::split_qkv(query.data, key.data, value.data, packed.data,
                     runtime.num_tokens, query_width, kv_width, kv_width,
                     state.problem.activation_dtype, stream);
}

void launch_qk_norm(void *raw_state, const PreparedKernelInvocation &invocation,
                    const RuntimeBindings &runtime, Stream stream) {
  const auto &state = *static_cast<NativeState *>(raw_state);
  const DeviceBufferView query = buffer(invocation, runtime, 0);
  const DeviceBufferView key = buffer(invocation, runtime, 1);
  const DeviceBufferView query_weight = buffer(invocation, runtime, 2);
  const DeviceBufferView key_weight = buffer(invocation, runtime, 3);
  kernels::qk_norm(query.data, query_weight.data, runtime.num_tokens,
                   state.problem.num_query_heads, state.problem.head_dim,
                   state.problem.rms_norm_eps, state.problem.activation_dtype,
                   stream);
  kernels::qk_norm(key.data, key_weight.data, runtime.num_tokens,
                   state.problem.num_kv_heads, state.problem.head_dim,
                   state.problem.rms_norm_eps, state.problem.activation_dtype,
                   stream);
}

void launch_rope(void *raw_state, const PreparedKernelInvocation &invocation,
                 const RuntimeBindings &runtime, Stream stream) {
  const auto &state = *static_cast<NativeState *>(raw_state);
  const DeviceBufferView query = buffer(invocation, runtime, 0);
  const DeviceBufferView key = buffer(invocation, runtime, 1);
  const DeviceBufferView positions = buffer(invocation, runtime, 2);
  RopeConfig rope;
  rope.theta = state.problem.rope_theta;
  rope.factor = state.problem.rope_factor;
  rope.scaling_type =
      static_cast<RopeScalingType>(state.problem.rope_scaling_type);
  rope.original_max_position_embeddings =
      state.problem.rope_original_max_positions;
  kernels::rope(query.data, key.data,
                static_cast<const int32_t *>(positions.data),
                runtime.num_tokens, state.problem.num_query_heads,
                state.problem.num_kv_heads, state.problem.head_dim, rope,
                state.problem.activation_dtype, stream);
}

std::byte *layer_cache(DeviceBufferView pool, const KernelProblem &problem,
                       bool value) {
  if (problem.layer < 0 || problem.layer >= problem.num_layers) {
    throw std::logic_error("KV kernel has an invalid layer");
  }
  const size_t base =
      value ? problem.v_cache_base_offset : problem.k_cache_base_offset;
  const size_t layer =
      static_cast<size_t>(problem.layer) * problem.kv_layer_stride_bytes;
  if (base > pool.size_bytes || layer > pool.size_bytes - base ||
      problem.kv_layer_stride_bytes > pool.size_bytes - base - layer) {
    throw std::out_of_range("KV layer lies outside the cache pool");
  }
  return static_cast<std::byte *>(pool.data) + base + layer;
}

void launch_kv_append(void *raw_state,
                      const PreparedKernelInvocation &invocation,
                      const RuntimeBindings &runtime, Stream stream) {
  const auto &state = *static_cast<NativeState *>(raw_state);
  if (state.problem.kv_backend != KVBackend::kContiguousDebug) {
    throw std::logic_error("native KV append requires contiguous KV");
  }
  const DeviceBufferView key = buffer(invocation, runtime, 0);
  const DeviceBufferView value = buffer(invocation, runtime, 1);
  const DeviceBufferView pool = buffer(invocation, runtime, 2);
  const DeviceBufferView sequence_indices = buffer(invocation, runtime, 4);
  const DeviceBufferView positions = buffer(invocation, runtime, 5);
  kernels::kv_append_contiguous(
      layer_cache(pool, state.problem, false),
      layer_cache(pool, state.problem, true), key.data, value.data,
      static_cast<const int32_t *>(sequence_indices.data),
      static_cast<const int32_t *>(positions.data), runtime.num_tokens,
      state.problem.max_requests, state.problem.max_seq_len,
      state.problem.num_kv_heads, state.problem.head_dim,
      state.problem.kv_dtype, stream);
}

kernels::AttnShape attention_shape(const KernelProblem &problem) {
  return kernels::AttnShape{
      problem.num_query_heads,
      problem.num_kv_heads,
      problem.head_dim,
      problem.attention_scale,
  };
}

void launch_prefill_attention(void *raw_state,
                              const PreparedKernelInvocation &invocation,
                              const RuntimeBindings &runtime, Stream stream) {
  const auto &state = *static_cast<NativeState *>(raw_state);
  if (runtime.num_tokens % runtime.batch_size != 0) {
    throw std::invalid_argument(
        "naive prefill attention requires equal sequence lengths");
  }
  const DeviceBufferView query = buffer(invocation, runtime, 0);
  const DeviceBufferView key = buffer(invocation, runtime, 1);
  const DeviceBufferView value = buffer(invocation, runtime, 2);
  const DeviceBufferView output = buffer(invocation, runtime, 3);
  kernels::attn_prefill_naive(
      output.data, query.data, key.data, value.data, runtime.batch_size,
      runtime.num_tokens / runtime.batch_size, attention_shape(state.problem),
      state.problem.activation_dtype, stream);
}

void launch_decode_attention(void *raw_state,
                             const PreparedKernelInvocation &invocation,
                             const RuntimeBindings &runtime, Stream stream) {
  const auto &state = *static_cast<NativeState *>(raw_state);
  if (state.problem.kv_backend != KVBackend::kContiguousDebug) {
    throw std::logic_error("native decode attention requires contiguous KV");
  }
  const DeviceBufferView query = buffer(invocation, runtime, 0);
  const DeviceBufferView pool = buffer(invocation, runtime, 1);
  const DeviceBufferView sequence_indices = buffer(invocation, runtime, 3);
  const DeviceBufferView sequence_lengths = buffer(invocation, runtime, 4);
  const DeviceBufferView output = buffer(invocation, runtime, 5);
  kernels::attn_decode_contiguous(
      output.data, query.data, layer_cache(pool, state.problem, false),
      layer_cache(pool, state.problem, true),
      static_cast<const int32_t *>(sequence_indices.data),
      static_cast<const int32_t *>(sequence_lengths.data), runtime.batch_size,
      state.problem.max_requests, state.problem.max_seq_len,
      attention_shape(state.problem), state.problem.activation_dtype, stream);
}

void launch_residual_add(void *raw_state,
                         const PreparedKernelInvocation &invocation,
                         const RuntimeBindings &runtime, Stream stream) {
  const auto &state = *static_cast<NativeState *>(raw_state);
  const DeviceBufferView destination = buffer(invocation, runtime, 0);
  const DeviceBufferView source = buffer(invocation, runtime, 1);
  kernels::residual_add(
      destination.data, source.data,
      static_cast<int64_t>(runtime.num_tokens) * state.problem.hidden_size,
      state.problem.activation_dtype, stream);
}

void launch_activation(void *raw_state,
                       const PreparedKernelInvocation &invocation,
                       const RuntimeBindings &runtime, Stream stream) {
  const auto &state = *static_cast<NativeState *>(raw_state);
  const DeviceBufferView gate_up = buffer(invocation, runtime, 0);
  const DeviceBufferView output = buffer(invocation, runtime, 1);
  kernels::silu_mul(output.data, gate_up.data, runtime.num_tokens,
                    state.problem.intermediate_size,
                    state.problem.activation_dtype, stream);
}

void launch_last_token_gather(void *raw_state,
                              const PreparedKernelInvocation &invocation,
                              const RuntimeBindings &runtime, Stream stream) {
  const auto &state = *static_cast<NativeState *>(raw_state);
  const DeviceBufferView input = buffer(invocation, runtime, 0);
  const DeviceBufferView sequence_lengths = buffer(invocation, runtime, 1);
  const DeviceBufferView output = buffer(invocation, runtime, 2);
  kernels::gather_last_rows(output.data, input.data,
                            static_cast<const int32_t *>(sequence_lengths.data),
                            runtime.batch_size, runtime.num_tokens,
                            state.problem.hidden_size,
                            state.problem.activation_dtype, stream);
}

void launch_selected_token_gather(void *raw_state,
                                  const PreparedKernelInvocation &invocation,
                                  const RuntimeBindings &runtime,
                                  Stream stream) {
  const auto &state = *static_cast<NativeState *>(raw_state);
  const DeviceBufferView input = buffer(invocation, runtime, 0);
  const DeviceBufferView row_indices = buffer(invocation, runtime, 1);
  const DeviceBufferView output = buffer(invocation, runtime, 2);
  kernels::gather_rows(
      output.data, input.data, static_cast<const int32_t *>(row_indices.data),
      runtime.selected_token_count, runtime.num_tokens,
      state.problem.hidden_size, state.problem.activation_dtype, stream);
}

void launch_cublas(void *raw_state, const PreparedKernelInvocation &invocation,
                   const RuntimeBindings &runtime, Stream stream) {
  auto &state = *static_cast<CublasState *>(raw_state);
  const DeviceBufferView activation =
      buffer(invocation, runtime, state.activation_index);
  const DeviceBufferView weight = buffer(invocation, runtime, 1);
  const DeviceBufferView output =
      buffer(invocation, runtime, state.output_index);
  const DeviceBufferView workspace =
      buffer(invocation, runtime, state.workspace_index);
  state.matmul.run(activation.data, weight.data, output.data, workspace.data,
                   workspace.size_bytes, stream);
}

PreparedLaunch prepare_cublas(CublasLtBackend &backend,
                              const PreparedKernelInvocation &invocation) {
  const KernelProblem &problem = invocation.problem;
  if (!problem.gemm || problem.m <= 0 || problem.n <= 0 || problem.k <= 0) {
    throw std::invalid_argument("cuBLASLt invocation has no GEMM problem");
  }
  const size_t output_index = problem.has_bias ? 3 : 2;
  const size_t workspace_index = problem.has_bias ? 4 : 3;
  validate_buffer_prefix(invocation, workspace_index + 1);
  const DeviceBufferView workspace =
      argument(invocation, workspace_index).plan_buffer;
  const void *bias = nullptr;
  if (problem.has_bias) {
    bias = argument(invocation, 2).plan_buffer.data;
    if (bias == nullptr) {
      throw std::invalid_argument("cuBLASLt bias has no load-time binding");
    }
  }
  GemmProblem gemm;
  gemm.m = problem.m;
  gemm.n = problem.n;
  gemm.k = problem.k;
  gemm.activation_dtype = problem.activation_dtype;
  gemm.weight_dtype = problem.weight_dtype;
  gemm.output_dtype = problem.output_dtype;
  gemm.epilogue = problem.has_bias ? GemmEpilogue::kBias : GemmEpilogue::kNone;
  auto state = std::make_shared<CublasState>(
      backend.prepare(gemm, workspace.size_bytes, bias), 0, output_index,
      workspace_index);
  return PreparedLaunch{std::move(state), launch_cublas};
}

void register_native(KernelRegistry &registry, KernelOp op, size_t buffer_count,
                     PreparedLaunchFn function) {
  registry.register_kernel(
      KernelId{KernelProvider::kOcatNative, op, 0},
      [buffer_count, function](const PreparedKernelInvocation &invocation) {
        validate_buffer_prefix(invocation, buffer_count);
        return native_launch(invocation, function);
      });
}

#endif

}  // namespace

struct CudaKernelExecutor::Impl {
  KernelRegistry registry;
  std::unique_ptr<CublasLtBackend> cublas;
};

CudaKernelExecutor::CudaKernelExecutor() : impl_(std::make_unique<Impl>()) {
#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
  impl_->cublas = std::make_unique<CublasLtBackend>();
  register_native(impl_->registry, KernelOp::kEmbedding, 3, launch_embedding);
  register_native(impl_->registry, KernelOp::kNorm, 3, launch_norm);
  register_native(impl_->registry, KernelOp::kQkvSplit, 4, launch_qkv_split);
  register_native(impl_->registry, KernelOp::kQkNorm, 4, launch_qk_norm);
  register_native(impl_->registry, KernelOp::kRope, 3, launch_rope);
  register_native(impl_->registry, KernelOp::kKvAppend, 6, launch_kv_append);
  register_native(impl_->registry, KernelOp::kPrefillAttention, 4,
                  launch_prefill_attention);
  register_native(impl_->registry, KernelOp::kDecodeAttention, 6,
                  launch_decode_attention);
  register_native(impl_->registry, KernelOp::kResidualAdd, 2,
                  launch_residual_add);
  register_native(impl_->registry, KernelOp::kActivationMul, 2,
                  launch_activation);
  register_native(impl_->registry, KernelOp::kFinalNorm, 3, launch_norm);
  register_native(impl_->registry, KernelOp::kLastTokenGather, 3,
                  launch_last_token_gather);
  register_native(impl_->registry, KernelOp::kSelectedTokenGather, 3,
                  launch_selected_token_gather);
  for (const KernelOp op : {KernelOp::kQkvProjection, KernelOp::kOProjection,
                            KernelOp::kGateUpProjection,
                            KernelOp::kDownProjection, KernelOp::kLmHead}) {
    impl_->registry.register_kernel(
        KernelId{KernelProvider::kCublasLt, op, 0},
        [this](const PreparedKernelInvocation &invocation) {
          return prepare_cublas(*impl_->cublas, invocation);
        });
  }
#endif
}

CudaKernelExecutor::~CudaKernelExecutor() = default;

PreparedLaunch CudaKernelExecutor::prepare(
    const PreparedKernelInvocation &invocation) {
#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
  return impl_->registry.prepare(invocation);
#else
  (void)invocation;
  throw std::runtime_error(
      "CudaKernelExecutor requires a CUDA-enabled ocat build");
#endif
}

}  // namespace ocat
