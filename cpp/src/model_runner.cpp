#include "ocat/model_runner.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>

namespace ocat {

namespace {

DeviceBufferView subview(DeviceBufferView allocation,
                         const BufferRegion &region,
                         uint32_t required_alignment) {
  if (allocation.data == nullptr) {
    throw std::runtime_error("device buffer resolver returned null");
  }
  if (region.offset_bytes > allocation.size_bytes ||
      region.size_bytes > allocation.size_bytes - region.offset_bytes) {
    throw std::out_of_range(
        "kernel buffer argument exceeds the resolved device buffer");
  }
  auto *address =
      static_cast<std::byte *>(allocation.data) + region.offset_bytes;
  if (required_alignment == 0 ||
      (required_alignment & (required_alignment - 1)) != 0 ||
      reinterpret_cast<uintptr_t>(address) % required_alignment != 0) {
    throw std::invalid_argument(
        "runtime device address violates kernel alignment");
  }
  return DeviceBufferView{address, region.size_bytes};
}

ScalarValue scalar_from_integer(ScalarType type, int64_t value) {
  switch (type) {
    case ScalarType::kI32:
      return ScalarValue::i32(static_cast<int32_t>(value));
    case ScalarType::kI64:
      return ScalarValue::i64(value);
    case ScalarType::kF32:
      return ScalarValue::f32(static_cast<float>(value));
    case ScalarType::kF64:
      return ScalarValue::f64(static_cast<double>(value));
    case ScalarType::kBool:
      return ScalarValue::boolean(value != 0);
  }
  throw std::logic_error("unsupported runtime scalar type");
}

void validate_runtime(const PreparedExecutionPlan &plan,
                      const RuntimeBindings &runtime) {
  if (runtime.batch_size < plan.constraints.min_batch_size ||
      runtime.batch_size > plan.constraints.max_batch_size) {
    throw std::invalid_argument(
        "runtime batch size is outside the prepared plan");
  }
  if (runtime.num_tokens < plan.constraints.min_num_tokens ||
      runtime.num_tokens > plan.constraints.max_num_tokens) {
    throw std::invalid_argument(
        "runtime token count is outside the prepared plan");
  }
  if (runtime.num_tokens < runtime.batch_size) {
    throw std::invalid_argument("runtime token count must cover every request");
  }
  if (plan.constraints.one_token_per_request &&
      runtime.num_tokens != runtime.batch_size) {
    throw std::invalid_argument("decode plans require one token per request");
  }
  if (plan.logits_mode == LogitsMode::kSelected) {
    if (runtime.selected_token_count <= 0 ||
        runtime.selected_token_count > runtime.num_tokens ||
        runtime.selected_token_count >
            plan.tensor_regions.logits.dimensions[0]) {
      throw std::invalid_argument(
          "selected token count is outside the prepared logits region");
    }
  }
}

}  // namespace

DeviceBufferView RuntimeBindings::resolve_buffer_argument(
    const PreparedKernelArgument &argument) const {
  if (argument.descriptor.kind == KernelArgumentKind::kScalar ||
      argument.descriptor.kind == KernelArgumentKind::kOpaqueProviderState) {
    throw std::invalid_argument(
        "requested a buffer view for a non-buffer argument");
  }
  if (argument.descriptor.binding_time == ArgumentBindingTime::kLoad) {
    if (argument.plan_buffer.data == nullptr) {
      throw std::logic_error(
          "prepared load-time argument has no device buffer");
    }
    return argument.plan_buffer;
  }
  if (argument.descriptor.binding_time != ArgumentBindingTime::kRuntime) {
    throw std::invalid_argument(
        "requested a buffer view for a plan-time argument");
  }
  if (resolve_buffer == nullptr) {
    throw std::invalid_argument(
        "runtime bindings have no device buffer resolver");
  }
  return subview(resolve_buffer(context, argument.descriptor.buffer.slot),
                 argument.descriptor.buffer,
                 argument.descriptor.required_alignment);
}

ScalarValue RuntimeBindings::resolve_scalar_argument(
    const PreparedKernelArgument &argument) const {
  if (argument.descriptor.kind != KernelArgumentKind::kScalar) {
    throw std::invalid_argument(
        "requested a scalar value for a non-scalar argument");
  }
  if (argument.descriptor.binding_time == ArgumentBindingTime::kPlan) {
    return argument.descriptor.scalar;
  }
  if (argument.descriptor.binding_time != ArgumentBindingTime::kRuntime) {
    throw std::invalid_argument("load-time scalar arguments are not supported");
  }

  int64_t value = 0;
  switch (argument.descriptor.runtime_scalar) {
    case RuntimeScalar::kBatchSize:
      value = batch_size;
      break;
    case RuntimeScalar::kNumTokens:
      value = num_tokens;
      break;
    case RuntimeScalar::kSelectedTokenCount:
      value = selected_token_count;
      break;
  }
  return scalar_from_integer(argument.descriptor.scalar.type, value);
}

ModelRunner::ModelRunner(Stream stream) : stream_(stream) {}

void ModelRunner::execute(const PreparedExecutionPlan &plan,
                          const RuntimeBindings &runtime) const {
  if (plan.execution_domain == nullptr) {
    throw std::invalid_argument("prepared plan has no execution domain");
  }
  std::unique_lock lock(plan.execution_domain->mutex);
  if (!plan.execution_domain->stream_bound) {
    plan.execution_domain->stream = stream_;
    plan.execution_domain->stream_bound = true;
  } else if (plan.execution_domain->stream != stream_) {
    throw std::invalid_argument(
        "an executable model must run on one CUDA stream");
  }
  validate_runtime(plan, runtime);
  for (const auto &invocation : plan.invocations) {
    for (const auto &argument : invocation.arguments) {
      if (argument.descriptor.kind == KernelArgumentKind::kScalar) {
        runtime.resolve_scalar_argument(argument);
      } else if (argument.descriptor.kind !=
                 KernelArgumentKind::kOpaqueProviderState) {
        runtime.resolve_buffer_argument(argument);
      }
    }
  }
  for (const auto &invocation : plan.invocations) {
    if (invocation.prepared_launch.function == nullptr) {
      throw std::logic_error("prepared invocation has no launch thunk");
    }
    invocation.prepared_launch.function(invocation.prepared_launch.state.get(),
                                        invocation, runtime, stream_);
  }
}

}  // namespace ocat
