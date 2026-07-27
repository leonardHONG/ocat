#include "ocat/model_runner.h"

#include <stdexcept>

namespace ocat {

void* RuntimeBindings::resolve(const BufferBinding& binding) const {
  if (resolve_buffer == nullptr) {
    throw std::invalid_argument("RuntimeBindings has no buffer resolver");
  }
  auto* base = static_cast<std::byte*>(
      resolve_buffer(context, binding.slot));
  if (base == nullptr) {
    throw std::runtime_error("RuntimeBindings could not resolve a buffer");
  }
  return base + binding.offset_bytes;
}

ModelRunner::ModelRunner(KernelExecutor& kernel_executor, Stream stream)
    : kernel_executor_(kernel_executor), stream_(stream) {}

void ModelRunner::execute(const ExecutionPlan& plan,
                          const RuntimeBindings& runtime) const {
  for (const auto& invocation : plan.invocations) {
    kernel_executor_.launch(invocation, runtime, stream_);
  }
}

}  // namespace ocat
