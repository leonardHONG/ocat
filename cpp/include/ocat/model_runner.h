#pragma once

#include <cstddef>
#include <cstdint>

#include "ocat/execution_plan.h"
#include "ocat/types.h"

namespace ocat {

using ResolveBufferFn = DeviceBufferView (*)(void *context, BufferSlot slot);

struct RuntimeBindings {
  void *context = nullptr;
  ResolveBufferFn resolve_buffer = nullptr;
  int batch_size = 0;
  int num_tokens = 0;
  int selected_token_count = 0;

  DeviceBufferView resolve_buffer_argument(
      const PreparedKernelArgument &argument) const;
  ScalarValue resolve_scalar_argument(
      const PreparedKernelArgument &argument) const;
};

class ModelRunner {
 public:
  explicit ModelRunner(Stream stream);
  ModelRunner(const ModelRunner &) = delete;
  ModelRunner &operator=(const ModelRunner &) = delete;

  void execute(const PreparedExecutionPlan &plan,
               const RuntimeBindings &runtime) const;

 private:
  Stream stream_ = nullptr;
};

}  // namespace ocat
