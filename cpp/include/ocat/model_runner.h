#pragma once

#include <cstddef>
#include <cstdint>

#include "ocat/execution_plan.h"
#include "ocat/types.h"

namespace ocat {

using ResolveBufferFn = void* (*)(void* context, BufferSlot slot);

struct RuntimeBindings {
  void* context = nullptr;
  ResolveBufferFn resolve_buffer = nullptr;
  int batch_size = 0;
  int num_tokens = 0;

  void* resolve(const BufferBinding& binding) const;
};

class KernelExecutor {
 public:
  virtual ~KernelExecutor() = default;
  virtual void launch(const KernelInvocation& invocation,
                      const RuntimeBindings& runtime, Stream stream) = 0;
};

class ModelRunner {
 public:
  ModelRunner(KernelExecutor& kernel_executor, Stream stream);
  ModelRunner(const ModelRunner&) = delete;
  ModelRunner& operator=(const ModelRunner&) = delete;

  void execute(const ExecutionPlan& plan,
               const RuntimeBindings& runtime) const;

 private:
  KernelExecutor& kernel_executor_;
  Stream stream_ = nullptr;
};

}  // namespace ocat
