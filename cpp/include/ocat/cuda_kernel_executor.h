#pragma once

#include <memory>

#include "ocat/execution_plan.h"

namespace ocat {

class CudaKernelExecutor final : public KernelExecutor {
 public:
  CudaKernelExecutor();
  ~CudaKernelExecutor() override;
  CudaKernelExecutor(const CudaKernelExecutor &) = delete;
  CudaKernelExecutor &operator=(const CudaKernelExecutor &) = delete;

  PreparedLaunch prepare(const PreparedKernelInvocation &invocation) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ocat
