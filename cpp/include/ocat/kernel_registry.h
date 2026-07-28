#pragma once

#include <functional>
#include <unordered_map>

#include "ocat/execution_plan.h"

namespace ocat {

using KernelPrepareFunction =
    std::function<PreparedLaunch(const PreparedKernelInvocation &)>;

class KernelRegistry {
 public:
  void register_kernel(KernelId id, KernelPrepareFunction prepare);
  bool contains(KernelId id) const;
  PreparedLaunch prepare(const PreparedKernelInvocation &invocation) const;

 private:
  struct KernelIdHash {
    size_t operator()(KernelId id) const noexcept;
  };

  std::unordered_map<KernelId, KernelPrepareFunction, KernelIdHash> entries_;
};

}  // namespace ocat
