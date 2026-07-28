#include "ocat/kernel_registry.h"

#include <stdexcept>
#include <utility>

namespace ocat {

size_t KernelRegistry::KernelIdHash::operator()(KernelId id) const noexcept {
  const size_t provider = static_cast<size_t>(id.provider);
  const size_t op = static_cast<size_t>(id.op);
  return (provider << 24U) ^ (op << 16U) ^ id.variant;
}

void KernelRegistry::register_kernel(KernelId id,
                                     KernelPrepareFunction prepare) {
  if (!prepare) {
    throw std::invalid_argument("kernel prepare function is empty");
  }
  if (!entries_.emplace(id, std::move(prepare)).second) {
    throw std::invalid_argument("kernel id is already registered");
  }
}

bool KernelRegistry::contains(KernelId id) const {
  return entries_.contains(id);
}

PreparedLaunch KernelRegistry::prepare(
    const PreparedKernelInvocation &invocation) const {
  const auto entry = entries_.find(invocation.kernel_id);
  if (entry == entries_.end()) {
    throw std::invalid_argument("kernel id is not registered");
  }
  PreparedLaunch launch = entry->second(invocation);
  if (launch.function == nullptr) {
    throw std::logic_error("kernel prepare function returned no launch thunk");
  }
  return launch;
}

}  // namespace ocat
