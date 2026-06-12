#include "ocat/scheduler.h"

#include <stdexcept>

namespace ocat {

struct Scheduler::Impl {};  // TODO(M1 single-request / M2 static / M4 continuous)

Scheduler::Scheduler(const SchedulerConfig& /*config*/,
                     const EngineLimits& /*limits*/,
                     KVCacheManager& /*kv_cache*/) {
  throw std::runtime_error("ocat::Scheduler: not implemented (M1)");
}

Scheduler::~Scheduler() = default;

void Scheduler::add_request(RequestState* /*request*/) {
  throw std::runtime_error("ocat::Scheduler::add_request: not implemented (M1)");
}

void Scheduler::cancel_request(RequestId /*id*/) {}

ScheduledBatch Scheduler::schedule() {
  throw std::runtime_error("ocat::Scheduler::schedule: not implemented (M1)");
}

void Scheduler::on_step_complete(const StepResult& /*result*/) {}

}  // namespace ocat
