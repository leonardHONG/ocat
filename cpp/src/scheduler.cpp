#include "ocat/scheduler.h"

#include <stdexcept>

namespace ocat {

struct Scheduler::Impl {};

Scheduler::Scheduler(const SchedulerConfig& /*config*/,
                     const EngineLimits& /*limits*/,
                     KVCacheManager& /*kv_cache*/) {
  throw std::runtime_error("ocat::Scheduler is unavailable");
}

Scheduler::~Scheduler() = default;

void Scheduler::add_request(RequestState* /*request*/) {
  throw std::runtime_error("ocat::Scheduler::add_request is unavailable");
}

void Scheduler::cancel_request(RequestId /*id*/) {}

ScheduledBatch Scheduler::schedule() {
  throw std::runtime_error("ocat::Scheduler::schedule is unavailable");
}

void Scheduler::on_step_complete(const StepResult& /*result*/) {}

}  // namespace ocat
