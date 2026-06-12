#include "ocat/model_runner.h"

#include <stdexcept>

namespace ocat {

struct ModelRunner::Impl {};  // TODO(M1)

ModelRunner::ModelRunner(const ModelSpec& /*spec*/,
                         const ExecutionPlan& /*plan*/, MemoryPool& /*pool*/,
                         KVCacheManager& /*kv_cache*/) {
  throw std::runtime_error("ocat::ModelRunner: not implemented (M1)");
}

ModelRunner::~ModelRunner() = default;

void ModelRunner::run_step(const ScheduledBatch& /*batch*/,
                           Stream /*stream*/) {
  throw std::runtime_error("ocat::ModelRunner::run_step: not implemented (M1)");
}

const float* ModelRunner::device_logits() const { return nullptr; }

}  // namespace ocat
