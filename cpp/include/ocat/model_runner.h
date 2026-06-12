#pragma once

#include <memory>

#include "ocat/kv_cache.h"
#include "ocat/memory_pool.h"
#include "ocat/model_spec.h"
#include "ocat/plan.h"
#include "ocat/scheduler.h"
#include "ocat/types.h"

namespace ocat {

// Executes the hand-written static layer sequence for one scheduled batch.
// Not a general graph executor: the layer loop is code, the ExecutionPlan
// supplies weights, kernel choices and buffer plan.
class ModelRunner {
 public:
  ModelRunner(const ModelSpec& spec, const ExecutionPlan& plan,
              MemoryPool& pool, KVCacheManager& kv_cache);
  ~ModelRunner();
  ModelRunner(const ModelRunner&) = delete;
  ModelRunner& operator=(const ModelRunner&) = delete;

  // Runs prefill chunks + decode tokens of the batch on `stream`.
  // Hot-path invariants: no cudaMalloc, no host sync, no per-step shape
  // inference; all dynamic metadata comes from fixed device buffers.
  void run_step(const ScheduledBatch& batch, Stream stream);

  // Device logits for the batch's sampled positions: [batch, vocab], fp32.
  const float* device_logits() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ocat
