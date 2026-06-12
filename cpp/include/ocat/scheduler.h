#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "ocat/kv_cache.h"
#include "ocat/request.h"
#include "ocat/types.h"

namespace ocat {

// Policy unified, kernels separated: scheduling uses a single token budget
// across all requests, but the produced batch keeps decode entries and
// prefill chunks distinct because their execution paths differ.
//
// Priorities: decode first; prefill admitted as chunks within the remaining
// budget; long prompts are always chunked. Scheduler p95 CPU time must stay
// below 100-200us for common buckets.
//
// Overlap (M3): step N+1 construction runs while the GPU executes step N.
// Double buffering lives host-side — two pinned staging buffers alternate,
// and each step is flushed via async copy into the single fixed-address
// device tables before launch. Device addresses never change: full-graph
// replay captures them, so flipping device buffers would break replay.
struct ScheduledBatch {
  // Slot assignment is owned by the scheduler; the runner and metadata
  // writers only read it. A slot is a row index into the fixed metadata
  // buffers, bounded by EngineLimits::max_requests, and stays stable for a
  // request's lifetime.
  struct DecodeEntry {
    RequestId id;
    int slot;
    int seq_len;  // KV length before this step's token
  };
  std::vector<DecodeEntry> decode;

  struct PrefillChunk {
    RequestId id;
    int slot;
    int start;  // prompt position
    int len;
  };
  std::vector<PrefillChunk> prefill_chunks;

  int graph_bucket = -1;  // selected decode CUDA-graph bucket; -1 = eager
  int total_tokens = 0;
};

struct SchedulerConfig {
  // Operating budget per step. Capacity comes from EngineLimits; this value
  // is clamped to EngineLimits::max_tokens_per_step, which is what actually
  // sizes the buffers.
  int token_budget = 8192;
};

struct StepResult;  // engine.h

class Scheduler {
 public:
  Scheduler(const SchedulerConfig& config, const EngineLimits& limits,
            KVCacheManager& kv_cache);
  ~Scheduler();
  Scheduler(const Scheduler&) = delete;
  Scheduler& operator=(const Scheduler&) = delete;

  void add_request(RequestState* request);
  void cancel_request(RequestId id);

  // Build the next batch: admission, slot assignment, KV block allocation,
  // chunk selection, graph bucket choice. EOS detection from step N may lag
  // one step (zero-sync decode loop).
  ScheduledBatch schedule();

  void on_step_complete(const StepResult& result);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ocat
