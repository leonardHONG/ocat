#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "ocat/kv_cache.h"
#include "ocat/request.h"
#include "ocat/types.h"

namespace ocat {

struct ScheduledBatch {
  struct DecodeEntry {
    RequestId id;
    int slot;
    int seq_len;
  };
  std::vector<DecodeEntry> decode;

  struct PrefillChunk {
    RequestId id;
    int slot;
    int start;
    int len;
  };
  std::vector<PrefillChunk> prefill_chunks;

  int graph_bucket = -1;
  int total_tokens = 0;
};

struct SchedulerConfig {
  int token_budget = 8192;
};

struct StepResult;

class Scheduler {
 public:
  Scheduler(const SchedulerConfig &config, const EngineLimits &limits,
            KVCacheManager &kv_cache);
  ~Scheduler();
  Scheduler(const Scheduler &) = delete;
  Scheduler &operator=(const Scheduler &) = delete;

  void add_request(RequestState *request);
  void cancel_request(RequestId id);

  ScheduledBatch schedule();

  void on_step_complete(const StepResult &result);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ocat
