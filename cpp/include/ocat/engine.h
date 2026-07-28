#pragma once

#include <memory>
#include <string>
#include <vector>

#include "ocat/request.h"
#include "ocat/types.h"

namespace ocat {

struct EngineConfig {
  std::string model_path;
  int device = 0;
  DType activation_dtype = DType::kBF16;
  int max_batch_size = 1;
  int max_seq_len = 4096;
  int64_t kv_pool_bytes = 0;
};

struct StepResult {
  struct Emission {
    RequestId id;
    TokenId token;
    bool finished;
  };
  std::vector<Emission> emissions;
};

class Engine {
 public:
  explicit Engine(const EngineConfig &config);
  ~Engine();
  Engine(const Engine &) = delete;
  Engine &operator=(const Engine &) = delete;

  RequestId submit(std::vector<TokenId> input_ids, SamplingParams params);
  StepResult step();
  void cancel(RequestId id);
  bool has_active_requests() const;

  std::vector<float> prefill_logits(std::vector<TokenId> input_ids);
  std::vector<std::vector<float>> teacher_forced_logits(
      std::vector<TokenId> prompt_ids, std::vector<TokenId> forced_ids);
  std::vector<TokenId> generate(std::vector<TokenId> input_ids,
                                SamplingParams params);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ocat
