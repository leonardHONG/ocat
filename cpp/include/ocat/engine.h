#pragma once

#include <memory>
#include <string>
#include <vector>

#include "ocat/request.h"
#include "ocat/types.h"

namespace ocat {

struct EngineConfig {
  std::string model_path;  // ocat artifact directory
  int device = 0;
  DType activation_dtype = DType::kBF16;
  int max_batch_size = 8;
  int max_seq_len = 4096;
  int64_t kv_pool_bytes = 0;  // 0 = auto from free VRAM
};

// Tokens produced by one engine step. EOS/finish flags may lag one step
// behind GPU state (zero-sync decode loop).
struct StepResult {
  struct Emission {
    RequestId id;
    TokenId token;
    bool finished;
  };
  std::vector<Emission> emissions;
};

// The public API is submit()/step() from day one; single-request generation
// is just the batch=1 special case, so continuous batching (M2) lands without
// breaking this interface. Tokenization happens outside (Python layer): the
// engine speaks token ids only.
class Engine {
 public:
  explicit Engine(const EngineConfig& config);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  RequestId submit(std::vector<TokenId> input_ids, SamplingParams params);
  StepResult step();
  void cancel(RequestId id);
  bool has_active_requests() const;

  // Convenience for M1 CLI/tests: submit + step until finished.
  std::vector<TokenId> generate(std::vector<TokenId> input_ids,
                                SamplingParams params);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ocat
