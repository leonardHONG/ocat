#pragma once

#include <memory>

#include "ocat/request.h"
#include "ocat/types.h"

namespace ocat {

// GPU-side sampling. The sampled token stays on device and feeds the next
// step's embedding gather (zero-sync decode loop, M3); the host consumes
// tokens asynchronously via a pinned ring buffer, and EOS detection may lag
// one step.
//
// Staged: greedy argmax lands in M1; temperature/top-k and top-p follow in
// later milestones; grammar bitmap masks come after M6. Kept outside the
// CUDA graph until per-request params live in fixed-address device buffers.
struct SamplerInputs {
  const float* device_logits = nullptr;  // [batch, vocab], fp32
  int batch = 0;
  int vocab = 0;
  // Per-request params in the Metadata arena (fixed address, graph-safe).
  const SamplingParams* device_params = nullptr;
};

class Sampler {
 public:
  Sampler();
  ~Sampler();
  Sampler(const Sampler&) = delete;
  Sampler& operator=(const Sampler&) = delete;

  // Writes sampled tokens to `device_out` [batch]; never syncs.
  void sample(const SamplerInputs& inputs, TokenId* device_out, Stream stream);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ocat
