#pragma once

#include <memory>

#include "ocat/request.h"
#include "ocat/types.h"

namespace ocat {

struct SamplerInputs {
  const float *device_logits = nullptr;
  int batch = 0;
  int vocab = 0;
  const SamplingParams *device_params = nullptr;
};

class Sampler {
 public:
  Sampler();
  ~Sampler();
  Sampler(const Sampler &) = delete;
  Sampler &operator=(const Sampler &) = delete;

  // Writes one token per logits row without synchronizing the stream.
  void sample(const SamplerInputs &inputs, TokenId *device_out, Stream stream);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ocat
