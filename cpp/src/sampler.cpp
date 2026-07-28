#include "ocat/sampler.h"

#include <stdexcept>

#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
#include "sampling/sampling.h"
#endif

namespace ocat {

struct Sampler::Impl {};

Sampler::Sampler() : impl_(std::make_unique<Impl>()) {}
Sampler::~Sampler() = default;

void Sampler::sample(const SamplerInputs &inputs, TokenId *device_out,
                     Stream stream) {
  if (inputs.device_logits == nullptr || device_out == nullptr) {
    throw std::invalid_argument("Sampler received a null device pointer");
  }
  if (inputs.batch <= 0 || inputs.vocab <= 0) {
    throw std::invalid_argument("Sampler dimensions must be positive");
  }
#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
  kernels::greedy_sample(device_out, inputs.device_logits, inputs.batch,
                         inputs.vocab, stream);
#else
  (void)stream;
  throw std::runtime_error("Sampler requires a CUDA-enabled ocat build");
#endif
}

}  // namespace ocat
