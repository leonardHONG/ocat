#include "ocat/sampler.h"

#include <stdexcept>

namespace ocat {

struct Sampler::Impl {};  // TODO(M1 greedy)

Sampler::Sampler() = default;
Sampler::~Sampler() = default;

void Sampler::sample(const SamplerInputs& /*inputs*/, TokenId* /*device_out*/,
                     Stream /*stream*/) {
  throw std::runtime_error("ocat::Sampler::sample: not implemented (M1)");
}

}  // namespace ocat
