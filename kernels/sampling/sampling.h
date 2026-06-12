#pragma once

#include "ocat/types.h"

namespace ocat::kernels {

// Staged sampling kernels (see ocat/sampler.h). All write device-side token
// ids and never sync; logits never leave the GPU.

// M1: greedy argmax over [batch, vocab] fp32 logits.
void greedy_sample(TokenId* device_out, const float* device_logits, int batch,
                   int vocab, Stream stream);

// Reserved for later milestones: temperature + top-k, then top-p, then
// grammar bitmap masks after M6.

}  // namespace ocat::kernels
