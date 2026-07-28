#pragma once

#include "ocat/types.h"

namespace ocat::kernels {

void greedy_sample(TokenId *device_out, const float *device_logits, int batch,
                   int vocab, Stream stream);

}  // namespace ocat::kernels
