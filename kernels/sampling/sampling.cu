#include <cuda_runtime.h>
#include <math_constants.h>

#include <cmath>
#include <stdexcept>

#include "ocat/kernels/cuda_dtype.cuh"
#include "sampling.h"

namespace ocat::kernels {
namespace {

constexpr int kThreads = 256;

struct Candidate {
  float value;
  int token;
};

__device__ Candidate better(Candidate lhs, Candidate rhs) {
  if (rhs.value > lhs.value ||
      (rhs.value == lhs.value && rhs.token < lhs.token)) {
    return rhs;
  }
  return lhs;
}

__global__ void greedy_sample_kernel(TokenId *output, const float *logits,
                                     int vocab) {
  const int batch = static_cast<int>(blockIdx.x);
  Candidate best{-CUDART_INF_F, 0};
  const int64_t row = static_cast<int64_t>(batch) * vocab;
  for (int token = threadIdx.x; token < vocab; token += blockDim.x) {
    float value = logits[row + token];
    if (isnan(value)) value = -CUDART_INF_F;
    best = better(best, Candidate{value, token});
  }

  __shared__ Candidate candidates[kThreads];
  candidates[threadIdx.x] = best;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride != 0; stride /= 2) {
    if (threadIdx.x < stride) {
      candidates[threadIdx.x] =
          better(candidates[threadIdx.x], candidates[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    output[batch] = candidates[0].token;
  }
}

}  // namespace

void greedy_sample(TokenId *device_out, const float *device_logits, int batch,
                   int vocab, Stream stream) {
  if (device_out == nullptr || device_logits == nullptr) {
    throw std::invalid_argument("greedy_sample received a null pointer");
  }
  if (batch <= 0 || vocab <= 0) {
    throw std::invalid_argument("greedy_sample dimensions must be positive");
  }
  greedy_sample_kernel<<<batch, kThreads, 0, detail::cuda_stream(stream)>>>(
      device_out, device_logits, vocab);
  detail::check_launch("greedy_sample kernel launch");
}

}  // namespace ocat::kernels
