#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <stdexcept>

#include "ocat/kernels/cuda_dtype.cuh"
#include "rmsnorm.h"

namespace ocat::kernels {
namespace {

constexpr int kThreads = 256;

template <typename T, bool AddResidual>
__global__ void rmsnorm_kernel(T *output, T *residual, const T *input,
                               const T *weight, int hidden, float eps) {
  const int row = static_cast<int>(blockIdx.x);
  const int64_t row_offset = static_cast<int64_t>(row) * hidden;
  float sum = 0.0f;
  for (int column = threadIdx.x; column < hidden; column += blockDim.x) {
    float value = detail::load_as_float(input + row_offset + column);
    if constexpr (AddResidual) {
      value += detail::load_as_float(residual + row_offset + column);
      detail::store_from_float(residual + row_offset + column, value);
    }
    sum = fmaf(value, value, sum);
  }

  __shared__ float reduction[kThreads];
  reduction[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride != 0; stride /= 2) {
    if (threadIdx.x < stride) {
      reduction[threadIdx.x] += reduction[threadIdx.x + stride];
    }
    __syncthreads();
  }

  const float inverse_rms = rsqrtf(reduction[0] / hidden + eps);
  for (int column = threadIdx.x; column < hidden; column += blockDim.x) {
    const T *normalized_input = AddResidual ? residual + row_offset + column
                                            : input + row_offset + column;
    const float value = detail::load_as_float(normalized_input);
    const float scale = detail::load_as_float(weight + column);
    detail::store_from_float(output + row_offset + column,
                             value * inverse_rms * scale);
  }
}

template <typename T>
void launch_rmsnorm(void *output, const void *input, const void *weight,
                    int rows, int hidden, float eps, Stream stream) {
  rmsnorm_kernel<T, false><<<rows, kThreads, 0, detail::cuda_stream(stream)>>>(
      static_cast<T *>(output), nullptr, static_cast<const T *>(input),
      static_cast<const T *>(weight), hidden, eps);
}

template <typename T>
void launch_rmsnorm_residual(void *output, void *residual, const void *input,
                             const void *weight, int rows, int hidden,
                             float eps, Stream stream) {
  rmsnorm_kernel<T, true><<<rows, kThreads, 0, detail::cuda_stream(stream)>>>(
      static_cast<T *>(output), static_cast<T *>(residual),
      static_cast<const T *>(input), static_cast<const T *>(weight), hidden,
      eps);
}

template <typename Launch>
void dispatch_dtype(DType dtype, Launch &&launch) {
  switch (dtype) {
    case DType::kF32:
      launch.template operator()<float>();
      break;
    case DType::kF16:
      launch.template operator()<half>();
      break;
    case DType::kBF16:
      launch.template operator()<__nv_bfloat16>();
      break;
    default:
      throw std::invalid_argument("RMSNorm dtype is not supported");
  }
}

void validate_arguments(const void *output, const void *input,
                        const void *weight, int rows, int hidden, float eps) {
  if (output == nullptr || input == nullptr || weight == nullptr) {
    throw std::invalid_argument("RMSNorm received a null pointer");
  }
  if (rows <= 0 || hidden <= 0) {
    throw std::invalid_argument("RMSNorm dimensions must be positive");
  }
  if (!(eps > 0.0f)) {
    throw std::invalid_argument("RMSNorm epsilon must be positive");
  }
}

}  // namespace

void rmsnorm(void *y, const void *x, const void *w, int rows, int hidden,
             float eps, DType dtype, Stream stream) {
  validate_arguments(y, x, w, rows, hidden, eps);
  dispatch_dtype(dtype, [&]<typename T>() {
    launch_rmsnorm<T>(y, x, w, rows, hidden, eps, stream);
  });
  detail::check_launch("RMSNorm kernel launch");
}

void rmsnorm_residual(void *y, void *residual, const void *x, const void *w,
                      int rows, int hidden, float eps, DType dtype,
                      Stream stream) {
  validate_arguments(y, x, w, rows, hidden, eps);
  if (residual == nullptr) {
    throw std::invalid_argument("RMSNorm residual pointer is null");
  }
  dispatch_dtype(dtype, [&]<typename T>() {
    launch_rmsnorm_residual<T>(y, residual, x, w, rows, hidden, eps, stream);
  });
  detail::check_launch("residual RMSNorm kernel launch");
}

void qk_norm(void *qk, const void *w, int tokens, int num_heads, int head_dim,
             float eps, DType dtype, Stream stream) {
  if (tokens <= 0 || num_heads <= 0) {
    throw std::invalid_argument("Q/K Norm dimensions must be positive");
  }
  const int64_t rows = static_cast<int64_t>(tokens) * num_heads;
  if (rows > static_cast<int64_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error("Q/K Norm row count exceeds int");
  }
  rmsnorm(qk, qk, w, static_cast<int>(rows), head_dim, eps, dtype, stream);
}

}  // namespace ocat::kernels
