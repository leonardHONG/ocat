#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

#include "ocat/kernels/cuda_dtype.cuh"
#include "silu_mul.h"

namespace ocat::kernels {
namespace {

constexpr int kThreads = 256;

template <typename T>
__global__ void silu_mul_kernel(T *output, const T *gate_up, int64_t elements,
                                int intermediate) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  const int64_t row = index / intermediate;
  const int column = static_cast<int>(index % intermediate);
  const int64_t input_row = row * (2LL * intermediate);
  const float gate = detail::load_as_float(gate_up + input_row + column);
  const float up =
      detail::load_as_float(gate_up + input_row + intermediate + column);
  const float activated = gate / (1.0f + expf(-gate));
  detail::store_from_float(output + index, activated * up);
}

template <typename T>
void launch_silu_mul(void *output, const void *gate_up, int rows,
                     int intermediate, Stream stream) {
  const int64_t elements = static_cast<int64_t>(rows) * intermediate;
  const int blocks = static_cast<int>((elements + kThreads - 1) / kThreads);
  silu_mul_kernel<<<blocks, kThreads, 0, detail::cuda_stream(stream)>>>(
      static_cast<T *>(output), static_cast<const T *>(gate_up), elements,
      intermediate);
}

}  // namespace

void silu_mul(void *out, const void *gate_up, int rows, int intermediate,
              DType dtype, Stream stream) {
  if (out == nullptr || gate_up == nullptr) {
    throw std::invalid_argument("silu_mul received a null pointer");
  }
  if (rows <= 0 || intermediate <= 0) {
    throw std::invalid_argument("silu_mul dimensions must be positive");
  }
  switch (dtype) {
    case DType::kF32:
      launch_silu_mul<float>(out, gate_up, rows, intermediate, stream);
      break;
    case DType::kF16:
      launch_silu_mul<half>(out, gate_up, rows, intermediate, stream);
      break;
    case DType::kBF16:
      launch_silu_mul<__nv_bfloat16>(out, gate_up, rows, intermediate, stream);
      break;
    default:
      throw std::invalid_argument("silu_mul dtype is not supported");
  }
  detail::check_launch("silu_mul kernel launch");
}

}  // namespace ocat::kernels
