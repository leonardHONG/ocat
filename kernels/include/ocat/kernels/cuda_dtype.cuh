#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>

#include "ocat/types.h"

namespace ocat::kernels::detail {

template <typename T>
__device__ inline float load_as_float(const T *value);

template <>
__device__ inline float load_as_float<float>(const float *value) {
  return *value;
}

template <>
__device__ inline float load_as_float<half>(const half *value) {
  return __half2float(*value);
}

template <>
__device__ inline float load_as_float<__nv_bfloat16>(
    const __nv_bfloat16 *value) {
  return __bfloat162float(*value);
}

template <typename T>
__device__ inline void store_from_float(T *destination, float value);

template <>
__device__ inline void store_from_float<float>(float *destination,
                                               float value) {
  *destination = value;
}

template <>
__device__ inline void store_from_float<half>(half *destination, float value) {
  *destination = __float2half_rn(value);
}

template <>
__device__ inline void store_from_float<__nv_bfloat16>(
    __nv_bfloat16 *destination, float value) {
  *destination = __float2bfloat16_rn(value);
}

inline cudaStream_t cuda_stream(Stream stream) {
  return reinterpret_cast<cudaStream_t>(stream);
}

inline void check_launch(const char *operation) {
  const cudaError_t status = cudaPeekAtLastError();
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) +
                             " failed: " + cudaGetErrorString(status));
  }
}

}  // namespace ocat::kernels::detail
