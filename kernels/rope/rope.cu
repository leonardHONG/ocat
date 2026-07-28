#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

#include "ocat/kernels/cuda_dtype.cuh"
#include "rope.h"

namespace ocat::kernels {
namespace {

constexpr int kThreads = 256;

template <typename T>
__global__ void rope_kernel(T *values, const int32_t *positions, int64_t pairs,
                            int num_heads, int head_dim, float theta,
                            float position_scale) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= pairs) return;
  const int half = head_dim / 2;
  const int pair = static_cast<int>(index % half);
  const int64_t row = index / half;
  const int token = static_cast<int>(row / num_heads);
  const int64_t base = row * head_dim;
  const float exponent =
      -2.0f * static_cast<float>(pair) / static_cast<float>(head_dim);
  const float angle = static_cast<float>(positions[token]) * position_scale *
                      powf(theta, exponent);
  float sine;
  float cosine;
  sincosf(angle, &sine, &cosine);
  const float first = detail::load_as_float(values + base + pair);
  const float second = detail::load_as_float(values + base + half + pair);
  detail::store_from_float(values + base + pair,
                           first * cosine - second * sine);
  detail::store_from_float(values + base + half + pair,
                           second * cosine + first * sine);
}

template <typename T>
void launch_rope(void *values, const int32_t *positions, int tokens,
                 int num_heads, int head_dim, float theta, float position_scale,
                 Stream stream) {
  const int64_t pairs =
      static_cast<int64_t>(tokens) * num_heads * (head_dim / 2);
  const int blocks = static_cast<int>((pairs + kThreads - 1) / kThreads);
  rope_kernel<<<blocks, kThreads, 0, detail::cuda_stream(stream)>>>(
      static_cast<T *>(values), positions, pairs, num_heads, head_dim, theta,
      position_scale);
}

template <typename T>
void launch_qk_rope(void *q, void *k, const int32_t *positions, int tokens,
                    int num_q_heads, int num_kv_heads, int head_dim,
                    float theta, float position_scale, Stream stream) {
  launch_rope<T>(q, positions, tokens, num_q_heads, head_dim, theta,
                 position_scale, stream);
  launch_rope<T>(k, positions, tokens, num_kv_heads, head_dim, theta,
                 position_scale, stream);
}

}  // namespace

void rope(void *q, void *k, const int32_t *positions, int tokens,
          int num_q_heads, int num_kv_heads, int head_dim,
          const RopeConfig &rope_config, DType dtype, Stream stream) {
  if (q == nullptr || k == nullptr || positions == nullptr) {
    throw std::invalid_argument("rope received a null pointer");
  }
  if (tokens <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 ||
      head_dim % 2 != 0) {
    throw std::invalid_argument(
        "rope dimensions must be positive with an even head_dim");
  }
  if (!(rope_config.theta > 0.0f) || !(rope_config.factor > 0.0f)) {
    throw std::invalid_argument("rope theta and factor must be positive");
  }

  float position_scale = 1.0f;
  if (rope_config.scaling_type == RopeScalingType::kLinear) {
    position_scale = 1.0f / rope_config.factor;
  } else if (rope_config.scaling_type != RopeScalingType::kNone) {
    throw std::invalid_argument(
        "rope scaling type is not supported by the native kernel");
  }

  switch (dtype) {
    case DType::kF32:
      launch_qk_rope<float>(q, k, positions, tokens, num_q_heads, num_kv_heads,
                            head_dim, rope_config.theta, position_scale,
                            stream);
      break;
    case DType::kF16:
      launch_qk_rope<half>(q, k, positions, tokens, num_q_heads, num_kv_heads,
                           head_dim, rope_config.theta, position_scale, stream);
      break;
    case DType::kBF16:
      launch_qk_rope<__nv_bfloat16>(q, k, positions, tokens, num_q_heads,
                                    num_kv_heads, head_dim, rope_config.theta,
                                    position_scale, stream);
      break;
    default:
      throw std::invalid_argument("rope dtype is not supported");
  }
  detail::check_launch("rope kernel launch");
}

}  // namespace ocat::kernels
