#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdint>
#include <limits>
#include <stdexcept>

#include "attention.h"
#include "ocat/kernels/cuda_dtype.cuh"

namespace ocat::kernels {
namespace {

constexpr int kThreads = 256;

template <typename T>
__global__ void prefill_attention_kernel(T *output, const T *query,
                                         const T *key, const T *value,
                                         int seq_len, int num_q_heads,
                                         int num_kv_heads, int head_dim,
                                         float scale) {
  const int query_head = static_cast<int>(blockIdx.x % num_q_heads);
  const uint32_t row = blockIdx.x / num_q_heads;
  const int query_position = static_cast<int>(row % seq_len);
  const int batch = static_cast<int>(row / seq_len);
  const int kv_head = query_head / (num_q_heads / num_kv_heads);
  const int64_t query_base =
      ((static_cast<int64_t>(batch) * seq_len + query_position) * num_q_heads +
       query_head) *
      head_dim;

  float accumulator = 0.0f;
  float running_max = -CUDART_INF_F;
  float running_sum = 0.0f;
  __shared__ float reduction[kThreads];
  __shared__ float alpha;
  __shared__ float beta;
  __shared__ float denominator;

  for (int key_position = 0; key_position <= query_position; ++key_position) {
    const int64_t key_base =
        ((static_cast<int64_t>(batch) * seq_len + key_position) * num_kv_heads +
         kv_head) *
        head_dim;
    float partial = 0.0f;
    for (int column = threadIdx.x; column < head_dim; column += blockDim.x) {
      partial = fmaf(detail::load_as_float(query + query_base + column),
                     detail::load_as_float(key + key_base + column), partial);
    }
    reduction[threadIdx.x] = partial;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride != 0; stride /= 2) {
      if (threadIdx.x < stride) {
        reduction[threadIdx.x] += reduction[threadIdx.x + stride];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      const float score = reduction[0] * scale;
      const float next_max = fmaxf(running_max, score);
      alpha = expf(running_max - next_max);
      beta = expf(score - next_max);
      running_sum = running_sum * alpha + beta;
      running_max = next_max;
      denominator = running_sum;
    }
    __syncthreads();
    if (threadIdx.x < head_dim) {
      accumulator =
          accumulator * alpha +
          detail::load_as_float(value + key_base + threadIdx.x) * beta;
    }
    __syncthreads();
  }
  if (threadIdx.x < head_dim) {
    detail::store_from_float(output + query_base + threadIdx.x,
                             accumulator / denominator);
  }
}

template <typename T>
__global__ void decode_attention_kernel(
    T *output, const T *query, const T *key_cache, const T *value_cache,
    const int32_t *sequence_indices, const int32_t *seq_lens, int max_requests,
    int max_seq_len, int num_q_heads, int num_kv_heads, int head_dim,
    float scale) {
  const int query_head = static_cast<int>(blockIdx.x % num_q_heads);
  const int batch = static_cast<int>(blockIdx.x / num_q_heads);
  const int64_t query_base =
      (static_cast<int64_t>(batch) * num_q_heads + query_head) * head_dim;
  const int sequence = sequence_indices[batch];
  if (sequence < 0 || sequence >= max_requests) {
    if (threadIdx.x < head_dim) {
      output[query_base + threadIdx.x] = T{};
    }
    return;
  }
  const int kv_head = query_head / (num_q_heads / num_kv_heads);
  int sequence_length = seq_lens[batch];
  if (sequence_length < 0) sequence_length = 0;
  if (sequence_length > max_seq_len) sequence_length = max_seq_len;
  float accumulator = 0.0f;
  float running_max = -CUDART_INF_F;
  float running_sum = 0.0f;
  __shared__ float reduction[kThreads];
  __shared__ float alpha;
  __shared__ float beta;
  __shared__ float denominator;

  for (int position = 0; position < sequence_length; ++position) {
    const int64_t cache_base =
        (((static_cast<int64_t>(sequence) * num_kv_heads + kv_head) *
              max_seq_len +
          position) *
         head_dim);
    float partial = 0.0f;
    for (int column = threadIdx.x; column < head_dim; column += blockDim.x) {
      partial =
          fmaf(detail::load_as_float(query + query_base + column),
               detail::load_as_float(key_cache + cache_base + column), partial);
    }
    reduction[threadIdx.x] = partial;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride != 0; stride /= 2) {
      if (threadIdx.x < stride) {
        reduction[threadIdx.x] += reduction[threadIdx.x + stride];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      const float score = reduction[0] * scale;
      const float next_max = fmaxf(running_max, score);
      alpha = expf(running_max - next_max);
      beta = expf(score - next_max);
      running_sum = running_sum * alpha + beta;
      running_max = next_max;
      denominator = running_sum;
    }
    __syncthreads();
    if (threadIdx.x < head_dim) {
      accumulator =
          accumulator * alpha +
          detail::load_as_float(value_cache + cache_base + threadIdx.x) * beta;
    }
    __syncthreads();
  }

  if (threadIdx.x < head_dim) {
    const float result =
        sequence_length == 0 ? 0.0f : accumulator / denominator;
    detail::store_from_float(output + query_base + threadIdx.x, result);
  }
}

template <typename T>
__global__ void kv_append_contiguous_kernel(
    T *key_cache, T *value_cache, const T *key, const T *value,
    const int32_t *sequence_indices, const int32_t *positions, int64_t elements,
    int max_requests, int max_seq_len, int num_kv_heads, int head_dim) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  const int column = static_cast<int>(index % head_dim);
  const int64_t head_row = index / head_dim;
  const int kv_head = static_cast<int>(head_row % num_kv_heads);
  const int token = static_cast<int>(head_row / num_kv_heads);
  const int sequence = sequence_indices[token];
  const int position = positions[token];
  if (sequence < 0 || sequence >= max_requests || position < 0 ||
      position >= max_seq_len) {
    return;
  }
  const int64_t cache_index =
      (((static_cast<int64_t>(sequence) * num_kv_heads + kv_head) *
            max_seq_len +
        position) *
           head_dim +
       column);
  key_cache[cache_index] = key[index];
  value_cache[cache_index] = value[index];
}

template <typename T>
void launch_prefill(void *output, const void *query, const void *key,
                    const void *value, int batch, int seq_len,
                    const AttnShape &shape, Stream stream) {
  const uint64_t block_count =
      static_cast<uint64_t>(shape.num_q_heads) * seq_len * batch;
  if (block_count > std::numeric_limits<uint32_t>::max()) {
    throw std::invalid_argument("prefill attention grid is too large");
  }
  prefill_attention_kernel<<<static_cast<uint32_t>(block_count), kThreads, 0,
                             detail::cuda_stream(stream)>>>(
      static_cast<T *>(output), static_cast<const T *>(query),
      static_cast<const T *>(key), static_cast<const T *>(value), seq_len,
      shape.num_q_heads, shape.num_kv_heads, shape.head_dim, shape.scale);
}

template <typename T>
void launch_decode(void *output, const void *query, const void *key_cache,
                   const void *value_cache, const int32_t *sequence_indices,
                   const int32_t *seq_lens, int batch, int max_requests,
                   int max_seq_len, const AttnShape &shape, Stream stream) {
  const uint64_t block_count = static_cast<uint64_t>(shape.num_q_heads) * batch;
  if (block_count > std::numeric_limits<uint32_t>::max()) {
    throw std::invalid_argument("decode attention grid is too large");
  }
  decode_attention_kernel<<<static_cast<uint32_t>(block_count), kThreads, 0,
                            detail::cuda_stream(stream)>>>(
      static_cast<T *>(output), static_cast<const T *>(query),
      static_cast<const T *>(key_cache), static_cast<const T *>(value_cache),
      sequence_indices, seq_lens, max_requests, max_seq_len, shape.num_q_heads,
      shape.num_kv_heads, shape.head_dim, shape.scale);
}

template <typename T>
void launch_kv_append(void *key_cache, void *value_cache, const void *key,
                      const void *value, const int32_t *sequence_indices,
                      const int32_t *positions, int tokens, int max_requests,
                      int max_seq_len, int num_kv_heads, int head_dim,
                      Stream stream) {
  const int64_t elements =
      static_cast<int64_t>(tokens) * num_kv_heads * head_dim;
  const int blocks = static_cast<int>((elements + kThreads - 1) / kThreads);
  kv_append_contiguous_kernel<<<blocks, kThreads, 0,
                                detail::cuda_stream(stream)>>>(
      static_cast<T *>(key_cache), static_cast<T *>(value_cache),
      static_cast<const T *>(key), static_cast<const T *>(value),
      sequence_indices, positions, elements, max_requests, max_seq_len,
      num_kv_heads, head_dim);
}

void validate_shape(const AttnShape &shape) {
  if (shape.num_q_heads <= 0 || shape.num_kv_heads <= 0 ||
      shape.head_dim <= 0 || shape.head_dim > kThreads ||
      shape.num_q_heads % shape.num_kv_heads != 0 || !(shape.scale > 0.0f)) {
    throw std::invalid_argument("attention shape is not supported");
  }
}

template <typename F32, typename F16, typename BF16>
void dispatch_dtype(DType dtype, F32 &&f32, F16 &&f16, BF16 &&bf16) {
  switch (dtype) {
    case DType::kF32:
      f32();
      break;
    case DType::kF16:
      f16();
      break;
    case DType::kBF16:
      bf16();
      break;
    default:
      throw std::invalid_argument("attention dtype is not supported");
  }
}

}  // namespace

void attn_prefill_naive(void *out, const void *q, const void *k, const void *v,
                        int batch, int seq_len, const AttnShape &shape,
                        DType dtype, Stream stream) {
  if (out == nullptr || q == nullptr || k == nullptr || v == nullptr) {
    throw std::invalid_argument("prefill attention received a null pointer");
  }
  if (batch <= 0 || seq_len <= 0) {
    throw std::invalid_argument(
        "prefill attention dimensions must be positive");
  }
  validate_shape(shape);
  dispatch_dtype(
      dtype,
      [&] {
        launch_prefill<float>(out, q, k, v, batch, seq_len, shape, stream);
      },
      [&] {
        launch_prefill<half>(out, q, k, v, batch, seq_len, shape, stream);
      },
      [&] {
        launch_prefill<__nv_bfloat16>(out, q, k, v, batch, seq_len, shape,
                                      stream);
      });
  detail::check_launch("prefill attention kernel launch");
}

void attn_decode_contiguous(void *out, const void *q, const void *k_cache,
                            const void *v_cache,
                            const int32_t *sequence_indices,
                            const int32_t *seq_lens, int batch,
                            int max_requests, int max_seq_len,
                            const AttnShape &shape, DType dtype,
                            Stream stream) {
  if (out == nullptr || q == nullptr || k_cache == nullptr ||
      v_cache == nullptr || sequence_indices == nullptr ||
      seq_lens == nullptr) {
    throw std::invalid_argument("decode attention received a null pointer");
  }
  if (batch <= 0 || max_requests <= 0 || max_seq_len <= 0) {
    throw std::invalid_argument("decode attention dimensions must be positive");
  }
  validate_shape(shape);
  dispatch_dtype(
      dtype,
      [&] {
        launch_decode<float>(out, q, k_cache, v_cache, sequence_indices,
                             seq_lens, batch, max_requests, max_seq_len, shape,
                             stream);
      },
      [&] {
        launch_decode<half>(out, q, k_cache, v_cache, sequence_indices,
                            seq_lens, batch, max_requests, max_seq_len, shape,
                            stream);
      },
      [&] {
        launch_decode<__nv_bfloat16>(out, q, k_cache, v_cache, sequence_indices,
                                     seq_lens, batch, max_requests, max_seq_len,
                                     shape, stream);
      });
  detail::check_launch("decode attention kernel launch");
}

void kv_append_contiguous(void *k_cache, void *v_cache, const void *k,
                          const void *v, const int32_t *sequence_indices,
                          const int32_t *positions, int tokens,
                          int max_requests, int max_seq_len, int num_kv_heads,
                          int head_dim, DType dtype, Stream stream) {
  if (k_cache == nullptr || v_cache == nullptr || k == nullptr ||
      v == nullptr || sequence_indices == nullptr || positions == nullptr) {
    throw std::invalid_argument("KV append received a null pointer");
  }
  if (tokens <= 0 || max_requests <= 0 || max_seq_len <= 0 ||
      num_kv_heads <= 0 || head_dim <= 0) {
    throw std::invalid_argument("KV append dimensions must be positive");
  }
  dispatch_dtype(
      dtype,
      [&] {
        launch_kv_append<float>(k_cache, v_cache, k, v, sequence_indices,
                                positions, tokens, max_requests, max_seq_len,
                                num_kv_heads, head_dim, stream);
      },
      [&] {
        launch_kv_append<half>(k_cache, v_cache, k, v, sequence_indices,
                               positions, tokens, max_requests, max_seq_len,
                               num_kv_heads, head_dim, stream);
      },
      [&] {
        launch_kv_append<__nv_bfloat16>(
            k_cache, v_cache, k, v, sequence_indices, positions, tokens,
            max_requests, max_seq_len, num_kv_heads, head_dim, stream);
      });
  detail::check_launch("KV append kernel launch");
}

}  // namespace ocat::kernels
