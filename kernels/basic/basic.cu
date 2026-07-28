#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

#include "basic.h"
#include "ocat/kernels/cuda_dtype.cuh"

namespace ocat::kernels {
namespace {

constexpr int kThreads = 256;

template <typename T>
__global__ void embedding_kernel(T *output, const TokenId *token_ids,
                                 const T *weight, int64_t elements,
                                 int vocab_size, int hidden_size) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  const int token_index = static_cast<int>(index / hidden_size);
  const int hidden_index = static_cast<int>(index % hidden_size);
  const TokenId token = token_ids[token_index];
  if (token < 0 || token >= vocab_size) {
    output[index] = T{};
    return;
  }
  output[index] =
      weight[static_cast<int64_t>(token) * hidden_size + hidden_index];
}

template <typename T>
__global__ void residual_add_kernel(T *destination, const T *source,
                                    int64_t elements) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  const float sum = detail::load_as_float(destination + index) +
                    detail::load_as_float(source + index);
  detail::store_from_float(destination + index, sum);
}

template <typename T>
__global__ void split_qkv_kernel(T *query, T *key, T *value, const T *packed,
                                 int64_t elements, int query_width,
                                 int key_width, int value_width) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  const int packed_width = query_width + key_width + value_width;
  const int token = static_cast<int>(index / packed_width);
  const int column = static_cast<int>(index % packed_width);
  if (column < query_width) {
    query[static_cast<int64_t>(token) * query_width + column] = packed[index];
  } else if (column < query_width + key_width) {
    const int key_column = column - query_width;
    key[static_cast<int64_t>(token) * key_width + key_column] = packed[index];
  } else {
    const int value_column = column - query_width - key_width;
    value[static_cast<int64_t>(token) * value_width + value_column] =
        packed[index];
  }
}

template <typename T>
__global__ void gather_rows_kernel(T *output, const T *input,
                                   const int32_t *row_indices,
                                   int64_t output_elements, int input_rows,
                                   int row_width) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= output_elements) return;
  const int output_row = static_cast<int>(index / row_width);
  const int column = static_cast<int>(index % row_width);
  const int32_t input_row = row_indices[output_row];
  if (input_row < 0 || input_row >= input_rows) {
    output[index] = T{};
    return;
  }
  output[index] = input[static_cast<int64_t>(input_row) * row_width + column];
}

template <typename T>
__global__ void gather_last_rows_kernel(T *output, const T *input,
                                        const int32_t *sequence_lengths,
                                        int64_t output_elements, int batch,
                                        int input_rows, int row_width) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= output_elements) return;
  const int output_row = static_cast<int>(index / row_width);
  if (output_row >= batch) return;
  int64_t input_row = -1;
  for (int row = 0; row <= output_row; ++row) {
    const int length = sequence_lengths[row];
    if (length <= 0) {
      output[index] = T{};
      return;
    }
    input_row += length;
  }
  if (input_row < 0 || input_row >= input_rows) {
    output[index] = T{};
    return;
  }
  const int column = static_cast<int>(index % row_width);
  output[index] = input[input_row * row_width + column];
}

template <typename T>
void launch_embedding(void *output, const TokenId *token_ids,
                      const void *weight, int tokens, int vocab_size,
                      int hidden_size, Stream stream) {
  const int64_t elements = static_cast<int64_t>(tokens) * hidden_size;
  const int blocks = static_cast<int>((elements + kThreads - 1) / kThreads);
  embedding_kernel<<<blocks, kThreads, 0, detail::cuda_stream(stream)>>>(
      static_cast<T *>(output), token_ids, static_cast<const T *>(weight),
      elements, vocab_size, hidden_size);
}

template <typename T>
void launch_residual_add(void *destination, const void *source,
                         int64_t elements, Stream stream) {
  const int blocks = static_cast<int>((elements + kThreads - 1) / kThreads);
  residual_add_kernel<<<blocks, kThreads, 0, detail::cuda_stream(stream)>>>(
      static_cast<T *>(destination), static_cast<const T *>(source), elements);
}

template <typename T>
void launch_split_qkv(void *query, void *key, void *value, const void *packed,
                      int tokens, int query_width, int key_width,
                      int value_width, Stream stream) {
  const int64_t elements =
      static_cast<int64_t>(tokens) * (query_width + key_width + value_width);
  const int blocks = static_cast<int>((elements + kThreads - 1) / kThreads);
  split_qkv_kernel<<<blocks, kThreads, 0, detail::cuda_stream(stream)>>>(
      static_cast<T *>(query), static_cast<T *>(key), static_cast<T *>(value),
      static_cast<const T *>(packed), elements, query_width, key_width,
      value_width);
}

template <typename T>
void launch_gather_rows(void *output, const void *input,
                        const int32_t *row_indices, int output_rows,
                        int input_rows, int row_width, Stream stream) {
  const int64_t elements = static_cast<int64_t>(output_rows) * row_width;
  const int blocks = static_cast<int>((elements + kThreads - 1) / kThreads);
  gather_rows_kernel<<<blocks, kThreads, 0, detail::cuda_stream(stream)>>>(
      static_cast<T *>(output), static_cast<const T *>(input), row_indices,
      elements, input_rows, row_width);
}

template <typename T>
void launch_gather_last_rows(void *output, const void *input,
                             const int32_t *sequence_lengths, int batch,
                             int input_rows, int row_width, Stream stream) {
  const int64_t elements = static_cast<int64_t>(batch) * row_width;
  const int blocks = static_cast<int>((elements + kThreads - 1) / kThreads);
  gather_last_rows_kernel<<<blocks, kThreads, 0, detail::cuda_stream(stream)>>>(
      static_cast<T *>(output), static_cast<const T *>(input), sequence_lengths,
      elements, batch, input_rows, row_width);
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
      throw std::invalid_argument("basic kernel dtype is not supported");
  }
}

}  // namespace

void embedding(void *output, const TokenId *token_ids, const void *weight,
               int tokens, int vocab_size, int hidden_size, DType dtype,
               Stream stream) {
  if (output == nullptr || token_ids == nullptr || weight == nullptr) {
    throw std::invalid_argument("embedding received a null pointer");
  }
  if (tokens <= 0 || vocab_size <= 0 || hidden_size <= 0) {
    throw std::invalid_argument("embedding dimensions must be positive");
  }
  switch (dtype) {
    case DType::kF32:
      launch_embedding<float>(output, token_ids, weight, tokens, vocab_size,
                              hidden_size, stream);
      break;
    case DType::kF16:
      launch_embedding<half>(output, token_ids, weight, tokens, vocab_size,
                             hidden_size, stream);
      break;
    case DType::kBF16:
      launch_embedding<__nv_bfloat16>(output, token_ids, weight, tokens,
                                      vocab_size, hidden_size, stream);
      break;
    default:
      throw std::invalid_argument("embedding dtype is not supported");
  }
  detail::check_launch("embedding kernel launch");
}

void residual_add(void *destination, const void *source, int64_t elements,
                  DType dtype, Stream stream) {
  if (destination == nullptr || source == nullptr) {
    throw std::invalid_argument("residual_add received a null pointer");
  }
  if (elements <= 0) {
    throw std::invalid_argument("residual_add elements must be positive");
  }
  switch (dtype) {
    case DType::kF32:
      launch_residual_add<float>(destination, source, elements, stream);
      break;
    case DType::kF16:
      launch_residual_add<half>(destination, source, elements, stream);
      break;
    case DType::kBF16:
      launch_residual_add<__nv_bfloat16>(destination, source, elements, stream);
      break;
    default:
      throw std::invalid_argument("residual_add dtype is not supported");
  }
  detail::check_launch("residual_add kernel launch");
}

void split_qkv(void *query, void *key, void *value, const void *packed,
               int tokens, int query_width, int key_width, int value_width,
               DType dtype, Stream stream) {
  if (query == nullptr || key == nullptr || value == nullptr ||
      packed == nullptr) {
    throw std::invalid_argument("split_qkv received a null pointer");
  }
  if (tokens <= 0 || query_width <= 0 || key_width <= 0 || value_width <= 0) {
    throw std::invalid_argument("split_qkv dimensions must be positive");
  }
  dispatch_dtype(
      dtype,
      [&] {
        launch_split_qkv<float>(query, key, value, packed, tokens, query_width,
                                key_width, value_width, stream);
      },
      [&] {
        launch_split_qkv<half>(query, key, value, packed, tokens, query_width,
                               key_width, value_width, stream);
      },
      [&] {
        launch_split_qkv<__nv_bfloat16>(query, key, value, packed, tokens,
                                        query_width, key_width, value_width,
                                        stream);
      });
  detail::check_launch("split_qkv kernel launch");
}

void gather_rows(void *output, const void *input, const int32_t *row_indices,
                 int output_rows, int input_rows, int row_width, DType dtype,
                 Stream stream) {
  if (output == nullptr || input == nullptr || row_indices == nullptr) {
    throw std::invalid_argument("gather_rows received a null pointer");
  }
  if (output_rows <= 0 || input_rows <= 0 || row_width <= 0) {
    throw std::invalid_argument("gather_rows dimensions must be positive");
  }
  switch (dtype) {
    case DType::kF32:
      launch_gather_rows<float>(output, input, row_indices, output_rows,
                                input_rows, row_width, stream);
      break;
    case DType::kF16:
      launch_gather_rows<half>(output, input, row_indices, output_rows,
                               input_rows, row_width, stream);
      break;
    case DType::kBF16:
      launch_gather_rows<__nv_bfloat16>(output, input, row_indices, output_rows,
                                        input_rows, row_width, stream);
      break;
    default:
      throw std::invalid_argument("gather_rows dtype is not supported");
  }
  detail::check_launch("gather_rows kernel launch");
}

void gather_last_rows(void *output, const void *input,
                      const int32_t *sequence_lengths, int batch,
                      int input_rows, int row_width, DType dtype,
                      Stream stream) {
  if (output == nullptr || input == nullptr || sequence_lengths == nullptr) {
    throw std::invalid_argument("gather_last_rows received a null pointer");
  }
  if (batch <= 0 || input_rows <= 0 || row_width <= 0) {
    throw std::invalid_argument("gather_last_rows dimensions must be positive");
  }
  dispatch_dtype(
      dtype,
      [&] {
        launch_gather_last_rows<float>(output, input, sequence_lengths, batch,
                                       input_rows, row_width, stream);
      },
      [&] {
        launch_gather_last_rows<half>(output, input, sequence_lengths, batch,
                                      input_rows, row_width, stream);
      },
      [&] {
        launch_gather_last_rows<__nv_bfloat16>(output, input, sequence_lengths,
                                               batch, input_rows, row_width,
                                               stream);
      });
  detail::check_launch("gather_last_rows kernel launch");
}

}  // namespace ocat::kernels
